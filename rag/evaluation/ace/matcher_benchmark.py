"""Phase 3.0b semantic matcher benchmark on the fixed Dev Top-5 cache.

Every matcher sees the same question text and the same cached Top-5 chunk texts; nothing else.
GT, Coverage drafts and Phase 1 annotations are used only for scoring and case selection.
Models load only inside ``score`` (one matcher group per process, so memory is measured cleanly).

    P=.venv-rag/bin/python; RUN=data/evaluation/runs/<UTC>-ace-phase3-matcher
    $P -m rag.evaluation.ace.matcher_benchmark select-poc --cache <dense-cache> --labels <labels> --phase1 <phase1> --out $RUN
    $P -m rag.evaluation.ace.matcher_benchmark score --group bge-m3 --subset poc  --cache ... --gt ... --labels ... --out $RUN
    $P -m rag.evaluation.ace.matcher_benchmark evaluate --subset poc --cache ... --gt ... --labels ... --phase1 ... --out $RUN
    (then ``score`` / ``evaluate`` with ``--subset dev`` for the candidates that passed the PoC)

Outputs contain questions and KB text: keep them under the Git-ignored ``data/evaluation/``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

from rag.evaluation import experiment_ace as ea
from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace_failure_analysis import outcome
from rag.evaluation.ace_labels import read_jsonl, sha256_text

SCHEMA = "ace-matcher-0.1"
TOP_K = ea.TOP_K
GROUPS = {"bge-m3": ("bge-m3-dense", "bge-m3-multivector"), "mrc-xlmr-squad2": ("mrc-xlmr-squad2",),
          "mrc-klue-hogeeny": ("mrc-klue-hogeeny",)}
# which MatcherOutput field is thresholded
SCORE_FIELD = {"bge-m3-dense": "relevance_score", "bge-m3-multivector": "relevance_score",
               "mrc-xlmr-squad2": "answerability_score", "mrc-klue-hogeeny": "answerability_score"}
NATIVE_THRESHOLD = {"mrc-xlmr-squad2": 0.0}  # SQuAD2 decision rule: best span beats the null score

# PoC strata: (label, Phase 1 reason / Phase 2 selection keys, how many)
POC_STRATA = (
    ("expression_mismatch", {"lexical_mismatch", "function_term_threshold", "category_taxonomy_mismatch"}, "false_rejection", 4),
    ("topic_only_document", {"topical_not_answer"}, None, 3),
    ("entity_brand_mismatch", {"target_mismatch", "entity_hierarchy", "entity_masked_in_kb"}, None, 3),
    ("request_action_mismatch", {"generic_term_overlap", "handoff_route_reference"}, "false_acceptance", 3),
    ("numeric_condition_mismatch", {"numeric_condition", "channel_condition", "condition_mismatch"}, None, 3),
    ("negation_exception", None, None, 2),
    ("partial_evidence", {"partial_coverage", "multi_document", "subspan_in_long_chunk"}, None, 3),
    ("answerable_control", None, "control_clean", 3),
    ("no_answer", None, "control_correct_rejection", 3),
)


def _w(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _labels(labels: Path | None, name: str) -> list[dict[str, Any]]:
    return read_jsonl(labels / name) if labels and (labels / name).exists() else []


# ---------------------------------------------------------------- PoC selection


def select_poc(items: Sequence[Mapping[str, Any]], failure_cases: Mapping[str, Mapping[str, Any]],
               sets: Sequence[Mapping[str, Any]], reqs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic, label-driven PoC sample (ids sorted, first unused per stratum)."""
    ids = sorted(i["id"] for i in items)
    set_reason = {s["query_id"]: s["selection_reason"] for s in sets}
    negation = {r["query_id"] for r in reqs if r["requirement_type"] == "NEGATION" or r.get("polarity") == "negative"}
    used: set[str] = set()
    out = []
    for label, reasons, extra, n in POC_STRATA:
        picked = 0
        for q in ids:
            if picked >= n or q in used:
                continue
            case = failure_cases.get(q) or {}
            tags = {case.get("primary_reason"), *case.get("secondary_reasons", [])} - {None}
            if label == "negation_exception":
                ok, why = q in negation, "requirement with NEGATION type or negative polarity (Phase 2 draft)"
            elif reasons is None:
                ok, why = set_reason.get(q) == extra, f"Phase 2 coverage set selection_reason={extra}"
            else:
                ok = bool(tags & reasons) and (extra is None or case.get("outcome") == extra)
                why = f"Phase 1 reasons {sorted(tags & reasons)}, A2 outcome {case.get('outcome')}"
            if ok:
                used.add(q)
                picked += 1
                out.append({"id": q, "stratum": label, "reason": why, "phase1_group": case.get("group"),
                            "label_basis": "selection uses unreviewed Phase 1/2 annotations"})
    return out


# ---------------------------------------------------------------- scoring


def _matchers(group: str, device: str):
    if group == "bge-m3":
        from rag.evaluation.ace.matchers.dense import DenseMatcher
        from rag.evaluation.ace.matchers.multivector import BgeM3Encoder, MultiVectorMatcher

        enc = BgeM3Encoder(device=device)
        return enc, [DenseMatcher(enc), MultiVectorMatcher(enc)]
    from rag.evaluation.ace.matchers.extractive_qa import ExtractiveQAMatcher

    m = ExtractiveQAMatcher(group, device=device)
    return None, [m]


def _rss_mb() -> float:
    import psutil

    return round(psutil.Process().memory_info().rss / 2**20, 1)


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1)


def _snapshot_mb(model_id: str, revision: str | None, subfolder: str = "") -> float | None:
    try:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(model_id, revision=revision, local_files_only=True)) / subfolder
        return round(sum(p.resolve().stat().st_size for p in root.rglob("*") if p.is_file() and p.suffix in (".bin", ".safetensors", ".pt")) / 2**20, 1)
    except Exception:  # noqa: BLE001 - size is informational
        return None


def score(group: str, subset: str, cache_path: Path, gt_path: Path, labels: Path | None, out: Path, *, device: str = "cpu") -> dict[str, Any]:
    if "test" in gt_path.name.lower():
        raise SystemExit("Phase 3.0b is Dev only")
    import torch

    items = r3.load_cache(cache_path)
    gt_ids = {r["id"] for r in read_jsonl(gt_path)}
    if {i["id"] for i in items} - gt_ids:
        raise SystemExit("cache contains ids outside the given GT split")
    if subset == "poc":
        keep = {r["id"] for r in read_jsonl(out / "poc-selection.jsonl")}
        items = [i for i in items if i["id"] in keep]
    cf_rows = _labels(labels, "counterfactual_dev.jsonl") if subset == "dev" else []
    rss0 = _rss_mb()
    enc, matchers = _matchers(group, device)
    load = matchers[0].load()
    rss_loaded = _rss_mb()
    pre = None
    if enc is not None:
        uniq = list({h["chunk_id"]: h for i in items for h in i["hits"][:TOP_K]}.values())
        pre = enc.precompute(uniq)
    # warm-up on a question outside the timed loop
    for m in matchers:
        m.match_batch(items[0]["query"], items[0]["hits"][:TOP_K])
    rows, batch_ms = [], defaultdict(list)
    for kind, units in (("dev", [(i["id"], i["query"], i["hits"][:TOP_K]) for i in items]),
                        ("cf", [(r["cf_id"], r["query"], [{"chunk_id": f"{r['base_chunk_id']}#cf:{r['variant_type']}",
                                                            "document_id": r["base_document_id"], "text": r["text"]}]) for r in cf_rows])):
        for uid, query, hits in units:
            per = {}
            for m in matchers:
                t0 = perf_counter()
                outs = m.match_batch(query, hits)
                ms = (perf_counter() - t0) * 1000
                if kind == "dev":
                    batch_ms[m.name].append(ms)
                per[m.name] = {"batch_ms": round(ms, 3), "outputs": [asdict(o) for o in outs]}
            rows.append({"id": uid, "kind": kind, "query": query,
                         "chunks": [{"chunk_id": h["chunk_id"], "document_id": h["document_id"], "rank": n + 1,
                                     "content_sha256": sha256_text(h["text"])} for n, h in enumerate(hits)],
                         "matchers": per})
    suffix = f"{group}-{subset}"
    _w(out / f"scores-{suffix}.jsonl", rows)
    latency = {"group": group, "subset": subset, "device": device, "torch_threads": torch.get_num_threads(),
               "torch": torch.__version__, "load": load, "rss_mb": {"before_load": rss0, "after_load": rss_loaded,
                                                                   "after_scoring": _rss_mb(), "peak": _peak_mb()},
               "vram": "not applicable (CPU run; no CUDA on this machine)",
               "disk_mb": _snapshot_mb(load["model_id"], load.get("revision"), load.get("subfolder", "")),
               "per_matcher": {name: {"questions": len(v), "batch": "Top-5 chunks of one question",
                                      "mean_ms": round(sum(v) / len(v), 3), "p50_ms": ea._pct(v, 0.5), "p95_ms": ea._pct(v, 0.95)}
                               for name, v in batch_ms.items()}}
    if enc is not None:
        latency["doc_precompute"] = pre
        latency["doc_cache"] = enc.save_cache(out / f"bge-m3-doc-cache-{subset}.npz")
        latency["doc_cache"]["counterfactual_texts_encoded_separately"] = len(cf_rows)
        latency["doc_cache_total_encode_s"] = round(enc.precompute_s, 3)
    (out / f"latency-{suffix}.json").write_text(json.dumps(latency, ensure_ascii=False, indent=2), encoding="utf-8")
    return latency


# ---------------------------------------------------------------- evaluation


def _load_scores(out: Path, subset: str) -> dict[str, dict[str, Any]]:
    """{matcher: {unit_id: row}} from every scores file of the subset."""
    res: dict[str, dict[str, Any]] = defaultdict(dict)
    for p in sorted(out.glob(f"scores-*-{subset}.jsonl")):
        for row in read_jsonl(p):
            for name, data in row["matchers"].items():
                res[name][row["id"]] = {**row, "batch_ms": data["batch_ms"], "outputs": {o["chunk_id"]: o for o in data["outputs"]}}
    return res


def _score(o: Mapping[str, Any], matcher: str) -> float | None:
    return o.get(SCORE_FIELD[matcher])


def _context_select(hits: Sequence[Mapping[str, Any]]) -> list[str]:
    if not hits:
        return []
    _, context = r3._backend()
    return list(context.build_official_context(ea._chunks(hits), max_chunks=TOP_K).selected_chunk_ids)


def _phase1_tags(case: Mapping[str, Any] | None) -> list[str]:
    return sorted({case.get("primary_reason"), *case.get("secondary_reasons", [])} - {None}) if case else []


def evaluate(subset: str, cache_path: Path, gt_path: Path, labels: Path | None, phase1: Path | None, out: Path) -> dict[str, Any]:
    if "test" in gt_path.name.lower():
        raise SystemExit("Phase 3.0b is Dev only")
    items_all = r3.load_cache(cache_path)
    reqs = defaultdict(list)
    for r in _labels(labels, "requirements_dev.jsonl"):
        reqs[r["query_id"]].append(r)
    cells = _labels(labels, "coverage_cells_dev.jsonl")
    cf_rows = _labels(labels, "counterfactual_dev.jsonl")
    classes = mm.chunk_classes(cells, reqs)
    failure = {r["id"]: r for r in read_jsonl(phase1 / "failure-cases.jsonl")} if phase1 else {}
    poc = {r["id"]: r for r in read_jsonl(out / "poc-selection.jsonl")} if (out / "poc-selection.jsonl").exists() else {}
    items = [i for i in items_all if subset == "dev" or i["id"] in poc]
    scores = _load_scores(out, subset)

    # A2 on exactly the same items (reproduction check on the full Dev set)
    a2_gate = ea.registry()["PROD_A2"]
    r3._backend()
    a2_dec, _, _ = ea.run_gate(a2_gate, {i["id"]: ea.gate_request(i) for i in items_all})
    a2_sel = {q: d.selected_document_ids for q, d in a2_dec.items()}
    report: dict[str, Any] = {"schema_version": SCHEMA, "subset": subset, "questions": len(items),
                              "a2_reproduction": ea.reproduce_a2(items_all, a2_dec, phase1),
                              "baselines": {"PROD_A2": _strip(mm.selection_summary(items, a2_sel))}, "matchers": {}}
    thresholds, failure_rows = {}, []
    for name, by_id in sorted(scores.items()):
        dev_rows = {q: r for q, r in by_id.items() if r["kind"] == "dev"}
        missing = [i["id"] for i in items if i["id"] not in dev_rows]
        if missing:
            report["matchers"][name] = {"status": "incomplete", "missing": len(missing)}
            continue
        sc = {i["id"]: {c: _score(o, name) for c, o in dev_rows[i["id"]]["outputs"].items()} for i in items}
        prefix = {i["id"]: mm.prefix_selections(i, sc[i["id"]], _context_select) for i in items}
        gt_pos = [sc[i["id"]][h["chunk_id"]] for i in items for h in i["hits"][:TOP_K] if h["document_id"] in i["relevant"]]
        gt_neg = [sc[i["id"]][h["chunk_id"]] for i in items for h in i["hits"][:TOP_K] if h["document_id"] not in i["relevant"]]
        una_neg = [sc[i["id"]][h["chunk_id"]] for i in items if not i["relevant"] for h in i["hits"][:TOP_K]]
        res: dict[str, Any] = {"score_field": SCORE_FIELD[name],
                               "chunk_separation_gt": {**mm.separation([x for x in gt_pos if x is not None], [x for x in gt_neg if x is not None]),
                                                       "label_basis": "human-reviewed GT (chunk positive = its document is GT-relevant)"},
                               "unanswerable_chunk_score_mean": round(sum(una_neg) / len(una_neg), 4) if una_neg else None}
        res["warnings"] = dict(Counter(w.split(":")[0] for r in dev_rows.values() for o in r["outputs"].values() for w in o["warnings"]))
        lat = [r["batch_ms"] for r in dev_rows.values()]
        res["latency_ms_top5_batch"] = {"mean": round(sum(lat) / len(lat), 3), "p50": ea._pct(lat, 0.5), "p95": ea._pct(lat, 0.95)}
        if name in NATIVE_THRESHOLD:
            t = NATIVE_THRESHOLD[name]
            native_sel = {i["id"]: mm.select_at(*prefix[i["id"]], t) for i in items}
            res["native_decision"] = {"threshold": t, "rule": "model's own SQuAD2 no-answer rule (best span - null > 0)",
                                      **_strip(mm.selection_summary(items, native_sel)),
                                      "no_answer_chunks_on_unanswerable": mm.rate(sum(x < t for x in una_neg), len(una_neg))}
        if name.startswith("mrc"):
            res["spans"] = _span_report(items, dev_rows, classes, name)
        sw = mm.sweep(items, prefix)
        cv = mm.cross_validate(items, prefix) if subset == "dev" else None
        final = mm.choose_threshold(items, prefix)
        t = final["threshold"]
        final_sel = {i["id"]: mm.select_at(*prefix[i["id"]], t) for i in items}
        res["full_dev_threshold"] = {**final, "note": "chosen and applied on the same questions: reference only, not generalisation"}
        res["at_full_dev_threshold"] = _strip(mm.selection_summary(items, final_sel))
        res["vs_PROD_A2_full_dev_threshold"] = _transitions(items, a2_sel, final_sel)
        flat = {(q, c): s for q, d in sc.items() for c, s in d.items()}
        res["provisional_chunk_classes"] = mm.provisional_chunk_metrics(classes, flat, t)
        if cv:
            oof = cv["runs"][0]["selected"]
            res["cross_validation"] = {**{k: cv[k] for k in ("k", "repeats", "objective", "aggregate")},
                                       "seed0": {**_strip(mm.selection_summary(items, oof)),
                                                 "fold_thresholds": cv["runs"][0]["thresholds"]},
                                       "seed0_vs_PROD_A2": _transitions(items, a2_sel, oof)}
            res["by_phase1_failure_cv_seed0"] = _by_failure(items, a2_sel, oof, failure)
            res["expression_mismatch_recovery"] = _recovery(items, a2_sel, oof, failure)
            if cf_rows:
                fold_of = cv["runs"][0]["fold_of"]
                fold_t = {th["fold"]: th["threshold"] for th in cv["runs"][0]["thresholds"]}
                cf_scores = {q: _score(next(iter(r["outputs"].values())), name) for q, r in by_id.items() if r["kind"] == "cf"}
                if len(cf_scores) == len(cf_rows):
                    pred_cv = {r["cf_id"]: (cf_scores[r["cf_id"]] is not None and cf_scores[r["cf_id"]] >= fold_t[fold_of[r["query_id"]]]) for r in cf_rows}
                    pred_full = {r["cf_id"]: (cf_scores[r["cf_id"]] is not None and cf_scores[r["cf_id"]] >= t) for r in cf_rows}
                    res["counterfactual"] = {"label_basis": "provisional (Phase 2 drafts, synthetic single chunk)",
                                             "cv_seed0_threshold_of_held_out_fold": _cf(cf_rows, pred_cv),
                                             "full_dev_threshold": _cf(cf_rows, pred_full),
                                             "score_by_type": _cf_scores(cf_rows, cf_scores)}
            for i in items:
                failure_rows.append(_case_row(i, name, sc[i["id"]], dev_rows[i["id"]], a2_sel[i["id"]], oof[i["id"]], final_sel[i["id"]], failure.get(i["id"])))
        if subset == "poc":
            res["per_question"] = [{"id": i["id"], "stratum": poc[i["id"]]["stratum"], "relevant": i["relevant"],
                                    "scores": [{"rank": n + 1, "doc": h["document_id"], "gt": h["document_id"] in i["relevant"],
                                                "score": None if sc[i["id"]][h["chunk_id"]] is None else round(sc[i["id"]][h["chunk_id"]], 4),
                                                "class": (classes.get((i["id"], h["chunk_id"])) or {}).get("class")}
                                               for n, h in enumerate(i["hits"][:TOP_K])]} for i in items]
            res["poc_strata_separation"] = _strata_sep(items, sc, poc)
        thresholds[name] = {"sweep": sw, "full_dev": final,
                            "cv": None if not cv else {"aggregate": cv["aggregate"], "runs": [{k: r[k] for k in ("seed", "thresholds", "adoption", "frr", "far")} for r in cv["runs"]]}}
        report["matchers"][name] = res
    if subset == "dev":
        report["comparisons"] = _comparisons(items, scores, report)
    tag = "poc" if subset == "poc" else "dev"
    (out / f"metrics-{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"threshold-results-{tag}.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    if failure_rows:
        _w(out / "failure-analysis.jsonl", failure_rows)
    return report


def _comparisons(items, scores, report) -> dict[str, Any]:
    sc = {name: {i["id"]: {c: _score(o, name) for c, o in by_id[i["id"]]["outputs"].items()} for i in items}
          for name, by_id in scores.items() if report["matchers"].get(name, {}).get("status") != "incomplete"}
    out: dict[str, Any] = {"paired_bootstrap_auroc_gt": {}, "conditional_separation_gt": {}}
    base = "bge-m3-dense"
    for name in sc:
        if name != base and base in sc:
            out["paired_bootstrap_auroc_gt"][f"{name} vs {base}"] = mm.paired_bootstrap(items, sc[base], sc[name])
    if "bge-m3-multivector" in sc and "mrc-xlmr-squad2" in sc:
        out["paired_bootstrap_auroc_gt"]["mrc-xlmr-squad2 vs bge-m3-multivector"] = mm.paired_bootstrap(items, sc["bge-m3-multivector"], sc["mrc-xlmr-squad2"])
    for gate in ("bge-m3-dense", "bge-m3-multivector"):
        if gate not in sc:
            continue
        t = report["matchers"][gate]["full_dev_threshold"]["threshold"]
        for other in sc:
            if other != gate:
                out["conditional_separation_gt"][f"{other} | accepted by {gate}"] = mm.conditional_separation(items, sc[gate], t, sc[other])
    out["note"] = "exploratory diagnostics for the ECM design; not a selection criterion on their own"
    return out


def _strip(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if k != "variant_metrics"} | {
        "precision_label_micro": summary["variant_metrics"]["precision_label_micro"],
        "unlabeled_evidence_adoption": summary["variant_metrics"]["unlabeled_evidence_adoption"],
        "mean_selected_docs_answerable": summary["variant_metrics"]["mean_selected_docs_answerable"]}


def _top(i):
    return [h["document_id"] for h in i["hits"][:TOP_K]]


RANK = {"clean": 2, "accepted_with_unlabeled": 2, "correct_rejection": 2, "false_rejection": 0, "retrieval_failure": 0, "false_acceptance": 0}


def _transitions(items, base, other) -> dict[str, Any]:
    trans, change = Counter(), Counter()
    for i in items:
        a, b = outcome(set(i["relevant"]), _top(i), base[i["id"]]), outcome(set(i["relevant"]), _top(i), other[i["id"]])
        if a != b:
            trans[f"{a}->{b}"] += 1
        d = RANK[b] - RANK[a]
        change["improved" if d > 0 else "regressed" if d < 0 else "same"] += 1
    return {**dict(change), "transitions": dict(trans)}


def _by_failure(items, a2, sel, failure) -> dict[str, Any]:
    out: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        case = failure.get(i["id"])
        a = outcome(set(i["relevant"]), _top(i), a2[i["id"]])
        b = outcome(set(i["relevant"]), _top(i), sel[i["id"]])
        d = RANK[b] - RANK[a]
        verdict = "improved" if d > 0 else "regressed" if d < 0 else "same"
        keys = [f"a2:{a}"] + ([f"group:{case['group']}", *[f"reason:{t}" for t in _phase1_tags(case)]] if case else ["group:not_in_phase1_80"])
        for k in keys:
            out[k][verdict] += 1
            out[k][f"->{b}"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def _recovery(items, a2, sel, failure) -> dict[str, Any]:
    lex = [i for i in items if outcome(set(i["relevant"]), _top(i), a2[i["id"]]) == "false_rejection"
           and {"lexical_mismatch", "function_term_threshold"} & set(_phase1_tags(failure.get(i["id"])))]
    fr = [i for i in items if outcome(set(i["relevant"]), _top(i), a2[i["id"]]) == "false_rejection"]
    fa = [i for i in items if outcome(set(i["relevant"]), _top(i), a2[i["id"]]) == "false_acceptance"]
    ok = [i for i in items if outcome(set(i["relevant"]), _top(i), a2[i["id"]]) in ("clean", "accepted_with_unlabeled")]
    adopted = lambda i: bool(set(sel[i["id"]]) & set(i["relevant"]))  # noqa: E731
    return {"expression_mismatch_recovery": {**mm.rate(sum(adopted(i) for i in lex), len(lex)),
                                             "basis": "A2 false rejections tagged lexical_mismatch / function_term_threshold in Phase 1 (unreviewed annotation)"},
            "a2_false_rejection_recovered": mm.rate(sum(adopted(i) for i in fr), len(fr)),
            "a2_false_acceptance_rejected": mm.rate(sum(not sel[i["id"]] for i in fa), len(fa)),
            "a2_adopted_newly_lost": mm.rate(sum(not adopted(i) for i in ok), len(ok))}


def _cf(rows, pred) -> dict[str, Any]:
    m = ea.counterfactual_metrics(rows, pred)
    by = m["accuracy_by_type"]
    return {"accuracy": m["accuracy"], "accuracy_by_type": by,
            "entity_mismatch_rejection (target_change)": by.get("target_change"),
            "condition_mismatch_rejection (condition_change)": by.get("condition_change"),
            "info_removal_rejection": m["info_removal_rejection_rate"], "original_acceptance": m["original_acceptance_rate"]}


def _cf_scores(rows, scores) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        if scores.get(r["cf_id"]) is not None:
            by[r["variant_type"]].append(scores[r["cf_id"]])
    # paired drop vs the original of the same query/chunk
    orig = {(r["query_id"], r["base_chunk_id"]): scores.get(r["cf_id"]) for r in rows if r["variant_type"] == "original"}
    drops = defaultdict(list)
    for r in rows:
        o = orig.get((r["query_id"], r["base_chunk_id"]))
        if r["variant_type"] != "original" and o is not None and scores.get(r["cf_id"]) is not None:
            drops[r["variant_type"]].append(scores[r["cf_id"]] - o)
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    return {t: {"mean": mean(v), "n": len(v), "paired_delta_vs_original_mean": mean(drops.get(t, [])),
                "paired_lower_than_original": f"{sum(d < 0 for d in drops.get(t, []))}/{len(drops.get(t, []))}"}
            for t, v in sorted(by.items())}


def _span_report(items, rows, classes, name) -> dict[str, Any]:
    tot = valid = 0
    agree = []
    una_pos = una_tot = 0
    for i in items:
        for h in i["hits"][:TOP_K]:
            o = rows[i["id"]]["outputs"][h["chunk_id"]]
            if o["candidate_spans"]:
                tot += 1
                valid += bool(o["candidate_spans"][0].get("in_source"))
                cls = classes.get((i["id"], h["chunk_id"]))
                if cls and cls["class"] == "sufficient":
                    a = mm.span_agreement(o["candidate_spans"][0]["text"], cls["spans"])
                    if a:
                        agree.append(a)
            if not i["relevant"] and name in NATIVE_THRESHOLD and o["answerability_score"] is not None:
                una_tot += 1
                una_pos += o["answerability_score"] >= NATIVE_THRESHOLD[name]
    out = {"best_span_verbatim_in_source": mm.rate(valid, tot),
           "provisional_span_agreement_on_sufficient_chunks": {
               "label_basis": "Phase 2 draft evidence spans (unreviewed): not Span EM/F1 against reviewed answers",
               "n": len(agree), "exact": mm.rate(sum(a["exact"] for a in agree), len(agree)),
               "pred_inside_gold": mm.rate(sum(a["contained"] for a in agree), len(agree)),
               "char_f1_mean": round(sum(a["char_f1"] for a in agree) / len(agree), 4) if agree else None},
           "reviewed_span_em_f1": "not measured: no human-reviewed answer spans exist"}
    if una_tot:
        out["unanswerable_question_chunks_with_span_above_native_threshold"] = mm.rate(una_pos, una_tot)
    return out


def _strata_sep(items, sc, poc) -> dict[str, Any]:
    by = defaultdict(lambda: ([], []))
    for i in items:
        for h in i["hits"][:TOP_K]:
            s = sc[i["id"]][h["chunk_id"]]
            if s is not None:
                by[poc[i["id"]]["stratum"]][0 if h["document_id"] in i["relevant"] else 1].append(s)
    return {k: mm.separation(*v) for k, v in sorted(by.items())}


def _case_row(i, name, sc, row, a2, oof, final, case) -> dict[str, Any]:
    top = _top(i)
    return {"id": i["id"], "matcher": name, "query": i["query"], "relevant": i["relevant"],
            "phase1_group": (case or {}).get("group"), "phase1_reasons": _phase1_tags(case),
            "a2": {"selected": a2, "outcome": outcome(set(i["relevant"]), top, a2)},
            "cv_seed0": {"selected": oof, "outcome": outcome(set(i["relevant"]), top, oof)},
            "full_dev_threshold": {"selected": final, "outcome": outcome(set(i["relevant"]), top, final)},
            "chunks": [{"rank": n + 1, "chunk_id": h["chunk_id"], "document_id": h["document_id"], "gt_relevant": h["document_id"] in i["relevant"],
                        "score": sc[h["chunk_id"]], "spans": [{k: s[k] for k in ("text", "start", "end", "score")} for s in row["outputs"][h["chunk_id"]]["candidate_spans"][:1]],
                        "diag": {k: v for k, v in row["outputs"][h["chunk_id"]].get("extra", {}).items() if k in ("min_token_sim", "weakest_alignments", "cls_null_score", "best_span_score")}}
                       for n, h in enumerate(i["hits"][:TOP_K])]}


# ---------------------------------------------------------------- manifest / CLI


def write_manifest(out: Path, args: argparse.Namespace, argv: Sequence[str]) -> None:
    path = out / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema_version": SCHEMA, "commands": []}
    m["commands"].append({"at": datetime.now(timezone.utc).isoformat(), "argv": shlex.join(["python", "-m", "rag.evaluation.ace.matcher_benchmark", *argv])})
    m["git"] = {"commit": ea._git("rev-parse", "HEAD"), "branch": ea._git("branch", "--show-current"),
                "dirty": (ea._git("status", "--porcelain") or "").splitlines()}
    m["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(), "hf_offline": os.environ.get("HF_HUB_OFFLINE")}
    inputs = m.setdefault("inputs", {})
    for key in ("cache", "gt"):
        p = getattr(args, key, None)
        if p:
            inputs[key] = {"path": str(p), "sha256": ea.file_sha(Path(p))}
    if getattr(args, "labels", None):
        inputs["labels"] = {p.name: ea.file_sha(p) for p in sorted(Path(args.labels).glob("*.jsonl"))}
    from rag.evaluation.ace.matchers.extractive_qa import CHECKPOINTS

    m["models"] = {"bge-m3": {"model_id": "BAAI/bge-m3", "weights": "local HF snapshot shared with retrieval (no re-download)"},
                   **{k: {"model_id": c.model_id, "revision": c.revision, "subfolder": c.subfolder,
                          "verified_no_answer": c.verified_no_answer, "license": c.license} for k, c in CHECKPOINTS.items()}}
    m["conditions"] = {"top_k": TOP_K, "retrieval": "fixed cached BGE-M3 Top-5 (no live Chroma)", "context_builder": "unchanged build_official_context",
                       "excluded": ["scope validator", "constraint validator", "cross-document coverage", "FEG", "LLM / SEV", "guardrails"],
                       "split": "dev only; Test 95 not opened"}
    path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select-poc", "score", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--labels", type=Path)
        p.add_argument("--out", type=Path, required=True)
        if name != "select-poc":
            p.add_argument("--gt", type=Path, required=True)
            p.add_argument("--subset", choices=("poc", "dev"), required=True)
        if name != "score":
            p.add_argument("--phase1", type=Path)
        if name == "score":
            p.add_argument("--group", choices=sorted(GROUPS), required=True)
            p.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "select-poc":
        items = r3.load_cache(args.cache)
        failure = {r["id"]: r for r in read_jsonl(args.phase1 / "failure-cases.jsonl")}
        rows = select_poc(items, failure, _labels(args.labels, "coverage_sets_dev.jsonl"), _labels(args.labels, "requirements_dev.jsonl"))
        _w(args.out / "poc-selection.jsonl", rows)
        print(json.dumps(Counter(r["stratum"] for r in rows), ensure_ascii=False), len(rows))
    elif args.cmd == "score":
        print(json.dumps(score(args.group, args.subset, args.cache, args.gt, args.labels, args.out, device=args.device), ensure_ascii=False, indent=1))
    else:
        rep = evaluate(args.subset, args.cache, args.gt, args.labels, args.phase1, args.out)
        print(json.dumps(rep["a2_reproduction"].get("matches_reference"), ensure_ascii=False))
        if not all(rep["a2_reproduction"]["matches_reference"].values()):
            write_manifest(args.out, args, argv)
            return 1
    write_manifest(args.out, args, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
