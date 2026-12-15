"""Phase 3.2a add-on — does the unchanged Scope Validator (SV-0 / SV-1 / SV-2) reject the
``condition_change`` counterfactuals?  Evaluation only: no new signal, no threshold rule, no matching.

Reads the stored artifacts of a Phase 3.2a run (``alignments-dev.jsonl``, ``idf.json``,
``cf-case-groups.json``) and reuses ``scope_benchmark``'s signals, gate and cross-validation as they
are, so the thresholds are the same held-out-fold thresholds the main benchmark uses.  Nothing is
written into the Phase 3.2a run folder::

    python -m rag.evaluation.ace.scope_condition_eval --scope-run RUN_3_2A \
        --cache CACHE --labels LABELS --out NEW_RUN

Case groups below are the analyst's provisional reading of the 20 condition_change rows
(``data/evaluation/ace-gate/analysis/condition_change_failure_v0.1.md``).  They are not labels: the
label file is never changed and every result is reported both on all 20 rows and on group A.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

GROUPING_VERSION = "condition-change-grouping-0.1 (provisional, unreviewed)"

# A: evidence really insufficient  B: the edited text still answers (incomplete edit / implicature)
# C: a scope-qualified answer is possible (the question names no scope)  D: the original is already insufficient
PROVISIONAL_GROUP = {
    "gt-04265f5d86": "A", "gt-9f19923795": "A", "gt-d4e8c6f391": "A", "gt-8740cb60c3": "A", "gt-0830617d30": "A",
    "gt-e3a79d9a9c": "A", "gt-b0cacc1d1d": "A", "gt-164c549321": "A", "gt-0bef34dcad": "A", "gt-6c45400578": "A",
    "gt-26c530cc18": "B", "gt-6537db93c4": "B",
    "gt-a54ef175ff": "C", "gt-1c66e5f9a8": "C", "gt-bfa23101d1": "C", "gt-c4c0988607": "C", "gt-4d4690ee9d": "C",
    "gt-f2ce39dca0": "C",
    "gt-eed087e417": "D", "gt-e9589b0959": "D",
}

# How the edit relates to the question's condition:
# replace  a condition the question states is swapped for another value in the document
# add      the document gains (or swaps) a restriction the question never states (VIP, store visit ...)
# remove   a condition the question states is deleted from the document
CHANGE_KIND = {
    "gt-04265f5d86": "replace", "gt-9f19923795": "replace", "gt-26c530cc18": "replace", "gt-d4e8c6f391": "replace",
    "gt-8740cb60c3": "replace", "gt-0830617d30": "replace", "gt-e3a79d9a9c": "replace", "gt-eed087e417": "replace",
    "gt-164c549321": "replace", "gt-0bef34dcad": "replace", "gt-6c45400578": "replace", "gt-e9589b0959": "replace",
    "gt-6537db93c4": "add", "gt-a54ef175ff": "add", "gt-1c66e5f9a8": "add", "gt-bfa23101d1": "add",
    "gt-c4c0988607": "add", "gt-4d4690ee9d": "add", "gt-f2ce39dca0": "add",
    "gt-b0cacc1d1d": "remove",
}

# Document-side restriction that the "add" edits introduce (surface text in the edited chunk)
ADDED_RESTRICTION = {
    "gt-6537db93c4": "단체 주문", "gt-a54ef175ff": "매장 방문 포장", "gt-1c66e5f9a8": "단체 주문",
    "gt-bfa23101d1": "온라인으로 주문", "gt-c4c0988607": "매장 방문 포장", "gt-4d4690ee9d": "본사 직영점",
    "gt-f2ce39dca0": "VIP 등급 회원",
}

REPORT_SIGNALS = ("sv0", "sv1", "sv1~oovx", "sv2a@0.5", "sv2b@0.5", "sv2c", "sv2c~oovx")


def check_grouping(cc_query_ids: Sequence[str]) -> list[str]:
    problems = []
    ids = set(cc_query_ids)
    for name, table in (("group", PROVISIONAL_GROUP), ("change_kind", CHANGE_KIND)):
        if set(table) != ids:
            problems.append(f"{name}: ids differ from the condition_change rows (missing {sorted(ids - set(table))}, extra {sorted(set(table) - ids)})")
    if not set(ADDED_RESTRICTION) <= {q for q, k in CHANGE_KIND.items() if k == "add"}:
        problems.append("added restriction given for a non-'add' case")
    return problems


def rate(n: int, d: int) -> dict[str, Any]:
    return {"value": round(n / d, 4) if d else None, "numerator": n, "denominator": d}


def rejection_table(rows: Sequence[Mapping[str, Any]], per_seed: Sequence[Mapping[str, bool]]) -> dict[str, Any]:
    """Seed-0 rejection count and the mean rejection rate over all seeds for one subset of rows."""
    if not rows:
        return {"seed0": rate(0, 0), "mean_over_seeds": None}
    p0 = per_seed[0]
    mean = sum(sum(not p[r["cf_id"]] for r in rows) / len(rows) for p in per_seed) / len(per_seed)
    return {"seed0": rate(sum(not p0[r["cf_id"]] for r in rows), len(rows)), "mean_over_seeds": round(mean, 4)}


def _span_tokens(span: Mapping[str, Any] | None, offsets) -> list[int]:
    if not span or span.get("start") is None:
        return []
    s, e = span["start"], span["end"]
    return [k for k, o in enumerate(offsets) if o and o[0] < e and s < o[1]]


def run(scope_run: Path, cache: Path, labels: Path, out: Path) -> dict[str, Any]:
    from rag.evaluation import experiment_r3 as r3
    from rag.evaluation.ace import scope_benchmark as sb
    from rag.evaluation.ace_labels import read_jsonl

    IdfTable, ScopeConfig, assess, _, _, token_importance, top_important = sb._backend_scope()
    idf = IdfTable.load(scope_run / "idf.json")
    items = r3.load_cache(cache)
    rows = read_jsonl(scope_run / "alignments-dev.jsonl")
    cf_rows = [r for r in read_jsonl(labels / "counterfactual_dev.jsonl")]
    groups = json.loads((scope_run / "cf-case-groups.json").read_text(encoding="utf-8"))
    reqs = defaultdict(dict)
    for r in read_jsonl(labels / "requirements_dev.jsonl"):
        reqs[r["query_id"]][r["requirement_id"]] = r

    cc = [r for r in cf_rows if r["variant_type"] == "condition_change"]
    tc = [r for r in cf_rows if r["variant_type"] == "target_change"]
    orig = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "original"}
    orig_ok = [r for r in orig.values() if r["expected_sufficient"]]
    problems = check_grouping([r["query_id"] for r in cc])
    if problems:
        raise SystemExit("; ".join(problems))

    sig = sb.signals(rows, idf, assess, ScopeConfig)
    gate = sb.Gate(items)
    hit = {q: [h["chunk_id"] for h in i["hits"][:sb.TOP_K]] for q, i in zip(gate.ids, items)}
    mat = lambda key: np.array([[np.nan if sig[(q, c)][key] is None else sig[(q, c)][key] for c in hit[q]] for q in gate.ids], dtype=float)  # noqa: E731
    mv = mat("sv0")
    cv_all = {"SV-0": sb.cross_validate(gate, mv, None, "mv")}
    for name in sb.SIGNALS + sb.ABLATIONS:
        for key in sb.signal_keys(name):
            for rule in ("joint", "preserve"):
                cv_all[f"{key}|{rule}"] = sb.cross_validate(gate, mv, mat(key), rule)

    clear = set(groups["clear_ids"])
    subsets = {
        "target_change_all20": tc,
        "target_change_clear": [r for r in tc if r["cf_id"] in clear],
        "condition_change_all20": cc,
        "condition_change_group_A10": [r for r in cc if PROVISIONAL_GROUP[r["query_id"]] == "A"],
        "condition_change_group_B": [r for r in cc if PROVISIONAL_GROUP[r["query_id"]] == "B"],
        "condition_change_group_C": [r for r in cc if PROVISIONAL_GROUP[r["query_id"]] == "C"],
        "condition_change_group_D": [r for r in cc if PROVISIONAL_GROUP[r["query_id"]] == "D"],
        "condition_change_replace": [r for r in cc if CHANGE_KIND[r["query_id"]] == "replace"],
        "condition_change_add": [r for r in cc if CHANGE_KIND[r["query_id"]] == "add"],
        "condition_change_remove": [r for r in cc if CHANGE_KIND[r["query_id"]] == "remove"],
        "condition_change_A_replace": [r for r in cc if PROVISIONAL_GROUP[r["query_id"]] == "A" and CHANGE_KIND[r["query_id"]] == "replace"],
    }
    variants: dict[str, Any] = {}
    preds: dict[str, list[dict[str, bool]]] = {}
    for vname, cv in cv_all.items():
        per_seed = []
        for run_ in cv["runs"]:
            th = {t["fold"]: t for t in run_["thresholds"]}
            per_seed.append({r["cf_id"]: sb._accept(sig[(r["cf_id"], r["cf_id"])], vname, th[run_["fold_of"][r["query_id"]]]) for r in cf_rows})
        preds[vname] = per_seed
        p0 = per_seed[0]
        variants[vname] = {
            "rejection": {k: rejection_table(v, per_seed) for k, v in subsets.items()},
            "original_acceptance": {"seed0": rate(sum(p0[r["cf_id"]] for r in orig_ok), len(orig_ok)),
                                    "mean_over_seeds": round(sum(sum(p[r["cf_id"]] for r in orig_ok) / len(orig_ok) for p in per_seed) / len(per_seed), 4)},
            "dev_cv": cv["aggregate"],
            "sv_off_folds_seed0": sum(t["t_sv"] == -math.inf for t in cv["runs"][0]["thresholds"]) if vname != "SV-0" else None,
        }
    sv0_p0 = preds["SV-0"][0]
    for vname, v in variants.items():
        if vname == "SV-0":
            continue
        p0 = preds[vname][0]
        v["vs_SV0_seed0"] = {
            "condition_change_newly_rejected": [r["query_id"] for r in cc if sv0_p0[r["cf_id"]] and not p0[r["cf_id"]]],
            "condition_change_newly_accepted": [r["query_id"] for r in cc if not sv0_p0[r["cf_id"]] and p0[r["cf_id"]]],
            "original_newly_rejected": [r["query_id"] for r in orig_ok if sv0_p0[r["cf_id"]] and not p0[r["cf_id"]]]}

    # per case: signals before/after, the changed condition's query tokens, weak tokens, doc-side restriction
    cases = []
    aligned = {(r["id"], r["id"]): r["alignments"][0] for r in rows if r["kind"] == "cf"}
    for r in cc:
        q = r["query_id"]
        o = orig[q]
        so, sc = sig[(o["cf_id"], o["cf_id"])], sig[(r["cf_id"], r["cf_id"])]
        ao, ac = aligned[(o["cf_id"], o["cf_id"])], aligned[(r["cf_id"], r["cf_id"])]
        offsets = [tuple(x) if x else None for x in ac["query_token_offsets"]]
        req = reqs[q].get(r["changed_requirement_id"]) if r["changed_requirement_id"] else None
        idx = _span_tokens(req.get("query_span") if req else None, offsets)
        imp = token_importance(ac["query_token_ids"], ac["query_tokens"], ac["query_token_is_special"], idf)
        top = top_important(imp, sb.TOP_IMPORTANT)
        content = sorted((t for t in imp if t.weight > 0), key=lambda t: (-t.weight, t.index))
        rank = {t.index: n + 1 for n, t in enumerate(content)}
        restriction = ADDED_RESTRICTION.get(q)
        a_o, a_c = so["assessment"], sc["assessment"]
        cases.append({
            "query_id": q, "cf_id": r["cf_id"], "group": PROVISIONAL_GROUP[q], "change_kind": CHANGE_KIND[q],
            "changed_requirement": {"id": r["changed_requirement_id"], "type": req["requirement_type"] if req else None,
                                    "query_span": (req.get("query_span") or {}).get("text") if req else None},
            "decisions_seed0": {v: {"original_accepted": preds[v][0][o["cf_id"]], "condition_change_accepted": preds[v][0][r["cf_id"]]}
                                for v in ("SV-0", "sv1|preserve", "sv1~oovx|preserve", "sv2a@0.5|joint", "sv2b@0.5|joint", "sv2c|preserve")},
            "signals": {k: {"original": so[k], "condition_change": sc[k],
                            "delta": None if so[k] is None or sc[k] is None else round(sc[k] - so[k], 4)} for k in REPORT_SIGNALS},
            "mismatch_candidate@0.5": {"original": a_o.mismatch_candidate, "condition_change": a_c.mismatch_candidate},
            "changed_condition_tokens": {
                "tokens": [ac["query_tokens"][k] for k in idx],
                "importance_rank": [rank.get(k) for k in idx], "in_top3": any(k in top for k in idx),
                "min_sim_original": round(min(ao["token_max_similarity"][k] for k in idx), 4) if idx else None,
                "min_sim_condition_change": round(min(ac["token_max_similarity"][k] for k in idx), 4) if idx else None,
                "matched_doc_token_condition_change": [ac["matched_document_token"][k] for k in idx]},
            "top3_tokens": [ac["query_tokens"][k] for k in top],
            "weak_tokens@0.5_condition_change": [w.query_token for w in a_c.weak_alignment_tokens],
            "weak_tokens@0.5_original": [w.query_token for w in a_o.weak_alignment_tokens],
            "document_side_restriction": None if not restriction else {
                "text": restriction, "in_edited_chunk": restriction in r["text"], "in_query": restriction in r["query"],
                "query_tokens_aligned_to_it": [ac["query_tokens"][k] for k, off in enumerate(ac["matched_document_token_offset"])
                                               if off and _overlaps(off, r["text"], restriction)]},
        })

    add = [c for c in cases if c["change_kind"] == "add"]
    rep = [c for c in cases if c["change_kind"] == "replace" and c["changed_condition_tokens"]["tokens"]]
    summary = {
        "doc_side_restriction_detection (add cases)": {
            "cases": len(add),
            "restriction_text_in_query": sum(c["document_side_restriction"]["in_query"] for c in add),
            "mismatch_candidate_new_vs_original": sum(c["mismatch_candidate@0.5"]["condition_change"] and not c["mismatch_candidate@0.5"]["original"] for c in add),
            "sv1_dropped": sum((c["signals"]["sv1"]["delta"] or 0) < 0 for c in add),
            "mean_sv1_delta": round(sum(c["signals"]["sv1"]["delta"] or 0 for c in add) / len(add), 4),
            "query_tokens_aligned_into_restriction": sum(bool(c["document_side_restriction"]["query_tokens_aligned_to_it"]) for c in add),
            "note": "assess() iterates query tokens only; a document token no query token aligns to cannot lower any SV signal"},
        "changed_condition_token (replace cases with a query span)": {
            "cases": len(rep),
            "in_top3_important": sum(c["changed_condition_tokens"]["in_top3"] for c in rep),
            **{f"below_tau_after_edit@{t}": sum(c["changed_condition_tokens"]["min_sim_condition_change"] < t for c in rep) for t in sb.TAUS},
            **{f"below_tau_before_edit@{t}": sum(c["changed_condition_tokens"]["min_sim_original"] < t for c in rep) for t in sb.TAUS},
            "mean_min_sim_drop": round(sum(c["changed_condition_tokens"]["min_sim_original"] - c["changed_condition_tokens"]["min_sim_condition_change"] for c in rep) / len(rep), 4)},
        "mean_signal_delta_by_kind": {k: {s: round(float(np.mean([c["signals"][s]["delta"] for c in cases if c["change_kind"] == k and c["signals"][s]["delta"] is not None])), 4)
                                          for s in REPORT_SIGNALS} for k in ("replace", "add", "remove")},
    }

    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": "ace-scope-condition-0.1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "inputs": {"scope_run": str(scope_run), "cache": str(cache), "labels": str(labels)},
              "label_basis": "counterfactual labels: provisional Phase 2 drafts (unchanged); A/B/C/D and change kinds: analyst grouping, provisional",
              "grouping_version": GROUPING_VERSION, "thresholds": "scope_benchmark.cross_validate (5-fold x 10, held-out fold of the source question)",
              "subset_sizes": {k: len(v) for k, v in subsets.items()}, "summary": summary, "variants": variants}
    (out / "metrics-condition.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=_default), encoding="utf-8")
    with (out / "condition-cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False, default=_default) + "\n")
    (out / "manifest.json").write_text(json.dumps({"argv": " ".join(sys.argv), "created_at": report["created_at"],
                                                   "grouping_version": GROUPING_VERSION}, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def _overlaps(off, text: str, term: str) -> bool:
    s = text.find(term)
    return s >= 0 and off[0] < s + len(term) and s < off[1]


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, float) and math.isinf(o):
        return None
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scope-run", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.resolve() == a.scope_run.resolve():
        raise SystemExit("--out must be a new folder, not the Phase 3.2a run")
    if "test" in a.cache.name.lower():
        raise SystemExit("Dev only")
    r = run(a.scope_run, a.cache, a.labels, a.out)
    print(json.dumps({k: r["variants"][k]["rejection"]["condition_change_all20"]["seed0"] for k in ("SV-0", "sv1|preserve", "sv2a@0.5|joint")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
