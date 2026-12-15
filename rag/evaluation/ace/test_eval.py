"""ACE-Gate Phase 4 Part 2: independent Test evaluation of the frozen configuration (no fitting on Test).

Subcommands::

    prepare   fit the comparison baselines on Dev only (Dense-only / MV-only single thresholds) and write
              ``baseline-config.json`` before any Test outcome is computed
    evaluate  apply the frozen ACE-Gate + the fixed baselines to the Test cache; SEV results are read only for
              questions a configuration calls (the frozen P3 uses only the questions it selects)

Test GT labels are used only to score outcomes (never for retrieval, features, evidence selection, SEV input or calls).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import frozen_gate as fg
from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace import sev_integration as si
from rag.evaluation.ace.scope_benchmark import Gate, choose_mv
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-phase4-test-eval-0.1"
RAND_SEEDS, RAND_DRAWS = 10, 20  # same as the Dev matched-random control (10 seeds x 20 draws)
GOOD = ("clean", "accepted_with_unlabeled")


def prepare(dev_cache: Path, dev_gt: Path, phase3b: Path, out: Path) -> dict[str, Any]:
    lite = si.Lite(dev_cache, dev_gt, phase3b)
    M, gate = lite.M, lite.gate
    allm = np.ones(len(lite.items), bool)
    cfg = {"schema": SCHEMA, "fitted_on": "Dev 143 (all)", "rule": "scope_benchmark.choose_mv on all Dev questions (same rule as the CV folds)"}
    for name, sc in (("dense_only", M.dense), ("multivector_only", M.mv)):
        ch = choose_mv(gate, np.where(M.elig, sc, np.nan), allm)
        cfg[name] = {"t": ch["t_mv"], "rule": ch["rule"], "dev_train_adoption_frr_far": ch["train"]}
    cfg["a2"] = "PROD_A2 rule gate (experiment_ace.registry), no training"
    cfg["random"] = f"offline: UNCERTAIN + P3's non-UNCERTAIN call count drawn at random from non-UNCERTAIN questions with official evidence; {RAND_SEEDS} seeds x {RAND_DRAWS} draws"
    cfg["full_sev"] = "P6: every question with official evidence"
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline-config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return cfg


class TestData:
    def __init__(self, run: Path, gt: Path) -> None:
        self.items = r3.load_cache(run / "dense-cache-test.jsonl")
        by = {u.id: u for u in lb.load_units(run / "ecm-test.jsonl")}
        self.units = [by[i["id"]] for i in self.items]
        for i, u in zip(self.items, self.units, strict=True):
            if [r.evidence_id for r in u.rows] != [h["chunk_id"] for h in i["hits"][:lb.TOP_K]]:
                raise SystemExit("ECM rows are not in retrieval order")
        self.M = lb.Matrix(self.units, lb.TOP_K)
        self.gate = Gate(self.items)
        self.ctx = lb.Context(run, self.items)
        self.gt = {r["id"]: r for r in read_jsonl(gt)}
        self.idx = {i["id"]: k for k, i in enumerate(self.items)}


def _fuse(td: TestData, rows, calls, store, integ) -> dict[str, dict[str, Any]]:
    out = {}
    for i in td.items:
        q = i["id"]
        row = rows[q]
        sres = store.get(q) if q in calls else None
        call = sres is not None
        sent = [h["chunk_id"] for h in i["hits"][:lb.TOP_K]]
        fused = integ.fuse(row["d"], row["sel"].selected, si._as_result(sres) if sres else None, sent,
                           role=integ._role(row["d"]) if call else None)
        ev = list(fused.evidence_ids) if fused.decision == "SUFFICIENT" else []
        out[q] = {"call": call, "feg": row["d"], "final": fused.decision, "evidence": ev, "docs": si._docs(i, ev) if ev else [],
                  "feg_docs": si._docs(i, row["sel"].selected) if row["d"] == "SUFFICIENT" else [],
                  "latency_ms": sres.get("latency_ms") if call else 0.0, "prompt_tokens": sres.get("prompt_tokens") if call else 0,
                  "completion_tokens": sres.get("completion_tokens") if call else 0, "status": sres.get("status") if call else None,
                  "bin": si._bin(row["f"]["top"])}
    return out


def _metrics(td: TestData, sel_docs: Mapping[str, list[str]], ids: Sequence[str], chunks: Mapping[str, list[str]] | None) -> dict[str, Any]:
    items = [td.items[td.idx[q]] for q in ids]
    s = mm.selection_summary(items, {q: sel_docs[q] for q in ids})
    out = {k: s[k] for k in ("adoption", "frr", "far")}
    out["evidence"] = s["evidence"]
    out["outcomes"] = s["outcomes"]
    if chunks is not None:
        toks, nch = [], []
        for i in items:
            if chunks[i["id"]]:
                c, t, _ = lb.context_tokens(td.ctx, i, chunks[i["id"]])
                toks.append(t)
                nch.append(c)
        out["final_evidence_chunks_mean"] = round(mean(nch), 3) if nch else 0.0
        out["context_tokens_mean"] = round(mean(toks), 1) if toks else 0.0
        out["questions_with_evidence"] = len(toks)
    return out


def _sev_detail(td: TestData, per_q: Mapping[str, Mapping[str, Any]], ids: Sequence[str]) -> dict[str, Any]:
    sub = {q: per_q[q] for q in ids}
    s = si._summ([td.items[td.idx[q]] for q in ids], sub)
    keep = ("call_rate", "calls", "recovered", "corrected", "new_errors", "new_errors_from_sufficient_recheck", "new_false_acceptance",
            "new_false_rejection", "held", "invalid_calls", "latency_total_s", "latency_per_question_s", "prompt_tokens_total", "completion_tokens_total")
    return {k: s[k] for k in keep}


def evaluate(run: Path, gt: Path, frozen: Path, baseline_cfg: Path, sev_results: Path, out: Path) -> dict[str, Any]:
    from rag.evaluation import experiment_ace as ea

    integ = si._integ()
    td = TestData(run, gt)
    cfg = fg.load(frozen)
    base = json.loads(baseline_cfg.read_text(encoding="utf-8"))
    store = si.SevStore(sev_results)
    ids_all = [i["id"] for i in td.items]
    missing = [q for q in ids_all if store.get(q) is None]
    dec = fg.decide(cfg, td.units, td.M, td.ctx)
    rows = {q: {"d": v["decision"], "sel": v["sel"], "f": v["features"], "off": v["official"], "rs": v["s_risk"], "ri": 0.0} for q, v in dec.items()}
    subsets = {"all_95": ids_all,
               "new_76 (v1 19 used in A2 design excluded)": [q for q in ids_all if td.gt[q]["origin"] != "v1_reviewed"]}
    dev_rel = {d for r in read_jsonl(gt.parent / "gt_v2_dev.jsonl") for d in r["relevant_document_ids"]}
    subsets["strict (new_76 minus answerable sharing a relevant FAQ with Dev)"] = [
        q for q in subsets["new_76 (v1 19 used in A2 design excluded)"] if not (set(td.gt[q]["relevant_document_ids"]) & dev_rel)]

    configs: dict[str, dict[str, Any]] = {}
    # A. A2
    a2_dec, a2_lat, _ = ea.run_gate(ea.registry()["PROD_A2"], {i["id"]: ea.gate_request(i) for i in td.items})
    configs["A. A2"] = {"docs": {q: list(d.selected_document_ids) for q, d in a2_dec.items()},
                        "chunks": {q: list(d.selected_chunk_ids) for q, d in a2_dec.items()}}
    # B / C single thresholds fitted on Dev
    for key, name, sc in (("dense_only", "B. Dense-only", td.M.dense), ("multivector_only", "C. Multi-vector-only", td.M.mv)):
        mask = td.gate.masks(np.where(td.M.elig, sc, np.nan), np.array([base[key]["t"]]))[0]
        sel = td.gate.selected(mask)
        configs[name] = {"docs": sel, "chunks": {i["id"]: [h["chunk_id"] for j, h in enumerate(i["hits"][:lb.TOP_K]) if int(mask[k]) >> j & 1]
                                                  for k, i in enumerate(td.items)}}
    # D. Lite (frozen FEG + CDC, auto answers only)
    configs["D. ACE-Gate Lite"] = {"docs": {q: si._docs(td.items[td.idx[q]], v["selected"]) if v["decision"] == "SUFFICIENT" else [] for q, v in dec.items()},
                                   "chunks": {q: v["selected"] if v["decision"] == "SUFFICIENT" else [] for q, v in dec.items()}}
    # E / F / H SEV policies
    p1 = {q for q in ids_all if si._call("P1", None, rows[q], {}, integ, None)}
    if p1 != {q for q, v in dec.items() if v["p1_call"]}:
        raise SystemExit("P1 selector mismatch")
    p3 = {q for q, v in dec.items() if v["p3_call"]}
    p6 = {q for q in ids_all if si._call("P6", None, rows[q], {}, integ, None)}
    perq = {}
    for name, calls in (("E. Lite + SEV P1", p1), ("F. ACE-Gate final (Lite + sev-v2 + P3@0.2 + E0)", p3), ("H. Full SEV v2 (P6)", p6)):
        pq = _fuse(td, rows, calls, store, integ)
        perq[name] = pq
        configs[name] = {"docs": {q: v["docs"] for q, v in pq.items()}, "chunks": {q: v["evidence"] for q, v in pq.items()}}
    # G. matched random (offline)
    n_non_unc = sum(rows[q]["d"] != "UNCERTAIN" for q in p3)
    pool = sorted(q for q in ids_all if rows[q]["d"] != "UNCERTAIN" and rows[q]["off"])
    unc = {q for q in p3 if rows[q]["d"] == "UNCERTAIN"}
    rand_runs = []
    for seed in range(RAND_SEEDS):
        for draw in range(RAND_DRAWS):
            rr = random.Random(f"{seed}:P3@0.2:{draw}")
            rand_runs.append(_fuse(td, rows, unc | set(rr.sample(pool, min(n_non_unc, len(pool)))), store, integ))

    rep: dict[str, Any] = {"schema": SCHEMA, "questions": len(ids_all), "sev_results": sev_results.name, "sev_missing": missing,
                           "frozen_config_sha256": fg.sha256_file(frozen / "ace-gate-config.json"),
                           "frozen_manifest_sha256": fg.sha256_file(frozen / "freeze-manifest.json"),
                           "baseline_config_sha256": fg.sha256_file(baseline_cfg), "subsets": {k: len(v) for k, v in subsets.items()},
                           "lite_decisions": dict(Counter(v["decision"] for v in dec.values())),
                           "calls": {"P1": len(p1), "P3": len(p3), "P3_uncertain": len(unc), "P3_sufficient": n_non_unc, "P6": len(p6)},
                           "results": {}}
    for sname, ids in subsets.items():
        res = {}
        for name, c in configs.items():
            res[name] = _metrics(td, c["docs"], ids, c["chunks"])
            if name in perq:
                res[name]["sev"] = _sev_detail(td, perq[name], ids)
        rm = [_metrics(td, {q: v["docs"] for q, v in r.items()}, ids, None) for r in rand_runs]
        rs = [_sev_detail(td, r, ids) for r in rand_runs]
        res["G. Same-call-count random (offline, P3 count)"] = {
            **{k: {"value": round(mean(m[k]["value"] for m in rm if m[k]["value"] is not None), 4),
                   "p2.5": round(float(np.quantile([m[k]["value"] for m in rm if m[k]["value"] is not None], 0.025)), 4),
                   "p97.5": round(float(np.quantile([m[k]["value"] for m in rm if m[k]["value"] is not None], 0.975)), 4),
                   "denominator": rm[0][k]["denominator"]} for k in ("adoption", "frr", "far")},
            "evidence_f1": round(mean(m["evidence"]["f1"] for m in rm if m["evidence"]["f1"] is not None), 4),
            "sev": {k: round(mean(x[k] for x in rs), 3) for k in rs[0]}, "draws": len(rand_runs)}
        rep["results"][sname] = res
    # retrieval vs gate failures
    ans = [i for i in td.items if i["relevant"]]
    rep["retrieval"] = {"answerable": len(ans), "hit@5": mm.rate(sum(bool(set(i["relevant"]) & set(si._top(i))) for i in ans), len(ans)),
                        "unanswerable": len(td.items) - len(ans)}
    # bootstrap over Test question groups (same rule as Dev)
    groups = si.question_groups(gt, ids_all)
    oc = lambda docs: {q: si._oc(td.items[td.idx[q]], docs[q]) for q in ids_all}  # noqa: E731
    O = {"A2": [oc(configs["A. A2"]["docs"])], "Lite": [oc(configs["D. ACE-Gate Lite"]["docs"])],
         "P1": [oc(configs["E. Lite + SEV P1"]["docs"])], "P3": [oc(configs["F. ACE-Gate final (Lite + sev-v2 + P3@0.2 + E0)"]["docs"])],
         "RAND": [oc({q: v["docs"] for q, v in r.items()}) for r in rand_runs], "P6": [oc(configs["H. Full SEV v2 (P6)"]["docs"])]}
    rep["bootstrap_groups"] = {"groups": len(groups), "multi_question_groups": sum(len(g) > 1 for g in groups.values())}
    rep["bootstrap"] = {f"{b} - {a}": si.bootstrap(td.items, groups, O[a], O[b]) for a, b in
                        (("A2", "P3"), ("Lite", "P3"), ("RAND", "P3"), ("A2", "Lite"), ("P1", "P3"), ("P6", "P3"))}
    # SEV call quality on the full Test cache (comparison run)
    allr = list(store.rows.values())
    lat = [r["latency_ms"] for r in allr if isinstance(r.get("latency_ms"), (int, float))]
    p3lat = [store.get(q)["latency_ms"] for q in p3 if store.get(q) and isinstance(store.get(q).get("latency_ms"), (int, float))]
    pct = lambda v, x: round(float(np.quantile(v, x)) / 1000, 2) if v else None  # noqa: E731
    rep["sev_calls_full_cache"] = {
        "results": len(allr), "status": dict(Counter(r["status"] for r in allr)), "decisions": dict(Counter(r["decision"] for r in allr)),
        "model_decisions": dict(Counter(str(r.get("model_decision")) for r in allr)),
        "format_errors": sum(not (r["validation"]["json_parsed"] and r["validation"]["required_fields_present"] and r["validation"]["enums_valid"]) for r in allr),
        "quote_verification_failures": sum(r.get("model_decision") == "SUFFICIENT" and not r["validation"]["quotes_verified"] for r in allr),
        "transport_errors": sum(r["status"] == "TRANSPORT_ERROR" for r in allr),
        "timeouts": sum("timeout" in str(r.get("error") or "").lower() for r in allr),
        "latency_s": {"mean": round(mean(lat) / 1000, 2), "p50": round(median(lat) / 1000, 2), "p95": pct(lat, 0.95), "max": round(max(lat) / 1000, 2)} if lat else None,
        "p3_called_latency_s": {"n": len(p3lat), "mean": round(mean(p3lat) / 1000, 2) if p3lat else None, "p50": round(median(p3lat) / 1000, 2) if p3lat else None,
                                "p95": pct(p3lat, 0.95)},
        "p3_estimated_added_latency_per_question_s": round(sum(p3lat) / 1000 / len(ids_all), 2),
        "prompt_tokens_mean": round(mean(r["prompt_tokens"] for r in allr if r.get("prompt_tokens")), 1) if allr else None,
        "completion_tokens_mean": round(mean(r["completion_tokens"] for r in allr if r.get("completion_tokens")), 1) if allr else None}
    out.mkdir(parents=True, exist_ok=True)
    si._w(out / "per-question-test.jsonl", [{"id": q, "origin": td.gt[q]["origin"], "lite": dec[q]["decision"], "s_risk": round(dec[q]["s_risk"], 4),
                                             "p3_call": q in p3, **{n: si._oc(td.items[td.idx[q]], c["docs"][q]) for n, c in configs.items()}} for q in ids_all])
    (out / "metrics-test.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dev-cache", type=Path, required=True)
    p.add_argument("--dev-gt", type=Path, required=True)
    p.add_argument("--phase3b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--gt", type=Path, required=True)
    e.add_argument("--frozen", type=Path, required=True)
    e.add_argument("--baseline-config", type=Path, required=True)
    e.add_argument("--sev-results", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        if (a.out / "baseline-config.json").exists():
            raise SystemExit("baseline-config.json exists (never overwritten)")
        print(json.dumps(prepare(a.dev_cache, a.dev_gt, a.phase3b, a.out), ensure_ascii=False))
    else:
        if (a.out / "metrics-test.json").exists():
            raise SystemExit("metrics-test.json exists (never overwritten)")
        rep = evaluate(a.run, a.gt, a.frozen, a.baseline_config, a.sev_results, a.out)
        print(json.dumps({k: rep[k] for k in ("questions", "sev_missing", "calls", "lite_decisions")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
