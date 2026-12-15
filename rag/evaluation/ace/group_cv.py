"""ACE-Gate Phase 4 Part 1: question-group CV, core ablation, nested policy selection (Dev only, caches only).

What changes against Phase 3-B / 3-C (nothing else):
* folds: ``mm.folds`` (one question = one group) is replaced for this process by a StratifiedGroupKFold over the
  Phase 3-C question groups (same normalised query, or same source-document set); strata = mm.stratum.
* risk-model inputs: training questions get FEG decisions from an inner group CV inside the outer training folds
  (out-of-fold), not from the FEG model fitted on themselves.  Evaluated questions use the outer-fold FEG fit.
* nested selection among P1 / P3@0.2 / P4@0.2: chosen per outer fold from inner-CV results on the outer training
  questions with a rule fixed in advance (inner FAR <= 0.10 and call rate <= 0.40 -> highest Adoption, ties to the
  simpler policy; none feasible -> lowest FAR).

SEV results are the cached sev-v2 E0 results (official Top-5 evidence, independent of folds); no model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import numpy as np

from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace import sev_integration as si
from rag.evaluation.ace.scope_benchmark import FOLDS, REPEATS
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-phase4-group-cv-0.1"
NESTED_CANDIDATES = ("P1", "P3@0.2", "P4@0.2")
SIMPLICITY = {"P1": 0, "P3@0.2": 1, "P4@0.2": 2}
TARGET_FAR, TARGET_CALL = 0.10, 0.40
ORIGINAL_FOLDS = mm.folds


# ---------------------------------------------------------------- group folds


def group_of(gt_path: Path, ids: Sequence[str]) -> dict[str, str]:
    groups = si.question_groups(gt_path, ids)
    return {q: g for g, members in groups.items() for q in members}


def make_group_folds(gmap: Mapping[str, str]):
    def folds(items: Sequence[Mapping[str, Any]], k: int, seed: int) -> dict[str, int]:
        from sklearn.model_selection import StratifiedGroupKFold

        ids = sorted((i["id"] for i in items), key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
        by = {i["id"]: i for i in items}
        y = [mm.stratum(by[q]) for q in ids]
        g = [gmap.get(q, q) for q in ids]
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        out = {}
        for f, (_, te) in enumerate(sgk.split(np.zeros(len(ids)), y, g)):
            for a in te:
                out[ids[a]] = f
        return out

    return folds


def split_check(items, gmap, fold_of) -> dict[str, Any]:
    gf = defaultdict(set)
    for i in items:
        gf[gmap[i["id"]]].add(fold_of[i["id"]])
    dist = defaultdict(Counter)
    for i in items:
        dist[fold_of[i["id"]]]["answerable" if i["relevant"] else "unanswerable"] += 1
    return {"groups_split_across_folds": sum(len(v) > 1 for v in gf.values()),
            "fold_sizes": {k: dict(v) for k, v in sorted(dist.items())}}


# ---------------------------------------------------------------- inner out-of-fold FEG decisions


def oof_decider(lite: si.Lite, folds_fn, inner_of: dict):
    arm = si.LITE_ARM
    items, units = lite.items, lite.units

    def decide(seed: int) -> dict[int, dict[str, Any]]:
        run = lite.res["runs"][seed]
        fold_of = run["fold_of"]
        out = {}
        for k, fit in run["fits"].items():
            per = {}
            s, risk, _ = lb.score_risk(lite.M, arm, lite.rel, np.zeros(len(items), bool), fit["fitted"])
            for a, u in enumerate(units):
                if fold_of[u.id] == k:
                    per[u.id] = (*lb.decide_unit(u, s[a], risk[a], fit["th"], arm, lite.ctx, lite.ctx.texts), fit["th"])
            tr_items = [i for i in items if fold_of[i["id"]] != k]
            inner = folds_fn(tr_items, FOLDS, 100_000 + seed * FOLDS + k)
            inner_of[(seed, k)] = inner
            for j in range(FOLDS):
                itrain = np.array([q in inner and inner[q] != j for q in (i["id"] for i in items)])
                s2, r2, _ = lb.score_risk(lite.M, arm, lite.rel, itrain)
                th2 = lb.fit_thresholds(lite.gate, s2, r2, itrain, arm.far_auto)
                for a, u in enumerate(units):
                    if inner.get(u.id) == j:
                        per[u.id] = (*lb.decide_unit(u, s2[a], r2[a], th2, arm, lite.ctx, lite.ctx.texts), th2)
            out[k] = {"per": per, "th": fit["th"]}
        return out

    return decide


# ---------------------------------------------------------------- nested selection of P1 / P3@0.2 / P4@0.2


def _inner_policy(policy, rows, tr, inner, lite, store, integ, idx, seed) -> dict[str, Any]:
    items, units, gate = lite.items, lite.units, lite.gate
    p, b = (policy.split("@")[0], float(policy.split("@")[1])) if "@" in policy else (policy, None)
    per_q = {}
    rng = random.Random(seed)
    for j in range(FOLDS):
        itr = [q for q in tr if inner[q] != j]
        ite = [q for q in tr if inner[q] == j]
        X = lambda qs: np.array([[rows[q]["f"][n] for n in si.FEATURES] for q in qs]) if qs else np.zeros((0, len(si.FEATURES)))  # noqa: E731
        sq = [q for q in itr if rows[q]["d"] == "SUFFICIENT"]
        ys = np.array([si._auto_outcome(items[idx[q]], gate, units[idx[q]], rows[q]["sel"].selected) not in ("clean", "accepted_with_unlabeled") for q in sq])
        iq = [q for q in itr if rows[q]["d"] == "INSUFFICIENT"]
        yi = np.array([bool(gate.retrieved[idx[q]]) for q in iq])
        ms, mi = si._fit_lr(X(sq), ys), si._fit_lr(X(iq), yi)
        both = itr + ite
        rs, ri = dict(zip(both, ms(X(both)), strict=True)), dict(zip(both, mi(X(both)), strict=True))
        r2 = {q: dict(rows[q], rs=float(rs[q]), ri=float(ri[q])) for q in both}
        thr = {}
        if b is not None:
            pr = sorted(((pp, q) for q in itr if r2[q]["d"] != "UNCERTAIN" and r2[q]["off"]
                         and (pp := si._priority(p, r2[q]["d"], r2[q]["f"], r2[q]["rs"], r2[q]["ri"], rng)) is not None), reverse=True)
            n_unc = sum(r2[q]["d"] == "UNCERTAIN" for q in itr)
            extra = max(0, int(round(b * len(itr))) - n_unc)
            thr[(p, b)] = pr[extra - 1][0] if 0 < extra <= len(pr) else (math.inf if extra == 0 else -math.inf)
        calls = {q for q in ite if si._call(p, b, r2[q], thr, integ, rng)}
        sub = [items[idx[q]] for q in ite]
        per_q.update(si._fused(sub, r2, calls, store, integ))
    return si._summ([items[idx[q]] for q in tr], per_q)


def choose(inner: Mapping[str, Mapping[str, Any]]) -> str:
    ok = [p for p, s in inner.items() if s["far"] is not None and s["far"] <= TARGET_FAR + 1e-12 and s["call_rate"] <= TARGET_CALL]
    if ok:
        return max(ok, key=lambda p: (inner[p]["adoption"] or 0, -SIMPLICITY[p]))
    return min(inner, key=lambda p: (inner[p]["far"] if inner[p]["far"] is not None else 1, SIMPLICITY[p]))


def nested(lite, hooks, inner_of, store, integ, seeds) -> dict[str, Any]:
    items = lite.items
    idx = {i["id"]: k for k, i in enumerate(items)}
    picks, runs, outcomes = [], [], []
    for seed in range(seeds):
        fold_of = lite.res["runs"][seed]["fold_of"]
        merged = {}
        for k in range(FOLDS):
            rows = hooks["rows"][(seed, k)]
            tr = [i["id"] for i in items if fold_of[i["id"]] != k]
            inner = {p: _inner_policy(p, rows, tr, inner_of[(seed, k)], lite, store, integ, idx, seed) for p in NESTED_CANDIDATES}
            pick = choose(inner)
            picks.append({"seed": seed, "fold": k, "pick": pick,
                          "inner": {p: {m: round(v[m], 4) if v[m] is not None else None for m in ("adoption", "frr", "far", "call_rate")}
                                    for p, v in inner.items()}})
            for q in (i["id"] for i in items if fold_of[i["id"]] == k):
                merged[q] = hooks["perq"][(seed, pick)][q]
        runs.append(si._summ(items, merged))
        outcomes.append({q: si._oc(items[idx[q]], v["docs"]) for q, v in merged.items()})
    return {"aggregate": si._agg(runs), "picks": picks, "pick_counts": dict(Counter(p["pick"] for p in picks))}, outcomes


# ---------------------------------------------------------------- ablation arms (same group folds)


def ablation(lite: si.Lite, gt_path: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    from rag.evaluation import experiment_ace as ea
    from rag.evaluation.ace.scope_benchmark import cross_validate as cv_single

    items, units, gate, ctx, M = lite.items, lite.units, lite.gate, lite.ctx, lite.M
    idx = {i["id"]: k for k, i in enumerate(items)}
    rep, outc = {}, {}
    a2_dec, a2_lat, _ = ea.run_gate(ea.registry()["PROD_A2"], {i["id"]: ea.gate_request(i) for i in items})
    a2_sel = {q: list(d.selected_document_ids) for q, d in a2_dec.items()}
    s, tk, nc = lb.single_summary(items, a2_sel, gate, ctx, {q: list(d.selected_chunk_ids) for q, d in a2_dec.items()})
    rep["A. A2"] = {**_m(s), "context_tokens_mean": tk["mean"] if tk else None, "chunks_mean": nc["mean"] if nc else None,
                    "trained": False, "note": "rule gate, no training; identical in every split"}
    outc["A2"] = [{q: si._oc(items[idx[q]], a2_sel[q]) for q in idx}]
    single = {"B. Dense-only": cv_single(gate, np.where(M.elig, M.dense, np.nan), None, "mv"),
              "C. Multi-vector-only": cv_single(gate, np.where(M.elig, M.mv, np.nan), None, "mv")}
    for name, cv in single.items():
        sums, oo = [], []
        for r in cv["runs"]:
            chunk_sel = {i["id"]: [h["chunk_id"] for j, h in enumerate(i["hits"][:si.TOP_K]) if int(r["mask"][k]) >> j & 1] for k, i in enumerate(items)}
            s, tk, nc = lb.single_summary(items, r["selected"], gate, ctx, chunk_sel)
            sums.append((_m(s), tk, nc))
            oo.append({q: si._oc(items[idx[q]], r["selected"][q]) for q in idx})
        rep[name] = _mean_m([x[0] for x in sums]) | {"context_tokens_mean": round(mean(x[1]["mean"] for x in sums if x[1]), 1),
                                                    "chunks_mean": round(mean(x[2]["mean"] for x in sums if x[2]), 3),
                                                    "trained": "single threshold on training folds (one-threshold gate, no UNCERTAIN)"}
        outc[name.split(". ")[1]] = oo
    arms = {"D. FEG-LR(MV)": lb.Arm("FEG-LR-MVonly", "lr", lr_features=("mv",)),
            "E. FEG-LR(MV+SV1)": lb.Arm("FEG-LR-final", "lr", lr_features=lb.LR_FINAL)}
    for name, arm in arms.items():
        res = lb.run_arm(arm, items, units, M, gate, lite.rel, ctx, None)
        sums = [lb.summarize_run(items, units, gate, r, ctx, lite.GD) for r in res["runs"]]
        rep[name] = _lite_m(sums)
        outc[name.split(". ")[1]] = [{q: si._oc(items[idx[q]], s["selected_auto"][q]) for q in idx} for s in sums]
    rep["F. Lite (FEG-LR(MV+SV1)+CDC)"] = _lite_m(lite.sums)
    outc["Lite"] = [{q: si._oc(items[idx[q]], s["selected_auto"][q]) for q in idx} for s in lite.sums]
    return rep, outc


def _m(s) -> dict[str, Any]:
    return {"adoption": s["adoption"]["value"], "frr": s["frr"]["value"], "far": s["far"]["value"],
            "evidence_precision": s["evidence"].get("precision"), "evidence_recall": s["evidence"].get("recall"),
            "evidence_f1": s["evidence"]["f1"]}


def _mean_m(ms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {k: round(float(np.mean([m[k] for m in ms if m[k] is not None])), 4) for k in ms[0]}


def _lite_m(sums) -> dict[str, Any]:
    auto = _mean_m([_m(s["auto"]) for s in sums])
    cand = _mean_m([_m(s["candidate"]) for s in sums])
    tok = lambda key: round(float(np.mean([s[key]["mean"] for s in sums if s[key]])), 1)  # noqa: E731
    pres = [s["gt_preservation_after_cdc"]["value"] for s in sums if s["gt_preservation_after_cdc"]["value"] is not None]
    return {**auto, "candidate_view": cand, "uncertain_rate": round(float(np.mean([s["uncertain_rate"] for s in sums])), 4),
            "context_tokens_candidate_mean": tok("context_tokens_candidate"), "chunks_candidate_mean": tok("chunks_candidate"),
            "gt_preservation_after_cdc": round(float(np.mean(pres)), 4) if pres else None,
            "per_seed": {k: [round(s["auto"][k]["value"], 4) for s in sums] for k in ("adoption", "frr", "far")}}


# ---------------------------------------------------------------- driver


def run(cache: Path, gt: Path, phase3b: Path, sev_results: Path, out: Path, seeds: int, id_cv_metrics: Path | None) -> dict[str, Any]:
    if any(x in gt.name.lower() for x in ("test", "blind")):
        raise SystemExit("Dev only")
    t0 = perf_counter()
    from rag.evaluation import experiment_r3 as r3

    items = r3.load_cache(cache)
    gmap = group_of(gt, [i["id"] for i in items])
    folds_fn = make_group_folds(gmap)
    mm.folds = folds_fn  # this process only: every Lite / baseline CV now splits by question group
    try:
        lite = si.Lite(cache, gt, phase3b)
        integ = si._integ()
        store = si.SevStore(sev_results)
        hooks: dict[str, Any] = {"capture": NESTED_CANDIDATES + ("P0", "P5", "P6", "RAND@0.2")}
        inner_of: dict = {}
        out.mkdir(parents=True, exist_ok=True)
        rep_sev = si.evaluate(cache, gt, phase3b, sev_results, out / "eval-group-cv", seeds=seeds,
                              decide=oof_decider(lite, folds_fn, inner_of), hooks=hooks, lite=lite)
        t_sev = perf_counter() - t0
        nest, nest_out = nested(lite, hooks, inner_of, store, integ, seeds)
        abl, abl_out = ablation(lite, gt)
        rep_sev["leakage_check"]["note"] = "folds group by question group (Phase 4); variant_groups_split_across_folds must be 0"
        decomp = {}
        for fk, ffn in (("id", ORIGINAL_FOLDS), ("group", folds_fn)):
            mm.folds = ffn
            lv = lite if fk == "group" else si.Lite(cache, gt, phase3b)
            for oof in (False, True):
                r = si.evaluate(cache, gt, phase3b, sev_results, out / f"decomp-{fk}-{'oof' if oof else 'insample'}", seeds=seeds,
                                decide=oof_decider(lv, ffn, {}) if oof else None, lite=lv)
                decomp[f"{fk}-folds / risk inputs {'inner-OOF' if oof else 'in-sample'}"] = {
                    n: {m: r["policies"][n][m]["mean"] for m in ("adoption", "frr", "far", "call_rate")}
                    for n in ("P0", "P1", "P3@0.2", "P4@0.2", "RAND@0.2", "P6")}
    finally:
        mm.folds = ORIGINAL_FOLDS
    idx = {i["id"]: k for k, i in enumerate(items)}
    checks = []
    for seed in range(seeds):
        fo = lite.res["runs"][seed]["fold_of"]
        c = split_check(items, gmap, fo)
        overlap = sum(fo[q] == k for (s_, k), inner in inner_of.items() if s_ == seed for q in inner)
        checks.append({"seed": seed, **c, "inner_oof_contains_outer_test_questions": overlap})
    pol = lambda name: [{q: si._oc(items[idx[q]], hooks["perq"][(s, name)][q]["docs"]) for q in idx} for s in range(seeds)]  # noqa: E731
    focus = defaultdict(list)
    for r in read_jsonl(out / "eval-group-cv" / "per-question-all-seeds-focus.jsonl"):
        focus[r["policy"]].append(r["outcomes"])
    groups = si.question_groups(gt, [i["id"] for i in items])
    O = {"A2": abl_out["A2"] * seeds, "MV": abl_out["FEG-LR(MV)"], "MV+SV1": abl_out["FEG-LR(MV+SV1)"], "Lite": abl_out["Lite"],
         "P1": pol("P1"), "P3": pol("P3@0.2"), "P4": pol("P4@0.2"), "RANDm(P3)": focus["MATCHED-RAND(P3@0.2)"],
         "RANDm(P4)": focus["MATCHED-RAND(P4@0.2)"], "Nested": nest_out, "P6": pol("P6")}
    pairs = [("A2", "P3"), ("A2", "P4"), ("A2", "P1"), ("A2", "Nested"), ("Lite", "P3"), ("Lite", "P4"), ("Lite", "P1"),
             ("Lite", "Nested"), ("RANDm(P3)", "P3"), ("RANDm(P4)", "P4"), ("P3", "P4"), ("P1", "P3"), ("P1", "P4"),
             ("MV", "MV+SV1"), ("A2", "Lite"), ("P3", "Nested")]
    boot = {f"{b} - {a}": si.bootstrap(items, groups, O[a], O[b]) for a, b in pairs}
    id_cv = None
    if id_cv_metrics and id_cv_metrics.exists():
        old = json.loads(id_cv_metrics.read_text(encoding="utf-8"))["policies"]
        id_cv = {n: {m: old[n][m]["mean"] for m in ("adoption", "frr", "far", "call_rate")} for n in ("P0", "P1", "P3@0.2", "P4@0.2", "P5", "P6", "RAND@0.2")}
    sev_m = {"recorded_latency_per_call_s": None}
    lat = [r["latency_ms"] for r in store.rows.values() if isinstance(r.get("latency_ms"), (int, float))]
    sev_m["recorded_latency_per_call_s"] = {"mean": round(mean(lat) / 1000, 2), "p95": round(float(np.quantile(lat, 0.95)) / 1000, 2), "n": len(lat)}
    rep = {"schema": SCHEMA, "seeds": seeds, "folds": FOLDS, "questions": len(items), "groups": len(groups),
           "multi_question_groups": sum(len(g) > 1 for g in groups.values()),
           "group_sizes": dict(Counter(len(g) for g in groups.values())),
           "split_checks": checks, "sev_cache": {"results": sev_results.name, "missing": rep_sev["sev_missing"],
                                                 "reuse_rule": "E0 = official Top-5 of the dense cache, independent of folds; one cached sev-v2 result per question"},
           "lite_under_group_cv": rep_sev["lite_reproduction"], "policies": rep_sev["policies"],
           "leakage_check_sev_eval": rep_sev["leakage_check"], "nested": nest, "ablation": abl, "bootstrap": boot,
           "id_cv_phase3c": id_cv, "decomposition": decomp, "sev_cost_cache_based": sev_m, "seconds": round(perf_counter() - t0, 1),
           "seconds_sev_eval": round(t_sev, 1)}
    (out / "metrics-group-cv.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-data", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--phase3b", type=Path, required=True)
    ap.add_argument("--sev-results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=REPEATS)
    ap.add_argument("--id-cv-metrics", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty (results are never overwritten)")
    rep = run(a.cache_data, a.gt, a.phase3b, a.sev_results, a.out, a.seeds, a.id_cv_metrics)
    print(json.dumps({k: rep[k] for k in ("seconds", "lite_under_group_cv", "nested")}, ensure_ascii=False, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
