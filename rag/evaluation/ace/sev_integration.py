"""ACE-Gate Phase 3-C: SEV integrated with Lite (FEG-LR(MV+SV-1) + CDC), Dev only.

Subcommands::

    pilot     10 representative Dev questions, real calls (concurrency 1), timings + full-run estimate
    run       real SEV calls for Dev (E0, all 143 -> cache), or the E1/E2 paired subset, or CF / xdoc
    evaluate  cache-only policy evaluation P0..P6 on the Lite CV (10 seeds x 5 folds); no model calls

Separation kept throughout:
* SEV results are produced once per (question, evidence composition, prompt, model) and cached;
  policy evaluation only reads them.  Online cost = the recorded per-call latency of the calls a policy makes.
* Selector inputs are runtime signals (FEG decision / score / thresholds, ECM).  Risk models for P3/P4 are
  fitted on the training folds of the same CV split (questions = groups), never on the evaluated fold.
* The Lite arm is ``FEG-LR-final+CDC`` from ``lite_benchmark`` and is re-run unchanged (regression check).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

import numpy as np

from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace import sev_benchmark as sb
from rag.evaluation.ace.matcher_benchmark import _top
from rag.evaluation.ace.scope_benchmark import FOLDS, REPEATS, Gate
from rag.evaluation.ace_failure_analysis import outcome
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-sev-integration-eval-0.1"
ROOT = Path(__file__).resolve().parents[3]
LITE_ARM = lb.Arm("FEG-LR-final+CDC", "lr", lr_features=lb.LR_FINAL, cdc=True)
LITE_EXPECTED = {"adoption": 0.766, "frr": 0.216, "far": 0.155}
BUDGETS = (0.20, 0.30, 0.40, 0.50, 0.60)
TOP_K = lb.TOP_K
PILOT_TIME_LIMIT_S = 2 * 3600


def _integ():
    sb._backend()
    from app.ai.evidence_gate.sev import integration

    return integration


# ---------------------------------------------------------------- pilot selection (runtime-free, analyst sampling)


def pilot_ids(phase3b: Path, gt_path: Path) -> list[tuple[str, str]]:
    """10 Dev questions: 2 normal adoption, 2 false acceptance, 2 false rejection, 1 condition mismatch risk,
    1 missing information, 2 multi-document.  Deterministic (sorted ids, first match per category)."""
    gt = {r["id"]: r for r in read_jsonl(gt_path)}
    ecm = {u["id"]: u for u in read_jsonl(phase3b / "ecm-dev.jsonl")}
    dec = {r["id"]: r["FEG-LR-final+CDC"] for r in read_jsonl(phase3b / "dev-decisions-seed0.jsonl")}
    ids = sorted(dec)
    cond = lambda q: bool(ecm[q]["query_constraints"]) and any(  # noqa: E731
        (r["features"].get("query_value_in_evidence") or {}).get("value") == 0 for r in ecm[q]["rows"])
    cats = [("normal_adoption", 2, lambda q: dec[q]["auto"] == "clean" and len(gt[q]["relevant_document_ids"]) == 1),
            ("false_acceptance", 2, lambda q: dec[q]["auto"] == "false_acceptance"),
            ("false_rejection_uncertain", 1, lambda q: dec[q]["decision"] == "UNCERTAIN" and dec[q]["auto"] == "false_rejection"),
            ("false_rejection_insufficient", 1, lambda q: dec[q]["decision"] == "INSUFFICIENT" and dec[q]["auto"] == "false_rejection"),
            ("condition_mismatch_risk", 1, cond),
            ("missing_information", 1, lambda q: gt[q]["no_answer_reason"] in ("unannounced_information", "not_covered_by_faq")
             and dec[q]["decision"] != "INSUFFICIENT"),
            ("multi_document", 2, lambda q: len(gt[q]["relevant_document_ids"]) >= 2 and dec[q]["decision"] != "INSUFFICIENT")]
    out, used = [], set()
    for name, n, pred in cats:
        got = [q for q in ids if q not in used and pred(q)][:n]
        used.update(got)
        out += [(q, name) for q in got]
    return out


def timing_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    res = [r["result"] for r in rows]

    def st(key):
        v = [x[key] for x in res if isinstance(x.get(key), (int, float))]
        return {"n": len(v), "mean": round(mean(v), 1), "p50": round(median(v), 1), "max": round(max(v), 1),
                "sum": round(sum(v), 1)} if v else None

    val = [x["validation"] for x in res]
    return {"n": len(res), "prompt_tokens": st("prompt_tokens"), "completion_tokens": st("completion_tokens"),
            "wall_latency_ms": st("latency_ms"), "load_ms": st("load_ms"), "prompt_eval_ms": st("prompt_eval_ms"),
            "eval_ms": st("eval_ms"), "total_ms": st("total_ms"),
            "json_valid": sum(bool(v["json_parsed"] and v["required_fields_present"] and v["enums_valid"]) for v in val),
            "grounding_valid": sum(bool(v["quotes_verified"]) for v, x in zip(val, res) if x["model_decision"] == "SUFFICIENT"),
            "model_sufficient": sum(x["model_decision"] == "SUFFICIENT" for x in res),
            "status": dict(Counter(x["status"] for x in res)), "decisions": dict(Counter(x["decision"] for x in res)),
            "model_decisions": dict(Counter(x["model_decision"] for x in res)),
            "done_reason": dict(Counter(str(x.get("done_reason")) for x in res))}


def estimate(per_call_s: float, sizes: Mapping[str, int]) -> dict[str, Any]:
    est = {k: round(per_call_s * n / 60, 1) for k, n in sizes.items()}
    total = sum(per_call_s * n for n in sizes.values())
    return {"per_call_s": round(per_call_s, 1), "minutes": est, "total_minutes": round(total / 60, 1),
            "within_2h": total <= PILOT_TIME_LIMIT_S}


# ---------------------------------------------------------------- Lite reproduction + runtime signals


class Lite:
    """Lite arm (unchanged) re-run on Dev with the stored ECM rows; keeps per-fold fits for train-side decisions."""

    def __init__(self, cache_path: Path, gt_path: Path, phase3b: Path) -> None:
        if "test" in gt_path.name.lower() or "blind" in gt_path.name.lower():
            raise SystemExit("Dev only")
        _, _, _, _, self.GD = lb._backend()
        self.items = r3.load_cache(cache_path)
        by = {u.id: u for u in lb.load_units(phase3b / "ecm-dev.jsonl")}
        self.units = [by[i["id"]] for i in self.items]
        self.M = lb.Matrix(self.units, TOP_K)
        self.rel = np.array([[h["document_id"] in set(i["relevant"]) for h in i["hits"][:TOP_K]] for i in self.items])
        self.gate = Gate(self.items)
        self.ctx = lb.Context(phase3b, self.items)
        t0 = perf_counter()
        self.res = lb.run_arm(LITE_ARM, self.items, self.units, self.M, self.gate, self.rel, self.ctx, None)
        self.sums = [lb.summarize_run(self.items, self.units, self.gate, r, self.ctx, self.GD) for r in self.res["runs"]]
        self.seconds = round(perf_counter() - t0, 1)

    def reproduction(self) -> dict[str, Any]:
        agg = lb.aggregate(self.sums)["auto"]
        got = {k: agg[k]["mean"] for k in ("adoption", "frr", "far")}
        return {"cv_auto": got, "expected": LITE_EXPECTED,
                "match_3dp": all(round(got[k], 3) == LITE_EXPECTED[k] for k in got), "seconds": self.seconds}

    def decisions_all(self, seed: int) -> dict[int, dict[str, Any]]:
        """For every fold of ``seed``: FEG/CDC decisions of *all* questions under that fold's fitted model
        (training questions are needed to fit the selector risk models on the training side only)."""
        run = self.res["runs"][seed]
        out = {}
        for k, fit in run["fits"].items():
            s, risk, _ = lb.score_risk(self.M, LITE_ARM, self.rel, np.zeros(len(self.items), bool), fit["fitted"])
            per = {}
            for a, u in enumerate(self.units):
                per[u.id] = lb.decide_unit(u, s[a], risk[a], fit["th"], LITE_ARM, self.ctx, self.ctx.texts)
            out[k] = {"per": per, "th": fit["th"]}
        return out


FEATURES = ("top", "margin_high", "margin_low", "gap12", "n_accepted", "n_docs_accepted", "mv_top", "sv1_top",
            "mv_sv1_diff", "value_missing_top", "faq_gap_top", "n_constraints", "dense_top")


def runtime_features(u, res, th) -> dict[str, float]:
    """Runtime-only signals of one question (FEG result + ECM rows)."""
    ecm, *_ = lb._backend()
    sc = {e: v for e, v in res.scores.items() if v is not None}
    order = sorted(sc, key=lambda e: -sc[e])
    top = sc[order[0]] if order else 0.0
    second = sc[order[1]] if len(order) > 1 else 0.0
    by = {r.evidence_id: r for r in u.rows}
    r0 = by[order[0]] if order else None
    v = lambda key: (r0.value(key) if r0 is not None else None)  # noqa: E731
    mv, sv1 = v(ecm.MV) or 0.0, v(ecm.SV1)
    fq, fa = v(ecm.FAQ_QUESTION), v(ecm.FAQ_ANSWER)
    return {"top": top, "margin_high": top - th["t_high"], "margin_low": top - th["t_low"], "gap12": top - second,
            "n_accepted": float(len(res.accepted)), "n_docs_accepted": float(len({by[e].document_id for e in res.accepted})),
            "mv_top": mv, "sv1_top": sv1 if sv1 is not None else mv, "mv_sv1_diff": abs(mv - (sv1 if sv1 is not None else mv)),
            "value_missing_top": 1.0 if v(ecm.VALUE_IN_EVIDENCE) == 0 else 0.0,
            "faq_gap_top": (fq - fa) if fq is not None and fa is not None else 0.0,
            "n_constraints": float(len(u.raw.get("query_constraints") or [])), "dense_top": v(ecm.DENSE) or 0.0}


def _fit_lr(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    if len(set(y.tolist())) < 2:
        p = float(y.mean()) if len(y) else 0.0
        return lambda Z: np.full(len(Z), p)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    return lambda Z: clf.predict_proba((Z - mu) / sd)[:, 1]


# ---------------------------------------------------------------- SEV result store


class SevStore:
    """Cached SEV results (one per question) for a given evidence mode; read-only during evaluation."""

    def __init__(self, path: Path) -> None:
        sev, _ = sb._backend()
        self.rows = {r["query_id"]: r["result"] for r in read_jsonl(path)} if path.exists() else {}
        self.path = path

    def get(self, q: str) -> dict[str, Any] | None:
        return self.rows.get(q)


def _as_result(d: Mapping[str, Any]):
    sev, _ = sb._backend()
    return sev.SevResult(query_id=d["query_id"], decision=sev.SevDecision(d["decision"]), answer_mode=sev.AnswerMode(d["answer_mode"]),
                         status=sev.SevStatus(d["status"]), model_decision=d.get("model_decision"),
                         applicable_conditions=tuple(d.get("applicable_conditions") or ()),
                         supported_evidence_ids=tuple(d.get("supported_evidence_ids") or ()))


# ---------------------------------------------------------------- policy evaluation


def _priority(policy: str, d: str, f: Mapping[str, float], risk_s: float, risk_i: float, rng: random.Random) -> float | None:
    """Order in which non-UNCERTAIN questions are added under a call budget (None = never)."""
    if policy == "P2":
        return -f["margin_high"] if d == "SUFFICIENT" else None
    if policy == "P3":
        return risk_s if d == "SUFFICIENT" else None
    if policy == "P4":
        return risk_s if d == "SUFFICIENT" else risk_i
    if policy == "P5":
        return -f["margin_high"] if d == "SUFFICIENT" else None
    if policy == "P6":
        return f["top"]
    if policy == "RAND":
        return rng.random()
    return None


def evaluate(cache_path: Path, gt_path: Path, phase3b: Path, sev_results: Path, out: Path, seeds: int = REPEATS,
             decide=None, hooks: dict[str, Any] | None = None, lite: "Lite | None" = None) -> dict[str, Any]:
    """``decide(seed)`` may replace ``lite.decisions_all`` (Phase 4: inner out-of-fold decisions for training questions;
    per-question entries may then carry their own thresholds).  ``hooks`` collects fold rows / per-question results."""
    integ = _integ()
    lite = lite or Lite(cache_path, gt_path, phase3b)
    items, units, gate = lite.items, lite.units, lite.gate
    store = SevStore(sev_results)
    missing = [i["id"] for i in items if store.get(i["id"]) is None]
    idx = {i["id"]: k for k, i in enumerate(items)}
    rep: dict[str, Any] = {"schema": SCHEMA, "questions": len(items), "sev_results": sev_results.name,
                           "sev_missing": missing, "lite_reproduction": lite.reproduction(), "policies": {}}
    if missing:
        rep["note"] = "questions without a cached SEV result are treated as not called (FEG kept) and listed"
    native = ("P0", "P1", "P5", "P6")
    budgeted = ("P2", "P3", "P4", "RAND")
    configs = [(p, None) for p in native] + [(p, b) for p in budgeted for b in BUDGETS] + [("P2", "native0"), ("P3", "native0.5"), ("P4", "native0.5")]
    acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_q_seed0: dict[str, dict[str, Any]] = {}
    perq_all: dict[str, list[dict[str, str]]] = defaultdict(list)
    leakage = {"risk_train_test_overlap": 0, "variant_groups_split_across_folds": []}
    groups = question_groups(gt_path, [i["id"] for i in items])
    for seed in range(seeds):
        fold_of = lite.res["runs"][seed]["fold_of"]
        leakage["variant_groups_split_across_folds"].append(
            sum(len({fold_of[q] for q in g}) > 1 for g in groups.values() if len(g) > 1))
        f_arr = np.array([fold_of[i["id"]] for i in items])
        dec_all = (decide or lite.decisions_all)(seed)
        rng = random.Random(seed)
        # per fold: features of all questions, risk models fitted on training questions
        test_rows: dict[str, dict[str, Any]] = {}
        thr_by_fold: dict[int, dict[str, Any]] = {}
        for k, blob in dec_all.items():
            feats = {}
            for a, (i, u) in enumerate(zip(items, units, strict=True)):
                res, sel, *th_q = blob["per"][u.id]
                feats[u.id] = (runtime_features(u, res, th_q[0] if th_q else blob["th"]), res, sel)
            train = [i for i in items if fold_of[i["id"]] != k]
            leakage["risk_train_test_overlap"] += sum(fold_of[i["id"]] == k for i in train)
            X = lambda qs: np.array([[feats[q][0][n] for n in FEATURES] for q in qs]) if qs else np.zeros((0, len(FEATURES)))  # noqa: E731
            # risk of a wrong FEG SUFFICIENT (auto answer not adopting a relevant doc: FA / FR / wrong evidence)
            sq = [i["id"] for i in train if feats[i["id"]][1].decision is lite.GD.SUFFICIENT]
            ys = np.array([_auto_outcome(items[idx[q]], gate, units[idx[q]], feats[q][2].selected) not in ("clean", "accepted_with_unlabeled") for q in sq])
            # risk of a wrong FEG INSUFFICIENT (an answer exists in the Top-5)
            iq = [i["id"] for i in train if feats[i["id"]][1].decision is lite.GD.INSUFFICIENT]
            yi = np.array([bool(gate.retrieved[idx[q]]) for q in iq])
            ms, mi = _fit_lr(X(sq), ys), _fit_lr(X(iq), yi)
            all_q = [i["id"] for i in items]
            rs = dict(zip(all_q, ms(X(all_q)), strict=True))
            ri = dict(zip(all_q, mi(X(all_q)), strict=True))
            rows = {}
            for q in all_q:
                f, res, sel = feats[q]
                has_off = any(r.official_eligible for r in units[idx[q]].rows)
                rows[q] = {"d": str(res.decision), "f": f, "res": res, "sel": sel, "rs": float(rs[q]), "ri": float(ri[q]),
                           "off": has_off, "fold": k}
            # budget thresholds on training questions only
            thr = {}
            tr_ids = [i["id"] for i in train]
            for p in budgeted:
                pr = sorted(((pp, q) for q in tr_ids if rows[q]["d"] != "UNCERTAIN" and rows[q]["off"]
                             and (pp := _priority(p, rows[q]["d"], rows[q]["f"], rows[q]["rs"], rows[q]["ri"], rng)) is not None), reverse=True)
                n_unc = sum(rows[q]["d"] == "UNCERTAIN" for q in tr_ids)
                for b in BUDGETS:
                    extra = max(0, int(round(b * len(tr_ids))) - n_unc)
                    thr[(p, b)] = pr[extra - 1][0] if 0 < extra <= len(pr) else (math.inf if extra == 0 else -math.inf)
            thr[("P2", "native0")] = -0.0  # P2 native: SUFFICIENT with margin_high <= 0.05 (fixed, documented)
            thr_by_fold[k] = thr
            if hooks is not None:
                hooks.setdefault("rows", {})[(seed, k)] = rows
            for q in all_q:
                if fold_of[q] == k:
                    test_rows[q] = rows[q]
        for p, b in configs:
            name = p if b is None else f"{p}@{b}"
            calls = {i["id"] for i in items if _call(p, b, test_rows[i["id"]], thr_by_fold[test_rows[i["id"]]["fold"]], integ, rng)}
            per_q = _fused(items, test_rows, calls, store, integ)
            acc[name].append(_summ(items, per_q))
            if hooks is not None and name in hooks.get("capture", ()):
                hooks.setdefault("perq", {})[(seed, name)] = per_q
            if name in FOCUS:
                perq_all[name].append({q: _oc(items[idx[q]], v["docs"]) for q, v in per_q.items()})
                # offline control: same number of non-UNCERTAIN calls per fold, chosen at random (oracle count)
                for draw in range(MATCHED_DRAWS):
                    rr = random.Random(f"{seed}:{name}:{draw}")
                    chosen = {q for q in calls if test_rows[q]["d"] == "UNCERTAIN"}
                    for k in range(FOLDS):
                        n_k = sum(1 for q in calls if test_rows[q]["fold"] == k and test_rows[q]["d"] != "UNCERTAIN")
                        pool = sorted(q for q, r in test_rows.items() if r["fold"] == k and r["d"] != "UNCERTAIN" and r["off"])
                        chosen |= set(rr.sample(pool, min(n_k, len(pool))))
                    pq = _fused(items, test_rows, chosen, store, integ)
                    acc[f"MATCHED-RAND({name})"].append(_summ(items, pq))
                    if draw == 0:
                        perq_all[f"MATCHED-RAND({name})"].append({q: _oc(items[idx[q]], v["docs"]) for q, v in pq.items()})
            if seed == 0:
                per_q_seed0[name] = per_q
    for name, runs in acc.items():
        rep["policies"][name] = _agg(runs)
    rep["leakage_check"] = {
        **leakage, "multi_question_groups": sum(len(g) > 1 for g in groups.values()), "groups": len(groups),
        "feg_fits": "lite_benchmark.run_arm fits the FEG-LR model and both thresholds on the training mask of each fold",
        "risk_models": "fitted on training-fold questions only (overlap counter above must be 0)",
        "note": "Lite folds group by question id (unchanged); variant groups below may span folds (Lite design, reported only)"}
    out.mkdir(parents=True, exist_ok=True)
    _w(out / "per-question-all-seeds-focus.jsonl", [{"policy": n, "seed": k, "outcomes": d} for n, v in perq_all.items() for k, d in enumerate(v)])
    rep["seed0_cases"] = {n: _cases(items, per_q_seed0["P0"], v) for n, v in per_q_seed0.items() if n != "P0"}
    rep["score_bins_seed0"] = {n: _bins(items, per_q_seed0[n]) for n in ("P0", "P1", "P5", "P6")}
    rep["settings"] = {"budgets": BUDGETS, "seeds": seeds, "folds": FOLDS, "features": FEATURES,
                       "budget_rule": "UNCERTAIN always called; remaining budget filled by policy priority; threshold = training-fold quantile",
                       "risk_models": "class-balanced LR on training-fold questions; S: auto outcome not adopted; I: relevant doc in Top-5",
                       "P2_native": "UNCERTAIN + SUFFICIENT with top - t_high <= 0.05", "P3/P4_native": "risk >= 0.5",
                       "RAND": "UNCERTAIN + random others at the same budget (call-count control)",
                       "MATCHED-RAND": f"offline only: UNCERTAIN + the policy's exact non-UNCERTAIN call count per fold, random; {MATCHED_DRAWS} draws/seed"}
    out.mkdir(parents=True, exist_ok=True)
    _w(out / "per-question-seed0.jsonl", [{"id": q, **{n: {k: v for k, v in pq[q].items() if k != "docs"} | {"outcome": _oc(items[idx[q]], pq[q]["docs"])}
                                                       for n, pq in per_q_seed0.items()}} for q in idx])
    (out / "metrics-integration.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rep


FOCUS = ("P0", "P1", "P3@0.2", "P4@0.2", "P5", "P6", "RAND@0.2")
MATCHED_DRAWS = 20


def _fused(items, test_rows, calls, store, integ) -> dict[str, dict[str, Any]]:
    per_q = {}
    for i in items:
        q = i["id"]
        row = test_rows[q]
        sres = store.get(q) if q in calls else None
        call = sres is not None
        feg_ev = row["sel"].selected
        fused = integ.fuse(row["d"], feg_ev, _as_result(sres) if sres else None, [h["chunk_id"] for h in i["hits"][:TOP_K]],
                           role=integ._role(row["d"]) if call else None)
        docs = _docs(i, fused.evidence_ids) if fused.decision == "SUFFICIENT" else []
        per_q[q] = {"call": call, "feg": row["d"], "final": fused.decision, "docs": docs,
                    "feg_docs": _docs(i, feg_ev) if row["d"] == "SUFFICIENT" else [],
                    "latency_ms": sres.get("latency_ms") if call else 0.0, "prompt_tokens": sres.get("prompt_tokens") if call else 0,
                    "completion_tokens": sres.get("completion_tokens") if call else 0,
                    "status": sres.get("status") if call else None, "bin": _bin(row["f"]["top"])}
    return per_q


def question_groups(gt_path: Path, ids: Sequence[str]) -> dict[str, list[str]]:
    """Question groups for leakage checks / bootstrap: union of (a) identical queries after removing spaces and
    punctuation and (b) answerable questions sharing the same non-empty source-document set."""
    import re

    gt = {r["id"]: r for r in read_jsonl(gt_path)}
    parent = {q: q for q in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys = defaultdict(list)
    for q in ids:
        keys["q:" + re.sub(r"[\s\W_]+", "", gt[q]["query"])].append(q)
        src = tuple(sorted(gt[q].get("source_document_ids") or ()))
        if src and gt[q].get("relevant_document_ids"):
            keys["s:" + "|".join(src)].append(q)
    for members in keys.values():
        for m in members[1:]:
            parent[find(m)] = find(members[0])
    out = defaultdict(list)
    for q in ids:
        out[find(q)].append(q)
    return dict(out)


def _call(p, b, row, thr, integ, rng) -> bool:
    d = row["d"]
    if b is None:
        return integ.select(p, integ.SelectorInput("", d, row["f"]["top"], 0, 0, row["off"])).call
    if not row["off"]:
        return False
    if d == "UNCERTAIN":
        return True
    if b == "native0":
        return d == "SUFFICIENT" and row["f"]["margin_high"] <= 0.05
    if b == "native0.5":
        risk = row["rs"] if d == "SUFFICIENT" else row["ri"]
        return (d == "SUFFICIENT" or p == "P4") and risk >= 0.5
    pr = _priority(p, d, row["f"], row["rs"], row["ri"], rng)
    return pr is not None and pr >= thr[(p, b)]


def _docs(i, chunk_ids) -> list[str]:
    hits = [h for h in i["hits"][:TOP_K] if h["chunk_id"] in set(chunk_ids)]
    return mm.docs_of(i, lb._context_select(hits)) if hits else []


def _auto_outcome(i, gate, u, selected) -> str:
    return outcome(set(i["relevant"]), _top(i), _docs(i, selected))


def _oc(i, docs) -> str:
    return outcome(set(i["relevant"]), _top(i), docs)


def _bin(top: float) -> str:
    return f"{math.floor(top * 10) / 10:.1f}"


def _summ(items, per_q) -> dict[str, Any]:
    sel = {q: v["docs"] for q, v in per_q.items()}
    s = mm.selection_summary(items, sel)
    n = len(items)
    calls = [v for v in per_q.values() if v["call"]]
    rec = cor = new_err = hold = loss_s = new_fa = new_fr = 0
    for i in items:
        v = per_q[i["id"]]
        before, after = _oc(i, v["feg_docs"]), _oc(i, v["docs"])
        good = lambda o: o in ("clean", "accepted_with_unlabeled", "correct_rejection", "retrieval_failure")  # noqa: E731
        if v["call"]:
            if v["feg"] != "SUFFICIENT" and v["final"] == "SUFFICIENT" and after in ("clean", "accepted_with_unlabeled"):
                rec += 1
            if v["feg"] == "SUFFICIENT" and not good(before) and good(after):
                cor += 1
            if good(before) and not good(after):
                new_err += 1
                loss_s += v["feg"] == "SUFFICIENT"
                new_fa += after == "false_acceptance"
                new_fr += after == "false_rejection"
            hold += v["final"] == "UNCERTAIN"
    lat = [v["latency_ms"] or 0.0 for v in calls]
    return {"adoption": s["adoption"]["value"], "frr": s["frr"]["value"], "far": s["far"]["value"], "evidence_f1": s["evidence"]["f1"],
            "call_rate": len(calls) / n, "calls": len(calls), "recovered": rec, "corrected": cor, "new_errors": new_err,
            "held": hold, "final_uncertain_rate": sum(v["final"] == "UNCERTAIN" for v in per_q.values()) / n,
            "new_errors_from_sufficient_recheck": loss_s, "new_false_acceptance": new_fa, "new_false_rejection": new_fr,
            "completion_tokens_total": sum(v.get("completion_tokens") or 0 for v in calls),
            "latency_total_s": sum(lat) / 1000, "latency_per_question_s": sum(lat) / 1000 / n,
            "prompt_tokens_total": sum(v["prompt_tokens"] or 0 for v in calls),
            "invalid_calls": sum(v["status"] in ("INVALID_RESPONSE", "TRANSPORT_ERROR") for v in calls),
            "outcomes": s["outcomes"]}


def _agg(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for k, v in runs[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [r[k] for r in runs if r[k] is not None]
            out[k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}
    out["seed0_outcomes"] = runs[0]["outcomes"]
    return out


def _cases(items, base, pol) -> dict[str, list[str]]:
    out = defaultdict(list)
    for i in items:
        q = i["id"]
        b, a = _oc(i, base[q]["docs"]), _oc(i, pol[q]["docs"])
        if b != a:
            out[f"{b}->{a}"].append(q)
    return dict(out)


def _bins(items, per_q) -> dict[str, dict[str, int]]:
    out = defaultdict(Counter)
    for i in items:
        v = per_q[i["id"]]
        out[v["bin"]][_oc(i, v["docs"])] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def _w(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------- E1 / E2 paired subset (seed 0 Lite)


def paired_ids(lite: "Lite") -> list[str]:
    """Seed-0 Lite: every UNCERTAIN, every SUFFICIENT false acceptance, first 12 other SUFFICIENT (sorted ids).
    Uses GT only to *choose the analysis subset*, never as a runtime input."""
    run = lite.res["runs"][0]
    summ = lite.sums[0]
    unc, fa, other = [], [], []
    for i in sorted(lite.items, key=lambda x: x["id"]):
        res, _ = run["per_q"][i["id"]]
        d = str(res.decision)
        if d == "UNCERTAIN":
            unc.append(i["id"])
        elif d == "SUFFICIENT":
            (fa if _oc(i, summ["selected_auto"][i["id"]]) == "false_acceptance" else other).append(i["id"])
    return unc + fa + other[:12]


def composed_requests(lite: "Lite", ids: Sequence[str], mode: str) -> list[Any]:
    integ = _integ()
    sev, _ = sb._backend()
    run = lite.res["runs"][0]
    by = {i["id"]: (i, u) for i, u in zip(lite.items, lite.units, strict=True)}
    reqs = []
    for q in ids:
        i, u = by[q]
        res, sel = run["per_q"][q]
        hits = {h["chunk_id"]: h for h in i["hits"][:TOP_K]}
        cands = [integ.Candidate(r.evidence_id, r.document_id, hits[r.evidence_id]["text"], res.scores.get(r.evidence_id))
                 for r in u.rows if r.official_eligible]
        chosen = integ.compose(mode, cands, sel.selected)
        reqs.append(sev.SevRequest(q, i["query"], tuple(sev.EvidenceCandidate(c.evidence_id, c.text, c.document_id) for c in chosen),
                                   evidence_mode=mode))
    return reqs


def paired_report(lite: "Lite", out: Path, prompt: str) -> dict[str, Any]:
    ids = paired_ids(lite)
    by = {i["id"]: i for i in lite.items}
    res = {m: {r["query_id"]: r["result"] for r in read_jsonl(out / f"results-dev-{prompt}-{m}{'-paired' if m != 'E0' else ''}.jsonl")}
           for m in ("E0", "E1", "E2")}
    rows, agg = [], defaultdict(lambda: defaultdict(list))
    for q in ids:
        i = by[q]
        row = {"id": q}
        for m in ("E0", "E1", "E2"):
            r = res[m].get(q)
            if r is None:
                continue
            docs = _docs(i, r["supported_evidence_ids"]) if r["decision"] == "SUFFICIENT" else []
            oc = _oc(i, docs)
            row[m] = {"decision": r["decision"], "outcome": oc, "prompt_tokens": r.get("prompt_tokens"), "latency_ms": r.get("latency_ms"),
                      "n_evidence": len(r.get("validation", {}) and r.get("supported_evidence_ids") or ())}
            a = agg[m]
            a["adopted"].append(oc in ("clean", "accepted_with_unlabeled"))
            a["fa"].append(oc == "false_acceptance")
            a["fr"].append(oc == "false_rejection")
            a["tokens"].append(r.get("prompt_tokens") or 0)
            a["latency"].append(r.get("latency_ms") or 0)
            a["invalid"].append(r["status"] not in ("OK",))
        rows.append(row)
    full = [r for r in rows if all(m in r for m in ("E0", "E1", "E2"))]
    summ = {m: {"n": len(v["adopted"]), "adopted": sum(v["adopted"]), "false_acceptance": sum(v["fa"]), "false_rejection": sum(v["fr"]),
                "prompt_tokens_mean": round(mean(v["tokens"]), 1) if v["tokens"] else None,
                "latency_ms_mean": round(mean(v["latency"]), 1) if v["latency"] else None, "not_ok": sum(v["invalid"])}
            for m, v in agg.items()}
    flips = {f"{a}->{b}": dict(Counter(f"{r[a]['outcome']}->{r[b]['outcome']}" for r in full if r[a]["outcome"] != r[b]["outcome"]))
             for a, b in (("E0", "E1"), ("E0", "E2"), ("E1", "E2"))}
    _w(out / "paired-E0-E1-E2.jsonl", rows)
    return {"ids": len(ids), "complete": len(full), "summary": summ, "outcome_changes": flips,
            "selection": "seed-0 Lite UNCERTAIN + SUFFICIENT false acceptances + 12 other SUFFICIENT (sorted ids); analysis subset"}


# ---------------------------------------------------------------- Stage D: counterfactual + xdoc


def xdoc_requests(xdoc_path: Path) -> list[Any]:
    sev, _ = sb._backend()
    return [sev.SevRequest(c["case_id"], c["query"], tuple(sev.EvidenceCandidate(xdoc_eid(e, k), e["text"], e["document_id"])
                                                       for k, e in enumerate(c["evidence_documents"])), evidence_mode="XDOC_POOL")
            for c in read_jsonl(xdoc_path)]


def xdoc_eid(e: Mapping[str, Any], k: int) -> str:
    """Pool documents without a chunk id (document-level entries) get a positional id."""
    return e.get("chunk_id") or f"{e['document_id']}#xdoc{k}"


def stage_d_report(lite: "Lite", out: Path, prompt: str, labels: Path, xdoc_path: Path, condition_run: Path | None,
                   phase3b: Path) -> dict[str, Any]:
    rep: dict[str, Any] = {"label_basis": "counterfactual / condition groups / xdoc are unreviewed drafts (not operational performance)"}
    # counterfactual: SEV alone, Lite seed-0 decision, fused under P1 / P5 / P6
    cf_rows = {r["cf_id"]: r for r in read_jsonl(labels / "counterfactual_dev.jsonl")}
    cf_res = {r["query_id"]: r["result"] for r in read_jsonl(out / f"results-cf-{prompt}.jsonl")} if (out / f"results-cf-{prompt}.jsonl").exists() else {}
    cf_units = lb.load_units(phase3b / "ecm-cf.jsonl")
    CM = lb.Matrix(cf_units, 1)
    lite_cf = lb._cf_decisions(LITE_ARM, lite.res["runs"][:1], (cf_units, CM), lite.rel, lite.ctx)[0]
    groups, kinds = {}, {}
    if condition_run and (condition_run / "condition-cases.jsonl").exists():
        for r in read_jsonl(condition_run / "condition-cases.jsonl"):
            groups[r["cf_id"]] = r.get("group")
            kinds[r["cf_id"]] = r.get("change_kind")
    def final(policy, lite_d, sev_d):
        call = {"P1": lite_d == "UNCERTAIN", "P5": lite_d in ("UNCERTAIN", "SUFFICIENT"), "P6": True}[policy]
        return (sev_d if sev_d else "UNCERTAIN") if call else lite_d
    table = defaultdict(lambda: defaultdict(Counter))
    for cid, r in cf_rows.items():
        sd = cf_res.get(cid, {}).get("decision")
        ld = lite_cf.get(cid)
        keys = [r["variant_type"]]
        if r["variant_type"] == "condition_change":
            keys += [f"condition_group_{groups.get(cid)}", f"condition_kind_{kinds.get(cid)}"]
        for k in keys:
            table[k]["expected_sufficient"][str(r["expected_sufficient"])] += 1
            table[k]["sev"][str(sd)] += 1
            table[k]["lite"][str(ld)] += 1
            for p in ("P1", "P5", "P6"):
                table[k][f"fused_{p}"][final(p, ld, sd)] += 1
    rep["counterfactual"] = {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in sorted(table.items())}
    rep["counterfactual_sev_reason_codes"] = dict(Counter(c for x in cf_res.values() for c in x.get("reason_codes") or []))
    # xdoc: SEV on the constructed pool vs draft expectation
    xr_path = out / f"results-xdoc-{prompt}.jsonl"
    if xr_path.exists():
        xres = {r["query_id"]: r["result"] for r in read_jsonl(xr_path)}
        cases = {c["case_id"]: c for c in read_jsonl(xdoc_path)}
        conf, by_type, cover, cover_den, codes = Counter(), defaultdict(Counter), 0, 0, defaultdict(Counter)
        for cid, c in cases.items():
            r = xres.get(cid)
            if not r:
                continue
            conf[f"{c['expected_sufficiency']}->{r['decision']}"] += 1
            by_type[c["case_type"]][r["decision"]] += 1
            for code in r.get("reason_codes") or []:
                codes[c["case_type"]][code] += 1
            if c["expected_minimal_evidence_sets"] and r["decision"] == "SUFFICIENT":
                docs = {e["document_id"] for k, e in enumerate(c["evidence_documents"]) if xdoc_eid(e, k) in set(r["supported_evidence_ids"])}
                cover_den += 1
                cover += any(set(ms) <= docs for ms in c["expected_minimal_evidence_sets"])
        rep["xdoc"] = {"confusion_expected_vs_sev": dict(conf), "sev_by_type": {k: dict(v) for k, v in sorted(by_type.items())},
                       "reason_codes_by_type": {k: dict(v) for k, v in sorted(codes.items())},
                       "minimal_set_cited_when_sufficient": mm.rate(cover, cover_den)}
    return rep


# ---------------------------------------------------------------- Phase 3-C Final (sev-v3)


def pilot_v3_ids(v2_results: Path, gt_path: Path, cache_path: Path) -> list[tuple[str, str]]:
    """Analysis sample for the v3 pilot, chosen from sev-v2 outcomes + GT (never a runtime input):
    6 enum errors, 4 other false rejections, 5 PERSONAL_DATA_REQUIRED on answerable, every quote failure,
    4 correct adoptions, 5 correct rejections (2 of them genuine personal-data questions).  Sorted ids, first N."""
    gt = {r["id"]: r for r in read_jsonl(gt_path)}
    items = {i["id"]: i for i in read_jsonl(cache_path)}
    v2 = {r["query_id"]: r["result"] for r in read_jsonl(v2_results)}
    oc = lambda q: _oc(items[q], _docs(items[q], v2[q]["supported_evidence_ids"]) if v2[q]["decision"] == "SUFFICIENT" else [])  # noqa: E731
    ans = lambda q: bool(gt[q]["relevant_document_ids"])  # noqa: E731
    pdr = lambda q: "PERSONAL_DATA_REQUIRED" in (v2[q]["reason_codes"] or [])  # noqa: E731
    cats = [("v2_enum_error", 6, lambda q: v2[q]["status"] == "INVALID_RESPONSE"),
            ("v2_quote_error", 99, lambda q: v2[q]["status"] == "DOWNGRADED"),
            ("v2_pdr_overuse", 5, lambda q: ans(q) and pdr(q)),
            ("v2_false_rejection_other", 4, lambda q: v2[q]["status"] == "OK" and oc(q) == "false_rejection"),
            ("v2_correct_adoption", 4, lambda q: v2[q]["status"] == "OK" and oc(q) == "clean"),
            ("v2_correct_rejection_personal", 2, lambda q: not ans(q) and v2[q]["decision"] == "INSUFFICIENT"
             and gt[q]["no_answer_reason"] == "individual_order_lookup"),
            ("v2_correct_rejection", 3, lambda q: not ans(q) and v2[q]["decision"] == "INSUFFICIENT")]
    out, used = [], set()
    for name, n, pred in cats:
        got = [q for q in sorted(v2) if q not in used and pred(q)][:n]
        used.update(got)
        out += [(q, name) for q in got]
    return out


def pilot_v3_check(picks, v2_results: Path, v3_results: Path, cache_path: Path) -> dict[str, Any]:
    items = {i["id"]: i for i in read_jsonl(cache_path)}
    v2 = {r["query_id"]: r["result"] for r in read_jsonl(v2_results)}
    v3 = {r["query_id"]: r["result"] for r in read_jsonl(v3_results)}
    rows, by = [], defaultdict(Counter)
    for q, cat in picks:
        a, b = v2[q], v3.get(q)
        if b is None:
            continue
        o = lambda r: _oc(items[q], _docs(items[q], r["supported_evidence_ids"]) if r["decision"] == "SUFFICIENT" else [])  # noqa: E731
        rows.append({"id": q, "category": cat, "v2": [a["status"], a["decision"], o(a)], "v3": [b["status"], b["decision"], o(b)],
                     "v3_codes": b["reason_codes"], "v3_completion_tokens": b.get("completion_tokens")})
        good = lambda x: x in ("clean", "accepted_with_unlabeled", "correct_rejection", "retrieval_failure")  # noqa: E731
        by[cat][("fixed" if not good(o(a)) and good(o(b)) else "broken" if good(o(a)) and not good(o(b))
                 else "same_good" if good(o(b)) else "still_wrong")] += 1
    correct_rej = [r for r in rows if r["category"].startswith("v2_correct_rejection")]
    stop = sum(r["v3"][1] == "SUFFICIENT" for r in correct_rej) >= 2
    return {"rows": rows, "by_category": {k: dict(v) for k, v in by.items()},
            "correct_rejections_turned_sufficient": sum(r["v3"][1] == "SUFFICIENT" for r in correct_rej),
            "stop_condition_met": stop, "stop_rule": ">= 2 of the 5 correct rejections become SUFFICIENT, or any invalid structured output"}


def core_cf_requests(labels: Path, condition_run: Path) -> list[Any]:
    """CF core set: condition_change add (7) + replace (12), info_removal (20), negation_change (20) = 59."""
    kinds = {r["cf_id"]: r.get("change_kind") for r in read_jsonl(condition_run / "condition-cases.jsonl")}
    reqs, _ = sb.cf_requests(labels, ["condition_change", "info_removal", "negation_change"])
    return [r for r in reqs if not r.query_id.endswith("condition_change") or kinds.get(r.query_id) in ("add", "replace")]


def core_xdoc_requests(xdoc_path: Path) -> list[Any]:
    keep = {c["case_id"] for c in read_jsonl(xdoc_path) if c["case_type"][0] in "ABC"}
    return [r for r in xdoc_requests(xdoc_path) if r.query_id in keep]


def sev_pairs(items, v2: Mapping[str, Any], v3: Mapping[str, Any], gt: Mapping[str, Any]) -> dict[str, Any]:
    """Question-level sev-v2 -> sev-v3 comparison of the standalone SEV verdict on E0 (P6 view)."""
    good = lambda x: x in ("clean", "accepted_with_unlabeled", "correct_rejection", "retrieval_failure")  # noqa: E731
    trans, n = Counter(), 0
    stat = {"v2": Counter(), "v3": Counter()}
    pdr_ans = {"v2": 0, "v3": 0}
    kept = kept_den = new_fa = new_fr = fixed = 0
    tok = {"v2": [], "v3": []}
    lat = {"v2": [], "v3": []}
    for i in items:
        q = i["id"]
        if q not in v2 or q not in v3:
            continue
        n += 1
        o = {}
        for name, r in (("v2", v2[q]), ("v3", v3[q])):
            stat[name][r["status"]] += 1
            pdr_ans[name] += bool(i["relevant"]) and "PERSONAL_DATA_REQUIRED" in (r["reason_codes"] or [])
            o[name] = _oc(i, _docs(i, r["supported_evidence_ids"]) if r["decision"] == "SUFFICIENT" else [])
            tok[name].append(r.get("completion_tokens") or 0)
            lat[name].append(r.get("latency_ms") or 0)
        trans[f"{o['v2']}->{o['v3']}"] += o["v2"] != o["v3"]
        if good(o["v2"]):
            kept_den += 1
            kept += good(o["v3"])
            new_fa += o["v3"] == "false_acceptance"
            new_fr += o["v3"] == "false_rejection"
        else:
            fixed += good(o["v3"])

    def st(v):
        v = sorted(v)
        return {"mean": round(mean(v), 1), "p50": v[len(v) // 2], "p95": v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]}

    return {"n": n, "status": {k: dict(v) for k, v in stat.items()},
            "enum_errors": {k: sum(1 for i in items if i["id"] in d and "enum_invalid" in d[i["id"]]["validation"]["failures"])
                            for k, d in (("v2", v2), ("v3", v3))},
            "pdr_on_answerable": pdr_ans, "v2_correct_retained": mm.rate(kept, kept_den), "v2_errors_fixed": fixed,
            "new_false_acceptance": new_fa, "new_false_rejection": new_fr,
            "outcome_transitions": {k: v for k, v in trans.items() if v},
            "completion_tokens": {k: st(v) for k, v in tok.items()}, "latency_ms": {k: st(v) for k, v in lat.items()},
            "completion_token_reduction": round(1 - mean(tok["v3"]) / mean(tok["v2"]), 3),
            "latency_mean_reduction": round(1 - mean(lat["v3"]) / mean(lat["v2"]), 3),
            "latency_p95_reduction": round(1 - st(lat["v3"])["p95"] / st(lat["v2"])["p95"], 3)}


def bootstrap(items, groups: Mapping[str, list[str]], a: Sequence[Mapping[str, str]], b: Sequence[Mapping[str, str]],
              B: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap over question groups of (b - a) for Adoption / FRR / FAR.  Per question the
    indicator is averaged over the CV seeds first (both arms use the same splits)."""
    ids = [i["id"] for i in items]
    ans = {i["id"]: bool(i["relevant"]) for i in items}
    ret = {i["id"]: bool(set(i["relevant"]) & set(_top(i))) for i in items}

    def ind(runs, q, kind):
        if kind == "adopt":
            return mean(r[q] in ("clean", "accepted_with_unlabeled") for r in runs)
        if kind == "fr":
            return mean(r[q] == "false_rejection" for r in runs)
        return mean(r[q] == "false_acceptance" for r in runs)

    vals = {q: {k: (ind(b, q, k) - ind(a, q, k)) for k in ("adopt", "fr", "fa")} for q in ids}
    glist = list(groups.values())

    def stat(sample):
        qs = [q for g in sample for q in g]
        na, nr, nu = sum(ans[q] for q in qs), sum(ret[q] for q in qs), sum(not ans[q] for q in qs)
        return (sum(vals[q]["adopt"] for q in qs if ans[q]) / max(na, 1), sum(vals[q]["fr"] for q in qs if ret[q]) / max(nr, 1),
                sum(vals[q]["fa"] for q in qs if not ans[q]) / max(nu, 1))

    point = stat(glist)
    rng = random.Random(seed)
    draws = np.array([stat([glist[rng.randrange(len(glist))] for _ in glist]) for _ in range(B)])
    out = {}
    for j, k in enumerate(("adoption", "frr", "far")):
        lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
        out[k] = {"diff": round(point[j], 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                  "p_le_0": round(float((draws[:, j] <= 0).mean()), 3)}
    return out


def compare(cache_path: Path, gt_path: Path, out: Path, v2_dir: Path, v3_dir: Path) -> dict[str, Any]:
    items = r3.load_cache(cache_path)
    gt = {r["id"]: r for r in read_jsonl(gt_path)}
    v2 = {r["query_id"]: r["result"] for r in read_jsonl(v2_dir / "results-dev-sev-v2-E0.jsonl")}
    v3 = {r["query_id"]: r["result"] for r in read_jsonl(v3_dir / "results-dev-sev-v3-E0.jsonl")}
    groups = question_groups(gt_path, [i["id"] for i in items])
    pol = {}
    for tag, d in (("v2", out / "eval-sev-v2"), ("v3", out / "eval-sev-v3")):
        pol[tag] = defaultdict(list)
        for r in read_jsonl(d / "per-question-all-seeds-focus.jsonl"):
            pol[tag][r["policy"]].append(r["outcomes"])
    pairs = [("v3 P4@0.2 - v2 P4@0.2", ("v2", "P4@0.2"), ("v3", "P4@0.2")),
             ("v3 P1 - v2 P1", ("v2", "P1"), ("v3", "P1")),
             ("v3 P3@0.2 - v2 P3@0.2", ("v2", "P3@0.2"), ("v3", "P3@0.2")),
             ("v3 P1 - P0", ("v3", "P0"), ("v3", "P1")),
             ("v3 P3@0.2 - v3 P1", ("v3", "P1"), ("v3", "P3@0.2")),
             ("v3 P4@0.2 - v3 P1", ("v3", "P1"), ("v3", "P4@0.2")),
             ("v3 P4@0.2 - v3 P3@0.2", ("v3", "P3@0.2"), ("v3", "P4@0.2")),
             ("v3 P4@0.2 - matched random", ("v3", "MATCHED-RAND(P4@0.2)"), ("v3", "P4@0.2")),
             ("v3 P3@0.2 - matched random", ("v3", "MATCHED-RAND(P3@0.2)"), ("v3", "P3@0.2"))]
    boot = {name: bootstrap(items, groups, pol[a[0]][a[1]], pol[b[0]][b[1]]) for name, a, b in pairs}
    rep = {"sev_v2_vs_v3": sev_pairs(items, v2, v3, gt), "bootstrap": boot,
           "bootstrap_settings": {"B": 2000, "groups": len(groups), "unit": "question group (normalized-duplicate queries + shared source documents)"}}
    (out / "compare-v2-v3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rep


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "run", "run-paired", "run-stage-d", "evaluate", "pilot-v3", "run-stage-d-core", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--cache-data", type=Path, required=True)
        s.add_argument("--gt", type=Path, required=True)
        s.add_argument("--phase3b", type=Path, required=True)
        s.add_argument("--prompt", default="sev-v2")
        s.add_argument("--env", type=Path, default=ROOT / ".env")
        s.add_argument("--sev-cache", type=Path, default=sb.DEFAULT_SEV_CACHE)
    sub.choices["run"].add_argument("--limit", type=int)
    sub.choices["evaluate"].add_argument("--seeds", type=int, default=REPEATS)
    for name in ("pilot-v3", "compare"):
        sub.choices[name].add_argument("--v2-dir", type=Path, default=ROOT / "data/evaluation/runs/20261214T190000Z-ace-phase3c-sev")
    for name in ("run-stage-d", "evaluate", "run-stage-d-core"):
        sub.choices[name].add_argument("--labels", type=Path, default=ROOT / "data/evaluation/ace-gate/labels")
        sub.choices[name].add_argument("--xdoc", type=Path, default=ROOT / "data/evaluation/ace-gate/cross_document/cross_document_v0.1.jsonl")
        sub.choices[name].add_argument("--condition-run", type=Path)
    a = ap.parse_args(argv)
    sb._refuse_holdout(a.cache_data, a.gt)
    if a.cmd == "pilot":
        picks = pilot_ids(a.phase3b, a.gt)
        rep = sb.run(a.env, a.out, "dev", a.prompt, cache_data=a.cache_data, labels=None, types=None, limit=None,
                     sev_cache=a.sev_cache, max_consecutive_failures=2, ids=[q for q, _ in picks], timed=True, tag="-pilot")
        rows = read_jsonl(a.out / f"results-dev-{a.prompt}-pilot.jsonl")
        t = timing_summary(rows)
        per_call = (t["wall_latency_ms"]["mean"] / 1000) if t["wall_latency_ms"] else float("nan")
        summary = {"picks": picks, "run": rep, "timing": t,
                   "estimate": estimate(per_call, {"dev_E0_all": 143, "cf_100": 100, "xdoc_40": 40, "dev_E1_E2_paired_60": 60})}
        (a.out / "pilot-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"timing": t, "estimate": summary["estimate"], "run": {k: rep[k] for k in ("called", "cached", "transport_errors", "stopped")}}, ensure_ascii=False, indent=1))
    elif a.cmd == "run":
        rep = sb.run(a.env, a.out, "dev", a.prompt, cache_data=a.cache_data, labels=None, types=None, limit=a.limit,
                     sev_cache=a.sev_cache, max_consecutive_failures=3, timed=True, tag="-E0")
        print(json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
    elif a.cmd == "pilot-v3":
        picks = pilot_v3_ids(a.v2_dir / "results-dev-sev-v2-E0.jsonl", a.gt, a.cache_data)
        rep = sb.run(a.env, a.out, "dev", a.prompt, cache_data=a.cache_data, labels=None, types=None, limit=None,
                     sev_cache=a.sev_cache, max_consecutive_failures=2, ids=[q for q, _ in picks], timed=True, tag="-pilot")
        rows = read_jsonl(a.out / f"results-dev-{a.prompt}-pilot.jsonl")
        t = timing_summary(rows)
        chk = pilot_v3_check(picks, a.v2_dir / "results-dev-sev-v2-E0.jsonl", a.out / f"results-dev-{a.prompt}-pilot.jsonl", a.cache_data)
        summary = {"picks": picks, "run": rep, "timing": t, "check": chk,
                   "estimate": estimate(t["wall_latency_ms"]["mean"] / 1000, {"dev_E0_rest": 143 - len(picks), "cf_core_59": 59, "xdoc_core_30": 30})}
        (a.out / "pilot-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ("timing", "estimate")} | {"check": {k: v for k, v in chk.items() if k != "rows"}}, ensure_ascii=False, indent=1))
    elif a.cmd == "run-stage-d-core":
        sb._refuse_holdout(a.labels, a.xdoc)
        cond = a.condition_run or ROOT / "data/evaluation/runs/20261214T133513Z-ace-phase3-scope-condition"
        rep = sb.run(a.env, a.out, "cf", a.prompt, cache_data=None, labels=None, types=None, limit=None, sev_cache=a.sev_cache,
                     max_consecutive_failures=3, timed=True, requests=core_cf_requests(a.labels, cond))
        print("cf", json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
        rep = sb.run(a.env, a.out, "xdoc", a.prompt, cache_data=None, labels=None, types=None, limit=None, sev_cache=a.sev_cache,
                     max_consecutive_failures=3, timed=True, requests=core_xdoc_requests(a.xdoc))
        print("xdoc", json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
    elif a.cmd == "compare":
        for tag, src in (("v2", a.v2_dir / "results-dev-sev-v2-E0.jsonl"), ("v3", a.out / "results-dev-sev-v3-E0.jsonl")):
            evaluate(a.cache_data, a.gt, a.phase3b, src, a.out / f"eval-sev-{tag}", REPEATS)
        rep = compare(a.cache_data, a.gt, a.out, a.v2_dir, a.out)
        print(json.dumps(rep["sev_v2_vs_v3"], ensure_ascii=False, indent=1))
    elif a.cmd == "run-paired":
        lite = Lite(a.cache_data, a.gt, a.phase3b)
        ids = paired_ids(lite)
        for m in ("E1", "E2"):
            rep = sb.run(a.env, a.out, "dev", a.prompt, cache_data=None, labels=None, types=None, limit=None, sev_cache=a.sev_cache,
                         max_consecutive_failures=3, timed=True, tag=f"-{m}-paired", requests=composed_requests(lite, ids, m))
            print(m, json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
    elif a.cmd == "run-stage-d":
        sb._refuse_holdout(a.labels, a.xdoc)
        rep = sb.run(a.env, a.out, "cf", a.prompt, cache_data=None, labels=a.labels, types=None, limit=None, sev_cache=a.sev_cache,
                     max_consecutive_failures=3, timed=True)
        print("cf", json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
        rep = sb.run(a.env, a.out, "xdoc", a.prompt, cache_data=None, labels=None, types=None, limit=None, sev_cache=a.sev_cache,
                     max_consecutive_failures=3, timed=True, requests=xdoc_requests(a.xdoc))
        print("xdoc", json.dumps({k: rep[k] for k in ("requests", "called", "cached", "transport_errors", "stopped")}))
    else:
        rep = evaluate(a.cache_data, a.gt, a.phase3b, a.out / f"results-dev-{a.prompt}-E0.jsonl", a.out, a.seeds)
        lite = Lite(a.cache_data, a.gt, a.phase3b)
        extra = {}
        if (a.out / f"results-dev-{a.prompt}-E1-paired.jsonl").exists():
            extra["paired_E0_E1_E2"] = paired_report(lite, a.out, a.prompt)
        extra["stage_d"] = stage_d_report(lite, a.out, a.prompt, a.labels, a.xdoc, a.condition_run, a.phase3b)
        (a.out / "metrics-paired-staged.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(json.dumps({"lite": rep["lite_reproduction"], **{n: {k: v["mean"] for k, v in p.items() if k in ("adoption", "frr", "far", "call_rate")}
                                                              for n, p in rep["policies"].items()}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
