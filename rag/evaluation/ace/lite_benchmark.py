"""ACE-Gate Phase 3-B: integrated offline evaluation of the Lite pipeline (no SEV).

Reads the ECM rows written by ``lite_features`` and evaluates, on the fixed Dev retrieval
(Dense Top-5, 143 questions), with the same question-grouped 5-fold x 10-seed CV as Phase 3.0b/3.2a:

    A2 | Dense | MV | MV+SV-1 | Lite/FEG-R | Lite/FEG-LR | (each Lite arm) + CDC | ablations

Every threshold, the FAQ gap limit and every LR model is fitted on the training folds only.
Decisions and evidence selection go through the backend modules (``feg.decide``,
``cdc.select_evidence``); the vectorised threshold search is checked against them.

Two views of every Lite arm:
* candidate  = SUFFICIENT + UNCERTAIN answered (what a perfect verifier could at most keep),
* auto       = only SUFFICIENT answered (operational without SEV: UNCERTAIN -> fallback / handoff).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from rag.evaluation import experiment_ace as ea
from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace.matcher_benchmark import (
    _context_select,
    _labels,
    _strip,
    _top,
    _transitions,
)
from rag.evaluation.ace.scope_benchmark import (
    FOLDS,
    REPEATS,
    Gate,
    _json_default,
    _mid_candidates,
    _stats,
    _w,
    choose_mv,
)
from rag.evaluation.ace.scope_benchmark import cross_validate as cv_single
from rag.evaluation.ace_failure_analysis import outcome
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-lite-eval-0.1"
TOP_K = ea.TOP_K
FAR_AUTO = 0.15          # auto-answer (SUFFICIENT) FAR bound used to pick t_high on training folds
FAR_AUTO_GRID = (0.05, 0.10, 0.15, 0.20, 0.2963)
GAP_QUANTILE = 0.95      # FAQ gap limit = this quantile of (question-part - answer-part) on training relevant rows
LR_C = 1.0
NEAR_DUP = 0.95


def _backend():
    r3._backend()
    from app.ai.evidence_gate import cdc, ecm, feg
    from app.ai.evidence_gate import sev_handoff as sev
    from app.ai.evidence_gate.contracts import GateDecision

    return ecm, feg, cdc, sev, GateDecision


# ---------------------------------------------------------------- data


@dataclass
class Unit:
    id: str
    query_id: str
    query: str
    rows: list            # backend EvidenceRow, rank order
    raw: dict


def load_units(path: Path) -> list[Unit]:
    ecm, *_ = _backend()
    out = []
    for u in read_jsonl(path):
        rows = sorted((ecm.EvidenceRow.from_dict(r) for r in u["rows"]), key=lambda r: r.rank)
        out.append(Unit(u["id"], u["query_id"], "", rows, u))
    return out


class Matrix:
    """(n questions, k rows) feature arrays; nan = not measured."""

    def __init__(self, units: Sequence[Unit], k: int | None = None) -> None:
        ecm, feg, *_ = _backend()
        k = k or max(len(u.rows) for u in units)
        n = len(units)
        self.units, self.k = list(units), k
        f = lambda: np.full((n, k), np.nan)
        self.mv, self.sv1, self.dense, self.fq, self.fa = f(), f(), f(), f(), f()
        self.elig = np.zeros((n, k), dtype=bool)
        self.present = np.zeros((n, k), dtype=bool)
        self.value_missing = np.zeros((n, k), dtype=bool)
        self.trunc = np.zeros((n, k), dtype=bool)
        self.has_faq = np.zeros((n, k), dtype=bool)
        self.X = np.full((n, k, len(feg.LR_FEATURES)), np.nan)
        for a, u in enumerate(units):
            for b, r in enumerate(u.rows):
                self.present[a, b] = True
                for arr, key in ((self.mv, ecm.MV), (self.sv1, ecm.SV1), (self.dense, ecm.DENSE),
                                 (self.fq, ecm.FAQ_QUESTION), (self.fa, ecm.FAQ_ANSWER)):
                    v = r.value(key)
                    arr[a, b] = np.nan if v is None else v
                self.elig[a, b] = r.official_eligible
                self.value_missing[a, b] = r.value(ecm.VALUE_IN_EVIDENCE) == 0
                self.trunc[a, b] = r.truncated
                self.has_faq[a, b] = r.value(ecm.FAQ_STRUCTURE) is True and not np.isnan(self.fq[a, b]) and not np.isnan(self.fa[a, b])
                x = feg.lr_vector(r, feg.LR_FEATURES)
                if x is not None:
                    self.X[a, b] = x


# ---------------------------------------------------------------- scorers


@dataclass(frozen=True)
class Arm:
    name: str
    scorer: str                     # "rule" | "lr"
    use_sv1: bool = True
    use_constraint: bool = True
    use_answerability: bool = True
    lr_features: tuple[str, ...] = ()
    cdc: bool = False
    far_auto: float = FAR_AUTO


LR_ALL = ("mv", "sv1", "dense", "faq_answer", "faq_gap", "has_faq", "value_missing")
LR_FINAL = ("mv", "sv1")


def rule_matrix(M: Matrix, arm: Arm, gap_limit: float | None) -> tuple[np.ndarray, np.ndarray]:
    s = np.where(arm.use_sv1 & ~np.isnan(M.sv1), (M.mv + M.sv1) / 2, M.mv)
    risk = M.trunc.copy()
    if arm.use_constraint:
        risk |= M.value_missing
    if arm.use_answerability and gap_limit is not None:
        risk |= M.has_faq & ((M.fq - M.fa) > gap_limit)
    return s, risk


def gap_limit_of(M: Matrix, rel: np.ndarray, rows: np.ndarray) -> float | None:
    sel = rows[:, None] & M.elig & M.has_faq & rel
    gaps = (M.fq - M.fa)[sel]
    return float(np.quantile(gaps, GAP_QUANTILE)) if gaps.size else None


def fit_lr(M: Matrix, rel: np.ndarray, rows: np.ndarray, names: Sequence[str]):
    from sklearn.linear_model import LogisticRegression

    _, feg, *_ = _backend()
    idx = [feg.LR_FEATURES.index(n) for n in names]
    sel = rows[:, None] & M.elig & M.present & ~np.isnan(M.X[..., 0])
    X, y = M.X[sel][:, idx], rel[sel]
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    clf = LogisticRegression(C=LR_C, max_iter=2000).fit((X - mu) / sd, y)
    return feg.LogisticModel(tuple(names), tuple(map(float, clf.coef_[0])), float(clf.intercept_[0]),
                             tuple(map(float, mu)), tuple(map(float, sd)), LR_C)


def lr_matrix(M: Matrix, model) -> np.ndarray:
    _, feg, *_ = _backend()
    idx = [feg.LR_FEATURES.index(n) for n in model.names]
    z = model.bias + ((M.X[..., idx] - np.array(model.means)) / np.array(model.scales)) @ np.array(model.weights)
    return 1 / (1 + np.exp(-z))


def score_risk(M: Matrix, arm: Arm, rel: np.ndarray, train: np.ndarray, fitted: Mapping[str, Any] | None = None):
    """Scores, risk matrix and what was fitted on ``train`` (or re-used from ``fitted``)."""
    fitted = dict(fitted or {})
    if arm.scorer == "rule":
        if "gap_limit" not in fitted:
            fitted["gap_limit"] = gap_limit_of(M, rel, train) if arm.use_answerability else None
        s, risk = rule_matrix(M, arm, fitted["gap_limit"])
    else:
        if "model" not in fitted:
            fitted["model"] = fit_lr(M, rel, train, arm.lr_features)
        s, risk = lr_matrix(M, fitted["model"]), M.trunc.copy()
    s = np.where(M.elig & M.present, s, np.nan)
    return s, risk, fitted


def fit_thresholds(gate: Gate, s: np.ndarray, risk: np.ndarray, train: np.ndarray, far_auto: float) -> dict[str, Any]:
    low = choose_mv(gate, s, train)
    t_low = low["t_mv"]
    vals = s[train][~np.isnan(s[train])]
    cands = np.unique(np.concatenate([[t_low], [c for c in _mid_candidates(vals) if c >= t_low], [np.inf]]))
    cmask = gate.masks(s, np.array([t_low]))[0]
    sa = np.where(risk, np.nan, s)
    autoq = (sa[None] >= cands[:, None, None]).any(-1)
    amask = np.where(autoq, cmask[None], 0)
    a, frr, far = gate.counts(amask, train)
    ok = np.where(far <= far_auto + 1e-12)[0]
    j = int(ok.min()) if ok.size else len(cands) - 1
    return {"t_low": float(t_low), "t_high": float(cands[j]), "rule_low": low["rule"], "train_candidate": low["train"],
            "train_auto": [float(a[j]), float(frr[j]), float(far[j])]}


# ---------------------------------------------------------------- per-question decision through backend modules


class Context:
    def __init__(self, run: Path, items) -> None:
        self.facts = json.loads((run / "chunks.json").read_text(encoding="utf-8"))
        self.dense = np.load(run / "chunk-dense.npy")
        self.dense /= np.linalg.norm(self.dense, axis=1, keepdims=True)
        self.texts = {h["chunk_id"]: h["text"] for i in items for h in i["hits"][:TOP_K]}

    def sig(self, key: str) -> frozenset:
        return frozenset(tuple(x) if not isinstance(x, str) else x for x in self.facts[key]["signature"])

    def sim(self, a: str, b: str) -> float:
        return float(self.dense[self.facts[a]["dense_index"]] @ self.dense[self.facts[b]["dense_index"]])


def decide_unit(u: Unit, s_row: np.ndarray, risk_row: np.ndarray, th: Mapping[str, float], arm: Arm, ctx: Context,
                texts: Mapping[str, str]):
    _, feg, cdc, *_ = _backend()
    names = {}
    scores, risks = {}, {}
    for b, r in enumerate(u.rows):
        scores[r.evidence_id] = None if np.isnan(s_row[b]) else float(s_row[b])
        risks[r.evidence_id] = ["risk"] if risk_row[b] else []
        names[r.evidence_id] = r.trace.get("cache_key", r.evidence_id)
    res = feg.decide(u.rows, scores, risks, th["t_low"], th["t_high"])
    keyed = {e: names[e] for e in names}
    sel = cdc.select_evidence(u.rows, res, texts=texts, signatures={e: ctx.sig(keyed[e]) for e in keyed},
                              similarity={(a, b): ctx.sim(keyed[a], keyed[b]) for a in res.accepted for b in res.accepted if a != b},
                              dedupe=arm.cdc, near_duplicate=NEAR_DUP)
    return res, sel


# ---------------------------------------------------------------- CV of one Lite arm


def run_arm(arm: Arm, items, units: Sequence[Unit], M: Matrix, gate: Gate, rel: np.ndarray, ctx: Context,
            cf: tuple[Sequence[Unit], Matrix] | None) -> dict[str, Any]:
    runs = []
    for seed in range(REPEATS):
        fold_of = mm.folds(items, FOLDS, seed)
        f = np.array([fold_of[i["id"]] for i in items])
        per_q: dict[str, Any] = {}
        fits = {}
        t_dec = []
        oof = np.full_like(M.mv, np.nan)
        for k in range(FOLDS):
            train, test = f != k, f == k
            s, risk, fitted = score_risk(M, arm, rel, train)
            th = fit_thresholds(gate, s, risk, train, arm.far_auto)
            fits[k] = {"fitted": fitted, "th": th}
            oof[test] = s[test]
            for a in np.where(test)[0]:
                t0 = perf_counter()
                res, sel = decide_unit(units[a], s[a], risk[a], th, arm, ctx, ctx.texts)
                t_dec.append((perf_counter() - t0) * 1000)
                per_q[units[a].id] = (res, sel)
        runs.append({"seed": seed, "fold_of": fold_of, "fits": fits, "per_q": per_q, "oof": oof, "decide_ms": t_dec})
    return {"arm": arm, "runs": runs, "cf": _cf_decisions(arm, runs, cf, rel, ctx) if cf else None}


def _cf_decisions(arm, runs, cf, rel, ctx) -> list[dict[str, str]]:
    cf_units, CM = cf
    out = []
    dummy = np.zeros(len(cf_units), dtype=bool)
    for run in runs:
        dec = {}
        for k, fit in run["fits"].items():
            s, risk, _ = score_risk(CM, arm, np.zeros_like(CM.elig), dummy, fit["fitted"])
            for a, u in enumerate(cf_units):
                if run["fold_of"][u.query_id] == k:
                    res, _ = decide_unit(u, s[a], risk[a], fit["th"], arm, ctx, {})
                    dec[u.id] = str(res.decision)
        out.append(dec)
    return out


# ---------------------------------------------------------------- metrics


def _mask(units_k: Unit, chosen: Sequence[str]) -> int:
    ids = [r.evidence_id for r in units_k.rows]
    return sum(1 << ids.index(c) for c in chosen)


def context_tokens(ctx: Context, item, chunk_ids: Sequence[str]) -> tuple[int, int, int]:
    hits = [h for h in item["hits"][:TOP_K] if h["chunk_id"] in set(chunk_ids)]
    final = _context_select(hits) if hits else []
    return len(final), sum(ctx.facts[c]["tokens"] for c in final), sum(ctx.facts[c]["chars"] for c in final)


def summarize_run(items, units, gate: Gate, run, ctx: Context, GD) -> dict[str, Any]:
    cand, auto, cand_pre = {}, {}, {}
    decisions = Counter()
    by_stratum = defaultdict(Counter)
    toks_auto, toks_cand, nchunks, pres_num, pres_den, removed = [], [], [], 0, 0, Counter()
    for k, (i, u) in enumerate(zip(items, units, strict=True)):
        res, sel = run["per_q"][u.id]
        decisions[str(res.decision)] += 1
        by_stratum[mm.stratum(i)][str(res.decision)] += 1
        pre = gate.docs[k][_mask(u, res.accepted)]
        post = gate.docs[k][_mask(u, sel.selected)]
        cand_pre[i["id"]] = pre
        cand[i["id"]] = post
        auto[i["id"]] = post if res.decision is GD.SUFFICIENT else []
        for _, why in sel.removed:
            removed[why.split(":")[0]] += 1
        removed["cancelled_questions"] += sel.cancelled
        if sel.selected:
            c, t, _ = context_tokens(ctx, i, sel.selected)
            toks_cand.append(t)
            nchunks.append(c)
            if res.decision is GD.SUFFICIENT:
                toks_auto.append(t)
        if set(pre) & set(i["relevant"]):
            pres_den += 1
            pres_num += bool(set(post) & set(i["relevant"]))
    sc, sa = mm.selection_summary(items, cand), mm.selection_summary(items, auto)
    return {"candidate": sc, "auto": sa, "decisions": dict(decisions), "decisions_by_stratum": {k: dict(v) for k, v in by_stratum.items()},
            "uncertain_rate": decisions["UNCERTAIN"] / len(items), "auto_rate": decisions["SUFFICIENT"] / len(items),
            "context_tokens_candidate": _stats(toks_cand), "context_tokens_auto": _stats(toks_auto), "chunks_candidate": _stats(nchunks),
            "gt_preservation_after_cdc": mm.rate(pres_num, pres_den), "cdc_removed": dict(removed),
            "selected_candidate": cand, "selected_auto": auto, "selected_pre_cdc": cand_pre}


def aggregate(sums: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def agg(vals):
        vals = [v for v in vals if v is not None]
        return {"mean": round(sum(vals) / len(vals), 4), "min": round(min(vals), 4), "max": round(max(vals), 4)} if vals else None

    out = {}
    for view in ("candidate", "auto"):
        out[view] = {key: agg([s[view][key]["value"] for s in sums]) for key in ("adoption", "frr", "far")}
        out[view]["evidence_f1"] = agg([s[view]["evidence"]["f1"] for s in sums])
        out[view]["evidence_precision"] = agg([s[view]["evidence"]["precision"] for s in sums])
        out[view]["evidence_recall"] = agg([s[view]["evidence"]["recall"] for s in sums])
        out[view]["false_rejections"] = agg([s[view]["outcomes"]["false_rejection"] for s in sums])
        out[view]["false_acceptances"] = agg([s[view]["outcomes"]["false_acceptance"] for s in sums])
    out["per_seed"] = {f"{view}_{key}": [s[view][key]["value"] for s in sums] for view in ("candidate", "auto") for key in ("adoption", "far")}
    out["uncertain_rate"] = agg([s["uncertain_rate"] for s in sums])
    out["auto_rate"] = agg([s["auto_rate"] for s in sums])
    out["context_tokens_candidate_mean"] = agg([s["context_tokens_candidate"]["mean"] for s in sums if s["context_tokens_candidate"].get("mean") is not None])
    out["chunks_candidate_mean"] = agg([s["chunks_candidate"]["mean"] for s in sums if s["chunks_candidate"].get("mean") is not None])
    out["gt_preservation_after_cdc"] = agg([s["gt_preservation_after_cdc"]["value"] for s in sums])
    return out


def single_summary(items, sel: Mapping[str, list[str]], gate: Gate, ctx: Context, chunk_sel: Mapping[str, list[str]] | None = None):
    s = mm.selection_summary(items, sel)
    toks, nch = [], []
    for i in items:
        cids = chunk_sel[i["id"]] if chunk_sel else [h["chunk_id"] for h in i["hits"][:TOP_K] if h["document_id"] in set(sel[i["id"]])]
        if cids:
            c, t, _ = context_tokens(ctx, i, cids)
            toks.append(t)
            nch.append(c)
    return s, _stats(toks), _stats(nch)


def _tok_mean(st):
    return st.get("mean") if st else None


# ---------------------------------------------------------------- risk-coverage and equal-operating-point comparisons


def curve(items, gate: Gate, s: np.ndarray) -> dict[str, Any]:
    vals = s[~np.isnan(s)]
    th = np.unique(np.concatenate([_mid_candidates(vals), [np.inf]]))
    masks = gate.masks(s, th)
    allq = np.ones(len(items), dtype=bool)
    a, frr, far = gate.counts(masks, allq)
    idx = np.arange(len(items))
    answered = gate.nonempty[idx, masks]
    correct = gate.adopt[idx, masks]
    cov = answered.mean(-1)
    risk = np.where(answered.sum(-1) > 0, (answered & ~correct).sum(-1) / np.maximum(answered.sum(-1), 1), 0.0)
    order = np.argsort(cov)
    c, r = cov[order], risk[order]
    aurc = float(np.sum((c[1:] - c[:-1]) * (r[1:] + r[:-1]) / 2))

    def best_a(far_max):
        ok = far <= far_max + 1e-12
        return float(a[ok].max()) if ok.any() else None

    def best_far(a_min):
        ok = a >= a_min - 1e-12
        return float(far[ok].min()) if ok.any() else None

    pts = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in zip(cov, risk)})
    return {"aurc": round(aurc, 4), "adoption_at_far": {str(x): best_a(x) for x in (0.10, 0.15, 0.2963)},
            "far_at_adoption": {str(x): best_far(x) for x in (0.5955, 0.70, 0.80, 0.85)},
            "frr_at_far_0.15": float(frr[far <= 0.15 + 1e-12].min()) if (far <= 0.15 + 1e-12).any() else None,
            "points": pts}


# ---------------------------------------------------------------- main evaluation


def evaluate(cache_path: Path, gt_path: Path, labels: Path, run: Path, condition_run: Path | None, xdoc_path: Path) -> dict[str, Any]:
    if "test" in gt_path.name.lower():
        raise SystemExit("Phase 3-B is Dev only")
    ecm, _, _, sev, GD = _backend()
    items = r3.load_cache(cache_path)
    if {i["id"] for i in items} - {r["id"] for r in read_jsonl(gt_path)}:
        raise SystemExit("cache contains ids outside the given GT split")
    units = {u.id: u for u in load_units(run / "ecm-dev.jsonl")}
    units = [units[i["id"]] for i in items]
    for i, u in zip(items, units, strict=True):
        if [r.evidence_id for r in u.rows] != [h["chunk_id"] for h in i["hits"][:TOP_K]]:
            raise SystemExit("ECM rows are not in retrieval order")
    M = Matrix(units, TOP_K)
    rel = np.array([[h["document_id"] in set(i["relevant"]) for h in i["hits"][:TOP_K]] for i in items])
    gate = Gate(items)
    ctx = Context(run, items)
    cf_units = load_units(run / "ecm-cf.jsonl")
    CM = Matrix(cf_units, 1)
    cf_rows = {r["cf_id"]: r for r in _labels(labels, "counterfactual_dev.jsonl")}
    rep: dict[str, Any] = {"schema": SCHEMA, "questions": len(items),
                           "label_bases": {"dev": "human-reviewed GT (document relevance)",
                                           "counterfactual, condition groups, xdoc": "provisional / unreviewed drafts"},
                           "settings": {"far_auto": FAR_AUTO, "gap_quantile": GAP_QUANTILE, "lr_C": LR_C, "near_duplicate": NEAR_DUP,
                                        "folds": FOLDS, "repeats": REPEATS, "threshold_objective": mm.OBJECTIVE,
                                        "lr_target": "row = Top-5 chunk of a training question; y = its document is in the reviewed GT relevant set"},
                           "arms": {}}

    # baselines
    t0 = perf_counter()
    a2_dec, a2_lat, _ = ea.run_gate(ea.registry()["PROD_A2"], {i["id"]: ea.gate_request(i) for i in items})
    a2_sel = {q: d.selected_document_ids for q, d in a2_dec.items()}
    s, tk, nc = single_summary(items, a2_sel, gate, ctx, {q: list(d.selected_chunk_ids) for q, d in a2_dec.items()})
    rep["arms"]["A2"] = {"seed0": _strip(s), "context_tokens": tk, "chunks": nc, "latency_ms": _stats(list(a2_lat.values()))}
    rep["a2_reproduction"] = {"selected_equal_phase3_2a": None}
    single = {"Dense": cv_single(gate, np.where(M.elig, M.dense, np.nan), None, "mv"),
              "MV": cv_single(gate, np.where(M.elig, M.mv, np.nan), None, "mv"),
              "MV+SV-1": cv_single(gate, np.where(M.elig, M.mv, np.nan), np.where(M.elig, M.sv1, np.nan), "joint")}
    for name, cv in single.items():
        sums = []
        for r in cv["runs"]:
            chunk_sel = {i["id"]: [h["chunk_id"] for j, h in enumerate(i["hits"][:TOP_K]) if int(r["mask"][k]) >> j & 1]
                         for k, i in enumerate(items)}
            s, tk, nc = single_summary(items, r["selected"], gate, ctx, chunk_sel)
            sums.append({"s": s, "tok": tk, "nc": nc})
        rep["arms"][name] = {"cv": cv["aggregate"], "seed0": _strip(sums[0]["s"]),
                             "context_tokens_mean": round(float(np.mean([x["tok"]["mean"] for x in sums])), 1),
                             "chunks_mean": round(float(np.mean([x["nc"]["mean"] for x in sums])), 3),
                             "seed0_vs_A2": _transitions(items, a2_sel, cv["runs"][0]["selected"])}
    rep["baseline_seconds"] = round(perf_counter() - t0, 1)

    # full Top-5 context (every eligible chunk) for the token comparison
    full = {i["id"]: [h["chunk_id"] for h in i["hits"][:TOP_K]] for i in items}
    _, tk, nc = single_summary(items, {i["id"]: _top(i) for i in items}, gate, ctx, full)
    rep["context_full_top5"] = {"tokens": tk, "chunks": nc}

    arms = [Arm("FEG-R", "rule"), Arm("FEG-R+CDC", "rule", cdc=True),
            Arm("FEG-LR", "lr", lr_features=LR_ALL), Arm("FEG-LR+CDC", "lr", lr_features=LR_ALL, cdc=True),
            Arm("FEG-R-noSV1", "rule", use_sv1=False), Arm("FEG-R-noConstraint", "rule", use_constraint=False),
            Arm("FEG-R-noAnswerability", "rule", use_answerability=False),
            Arm("FEG-R-MVonly", "rule", use_sv1=False, use_constraint=False, use_answerability=False),
            Arm("FEG-LR-noSV1", "lr", lr_features=tuple(x for x in LR_ALL if x != "sv1")),
            Arm("FEG-LR-noConstraint", "lr", lr_features=tuple(x for x in LR_ALL if x != "value_missing")),
            Arm("FEG-LR-noAnswerability", "lr", lr_features=tuple(x for x in LR_ALL if x not in ("faq_answer", "faq_gap", "has_faq"))),
            Arm("FEG-LR-noDense", "lr", lr_features=tuple(x for x in LR_ALL if x != "dense")),
            Arm("FEG-LR-MVonly", "lr", lr_features=("mv",))]
    # final configuration: features whose removal did not lower auto Adoption at the same FAR bound are off
    # (selected on this same Dev CV -> optimistic; to be confirmed on held-out data)
    arms += [Arm("FEG-R-final", "rule", use_constraint=False, use_answerability=False),
             Arm("FEG-R-final+CDC", "rule", use_constraint=False, use_answerability=False, cdc=True),
             Arm("FEG-LR-final", "lr", lr_features=LR_FINAL), Arm("FEG-LR-final+CDC", "lr", lr_features=LR_FINAL, cdc=True)]
    arms += [Arm(f"FEG-R-final@farauto{x}", "rule", use_constraint=False, use_answerability=False, far_auto=x)
             for x in FAR_AUTO_GRID if x != FAR_AUTO]
    arms += [Arm(f"FEG-LR-final@farauto{x}", "lr", lr_features=LR_FINAL, far_auto=x) for x in FAR_AUTO_GRID if x != FAR_AUTO]
    results = {}
    for arm in arms:
        t0 = perf_counter()
        res = run_arm(arm, items, units, M, gate, rel, ctx, (cf_units, CM))
        sums = [summarize_run(items, units, gate, r, ctx, GD) for r in res["runs"]]
        results[arm.name] = (res, sums)
        r0 = res["runs"][0]
        rep["arms"][arm.name] = {
            "config": {k: v for k, v in arm.__dict__.items()},
            "cv": aggregate(sums),
            "seed0": {view: _strip(sums[0][view]) for view in ("candidate", "auto")} | {
                "decisions": sums[0]["decisions"], "decisions_by_stratum": sums[0]["decisions_by_stratum"],
                "context_tokens_candidate": sums[0]["context_tokens_candidate"], "context_tokens_auto": sums[0]["context_tokens_auto"],
                "chunks_candidate": sums[0]["chunks_candidate"], "gt_preservation_after_cdc": sums[0]["gt_preservation_after_cdc"],
                "cdc_removed": sums[0]["cdc_removed"],
                "fits": {k: {"th": v["th"], "gap_limit": v["fitted"].get("gap_limit"),
                             "lr": v["fitted"]["model"].to_dict() if "model" in v["fitted"] else None} for k, v in r0["fits"].items()}},
            "seed0_candidate_vs_A2": _transitions(items, a2_sel, sums[0]["selected_candidate"]),
            "seed0_auto_vs_A2": _transitions(items, a2_sel, sums[0]["selected_auto"]),
            "decide_ms": _stats([x for r in res["runs"] for x in r["decide_ms"]]),
            "cf": cf_summary(res["cf"], cf_rows, condition_run),
            "seconds": round(perf_counter() - t0, 1)}
        print(arm.name, json.dumps(rep["arms"][arm.name]["cv"]["auto"]["adoption"]), json.dumps(rep["arms"][arm.name]["cv"]["candidate"]["adoption"]), flush=True)

    # consistency: vectorised training-fold counts vs backend decisions on the same fold
    rep["consistency"] = {n: consistency(results[n][0], items, units, M, gate, rel, ctx, GD) for n in ("FEG-R", "FEG-LR", "FEG-LR-final")}

    # risk-coverage (single threshold on the per-row score; LR = out-of-fold seed 0 scores)
    rc = {"Dense": np.where(M.elig, M.dense, np.nan), "MV": np.where(M.elig, M.mv, np.nan),
          "FEG-R score": score_risk(M, Arm("x", "rule"), rel, np.ones(len(items), bool))[0],
          "FEG-LR score (OOF seed0)": results["FEG-LR"][0]["runs"][0]["oof"],
          "FEG-LR-final score (OOF seed0)": results["FEG-LR-final"][0]["runs"][0]["oof"]}
    rep["risk_coverage"] = {k: curve(items, gate, v) for k, v in rc.items()}
    rep["risk_coverage_note"] = ("in-sample threshold sweep over all Dev (descriptive operating curve, not a CV estimate); "
                                 "LR uses out-of-fold scores whose fold models differ")

    # low-score-UNCERTAIN limitation and SEV requests (seed 0, final arms)
    rep["uncertain_analysis"] = {name: uncertain_analysis(items, units, results[name][0]["runs"][0], results[name][1][0], GD)
                                 for name in ("FEG-R", "FEG-LR", "FEG-R-final", "FEG-LR-final")}
    sev_reqs = sev_requests(items, units, results["FEG-LR-final+CDC"][0]["runs"][0], ctx, sev, GD, ecm)
    _w(run / "sev-requests-seed0.jsonl", sev_reqs)
    rep["sev_interface"] = {"handoffs_seed0_FEG-LR-final+CDC": len(sev_reqs), "final_decisions": dict(Counter(r["final"] for r in sev_reqs)), "all_candidates_official": all(
        all(c["official_eligible"] for c in r["candidates"]) for r in sev_reqs), "llm_calls": 0}

    # xdoc (fitted on all Dev; constructed pools, draft labels)
    rep["xdoc"] = xdoc_eval(run, xdoc_path, results, items, units, M, gate, rel, ctx, GD)

    # per-question changes (raw, git-ignored)
    _w(run / "dev-decisions-seed0.jsonl", [
        {"id": i["id"], "stratum": mm.stratum(i), "A2": outcome(set(i["relevant"]), _top(i), a2_sel[i["id"]]),
         **{name: {"decision": str(results[name][0]["runs"][0]["per_q"][i["id"]][0].decision),
                   "reasons": results[name][0]["runs"][0]["per_q"][i["id"]][0].reasons,
                   "candidate": outcome(set(i["relevant"]), _top(i), results[name][1][0]["selected_candidate"][i["id"]]),
                   "auto": outcome(set(i["relevant"]), _top(i), results[name][1][0]["selected_auto"][i["id"]])}
            for name in ("FEG-R", "FEG-LR", "FEG-R-final+CDC", "FEG-LR-final+CDC")}} for i in items])
    (run / "metrics-lite.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=_default), encoding="utf-8")
    return rep


def _default(o):
    if isinstance(o, frozenset):
        return sorted(map(str, o))
    return _json_default(o)


def consistency(res, items, units, M, gate, rel, ctx, GD) -> dict[str, Any]:
    """Backend decisions on training questions must reproduce the vectorised training counts."""
    run = res["runs"][0]
    arm = res["arm"]
    f = np.array([run["fold_of"][i["id"]] for i in items])
    bad = 0
    for k, fit in run["fits"].items():
        train = f != k
        s, risk, _ = score_risk(M, arm, rel, train, fit["fitted"])
        sel = {}
        for a in range(len(items)):
            r, _ = decide_unit(units[a], s[a], risk[a], fit["th"], arm, ctx, ctx.texts)
            sel[items[a]["id"]] = gate.docs[a][_mask(units[a], r.accepted)] if r.decision is GD.SUFFICIENT else []
        sub = [i for i, t in zip(items, train) if t]
        summ = mm.selection_summary(sub, {i["id"]: sel[i["id"]] for i in sub})
        got = [summ[k]["numerator"] / summ[k]["denominator"] for k in ("adoption", "frr", "far")]  # unrounded
        bad += any(abs(x - y) > 1e-12 for x, y in zip(got, fit["th"]["train_auto"], strict=True))
    return {"folds_checked": len(run["fits"]), "mismatches": bad}


def cf_summary(per_seed: Sequence[Mapping[str, str]] | None, cf_rows, condition_run: Path | None) -> dict[str, Any] | None:
    if not per_seed:
        return None
    groups = {}
    if condition_run and (condition_run / "condition-cases.jsonl").exists():
        for r in read_jsonl(condition_run / "condition-cases.jsonl"):
            groups[r["cf_id"]] = r["group"]
    out: dict[str, Any] = {"label_basis": "provisional (Phase 2 drafts); condition groups are an analyst's provisional grouping"}
    seed0 = per_seed[0]
    for vt in ("original", "target_change", "condition_change", "info_removal", "negation_change"):
        ids = [c for c, r in cf_rows.items() if r["variant_type"] == vt]
        out[vt] = {"n": len(ids), "seed0": dict(Counter(seed0[c] for c in ids)),
                   "mean_rates": {d: round(sum(sum(p[c] == d for c in ids) for p in per_seed) / (len(ids) * len(per_seed)), 4)
                                  for d in ("SUFFICIENT", "UNCERTAIN", "INSUFFICIENT")},
                   "expected_sufficient": sum(cf_rows[c]["expected_sufficient"] for c in ids)}
    for g in sorted(set(groups.values())):
        ids = [c for c, x in groups.items() if x == g]
        out[f"condition_group_{g}"] = {"n": len(ids), "seed0": dict(Counter(seed0[c] for c in ids))}
    return out


def uncertain_analysis(items, units, run, summ, GD) -> dict[str, Any]:
    unc = [i for i in items if run["per_q"][i["id"]][0].decision is GD.UNCERTAIN]
    suff = [i for i in items if run["per_q"][i["id"]][0].decision is GD.SUFFICIENT]
    oc = lambda i: outcome(set(i["relevant"]), _top(i), summ["selected_candidate"][i["id"]])
    reasons = Counter(x.split(":")[0] for i in unc for x in run["per_q"][i["id"]][0].reasons)
    return {"uncertain": len(unc), "uncertain_by_stratum": dict(Counter(mm.stratum(i) for i in unc)),
            "uncertain_candidate_outcome": dict(Counter(oc(i) for i in unc)), "uncertain_reasons": dict(reasons),
            "sufficient_outcome": dict(Counter(outcome(set(i["relevant"]), _top(i), summ["selected_auto"][i["id"]]) for i in suff))}


def sev_requests(items, units, run, ctx, sev, GD, ecm) -> list[dict[str, Any]]:
    out = []
    by = {u.id: u for u in units}
    for i in items:
        res, sel = run["per_q"][i["id"]]
        if res.decision is not GD.UNCERTAIN:
            continue
        u = by[i["id"]]
        h = sev.build_handoff(i["id"], i["query"], u.rows, sel.selected, res.scores, res.reasons,
                              [c["source_span"] for c in u.raw["query_constraints"]], ctx.texts,
                              {"feg": feg_version(), "ecm": ecm.ECM_VERSION})
        final, why = sev.apply_sev_verdict(res.decision, h, None)
        elig = {r.evidence_id: r.official_eligible for r in u.rows}
        out.append({"id": i["id"], "final": str(final), "why": why,
                    "candidates": [{"chunk_id": c[0], "document_id": c[1], "official_eligible": elig[c[0]]} for c in h.candidates],
                    "uncertain_reasons": list(h.uncertain_reasons), "potential_condition_mismatch": list(h.potential_condition_mismatch),
                    "request_field_names": sorted(h.request_fields()), "versions": h.versions})
    return out


def feg_version() -> str:
    _, feg, *_ = _backend()
    return feg.FEG_VERSION


def xdoc_eval(run, xdoc_path, results, items, units, M, gate, rel, ctx, GD) -> dict[str, Any]:
    ecm, *_ = _backend()
    cases = {c["case_id"]: c for c in read_jsonl(xdoc_path)}
    xu = load_units(run / "ecm-xdoc.jsonl")
    assumed = 0
    for u in xu:
        for r in u.rows:
            if r.status(ecm.OFFICIAL) is ecm.FeatureStatus.UNSUPPORTED:
                r.features[ecm.OFFICIAL] = ecm.measured(True, ecm.FeatureKind.FACT, "assumed eligible for the xdoc experiment")
                assumed += 1
    XM = Matrix(xu)
    allq = np.ones(len(items), dtype=bool)
    out: dict[str, Any] = {"label_basis": "xdoc v0.1 draft (unreviewed); pools are constructed, not retrieved",
                           "rows_assumed_eligible": assumed, "arms": {}}
    texts = {r.evidence_id: d["text"] for u in xu for r, d in zip(u.rows, cases[u.id]["evidence_documents"])}
    for name in ("FEG-R-final+CDC", "FEG-LR-final+CDC", "FEG-R+CDC", "FEG-LR+CDC"):
        arm = results[name][0]["arm"]
        s_dev, risk_dev, fitted = score_risk(M, arm, rel, allq)
        th = fit_thresholds(gate, s_dev, risk_dev, allq, arm.far_auto)
        s, risk, _ = score_risk(XM, arm, np.zeros_like(XM.elig), np.zeros(len(xu), bool), fitted)
        conf = Counter()
        per_type = defaultdict(Counter)
        cover, cover_den, sizes = 0, 0, defaultdict(list)
        for a, u in enumerate(xu):
            c = cases[u.id]
            res, sel = decide_unit(u, s[a], risk[a], th, arm, ctx, texts)
            conf[(c["expected_sufficiency"], str(res.decision))] += 1
            per_type[c["case_type"]][str(res.decision)] += 1
            docs_sel = {r.document_id for r in u.rows if r.evidence_id in sel.selected}
            docs_pre = {r.document_id for r in u.rows if r.evidence_id in res.accepted}
            sizes[c["case_type"]].append((len(docs_pre), len(docs_sel)))
            if c["expected_minimal_evidence_sets"]:
                cover_den += 1
                cover += any(set(ms) <= docs_sel for ms in c["expected_minimal_evidence_sets"])
        out["arms"][name] = {"thresholds_all_dev": th, "confusion_expected_vs_decision": {f"{e}->{d}": n for (e, d), n in sorted(conf.items())},
                             "decision_by_type": {k: dict(v) for k, v in sorted(per_type.items())},
                             "minimal_set_preserved_after_cdc": mm.rate(cover, cover_den),
                             "docs_before_after_cdc_by_type": {k: {"before_mean": round(float(np.mean([x for x, _ in v])), 2),
                                                                   "after_mean": round(float(np.mean([y for _, y in v])), 2)} for k, v in sizes.items()}}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--condition-run", type=Path)
    p.add_argument("--xdoc", type=Path, required=True)
    a = p.parse_args(argv)
    evaluate(a.cache, a.gt, a.labels, a.run, a.condition_run, a.xdoc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
