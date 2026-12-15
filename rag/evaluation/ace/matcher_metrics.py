"""Metrics for the Phase 3.0b semantic matcher benchmark (no model imports).

Gate under test: a chunk is eligible when its matcher score >= threshold; eligible chunks keep their
retrieval rank and pass through the unchanged ``build_official_context`` (the same official-document
qualification every Phase 2 gate uses).  Selection metrics reuse ``variant_metrics`` so Adoption / FRR /
FAR keep the Phase 2 numerators and denominators (89 / 87 / 54 on Dev).

Label bases are kept apart:

* ``gt``           human-reviewed GT relevant document ids (headline metrics).
* ``provisional``  Phase 2 Coverage / Counterfactual drafts and Phase 1 failure annotations, not yet
                   reviewed by a person.  Every metric computed from them is tagged provisional.

Chunk classes derived from requirement-level coverage cells (provisional; the conversion rule is
explicit and never turns requirement GT into a question-document label silently):

    sufficient        every required ``must_cover`` requirement SUPPORTED by this chunk alone,
                      and no ``must_not_conflict`` requirement CONFLICT
    topic_only        not sufficient, the INTENT requirement not SUPPORTED, >= 1 ENTITY requirement SUPPORTED
    partial           not sufficient, not topic_only, >= 1 required requirement SUPPORTED
    unsupported       no required requirement SUPPORTED
    entity_mismatch   (flag) an ENTITY cell is CONFLICT or has applicability scope_mismatch, chunk not sufficient
    condition_mismatch(flag) a CONDITION/NUMERIC/CHANNEL/TEMPORAL/ELIGIBILITY/NEGATION cell is CONFLICT or
                      scope_mismatch, chunk not sufficient
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import re
from typing import Any, Callable, Mapping, Sequence

from rag.evaluation.ace_failure_analysis import outcome, variant_metrics

CONDITION_TYPES = ("CONDITION", "NUMERIC", "CHANNEL", "TEMPORAL", "ELIGIBILITY", "NEGATION")
PHASE2_MINIMUM = {"relevant_evidence_adoption": (">", 0.5955), "false_acceptance_rate": ("<=", 0.2963),
                  "false_rejection_rate": ("<=", 0.3908)}


def rate(num: int, den: int) -> dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "numerator": num, "denominator": den}


# ---------------------------------------------------------------- ranking quality


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """Mann-Whitney AUROC with ties counted 0.5."""
    if not pos or not neg:
        return None
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    n_pos, n_neg = len(pos), len(neg)
    return round((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg), 4)


def auprc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """Average precision (step-wise, ties broken pessimistically)."""
    if not pos:
        return None
    rows = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda r: (-r[0], r[1]))
    tp, ap = 0, 0.0
    for k, (_, y) in enumerate(rows, 1):
        if y:
            tp += 1
            ap += tp / k
    return round(ap / len(pos), 4)


def separation(pos: Sequence[float], neg: Sequence[float]) -> dict[str, Any]:
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    return {"auroc": auroc(pos, neg), "auprc": auprc(pos, neg), "positives": len(pos), "negatives": len(neg),
            "mean_pos": mean(pos), "mean_neg": mean(neg), "positive_rate": round(len(pos) / (len(pos) + len(neg)), 4) if pos or neg else None}


# ---------------------------------------------------------------- gate simulation


def prefix_selections(item: Mapping[str, Any], scores: Mapping[str, float | None], build: Callable[[list[Mapping[str, Any]]], list[str]],
                      top_k: int = 5) -> tuple[list[float], list[list[str]]]:
    """Eligible sets for all thresholds of one question.

    Sorting chunks by score, the eligible set for any threshold is a score-prefix; ``build`` maps the
    eligible hits (kept in retrieval order) to selected chunk ids.  Returns the descending score list and
    the selected document ids for prefixes of length 0..n (chunks without a score are never eligible).
    """
    hits = [h for h in item["hits"][:top_k] if scores.get(h["chunk_id"]) is not None]
    order = sorted(range(len(hits)), key=lambda i: -scores[hits[i]["chunk_id"]])
    desc = [scores[hits[i]["chunk_id"]] for i in order]
    sels = []
    for n in range(len(order) + 1):
        chosen = sorted(order[:n])
        sels.append(docs_of(item, build([hits[i] for i in chosen])))
    return desc, sels


def select_at(desc: Sequence[float], sels: Sequence[list[str]], threshold: float) -> list[str]:
    n = sum(1 for s in desc if s >= threshold)
    return sels[n]


def docs_of(item: Mapping[str, Any], chunk_ids: Sequence[str]) -> list[str]:
    doc = {h["chunk_id"]: h["document_id"] for h in item["hits"]}
    return list(dict.fromkeys(doc[c] for c in chunk_ids))


def candidate_thresholds(values: Sequence[float]) -> list[float]:
    xs = sorted(set(values))
    if not xs:
        return [math.inf]
    mids = [(a + b) / 2 for a, b in zip(xs, xs[1:])]
    return [xs[0] - 1e-9, *mids, xs[-1] + 1e-9]


def evidence_prf(items: Sequence[Mapping[str, Any]], selected: Mapping[str, list[str]], top_k: int = 5) -> dict[str, Any]:
    """Document-level evidence P/R/F1 over all questions.

    tp = selected & relevant; fp = selected - relevant (includes every selection on an unanswerable
    question, and unlabeled-but-relevant documents: GT label gap, see Phase 1); fn = (relevant & Top-5) - selected.
    Recall is therefore gate recall given retrieval, identical denominators for every matcher.
    """
    tp = fp = fn = 0
    for i in items:
        rel, sel = set(i["relevant"]), set(selected[i["id"]])
        top = {h["document_id"] for h in i["hits"][:top_k]}
        tp += len(sel & rel)
        fp += len(sel - rel)
        fn += len((rel & top) - sel)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return {"precision": None if p is None else round(p, 4), "recall": None if r is None else round(r, 4),
            "f1": None if f is None else round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def no_answer_metrics(items: Sequence[Mapping[str, Any]], selected: Mapping[str, list[str]]) -> dict[str, Any]:
    """Question-level abstention: predicted no-answer = nothing selected; positive class = unanswerable GT."""
    pred = [i for i in items if not selected[i["id"]]]
    una = [i for i in items if not i["relevant"]]
    tp = sum(1 for i in pred if not i["relevant"])
    return {"precision": rate(tp, len(pred)), "recall": rate(tp, len(una))}


def selection_summary(items: Sequence[Mapping[str, Any]], selected: Mapping[str, list[str]]) -> dict[str, Any]:
    m = variant_metrics(items, selected)
    o = m["outcomes"]
    d = m["denominators"]
    return {
        "adoption": rate(o["clean"] + o["accepted_with_unlabeled"], d["answerable"]),
        "frr": rate(o["false_rejection"], d["retrieved"]),
        "far": rate(o["false_acceptance"], d["unanswerable"]),
        "evidence": evidence_prf(items, selected),
        "no_answer": no_answer_metrics(items, selected),
        "outcomes": o,
        "phase2_minimum": phase2_minimum({"relevant_evidence_adoption": m["relevant_evidence_adoption"],
                                          "false_acceptance_rate": m["false_acceptance_rate"],
                                          "false_rejection_rate": m["false_rejection_rate"]}),
        "variant_metrics": m,
    }


def phase2_minimum(values: Mapping[str, float | None]) -> dict[str, bool | None]:
    ops = {">": lambda a, b: a > b, "<=": lambda a, b: a <= b}
    return {k: (None if values.get(k) is None else ops[op](values[k], t)) for k, (op, t) in PHASE2_MINIMUM.items()}


# ---------------------------------------------------------------- threshold selection


OBJECTIVE = ("1) among thresholds with FAR <= 0.2963 and FRR <= 0.3908 on the tuning questions, maximise Adoption "
             "(ties: lower FAR, then the middle candidate); 2) if none is feasible, maximise Adoption - FAR")


def _counts(items, selected) -> tuple[float, float, float]:
    ans = [i for i in items if i["relevant"]]
    una = [i for i in items if not i["relevant"]]
    ret = [i for i in ans if set(i["relevant"]) & {h["document_id"] for h in i["hits"][:5]}]
    hit = lambda i: bool(set(selected[i["id"]]) & set(i["relevant"]))  # noqa: E731
    adoption = sum(hit(i) for i in ans) / len(ans) if ans else 0.0
    frr = sum(not hit(i) for i in ret) / len(ret) if ret else 0.0
    far = sum(bool(selected[i["id"]]) for i in una) / len(una) if una else 0.0
    return adoption, frr, far


def choose_threshold(items: Sequence[Mapping[str, Any]], prefix: Mapping[str, tuple[list[float], list[list[str]]]]) -> dict[str, Any]:
    cands = candidate_thresholds([s for i in items for s in prefix[i["id"]][0]])
    rows = []
    for t in cands:
        sel = {i["id"]: select_at(*prefix[i["id"]], t) for i in items}
        a, frr, far = _counts(items, sel)
        rows.append((t, a, frr, far))
    feasible = [r for r in rows if r[3] <= 0.2963 and r[2] <= 0.3908]
    if feasible:
        best_a = max(r[1] for r in feasible)
        tied = [r for r in feasible if r[1] == best_a]
        best_far = min(r[3] for r in tied)
        tied = [r for r in tied if r[3] == best_far]
        pick, rule = tied[len(tied) // 2], "feasible_max_adoption"
    else:
        best = max(r[1] - r[3] for r in rows)
        tied = [r for r in rows if r[1] - r[3] == best]
        pick, rule = tied[len(tied) // 2], "infeasible_max_adoption_minus_far"
    return {"threshold": pick[0], "rule": rule, "train_adoption": round(pick[1], 4), "train_frr": round(pick[2], 4),
            "train_far": round(pick[3], 4), "candidates": len(cands), "feasible_candidates": len(feasible)}


def sweep(items, prefix, points: int = 41) -> list[dict[str, Any]]:
    vals = sorted(s for i in items for s in prefix[i["id"]][0])
    if not vals:
        return []
    qs = sorted({vals[min(len(vals) - 1, int(k * (len(vals) - 1) / (points - 1)))] for k in range(points)})
    out = []
    for t in qs:
        sel = {i["id"]: select_at(*prefix[i["id"]], t) for i in items}
        a, frr, far = _counts(items, sel)
        out.append({"threshold": round(t, 5), "adoption": round(a, 4), "frr": round(frr, 4), "far": round(far, 4)})
    return out


def stratum(item: Mapping[str, Any]) -> str:
    if not item["relevant"]:
        return "unanswerable"
    top = {h["document_id"] for h in item["hits"][:5]}
    return "retrieved" if set(item["relevant"]) & top else "retrieval_miss"


def folds(items: Sequence[Mapping[str, Any]], k: int, seed: int) -> dict[str, int]:
    """Question-grouped stratified folds (one question = one group; deterministic hash order)."""
    by = defaultdict(list)
    for i in items:
        by[stratum(i)].append(i["id"])
    out = {}
    for s, ids in sorted(by.items()):
        ids = sorted(ids, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
        for n, q in enumerate(ids):
            out[q] = n % k
    return out


def cross_validate(items, prefix, *, k: int = 5, repeats: int = 10) -> dict[str, Any]:
    runs = []
    for seed in range(repeats):
        fold_of = folds(items, k, seed)
        oof, thresholds = {}, []
        for f in range(k):
            train = [i for i in items if fold_of[i["id"]] != f]
            test = [i for i in items if fold_of[i["id"]] == f]
            ch = choose_threshold(train, prefix)
            thresholds.append({"fold": f, **{x: ch[x] for x in ("threshold", "rule", "train_adoption", "train_frr", "train_far")}})
            for i in test:
                oof[i["id"]] = select_at(*prefix[i["id"]], ch["threshold"])
        summ = selection_summary(items, oof)
        runs.append({"seed": seed, "fold_of": fold_of, "thresholds": thresholds, "selected": oof,
                     "adoption": summ["adoption"], "frr": summ["frr"], "far": summ["far"],
                     "evidence_f1": summ["evidence"]["f1"]})
    agg = {}
    for key in ("adoption", "frr", "far"):
        vals = [r[key]["value"] for r in runs]
        agg[key] = {"mean": round(sum(vals) / len(vals), 4), "min": min(vals), "max": max(vals)}
    f1 = [r["evidence_f1"] for r in runs if r["evidence_f1"] is not None]
    agg["evidence_f1"] = {"mean": round(sum(f1) / len(f1), 4) if f1 else None}
    return {"k": k, "repeats": repeats, "objective": OBJECTIVE, "aggregate": agg, "runs": runs}


# ---------------------------------------------------------------- provisional chunk classes


def chunk_classes(cells: Sequence[Mapping[str, Any]], reqs: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[tuple[str, str], dict[str, Any]]:
    req_of = {(q, r["requirement_id"]): r for q, rs in reqs.items() for r in rs}
    by = defaultdict(list)
    for c in cells:
        by[(c["query_id"], c["chunk_id"])].append(c)
    out = {}
    for key, cs in by.items():
        status = {}
        for c in cs:
            r = req_of.get((c["query_id"], c["requirement_id"]))
            if r:
                status[c["requirement_id"]] = (r, c)
        must = [(r, c) for r, c in status.values() if r["required"] and r["applicability"] == "must_cover"]
        conflict = [(r, c) for r, c in status.values() if r["applicability"] == "must_not_conflict"]
        sup = lambda rc: rc[1]["coverage_status"] == "SUPPORTED"  # noqa: E731
        bad = lambda rc: rc[1]["coverage_status"] == "CONFLICT" or rc[1].get("applicability") == "scope_mismatch"  # noqa: E731
        sufficient = bool(must) and all(sup(x) for x in must) and not any(x[1]["coverage_status"] == "CONFLICT" for x in conflict)
        intent_ok = any(sup(x) for x in must if x[0]["requirement_type"] == "INTENT")
        entity_ok = any(sup(x) for x in must if x[0]["requirement_type"] == "ENTITY")
        if sufficient:
            cls = "sufficient"
        elif not intent_ok and entity_ok:
            cls = "topic_only"
        elif any(sup(x) for x in must):
            cls = "partial"
        else:
            cls = "unsupported"
        out[key] = {"class": cls,
                    "entity_mismatch": (not sufficient) and any(bad(x) for x in status.values() if x[0]["requirement_type"] == "ENTITY"),
                    "condition_mismatch": (not sufficient) and any(bad(x) for x in status.values() if x[0]["requirement_type"] in CONDITION_TYPES),
                    "spans": [c["evidence_span"] for _, c in status.values() if c["coverage_status"] == "SUPPORTED" and c.get("evidence_span")]}
    return out


def provisional_chunk_metrics(classes: Mapping[tuple[str, str], Mapping[str, Any]], scores: Mapping[tuple[str, str], float | None],
                              threshold: float | None) -> dict[str, Any]:
    keyed = {k: v for k, v in classes.items() if scores.get(k) is not None}
    s = lambda k: scores[k]  # noqa: E731
    pos = [s(k) for k, v in keyed.items() if v["class"] == "sufficient"]
    neg = [s(k) for k, v in keyed.items() if v["class"] != "sufficient"]
    out: dict[str, Any] = {"label_basis": "provisional (Phase 2 coverage drafts, unreviewed)",
                           "sufficient_vs_rest": separation(pos, neg),
                           "class_counts": dict(Counter(v["class"] for v in keyed.values()))}
    if threshold is not None:
        acc = lambda pred: [k for k, v in keyed.items() if pred(v)]  # noqa: E731
        def rej(pred):
            ks = acc(pred)
            return rate(sum(s(k) < threshold for k in ks), len(ks))
        out["at_threshold"] = {
            "sufficient_acceptance": rate(sum(s(k) >= threshold for k in acc(lambda v: v["class"] == "sufficient")),
                                          len(acc(lambda v: v["class"] == "sufficient"))),
            "partial_rejection": rej(lambda v: v["class"] == "partial"),
            "topic_only_rejection": rej(lambda v: v["class"] == "topic_only"),
            "unsupported_rejection": rej(lambda v: v["class"] == "unsupported"),
            "entity_mismatch_rejection": rej(lambda v: v["entity_mismatch"]),
            "condition_mismatch_rejection": rej(lambda v: v["condition_mismatch"]),
        }
    return out


# ---------------------------------------------------------------- spans (MRC)


def char_f1(pred: str, gold: str) -> float:
    """Character-bag F1 after whitespace removal (Korean-friendly; no morphological analysis)."""
    p, g = Counter(pred.replace(" ", "")), Counter(gold.replace(" ", ""))
    common = sum((p & g).values())
    if not common:
        return 0.0
    pr, rc = common / sum(p.values()), common / sum(g.values())
    return 2 * pr * rc / (pr + rc)


def span_agreement(pred: str | None, golds: Sequence[str]) -> dict[str, Any] | None:
    if not golds or pred is None:
        return None
    norm = lambda x: re.sub(r"\s+", "", x)  # noqa: E731
    return {"exact": any(norm(pred) == norm(g) for g in golds),
            "contained": any(norm(pred) and norm(pred) in norm(g) for g in golds),
            "char_f1": round(max(char_f1(pred, g) for g in golds), 4)}


# ---------------------------------------------------------------- paired comparison


def paired_bootstrap(items: Sequence[Mapping[str, Any]], a: Mapping[str, Mapping[str, float | None]],
                     b: Mapping[str, Mapping[str, float | None]], *, n: int = 2000, seed: int = 0, top_k: int = 5) -> dict[str, Any]:
    """Question-resampled bootstrap of the chunk-level GT AUROC difference (b - a).

    All Top-5 chunks of a resampled question move together (question = group).
    """
    import random

    def chunks(qs):
        pos_a, neg_a, pos_b, neg_b = [], [], [], []
        for i in qs:
            for h in i["hits"][:top_k]:
                sa, sb = a[i["id"]].get(h["chunk_id"]), b[i["id"]].get(h["chunk_id"])
                if sa is None or sb is None:
                    continue
                (pos_a if h["document_id"] in i["relevant"] else neg_a).append(sa)
                (pos_b if h["document_id"] in i["relevant"] else neg_b).append(sb)
        return auroc(pos_a, neg_a), auroc(pos_b, neg_b)

    base_a, base_b = chunks(items)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [items[rng.randrange(len(items))] for _ in items]
        x, y = chunks(sample)
        if x is not None and y is not None:
            diffs.append(y - x)
    diffs.sort()
    lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
    return {"auroc_a": base_a, "auroc_b": base_b, "diff_b_minus_a": round(base_b - base_a, 4),
            "ci95": [round(lo, 4), round(hi, 4)], "share_b_better": round(sum(d > 0 for d in diffs) / len(diffs), 4),
            "resamples": len(diffs), "group": "question"}


def conditional_separation(items: Sequence[Mapping[str, Any]], gate: Mapping[str, Mapping[str, float | None]], gate_t: float,
                           other: Mapping[str, Mapping[str, float | None]], top_k: int = 5) -> dict[str, Any]:
    """Does ``other`` still separate GT-relevant from irrelevant chunks among chunks ``gate`` accepts?"""
    pos, neg = [], []
    for i in items:
        for h in i["hits"][:top_k]:
            g, o = gate[i["id"]].get(h["chunk_id"]), other[i["id"]].get(h["chunk_id"])
            if g is None or o is None or g < gate_t:
                continue
            (pos if h["document_id"] in i["relevant"] else neg).append(o)
    return separation(pos, neg)
