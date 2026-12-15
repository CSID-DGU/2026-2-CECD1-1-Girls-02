"""SEV evaluation metrics (evidence-judgement only; answer-generation accuracy is not measured here).

Selection rule for gate metrics: documents of the validated ``supported_evidence_ids`` when the SEV
decision is SUFFICIENT, nothing otherwise.  UNCERTAIN therefore counts as "no evidence adopted" in the
primary numbers and is also reported on its own.  Adoption / FRR / FAR reuse the Phase 3.0b
``selection_summary`` (same denominators: 89 / 87 / 54 on Dev).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from rag.evaluation.ace import matcher_metrics as mm

DECISIONS = ("SUFFICIENT", "UNCERTAIN", "INSUFFICIENT")


def _pct(xs: Sequence[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def selected_documents(result: Mapping[str, Any], evidence_doc: Mapping[str, str]) -> list[str]:
    if result["decision"] != "SUFFICIENT":
        return []
    return list(dict.fromkeys(evidence_doc[e] for e in result["supported_evidence_ids"] if e in evidence_doc))


def response_quality(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(results)
    called = [r for r in results if r["status"] != "TRANSPORT_ERROR"]
    val = [r["validation"] for r in called if r.get("validation")]
    with_quotes = [v for v in val if v["quotes_verified"] is not None]
    lat = [r["latency_ms"] for r in called if r.get("latency_ms") is not None]
    pt = [r["prompt_tokens"] for r in called if r.get("prompt_tokens") is not None]
    ct = [r["completion_tokens"] for r in called if r.get("completion_tokens") is not None]
    return {
        "requests": n,
        "decisions": dict(Counter(r["decision"] for r in results)),
        "decision_share": {d: mm.rate(sum(r["decision"] == d for r in results), n) for d in DECISIONS},
        "model_decisions": dict(Counter(r.get("model_decision") for r in called)),
        "status": dict(Counter(r["status"] for r in results)),
        "transport_failure_rate": mm.rate(n - len(called), n),
        "errors": dict(Counter(r["error"] for r in results if r.get("error"))),
        "json_valid_rate": mm.rate(sum(v["json_parsed"] and v["required_fields_present"] and v["enums_valid"] for v in val), len(called)),
        "quote_verified_rate (responses with quotes)": mm.rate(sum(bool(v["quotes_verified"]) for v in with_quotes), len(with_quotes)),
        "downgraded_sufficient": sum(r["status"] == "DOWNGRADED" for r in results),
        "failures": dict(Counter(f for v in val for f in v["failures"])),
        "answer_mode": dict(Counter(r["answer_mode"] for r in results)),
        "reason_codes": dict(Counter(c for r in results for c in r.get("reason_codes", []))),
        "latency_ms": {"mean": round(sum(lat) / len(lat), 1) if lat else None, "p50": round(median(lat), 1) if lat else None,
                       "p95": _pct(lat, 0.95), "max": max(lat) if lat else None, "n": len(lat)},
        "tokens": {"prompt_mean": round(sum(pt) / len(pt), 1) if pt else None, "completion_mean": round(sum(ct) / len(ct), 1) if ct else None,
                   "prompt_total": sum(pt), "completion_total": sum(ct)},
        "note": "quote verification proves the quoted text exists in the evidence, not that it is sufficient",
    }


def dev_metrics(items: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                evidence_doc: Mapping[str, Mapping[str, str]], subsets: Mapping[str, set[str]] | None = None) -> dict[str, Any]:
    """``results`` and ``evidence_doc`` keyed by question id; items must all have a result."""
    missing = [i["id"] for i in items if i["id"] not in results]
    if missing:
        raise ValueError(f"{len(missing)} questions have no SEV result")
    sel = {i["id"]: selected_documents(results[i["id"]], evidence_doc[i["id"]]) for i in items}
    summ = mm.selection_summary(items, sel)
    ans = [i for i in items if i["relevant"]]
    retrieved = [i for i in ans if set(i["relevant"]) & {h["document_id"] for h in i["hits"][:5]}]
    una = [i for i in items if not i["relevant"]]
    out = {
        "adoption": summ["adoption"], "frr": summ["frr"], "far": summ["far"], "evidence_prf": summ["evidence"],
        "outcomes": summ["outcomes"],
        "uncertain": {"answerable_retrieved": mm.rate(sum(results[i["id"]]["decision"] == "UNCERTAIN" for i in retrieved), len(retrieved)),
                      "unanswerable": mm.rate(sum(results[i["id"]]["decision"] == "UNCERTAIN" for i in una), len(una))},
        "normal_evidence_false_rejection": mm.rate(sum(not set(sel[i["id"]]) & set(i["relevant"]) for i in retrieved), len(retrieved)),
        "wrong_evidence_adoption": {
            "unanswerable_with_evidence": mm.rate(sum(bool(sel[i["id"]]) for i in una), len(una)),
            "answerable_with_unlabeled_document": mm.rate(sum(bool(set(sel[i["id"]]) - set(i["relevant"])) for i in ans), len(ans)),
            "note": "unlabeled documents include relevant-but-unlabeled ones (GT label gap); a lower bound on precision"},
        "response_quality": response_quality([results[i["id"]] for i in items]),
        "uncertain_as_accept_sensitivity": _uncertain_accept(items, results, evidence_doc),
    }
    if subsets:
        out["subsets"] = {name: _subset(items, ids, sel) for name, ids in subsets.items()}
    return out


def _uncertain_accept(items, results, evidence_doc) -> dict[str, Any]:
    """Sensitivity only: UNCERTAIN with model-cited known evidence counted as adoption."""
    sel = {}
    for i in items:
        r = results[i["id"]]
        if r["decision"] == "UNCERTAIN":
            ids = [q["evidence_id"] for q in r.get("evidence", []) if q.get("id_known")]
            sel[i["id"]] = list(dict.fromkeys(evidence_doc[i["id"]][e] for e in ids if e in evidence_doc[i["id"]]))
        else:
            sel[i["id"]] = selected_documents(r, evidence_doc[i["id"]])
    s = mm.selection_summary(items, sel)
    return {"adoption": s["adoption"], "frr": s["frr"], "far": s["far"]}


def _subset(items, ids, sel) -> dict[str, Any]:
    sub = [i for i in items if i["id"] in ids]
    ans = [i for i in sub if i["relevant"]]
    una = [i for i in sub if not i["relevant"]]
    return {"questions": len(sub),
            "adopted_relevant": mm.rate(sum(bool(set(sel[i["id"]]) & set(i["relevant"])) for i in ans), len(ans)),
            "rejected_unanswerable": mm.rate(sum(not sel[i["id"]] for i in una), len(una))}


def counterfactual_metrics(rows: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
                           groups: Mapping[str, Mapping[str, str]] | None = None) -> dict[str, Any]:
    """Single-chunk counterfactuals (provisional, unreviewed labels).  Rejection = decision != SUFFICIENT."""
    done = [r for r in rows if r["cf_id"] in results]
    by_type: dict[str, Any] = {}
    for t in sorted({r["variant_type"] for r in done}):
        sub = [r for r in done if r["variant_type"] == t]
        exp_t = [r for r in sub if r["expected_sufficient"]]
        exp_f = [r for r in sub if not r["expected_sufficient"]]
        by_type[t] = {"n": len(sub),
                      "accuracy": mm.rate(sum((results[r["cf_id"]]["decision"] == "SUFFICIENT") == r["expected_sufficient"] for r in sub), len(sub)),
                      "expected_sufficient_accepted": mm.rate(sum(results[r["cf_id"]]["decision"] == "SUFFICIENT" for r in exp_t), len(exp_t)),
                      "expected_insufficient_rejected": mm.rate(sum(results[r["cf_id"]]["decision"] != "SUFFICIENT" for r in exp_f), len(exp_f)),
                      "decisions": dict(Counter(results[r["cf_id"]]["decision"] for r in sub))}
    out: dict[str, Any] = {"label_basis": "Phase 2 counterfactual drafts (unreviewed); synthetic single chunk", "by_type": by_type,
                           "response_quality": response_quality([results[r["cf_id"]] for r in done])}
    if groups:
        cc = [r for r in done if r["variant_type"] == "condition_change"]
        grp, kind = groups.get("group", {}), groups.get("kind", {})
        out["condition_change_by_group (provisional analyst grouping)"] = {
            g: _cc(results, [r for r in cc if grp.get(r["query_id"]) == g]) for g in ("A", "B", "C", "D")}
        out["condition_change_by_kind"] = {k: _cc(results, [r for r in cc if kind.get(r["query_id"]) == k]) for k in ("replace", "add", "remove")}
        add = [r for r in cc if kind.get(r["query_id"]) == "add"]
        out["document_only_restriction (add cases)"] = {
            "n": len(add),
            "flagged_DOCUMENT_ONLY_RESTRICTION": sum("DOCUMENT_ONLY_RESTRICTION" in results[r["cf_id"]].get("reason_codes", []) for r in add),
            "answer_mode_CONDITIONAL": sum(results[r["cf_id"]]["answer_mode"] == "CONDITIONAL" for r in add),
            "not_SUFFICIENT_DIRECT": sum(not (results[r["cf_id"]]["decision"] == "SUFFICIENT" and results[r["cf_id"]]["answer_mode"] == "DIRECT") for r in add),
            "with_applicable_conditions": sum(bool(results[r["cf_id"]].get("applicable_conditions")) for r in add),
            "rule": "detected = not answered as an unconditional SUFFICIENT/DIRECT (restriction flagged, conditional, or rejected)"}
    return out


def _cc(results, rows) -> dict[str, Any]:
    return {"n": len(rows), "rejected": sum(results[r["cf_id"]]["decision"] != "SUFFICIENT" for r in rows),
            "decisions": dict(Counter(results[r["cf_id"]]["decision"] for r in rows)),
            "answer_mode": dict(Counter(results[r["cf_id"]]["answer_mode"] for r in rows))}
