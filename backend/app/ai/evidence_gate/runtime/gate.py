"""ACE-Gate service entry point: one call per request, frozen model, SEV only when P3 selects it.

Flow: QRE-Lite + multi-vector + SV-1 -> ECM rows -> frozen FEG-LR -> CDC -> P3 risk -> SEV v2 (E0, official
Top-k only) when selected -> decision fusion.  SEV is a sufficiency check only; its text never becomes the
answer.  Every SEV failure ends in UNCERTAIN (never SUFFICIENT).  The trace carries IDs, scores and states
only: no question text, document text or prompt.
"""
from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from app.ai.context import RetrievedChunk
from app.ai.evidence_gate import cdc, ecm, feg
from app.ai.evidence_gate.contracts import GateDecision
from app.ai.evidence_gate.sev import integration as integ
from app.ai.evidence_gate.sev.contracts import EvidenceCandidate, SevRequest, SevResult, SevStatus
from app.ai.evidence_gate.sev.verifier import SelectiveEvidenceVerifier

from .features import FeatureBuilder, FeatureError, RequestFeatures
from .frozen import FrozenAceGate

logger = logging.getLogger(__name__)
TRACE_SCHEMA = "ace-gate-trace-0.1"


@dataclass(frozen=True)
class LiteDecision:
    feg: feg.FegResult
    cdc: cdc.CdcResult
    features: dict[str, float]
    s_risk: float
    official: bool
    p3_call: bool
    call_reason: str


@dataclass
class AceGateOutcome:
    decision: str                           # final SUFFICIENT / UNCERTAIN / INSUFFICIENT
    evidence_ids: tuple[str, ...]           # adopted official evidence (empty unless SUFFICIENT)
    feg_decision: str | None
    sev_called: bool
    sev_decision: str | None
    sev_status: str | None
    applicable_conditions: tuple[str, ...]
    source: str                             # feg | sev | no_official_evidence
    trace: dict[str, Any] = field(default_factory=dict)


def runtime_features(rows: Sequence[ecm.EvidenceRow], res: feg.FegResult, t_low: float, t_high: float,
                     n_constraints: int) -> dict[str, float]:
    """The 13 P3 risk inputs (identical to the research ``runtime_features``)."""
    sc = {e: v for e, v in res.scores.items() if v is not None}
    order = sorted(sc, key=lambda e: -sc[e])
    top = sc[order[0]] if order else 0.0
    second = sc[order[1]] if len(order) > 1 else 0.0
    by = {r.evidence_id: r for r in rows}
    r0 = by[order[0]] if order else None
    v = lambda key: (r0.value(key) if r0 is not None else None)
    mv, sv1 = v(ecm.MV) or 0.0, v(ecm.SV1)
    fq, fa = v(ecm.FAQ_QUESTION), v(ecm.FAQ_ANSWER)
    return {"top": top, "margin_high": top - t_high, "margin_low": top - t_low, "gap12": top - second,
            "n_accepted": float(len(res.accepted)), "n_docs_accepted": float(len({by[e].document_id for e in res.accepted})),
            "mv_top": mv, "sv1_top": sv1 if sv1 is not None else mv, "mv_sv1_diff": abs(mv - (sv1 if sv1 is not None else mv)),
            "value_missing_top": 1.0 if v(ecm.VALUE_IN_EVIDENCE) == 0 else 0.0,
            "faq_gap_top": (fq - fa) if fq is not None and fa is not None else 0.0,
            "n_constraints": float(n_constraints), "dense_top": v(ecm.DENSE) or 0.0}


def decide_lite(model: FrozenAceGate, rows: Sequence[ecm.EvidenceRow], texts: Mapping[str, str],
                signatures: Mapping[str, frozenset], similarity: Mapping[tuple[str, str], float], n_constraints: int) -> LiteDecision:
    """Frozen FEG-LR + CDC + P3 call rule on given ECM rows (pure, no I/O)."""
    scores, risks = {}, {}
    for r in rows:
        x = feg.lr_vector(r, model.feg.names)
        scores[r.evidence_id] = model.feg(x) if (x is not None and r.official_eligible) else None
        risks[r.evidence_id] = ["risk"] if r.truncated else []
    res = feg.decide(rows, scores, risks, model.t_low, model.t_high)
    sel = cdc.select_evidence(rows, res, texts=texts, signatures=signatures,
                              similarity={k: v for k, v in similarity.items() if k[0] in res.accepted and k[1] in res.accepted},
                              dedupe=True, near_duplicate=model.near_duplicate)
    f = runtime_features(rows, res, model.t_low, model.t_high, n_constraints)
    rs = model.risk([f[n] for n in model.risk.names])
    off = any(r.official_eligible for r in rows)
    d = res.decision
    if not off:
        call, why = False, "no_official_evidence"
    elif d is GateDecision.UNCERTAIN:
        call, why = True, "uncertain"
    elif d is GateDecision.SUFFICIENT and rs >= model.t_call:
        call, why = True, "sufficient_high_risk"
    else:
        call, why = False, "sufficient_low_risk" if d is GateDecision.SUFFICIENT else "insufficient_skip"
    return LiteDecision(res, sel, f, rs, off, call, why)


class SevGuard:
    """Bounded SEV access: model digest check, concurrency limit, no retry, fail-fast when the server is down."""

    def __init__(self, verifier: SelectiveEvidenceVerifier, *, adapter: Any, expected_digest: str, max_concurrency: int = 1,
                 queue_timeout_seconds: float = 5.0, probe_timeout_seconds: float = 3.0) -> None:
        self.verifier, self.adapter = verifier, adapter
        self.expected_digest = expected_digest
        self._sem = threading.BoundedSemaphore(max(1, max_concurrency))
        self.queue_timeout, self.probe_timeout = queue_timeout_seconds, probe_timeout_seconds
        self._digest_ok: bool | None = None

    def _check_model(self) -> str | None:
        if self._digest_ok is True:
            return None
        if self._digest_ok is False:
            return "sev_model_digest_mismatch"
        info = self.adapter.model_info(timeout_seconds=self.probe_timeout)
        if info.get("available") is None:
            return f"sev_server_unreachable:{info.get('error')}"
        if not info.get("available"):
            return "sev_model_not_served"
        self._digest_ok = info.get("digest") == self.expected_digest
        return None if self._digest_ok else "sev_model_digest_mismatch"

    def verify(self, request: SevRequest) -> tuple[SevResult | None, str | None]:
        """(result, error).  ``result`` None means SEV did not run; the caller holds the question (UNCERTAIN)."""
        if not self._sem.acquire(timeout=self.queue_timeout):
            return None, "sev_busy"
        try:
            problem = self._check_model()
            if problem:
                return None, problem
            res = self.verifier.verify(request)
            return res, (res.error if res.status is not SevStatus.OK else None)
        except Exception as exc:
            logger.exception("ace_gate sev failure")
            return None, f"sev_exception:{type(exc).__name__}"
        finally:
            self._sem.release()


class AceGate:
    def __init__(self, model: FrozenAceGate, features: FeatureBuilder, sev: SevGuard | None) -> None:
        self.model, self.features, self.sev = model, features, sev

    def assess(self, query: str, hits: Sequence[RetrievedChunk], *, mode: str, trace_id: str | None = None,
               allow_sev: bool = True, inspect: dict[str, Any] | None = None) -> AceGateOutcome:
        """Raises :class:`FeatureError` when features cannot be computed (caller applies the error policy).

        ``inspect`` (admin Decision Inspector only) receives the intermediate objects of this same call
        (request features, Lite decision, SEV result).  It never changes the decision.
        """
        t_all = perf_counter()
        trace: dict[str, Any] = {"schema": TRACE_SCHEMA, "trace_id": trace_id or uuid.uuid4().hex, "mode": mode,
                                 **self.model.trace_info(), "retrieval": [{"chunk_id": h.chunk_id, "document_id": str(h.metadata.get("document_id") or ""),
                                                                            "dense": round(float(h.score), 4)} for h in hits]}
        timings: dict[str, float] = {}
        if not hits:
            trace.update({"final": "INSUFFICIENT", "source": "no_official_evidence", "sev": {"called": False, "reason": "no_hits"},
                          "timings_ms": {"total_ms": round((perf_counter() - t_all) * 1000, 2)}})
            return AceGateOutcome("INSUFFICIENT", (), None, False, None, None, (), "no_official_evidence", trace)
        rf: RequestFeatures = self.features.build(query, hits)
        timings.update(rf.timings_ms)
        t0 = perf_counter()
        lite = decide_lite(self.model, rf.rows, rf.texts, rf.signatures, rf.similarity([r.evidence_id for r in rf.rows]), rf.n_query_constraints)
        timings["feg_cdc_risk_ms"] = round((perf_counter() - t0) * 1000, 2)
        by_row = {r.evidence_id: r for r in rf.rows}
        trace["rows"] = [{"chunk_id": e, "mv": _r(by_row[e].value(ecm.MV)), "sv1": _r(by_row[e].value(ecm.SV1)),
                          "dense": _r(by_row[e].value(ecm.DENSE)), "eligible": by_row[e].official_eligible,
                          "feg_score": _r(lite.feg.scores.get(e)), "truncated": by_row[e].truncated} for e in by_row]
        trace["doc_cache"] = rf.cache_stats
        d = str(lite.feg.decision)
        trace["feg"] = {"decision": d, "accepted": list(lite.feg.accepted), "cdc_selected": list(lite.cdc.selected),
                        "cdc_cancelled": lite.cdc.cancelled, "reasons": list(lite.feg.reasons)}
        trace["p3"] = {"s_risk": round(lite.s_risk, 6), "call": lite.p3_call, "reason": lite.call_reason}
        sres, err, sent = None, None, []
        if lite.p3_call and allow_sev and self.sev is not None:
            hit_by = {h.chunk_id: h for h in hits}
            ev = tuple(EvidenceCandidate(r.evidence_id, hit_by[r.evidence_id].text, r.document_id) for r in rf.rows if r.official_eligible)
            sent = [c.evidence_id for c in ev]
            t0 = perf_counter()
            sres, err = self.sev.verify(SevRequest(trace["trace_id"], query, ev, evidence_mode="E0"))
            timings["sev_ms"] = round((perf_counter() - t0) * 1000, 2)
        elif lite.p3_call:
            err = "sev_not_configured" if self.sev is None else "sev_skipped_shadow"
        role = integ._role(d) if lite.p3_call else None
        if lite.p3_call and sres is None:
            # required SEV did not run (offline, busy, digest, not configured): fail-safe hold
            fused = integ.FusionResult("UNCERTAIN", (), "sev", role=str(role) if role else None, notes=(err or "sev_unavailable",))
        else:
            fused = integ.fuse(d, lite.cdc.selected, sres, sent, role=role)
        trace["sev"] = {"called": sres is not None, "required": lite.p3_call, "reason": lite.call_reason,
                        "decision": str(sres.decision) if sres else None, "status": str(sres.status) if sres else None,
                        "error": err, "supported_ids": list(sres.supported_evidence_ids) if sres else [],
                        "latency_ms": sres.latency_ms if sres else None, "attempts": sres.attempts if sres else 0}
        timings["total_ms"] = round((perf_counter() - t_all) * 1000, 2)
        if inspect is not None:
            inspect.update({"features": rf, "lite": lite, "sev_result": sres, "sev_sent": sent})
        trace.update({"final": fused.decision, "source": fused.source, "final_evidence_ids": list(fused.evidence_ids),
                      "fusion_notes": list(fused.notes), "timings_ms": timings})
        return AceGateOutcome(fused.decision, tuple(fused.evidence_ids), d, sres is not None, str(sres.decision) if sres else None,
                              str(sres.status) if sres else (err if lite.p3_call else None), tuple(fused.applicable_conditions),
                              fused.source, trace)


def _r(v: Any) -> Any:
    return round(float(v), 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


__all__ = ["AceGate", "AceGateOutcome", "FeatureError", "LiteDecision", "SevGuard", "decide_lite", "runtime_features"]
