"""Admin ACE-Gate Decision Inspector: one question, one official search, A2 and the frozen ACE-Gate side by side.

Read-only by construction: it calls the service's existing search, A2 (``assess_answerability``), the frozen
gate (``AceGate.assess``) and the orchestrator's existing escalation rules.  It never generates an answer,
never searches VOC, never writes to the database and never changes ``ace_gate_mode`` of the service.
The route it reports is the *expected* route under the existing policies, not a performed action.
The response carries IDs, scores, states and short PII-redacted official excerpts; no VOC text, no SEV prompt
and no free-form SEV reasoning.
"""
from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from app.ai.agent import AGENT_DRAFT_PURPOSE, route_after_official_retrieval
from app.ai.answerability import assess_answerability
from app.ai.clarification import clarification_for
from app.ai.context import RetrievedChunk, build_official_context
from app.ai.evidence_gate import ecm
from app.ai.evidence_gate.contracts import ConstraintType
from app.ai.guardrails import evaluate_input_guardrail
from app.ai.handoff import requires_franchise_handoff
from app.ai.models import DraftRequest
from app.ai.privacy import redact_pii
from app.ai.retrieval_adapter import OfficialRetrievalUnavailable
from app.ai.voc_fallback import is_safety_risk

from .features import FeatureError
from .frozen import ALGORITHM, FrozenModelError
from .service import AceGateRuntime

logger = logging.getLogger(__name__)

REQUEST_TYPES = ("CUSTOMER_CHAT", "AGENT_DRAFT")
MAX_QUESTION_CHARS = 1000          # same limit as the customer chat API
EXCERPT_CHARS = 160
QUOTE_CHARS = 200
TEXT_ITEM_CHARS = 200

# How each ECM feature is used by the frozen algorithm (display only; mirrors feg.lr_vector / runtime_features).
FEATURE_ROLES = {
    ecm.MV: "FEG_INPUT",
    ecm.SV1: "FEG_INPUT",
    ecm.OFFICIAL: "ELIGIBILITY",
    ecm.DENSE: "P3_RISK_INPUT",
    ecm.FAQ_QUESTION: "P3_RISK_INPUT",
    ecm.FAQ_ANSWER: "P3_RISK_INPUT",
    ecm.VALUE_IN_EVIDENCE: "P3_RISK_INPUT",
    ecm.FAQ_STRUCTURE: "OBSERVATION",
    ecm.QUERY_VALUES: "OBSERVATION",
    ecm.CONSTRAINT_RELATION: "OBSERVATION",
    ecm.QUERY_NEGATION: "OBSERVATION",
    ecm.EVIDENCE_CONSTRAINTS: "OBSERVATION",
}

# Initialisation / feature failure reasons -> UI error kinds.
_ERROR_KINDS = (
    ("idf", "IDF_MISSING"),
    ("not_configured", "FROZEN_NOT_INSTALLED"),
    ("package", "FROZEN_NOT_INSTALLED"),
    ("not_found", "FROZEN_NOT_INSTALLED"),
    ("schema", "SCHEMA_MISMATCH"),
    ("mismatch", "SCHEMA_MISMATCH"),
    ("revision", "SCHEMA_MISMATCH"),
    ("sha", "SCHEMA_MISMATCH"),
    ("feature_computation", "FEATURE_FAILURE"),
)


class AnalysisBusy(RuntimeError):
    """Another analysis is running (server-side limit: one at a time)."""


def classify_gate_error(reason: str | None) -> str:
    text = (reason or "").lower()
    for needle, kind in _ERROR_KINDS:
        if needle in text:
            return kind
    return "GATE_FAILURE"


def classify_sev_error(error: str | None) -> str | None:
    if not error:
        return None
    text = error.lower()
    if "unreachable" in text or "not_served" in text or "connection" in text:
        return "SEV_SERVER_OFFLINE"
    if "timeout" in text:
        return "SEV_TIMEOUT"
    if "digest" in text:
        return "SEV_MODEL_MISMATCH"
    if "busy" in text:
        return "SEV_BUSY"
    if "quote" in text:
        return "SEV_QUOTE_VERIFICATION_FAILED"
    if "json" in text or "enum" in text or "schema" in text or "field" in text or "invalid" in text:
        return "SEV_INVALID_OUTPUT"
    return "SEV_FAILURE"


def _num(v: Any, digits: int = 6) -> float | None:
    return round(float(v), digits) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _short(text: str | None, limit: int) -> str | None:
    if not text:
        return None
    text = redact_pii(" ".join(str(text).split()))
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _stage(key: str, status: str, ms: float | None = None, note: str | None = None) -> dict[str, Any]:
    return {"key": key, "status": status, "ms": _num(ms, 2), "note": note}


@dataclass
class AceGateInspector:
    search: Any
    orchestrator: Any
    gate_runtime: AceGateRuntime
    top_k: int = 5
    voc_fallback_enabled: bool = True

    def __post_init__(self) -> None:
        self._slot = threading.BoundedSemaphore(1)

    # ------------------------------------------------------------------ entry point
    def analyze(self, question: str, request_type: str) -> dict[str, Any]:
        if not self._slot.acquire(blocking=False):
            raise AnalysisBusy()
        try:
            return self._analyze(question, request_type)
        finally:
            self._slot.release()

    def _analyze(self, question: str, request_type: str) -> dict[str, Any]:
        t_all = perf_counter()
        analysis_id = uuid.uuid4().hex
        errors: list[dict[str, str]] = []
        stages: list[dict[str, Any]] = []
        timings: dict[str, float | None] = {}

        # 1. existing guardrail and rule handoffs (same order as the agent's classify step)
        t0 = perf_counter()
        guard = evaluate_input_guardrail(question)
        franchise = requires_franchise_handoff(question)
        timings["guardrail_ms"] = _num((perf_counter() - t0) * 1000, 2)
        blocked = guard.should_handoff or franchise
        guardrail = {"blocked": blocked, "reason_code": guard.reason_code or ("INDIVIDUAL_FRANCHISE" if franchise else None),
                     "reason": guard.reason or ("개별 창업 상담은 담당자 검토가 필요합니다." if franchise else None)}
        stages.append(_stage("guardrail", "BLOCKED" if blocked else "DONE", timings["guardrail_ms"]))
        base = {"analysis_id": analysis_id, "algorithm_version": ALGORITHM, "request_type": request_type, "guardrail": guardrail}
        later = ("retrieval", "qre", "mv_sv1", "ecm", "feg", "p3", "sev", "fusion", "cdc")
        if blocked:
            stages += [_stage(k, "BLOCKED") for k in later]
            route = {"code": "GUARDRAIL_BLOCKED", "system": "BOTH", "reason": guardrail["reason"]}
            return self._result(base, None, None, None, [], stages, route, route, timings, errors, t_all)

        # 2. one official search; A2 and ACE-Gate judge exactly these hits
        t0 = perf_counter()
        try:
            hits: tuple[RetrievedChunk, ...] = tuple(self.search.search_official(question, top_k=self.top_k))
        except OfficialRetrievalUnavailable:
            timings["retrieval_ms"] = _num((perf_counter() - t0) * 1000, 2)
            errors.append({"kind": "RETRIEVAL_FAILURE", "detail": "official_search_unavailable"})
            stages.append(_stage("retrieval", "ERROR", timings["retrieval_ms"]))
            stages += [_stage(k, "NOT_RUN") for k in later[1:]]
            route = {"code": "RETRIEVAL_FAILURE", "system": "BOTH", "reason": "공식 지식 검색을 사용할 수 없습니다."}
            return self._result(base, {"status": "ERROR", "hit_count": 0}, None, None, [], stages, route, route, timings, errors, t_all)
        timings["retrieval_ms"] = _num((perf_counter() - t0) * 1000, 2)
        stages.append(_stage("retrieval", "DONE", timings["retrieval_ms"], f"{len(hits)} hits"))
        retrieval = {"status": "OK", "hit_count": len(hits), "top_k": self.top_k}

        # 3. A2 (existing code path)
        t0 = perf_counter()
        a2_assessment = assess_answerability(question, hits)
        a2_context = build_official_context(a2_assessment.eligible_hits, max_chunks=self.top_k)
        timings["a2_ms"] = _num((perf_counter() - t0) * 1000, 2)
        a2 = self._a2_view(a2_assessment, a2_context, hits, timings["a2_ms"])

        # 4. frozen ACE-Gate on the same hits (SEV only when P3 selects it)
        ace, cap = self._run_gate(question, hits, errors)
        stages += self._gate_stages(ace, cap, hits)

        # 5. expected routes (existing policies; nothing is generated)
        a2_route = self._expected_route(question, request_type, [h for h in hits if h.chunk_id in a2_context.selected_chunk_ids])
        if ace["effective"] == "ACE_GATE":
            chosen = [h for h in hits if h.chunk_id in set(ace["final_evidence_ids"])]
            ace_route = self._expected_route(question, request_type, chosen)
        else:
            ace_route = {**a2_route, "code": "A2_FALLBACK", "fallback_route": a2_route["code"],
                         "reason": "ACE-Gate를 실행하지 못해 기존 A2 판정으로 대체됩니다."}
        evidence = self._evidence_rows(hits, a2_assessment, a2_context, cap, ace)
        return self._result(base, retrieval, a2, ace, evidence, stages, a2_route, ace_route, timings, errors, t_all, cap)

    # ------------------------------------------------------------------ pieces
    def _a2_view(self, assessment, context, hits: Sequence[RetrievedChunk], ms: float | None) -> dict[str, Any]:
        inferred = list(assessment.inferred_categories)
        allowed = {c.upper() for c in inferred} | {"GENERAL"}
        category_rejected, keyword_rejected = [], []
        for h in hits:
            if h.chunk_id not in assessment.rejected_chunk_ids:
                continue
            cat = h.metadata.get("category")
            ok_cat = not inferred or (isinstance(cat, str) and cat.strip().upper() in allowed)
            (keyword_rejected if ok_cat else category_rejected).append(h.chunk_id)
        selected = list(context.selected_chunk_ids)
        return {"decision": "ADOPT" if context.official_evidence else "REJECT", "inferred_categories": inferred,
                "category_check": "NOT_RUN" if not hits else "PASS" if len(category_rejected) < len(hits) else "FAIL",
                "keyword_check": "PASS" if assessment.eligible_hits else ("NOT_RUN" if not hits or len(category_rejected) == len(hits) else "FAIL"),
                "category_rejected_ids": category_rejected, "keyword_rejected_ids": keyword_rejected,
                "reason": assessment.reason, "adopted_ids": selected, "adopted_count": len(selected), "latency_ms": ms}

    def _run_gate(self, question: str, hits: Sequence[RetrievedChunk], errors: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
        cap: dict[str, Any] = {}
        t0 = perf_counter()
        try:
            gate = self.gate_runtime.gate()
            cap["model"] = gate.model
            out = gate.assess(question, hits, mode="INSPECT", inspect=cap)
        except (FrozenModelError, FeatureError) as exc:
            reason = getattr(exc, "reason", None) or str(exc)
            kind = classify_gate_error(reason)
            errors.append({"kind": kind, "detail": reason})
            return {"effective": "A2_FALLBACK", "error": reason, "error_kind": kind, "final_evidence_ids": [],
                    "latency_ms": _num((perf_counter() - t0) * 1000, 2)}, cap
        trace = out.trace
        if out.sev_called or (trace.get("sev") or {}).get("required"):
            kind = classify_sev_error((trace.get("sev") or {}).get("error"))
            if kind:
                errors.append({"kind": kind, "detail": str((trace.get("sev") or {}).get("error"))})
        cap["trace"] = trace
        return {"effective": "ACE_GATE", "error": None, "trace_id": trace.get("trace_id"), "feg_decision": out.feg_decision,
                "final": out.decision, "source": out.source, "final_evidence_ids": list(out.evidence_ids),
                "sev_called": out.sev_called, "sev_decision": out.sev_decision, "sev_status": out.sev_status,
                "latency_ms": _num((perf_counter() - t0) * 1000, 2), "timings_ms": trace.get("timings_ms", {})}, cap

    def _gate_stages(self, ace: dict[str, Any], cap: dict[str, Any], hits: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
        if ace["effective"] != "ACE_GATE":
            failed_at = "mv_sv1" if ace.get("error_kind") == "FEATURE_FAILURE" else "qre"
            out, seen = [], False
            for k in ("qre", "mv_sv1", "ecm", "feg", "p3", "sev", "fusion", "cdc"):
                seen = seen or k == failed_at
                out.append(_stage(k, "ERROR" if k == failed_at else "NOT_RUN" if seen else "DONE"))
            return out
        t = ace.get("timings_ms") or {}
        if not hits:
            return [_stage(k, "SKIPPED", note="no_hits") for k in ("qre", "mv_sv1", "ecm", "feg", "p3", "sev", "fusion", "cdc")]
        trace = cap.get("trace") or {}
        sev = trace.get("sev") or {}
        if sev.get("called"):
            sev_stage = _stage("sev", "ERROR" if sev.get("status") != "OK" else "DONE", t.get("sev_ms"), sev.get("status"))
        elif sev.get("required"):
            sev_stage = _stage("sev", "ERROR", t.get("sev_ms"), sev.get("error"))
        else:
            sev_stage = _stage("sev", "SKIPPED", note=(trace.get("p3") or {}).get("reason"))
        return [_stage("qre", "DONE", t.get("qre_ms")),
                _stage("mv_sv1", "DONE", (t.get("query_encode_ms") or 0) + (t.get("features_ms") or 0)),
                _stage("ecm", "DONE", None, "measured with mv_sv1"),
                _stage("feg", "DONE", t.get("feg_cdc_risk_ms"), "FEG + CDC + P3 risk share this timing"),
                _stage("p3", "DONE"), sev_stage, _stage("fusion", "DONE"), _stage("cdc", "DONE")]

    def _expected_route(self, question: str, request_type: str, chosen: Sequence[RetrievedChunk]) -> dict[str, Any]:
        context = build_official_context(chosen, max_chunks=self.top_k)
        # The Agent's own post-retrieval routing (shared pure function), for a first chat turn (no prior clarification).
        node = route_after_official_retrieval({
            "inquiry_text": question, "context": context, "retrieval_failed": False, "clarification_count": 0,
            "request_purpose": AGENT_DRAFT_PURPOSE if request_type == "AGENT_DRAFT" else None,
        })
        if node == "generate":
            rule = self.orchestrator._required_escalation_reason(DraftRequest(question, official_evidence=context.official_evidence))
            if rule:
                return {"code": "HANDOFF_EXPECTED", "reason": rule, "by": "orchestrator_rule"}
            return {"code": "OFFICIAL_ANSWER_POSSIBLE", "reason": None, "evidence_count": len(context.official_evidence)}
        if node == "voc_fallback" and self.voc_fallback_enabled and not is_safety_risk(question):
            return {"code": "VOC_FALLBACK_REVIEW", "reason": "공식 근거가 없어 관리자 초안은 기존 VOC 참고 경로 대상입니다 (VOC 검색은 실행하지 않음)."}
        if node == "clarify":
            request = clarification_for(question, clarification_count=0)
            return {"code": "CLARIFY_EXPECTED", "by": "agent_clarify_policy",
                    "intent": request.intent if request else None,
                    "missing_slots": list(request.missing_slots) if request else [],
                    "reason": "공식 근거가 부족하여 첫 대화에서는 추가 정보 요청(1회)이 예상됩니다. 추가 정보 요청 메시지는 생성하지 않았으며, "
                              "추가 정보 요청 후에도 근거가 부족하면 상담원 연결로 이어집니다."}
        return {"code": "HANDOFF_EXPECTED", "reason": "공식 근거가 부족하여 담당자 검토가 필요합니다.", "by": "insufficient_evidence"}

    def _evidence_rows(self, hits, a2_assessment, a2_context, cap: dict[str, Any], ace: dict[str, Any]) -> list[dict[str, Any]]:
        trace = cap.get("trace") or {}
        rows = {r["chunk_id"]: r for r in trace.get("rows") or []}
        feg_t = trace.get("feg") or {}
        sev_ids = set((trace.get("sev") or {}).get("supported_ids") or [])
        final = set(ace.get("final_evidence_ids") or [])
        a2_sel = set(a2_context.selected_chunk_ids)
        out = []
        for rank, h in enumerate(hits, start=1):
            r = rows.get(h.chunk_id, {})
            md = h.metadata or {}
            out.append({"rank": rank, "chunk_id": h.chunk_id, "document_id": str(md.get("document_id") or md.get("source_id") or ""),
                        "title": _short(md.get("title") if isinstance(md.get("title"), str) else None, 120),
                        "category": md.get("category") if isinstance(md.get("category"), str) else None,
                        "retrieval_score": _num(h.score, 4), "dense": r.get("dense"), "mv": r.get("mv"), "sv1": r.get("sv1"),
                        "feg_score": r.get("feg_score"), "official_eligible": r.get("eligible"),
                        "a2_adopted": h.chunk_id in a2_sel,
                        "a2_reject": None if h.chunk_id in a2_sel else ("rejected" if h.chunk_id in a2_assessment.rejected_chunk_ids else "not_selected"),
                        "feg_accepted": h.chunk_id in set(feg_t.get("accepted") or []) if trace else None,
                        "cdc_selected": h.chunk_id in set(feg_t.get("cdc_selected") or []) if trace else None,
                        "sev_supported": h.chunk_id in sev_ids if (trace.get("sev") or {}).get("called") else None,
                        "final_adopted": h.chunk_id in final if ace.get("effective") == "ACE_GATE" else None,
                        "excerpt": _short(h.text, EXCERPT_CHARS)})
        return out

    # ------------------------------------------------------------------ detail sections
    def _detail(self, cap: dict[str, Any], ace: dict[str, Any] | None) -> dict[str, Any]:
        model = cap.get("model")
        trace = cap.get("trace") or {}
        rf, lite, sres = cap.get("features"), cap.get("lite"), cap.get("sev_result")
        out: dict[str, Any] = {"frozen": None, "qre": None, "ecm": None, "feg": None, "selector": None, "sev": None, "fusion": None, "cdc": None}
        if model is not None:
            out["frozen"] = {"version": model.version, "config_sha256": model.config_sha256[:16], "t_low": model.t_low, "t_high": model.t_high,
                             "t_call": model.t_call, "boundary_rule": "INSUFFICIENT < t_low <= UNCERTAIN < t_high <= SUFFICIENT (score >= threshold)",
                             "feg_features": list(model.feg.names), "risk_features": list(model.risk.names),
                             "sev_model": model.sev_model, "prompt_version": model.prompt_version, "policy": "P3@0.2", "evidence_mode": "E0"}
        if rf is not None and rf.query_analysis is not None:
            qa = rf.query_analysis
            types = [str(c.constraint_type) for c in qa.explicit_constraints]
            out["qre"] = {"normalized_changed": qa.normalized_query != qa.original_query, "constraint_count": len(types),
                          "numeric": [self._constraint(c) for c in qa.explicit_constraints if c.constraint_type in (ConstraintType.AMOUNT, ConstraintType.QUANTITY, ConstraintType.RATIO)],
                          "date_or_duration": [self._constraint(c) for c in qa.explicit_constraints if c.constraint_type in (ConstraintType.DATE, ConstraintType.DURATION)],
                          "comparison": [self._constraint(c) for c in qa.explicit_constraints if c.constraint_type is ConstraintType.COMPARISON],
                          "negation": ConstraintType.NEGATION.value in types, "warnings": list(qa.warnings), "version": qa.version}
        if rf is not None:
            out["ecm"] = {"rows": [{"chunk_id": r.evidence_id, "features": [
                {"name": k, "role": FEATURE_ROLES.get(k, "OBSERVATION"), "status": str(f.status),
                 "value": _num(f.value) if not isinstance(f.value, bool) else f.value} if not isinstance(f.value, (list, tuple, dict))
                else {"name": k, "role": FEATURE_ROLES.get(k, "OBSERVATION"), "status": str(f.status), "value": f"{len(f.value)} items"}
                for k, f in r.features.items()]} for r in rf.rows]}
        if lite is not None:
            scores = {k: _num(v) for k, v in lite.feg.scores.items()}
            out["feg"] = {"decision": str(lite.feg.decision), "top_score": _num(lite.feg.top_score), "scores": scores,
                          "accepted": list(lite.feg.accepted), "supporting": list(lite.feg.supporting), "reasons": list(lite.feg.reasons)}
            out["selector"] = {"feg_decision": str(lite.feg.decision), "s_risk": _num(lite.s_risk), "t_call": model.t_call if model else None,
                               "selected": lite.p3_call, "reason": lite.call_reason,
                               "risk_inputs": {k: _num(v) for k, v in lite.features.items()},
                               "sev_called": bool((trace.get("sev") or {}).get("called"))}
            out["cdc"] = {"input_ids": list(lite.feg.accepted), "selected_ids": list(lite.cdc.selected),
                          "removed": [{"chunk_id": a, "reason": b} for a, b in lite.cdc.removed], "cancelled": lite.cdc.cancelled}
        sev_t = trace.get("sev")
        if sev_t is not None:
            out["sev"] = {"called": bool(sev_t.get("called")), "required": bool(sev_t.get("required")), "call_reason": sev_t.get("reason"),
                          "model": model.sev_model if model else None, "prompt_version": model.prompt_version if model else None,
                          "status": sev_t.get("status"), "decision": sev_t.get("decision"), "error": sev_t.get("error"),
                          "error_kind": classify_sev_error(sev_t.get("error")), "supported_ids": list(sev_t.get("supported_ids") or []),
                          "sent_ids": list(cap.get("sev_sent") or []), "latency_ms": sev_t.get("latency_ms"), "attempts": sev_t.get("attempts")}
            if sres is not None:
                v = sres.validation
                out["sev"].update({
                    "reason_codes": list(sres.reason_codes), "answer_mode": str(sres.answer_mode),
                    "quotes": [{"evidence_id": q.evidence_id, "id_known": q.id_known, "verified": q.quote_found, "match": q.match,
                                "quote": _short(q.quote, QUOTE_CHARS) if q.quote_found else None} for q in sres.evidence],
                    "applicable_conditions": [_short(c, TEXT_ITEM_CHARS) for c in sres.applicable_conditions],
                    "missing_information": [_short(c, TEXT_ITEM_CHARS) for c in sres.missing_information],
                    "validation": None if v is None else {"json_parsed": v.json_parsed, "enums_valid": v.enums_valid, "evidence_ids_valid": v.evidence_ids_valid,
                                                          "quotes_verified": v.quotes_verified, "failures": list(v.failures)},
                    "prompt_tokens": sres.prompt_tokens, "completion_tokens": sres.completion_tokens})
        if ace is not None and ace.get("effective") == "ACE_GATE":
            feg_d, final = ace.get("feg_decision"), ace.get("final")
            order = {"INSUFFICIENT": 0, "UNCERTAIN": 1, "SUFFICIENT": 2}
            changed = feg_d is not None and feg_d != final
            out["fusion"] = {"feg_decision": feg_d, "sev_decision": ace.get("sev_decision") if ace.get("sev_called") else "SKIP",
                             "final": final, "source": ace.get("source"), "changed": changed,
                             "direction": None if not changed else ("UP" if order.get(final, 0) > order.get(feg_d, 0) else "DOWN"),
                             "notes": list(trace.get("fusion_notes") or []), "initial_candidates": len(trace.get("retrieval") or []),
                             "feg_accepted_count": len((trace.get("feg") or {}).get("accepted") or []),
                             "final_evidence_ids": list(ace.get("final_evidence_ids") or []),
                             "final_count": len(ace.get("final_evidence_ids") or [])}
        return out

    @staticmethod
    def _constraint(c) -> dict[str, Any]:
        v = c.normalized_value
        return {"type": str(c.constraint_type), "value": str(v) if v is not None else None, "unit": c.unit, "operator": c.operator}

    def _result(self, base, retrieval, a2, ace, evidence, stages, a2_route, ace_route, timings, errors, t_all, cap=None) -> dict[str, Any]:
        detail = self._detail(cap or {}, ace)
        timings["total_ms"] = _num((perf_counter() - t_all) * 1000, 2)
        if ace is not None:
            timings["ace_gate_ms"] = ace.get("latency_ms")
        if a2 is not None:
            timings["a2_ms"] = a2.get("latency_ms")
        diff = None
        if a2 is not None and ace is not None and ace.get("effective") == "ACE_GATE":
            a2_ok, ace_ok = a2["decision"] == "ADOPT", ace.get("final") == "SUFFICIENT"
            stage = None
            if a2_ok != ace_ok:
                fusion = detail.get("fusion") or {}
                stage = "SEV" if fusion.get("changed") else "FEG"
            diff = {"same_adoption": a2_ok == ace_ok, "same_evidence": set(a2["adopted_ids"]) == set(ace["final_evidence_ids"]),
                    "decided_at": stage, "note": "정답(GT)이 없는 실시간 질문이므로 판정 차이만 표시합니다."}
        logger.info("ace_gate_inspector analysis_id=%s request_type=%s ace=%s a2=%s total_ms=%s", base["analysis_id"], base["request_type"],
                    (ace or {}).get("final") or (ace or {}).get("effective"), (a2 or {}).get("decision"), timings["total_ms"])
        return {**base, "frozen_config_version": (detail.get("frozen") or {}).get("version"), "retrieval": retrieval,
                "a2_result": a2, "ace_gate_result": ace, "comparison": diff, "evidence": evidence, "pipeline": stages,
                **detail, "expected_route": {"a2": a2_route, "ace_gate": ace_route,
                                             "note": "기존 Agent 라우팅 정책(첫 대화 기준)에 따른 예상 경로이며 답변 생성·추가 정보 요청·VOC 초안·상담원 연결은 실행하지 않았습니다."},
                "timings": timings, "errors": errors}
