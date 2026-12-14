"""LangGraph orchestration for the safe RAG answer-draft agent.

Flow (Official-first Conditional Fallback)::

    classify ─┬─ rule/safety handoff ───────────────────────────────► handoff
              └─ retrieve (official) ─┬─ official evidence ─────────► generate
                                      ├─ insufficient + agent draft ► voc_fallback ─┬─ references ► generate_reference
                                      │                                             └─ none ───────► handoff
                                      └─ otherwise (chatbot, outage) ────────────────────────────────► handoff

VOC is searched only after the official gate found no usable evidence, only for
an agent-reviewed inquiry draft, and never for the customer chatbot.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from time import perf_counter
from typing import Any, Protocol, TypedDict

from app.ai.answerability import assess_answerability
from app.ai.clarification import clarification_for
from app.ai.context import ContextBuildResult, RetrievedChunk, build_official_context
from app.ai.guardrails import evaluate_input_guardrail
from app.ai.handoff import requires_franchise_handoff
from app.ai.models import DraftRequest, DraftResult, Evidence
from app.ai.orchestrator import DraftOrchestrator
from app.ai.retrieval_adapter import OfficialRetrievalUnavailable
from app.ai.voc_fallback import (
    FallbackReason,
    VocFallbackSettings,
    VocReferenceUnavailable,
    assess_voc_references,
    build_voc_references,
    is_safety_risk,
)

logger = logging.getLogger(__name__)

# Same value as GenerationPurpose.INQUIRY_DRAFT; kept as a string so the agent
# does not depend on the database layer.
AGENT_DRAFT_PURPOSE = "INQUIRY_DRAFT"


class OfficialKnowledgeSearch(Protocol):
    """Adapter implemented by the retrieval owner; only official hits are requested."""

    def search_official(self, query: str, *, top_k: int) -> Iterable[RetrievedChunk]: ...


class VocCaseSearch(Protocol):
    """Agent-only historical case search used as a conditional fallback."""

    def search_voc(self, query: str, *, top_k: int) -> Iterable[RetrievedChunk]: ...


class AgentState(TypedDict, total=False):
    inquiry_text: str
    request_purpose: str
    clarification_count: int
    intent: str
    missing_slots: list[str]
    clarification_question: str
    pipeline_started_at: float
    has_individual_order_context: bool
    is_sensitive: bool
    is_safety_related: bool
    is_urgent: bool
    retrieval_failed: bool
    answerability_reason: str | None
    retrieval_latency_ms: int
    context_latency_ms: int
    orchestration_latency_ms: int
    context: ContextBuildResult
    official_hits: list[dict[str, Any]]
    voc_references: list[Evidence]
    voc_fallback: dict[str, Any]
    voc_retrieval_latency_ms: int
    retrieval_trace: dict[str, Any]
    result: DraftResult


def _needs_rule_handoff(state: AgentState) -> bool:
    return bool(
        state.get("has_individual_order_context")
        or state.get("is_sensitive")
        or state.get("is_safety_related")
        or state.get("is_urgent")
        or requires_franchise_handoff(state["inquiry_text"])
    )


def _request_from_state(
    state: AgentState, context: ContextBuildResult | None = None, voc_references: list[Evidence] | None = None
) -> DraftRequest:
    return DraftRequest(
        inquiry_text=state["inquiry_text"],
        official_evidence=context.official_evidence if context else [],
        voc_references=voc_references or [],
        has_individual_order_context=state.get("has_individual_order_context", False),
        is_sensitive=state.get("is_sensitive", False),
        is_safety_related=state.get("is_safety_related", False),
        is_urgent=state.get("is_urgent", False),
        retrieval_failed=state.get("retrieval_failed", False),
    )


def _hit_trace(hit: RetrievedChunk) -> dict[str, Any]:
    """IDs and scores only; retrieved text never enters the trace."""
    return {
        "chunk_id": hit.chunk_id,
        "document_id": str(hit.metadata.get("document_id") or hit.metadata.get("source_id") or ""),
        "score": round(float(hit.score), 4),
    }


def _not_executed_reason(state: AgentState) -> FallbackReason:
    if "context" not in state:
        return FallbackReason.RULE_HANDOFF
    if state.get("retrieval_failed"):
        return FallbackReason.OFFICIAL_RETRIEVAL_FAILED
    if state["context"].official_evidence:
        return FallbackReason.OFFICIAL_SUFFICIENT
    return FallbackReason.NOT_AGENT_DRAFT


def _finish(state: AgentState, result: DraftResult) -> dict[str, object]:
    latency = round((perf_counter() - state["pipeline_started_at"]) * 1000)
    if not isinstance(result, DraftResult):
        # Diagnostic orchestrators (e.g. the routing demo CLI) stop before drafting.
        return {"result": result, "orchestration_latency_ms": latency}
    context = state.get("context")
    voc_fallback = state.get("voc_fallback") or {
        "executed": False, "reason": _not_executed_reason(state).value, "hits": [], "latency_ms": None,
    }
    trace = {
        "request_purpose": state.get("request_purpose"),
        "official": {
            "searched": "context" in state,
            "failed": bool(state.get("retrieval_failed")),
            "hits": state.get("official_hits", []),
            "selected_chunk_ids": list(context.selected_chunk_ids) if context else [],
            "sufficient": bool(context and context.official_evidence),
            "reason": state.get("answerability_reason"),
            "latency_ms": state.get("retrieval_latency_ms"),
        },
        "voc_fallback": voc_fallback,
        "context": {
            "official_source_ids": list(result.event.official_source_ids),
            "voc_source_ids": list(result.event.voc_reference_ids),
        },
        "decision": {
            "action": result.action.value,
            "status": result.event.status.value,
            "prompt_version": result.event.prompt_version,
            "cited_source_ids": list(result.cited_source_ids),
        },
    }
    logger.info("rag_agent_trace %s", json.dumps(trace, ensure_ascii=False, sort_keys=True))
    return {
        "result": result,
        "retrieval_trace": trace,
        "orchestration_latency_ms": latency,
    }


def build_rag_agent_graph(
    *,
    search: OfficialKnowledgeSearch,
    orchestrator: DraftOrchestrator,
    top_k: int = 5,
    voc_search: VocCaseSearch | None = None,
    voc_settings: VocFallbackSettings | None = None,
):
    """Build a compiled LangGraph agent without letting the LLM choose safety routes.

    ``langgraph`` is intentionally imported here, so the normal FastAPI test
    suite can run without agent extras installed.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:  # pragma: no cover - dependency boundary
        raise RuntimeError("Install the agent extras to use the LangGraph orchestrator") from error

    fallback_settings = voc_settings or VocFallbackSettings()

    def classify(_: AgentState) -> dict[str, object]:
        return {"pipeline_started_at": perf_counter()}

    def route_after_classify(state: AgentState) -> str:
        guardrail = evaluate_input_guardrail(state["inquiry_text"])
        return "handoff" if guardrail.should_handoff or _needs_rule_handoff(state) else "retrieve"

    def retrieve(state: AgentState) -> dict[str, object]:
        retrieval_started = perf_counter()
        try:
            hits = search.search_official(state["inquiry_text"], top_k=top_k)
        except OfficialRetrievalUnavailable:
            # A retrieval outage must never fall through to a model-generated answer.
            return {
                "context": build_official_context([]),
                "retrieval_failed": True,
                "retrieval_latency_ms": round((perf_counter() - retrieval_started) * 1000),
            }

        hits = tuple(hits)
        context_started = perf_counter()
        assessment = assess_answerability(state["inquiry_text"], hits)
        context = build_official_context(assessment.eligible_hits, max_chunks=top_k)
        return {
            "context": context,
            "official_hits": [_hit_trace(hit) for hit in hits],
            "answerability_reason": assessment.reason,
            "retrieval_latency_ms": round((context_started - retrieval_started) * 1000),
            "context_latency_ms": round((perf_counter() - context_started) * 1000),
        }

    def route_after_retrieve(state: AgentState) -> str:
        if state["context"].official_evidence:
            return "generate"
        if not state.get("retrieval_failed") and state.get("request_purpose") == AGENT_DRAFT_PURPOSE:
            return "voc_fallback"
        if not state.get("retrieval_failed") and clarification_for(
            state["inquiry_text"], clarification_count=state.get("clarification_count", 0)
        ):
            return "clarify"
        return "handoff"

    def clarify(state: AgentState) -> dict[str, object]:
        request = clarification_for(state["inquiry_text"], clarification_count=state.get("clarification_count", 0))
        if request is None:  # Defensive: routing and state must agree.
            return {}
        logger.info(
            "rag_agent_clarification intent=%s missing_slots=%s",
            request.intent,
            list(request.missing_slots),
        )
        return {
            "intent": request.intent,
            "missing_slots": list(request.missing_slots),
            "clarification_question": request.question,
        }

    def voc_fallback(state: AgentState) -> dict[str, object]:
        if is_safety_risk(state["inquiry_text"]):
            return {"voc_fallback": {"executed": False, "reason": FallbackReason.SAFETY_PRECHECK.value, "hits": [], "latency_ms": None}}
        if voc_search is None:
            return {"voc_fallback": {"executed": False, "reason": FallbackReason.NOT_CONFIGURED.value, "hits": [], "latency_ms": None}}
        started = perf_counter()
        try:
            hits = tuple(voc_search.search_voc(state["inquiry_text"], top_k=top_k))
        except VocReferenceUnavailable as error:
            latency = round((perf_counter() - started) * 1000)
            return {
                "voc_fallback": {"executed": True, "reason": error.reason.value, "hits": [], "latency_ms": latency},
                "voc_retrieval_latency_ms": latency,
            }
        latency = round((perf_counter() - started) * 1000)
        assessment = assess_voc_references(state["inquiry_text"], hits, fallback_settings)
        rejected = dict(assessment.rejected)
        references = build_voc_references(assessment.eligible_hits)
        return {
            "voc_references": references,
            "voc_retrieval_latency_ms": latency,
            "voc_fallback": {
                "executed": True,
                "reason": (FallbackReason.REFERENCES_FOUND if references else FallbackReason.NO_RELEVANT_CASE).value,
                "hits": [
                    {**_hit_trace(hit), "eligible": hit.chunk_id not in rejected, "reject_reason": rejected.get(hit.chunk_id)}
                    for hit in hits
                ],
                "latency_ms": latency,
                "min_score": fallback_settings.min_score,
            },
        }

    def route_after_voc(state: AgentState) -> str:
        return "generate_reference" if state.get("voc_references") else "handoff"

    def generate(state: AgentState) -> dict[str, object]:
        return _finish(state, orchestrator.create_draft(_request_from_state(state, state["context"])))

    def generate_reference(state: AgentState) -> dict[str, object]:
        request = _request_from_state(state, state["context"], state["voc_references"])
        return _finish(state, orchestrator.create_reference_draft(request))

    def handoff(state: AgentState) -> dict[str, object]:
        return _finish(state, orchestrator.create_draft(_request_from_state(state)))

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("clarify", clarify)
    graph.add_node("voc_fallback", voc_fallback)
    graph.add_node("generate", generate)
    graph.add_node("generate_reference", generate_reference)
    graph.add_node("handoff", handoff)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route_after_classify, {"retrieve": "retrieve", "handoff": "handoff"})
    graph.add_conditional_edges(
        "retrieve", route_after_retrieve,
        {"generate": "generate", "voc_fallback": "voc_fallback", "clarify": "clarify", "handoff": "handoff"},
    )
    graph.add_conditional_edges(
        "voc_fallback", route_after_voc, {"generate_reference": "generate_reference", "handoff": "handoff"}
    )
    graph.add_edge("generate", END)
    graph.add_edge("generate_reference", END)
    graph.add_edge("clarify", END)
    graph.add_edge("handoff", END)
    return graph.compile()
