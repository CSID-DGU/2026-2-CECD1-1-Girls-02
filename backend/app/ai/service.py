"""Persist one AI inquiry-processing result as a short database transaction."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.orm import Session

from app.ai.context import ContextBuildResult
from app.ai.handoff import requires_individual_order_handoff
from app.ai.models import DraftResult, EvidenceKind
from app.ai.privacy import redact_pii
from app.ai.runtime import get_rag_agent_runtime
from app.core.errors import AppError, ErrorCode
from app.db.models import (
    AiGenerationLog,
    AiGenerationSource,
    AnswerDraft,
    GenerationPurpose,
    Inquiry,
    InquiryStatus,
)

SOURCE_EXCERPT_LENGTH = 200


class AgentGraph(Protocol):
    def invoke(self, input: Mapping[str, object]) -> Mapping[str, object]: ...


@dataclass(frozen=True)
class InquiryAiCommand:
    """Backend-derived routing information for one stored inquiry."""

    inquiry_id: int
    has_individual_order_context: bool = False
    is_sensitive: bool = False
    is_safety_related: bool = False
    is_urgent: bool = False


class InquiryAiService:
    """Invoke the RAG Agent without holding a DB transaction during AI work."""

    def __init__(self, session: Session, graph: AgentGraph) -> None:
        self._session = session
        self._graph = graph

    @classmethod
    def from_runtime(cls, session: Session) -> InquiryAiService:
        return cls(session, get_rag_agent_runtime().graph)

    def generate_draft(self, command: InquiryAiCommand) -> DraftResult:
        inquiry_text = self._load_inquiry_text(command.inquiry_id)
        has_individual_order_context = (
            command.has_individual_order_context
            or requires_individual_order_handoff(inquiry_text)
        )

        # Chroma and Ollama may take seconds.  Do not hold a DB transaction here.
        state = self._graph.invoke(
            {
                "inquiry_text": inquiry_text,
                # Only an agent-reviewed inquiry draft may use the VOC fallback.
                "request_purpose": GenerationPurpose.INQUIRY_DRAFT.value,
                "has_individual_order_context": has_individual_order_context,
                "is_sensitive": command.is_sensitive,
                "is_safety_related": command.is_safety_related,
                "is_urgent": command.is_urgent,
            }
        )
        result = state.get("result")
        if not isinstance(result, DraftResult):
            raise TypeError("RAG Agent completed without a DraftResult")

        self._persist_result(command.inquiry_id, result, state)
        return result

    def _load_inquiry_text(self, inquiry_id: int) -> str:
        with self._session.begin():
            inquiry = self._session.get(Inquiry, inquiry_id)
            if inquiry is None:
                raise AppError(ErrorCode.NOT_FOUND, "문의를 찾을 수 없습니다.")
            if inquiry.status is not InquiryStatus.DRAFT_GENERATING:
                raise AppError(ErrorCode.CONFLICT, "이미 AI 처리되었거나 처리할 수 없는 문의입니다.")

            # Deliberately exclude customer_name from AI input, and mask direct identifiers.
            return redact_pii(
                f"제목: {inquiry.title}\n내용: {inquiry.content}"
            )           

    def _persist_result(
        self,
        inquiry_id: int,
        result: DraftResult,
        state: Mapping[str, object],
    ) -> None:
        with self._session.begin():
            # Re-check under a row lock: a concurrent request must not overwrite a result.
            inquiry = self._session.get(Inquiry, inquiry_id, with_for_update=True)
            if inquiry is None:
                raise AppError(ErrorCode.NOT_FOUND, "문의를 찾을 수 없습니다.")
            if inquiry.status is not InquiryStatus.DRAFT_GENERATING:
                raise AppError(ErrorCode.CONFLICT, "이미 AI 처리된 문의입니다.")

            draft = AnswerDraft(
                inquiry_id=inquiry.id,
                action=result.action,
                ai_draft_text=result.draft_text,
                escalation_reason=result.escalation_reason,
            )
            generation = AiGenerationLog(
                purpose=GenerationPurpose.INQUIRY_DRAFT,
                inquiry_id=inquiry.id,
                model=result.event.model,
                prompt_version=result.event.prompt_version,
                status=result.event.status,
                action=result.action,
                latency_ms=result.event.latency_ms,
                retrieval_latency_ms=_timing(state, "retrieval_latency_ms"),
                context_latency_ms=_timing(state, "context_latency_ms"),
                orchestration_latency_ms=_timing(state, "orchestration_latency_ms"),
            )
            generation.sources = self._sources_from(result, state)

            inquiry.status = InquiryStatus.PENDING_REVIEW
            self._session.add_all((draft, generation))

    @staticmethod
    def _sources_from(result: DraftResult, state: Mapping[str, object]) -> list[AiGenerationSource]:
        cited = set(result.cited_source_ids)
        # 관리자 검토 화면에 근거 제목·본문을 보여주기 위해 그래프가 실제로 쓴 근거에서 상세를 채운다.
        context = state.get("context")
        details = (
            {evidence.source_id: evidence for evidence in context.official_evidence}
            if isinstance(context, ContextBuildResult)
            else {}
        )
        # Retrieval scores for official and VOC sources; VOC case text is never copied.
        scores = _source_scores(state)
        sources: list[AiGenerationSource] = []
        seen: set[tuple[str, EvidenceKind]] = set()
        for source_id, kind in (
            *((source_id, EvidenceKind.OFFICIAL) for source_id in result.event.official_source_ids),
            *((source_id, EvidenceKind.VOC_REFERENCE) for source_id in result.event.voc_reference_ids),
        ):
            key = (source_id, kind)
            if key in seen:
                continue
            seen.add(key)
            evidence = details.get(source_id)
            sources.append(
                AiGenerationSource(
                    source_id=source_id,
                    document_id=source_id,
                    title=evidence.title if evidence else None,
                    excerpt=evidence.excerpt[:SOURCE_EXCERPT_LENGTH] if evidence else None,
                    score=scores.get((source_id, kind)),
                    kind=kind,
                    cited=source_id in cited,
                )
            )
        return sources


def _source_scores(state: Mapping[str, object]) -> dict[tuple[str, EvidenceKind], float]:
    """Best retrieval score per source from the agent trace (no retrieved text)."""
    trace = state.get("retrieval_trace")
    if not isinstance(trace, Mapping):
        return {}
    scores: dict[tuple[str, EvidenceKind], float] = {}
    for section, kind in (("official", EvidenceKind.OFFICIAL), ("voc_fallback", EvidenceKind.VOC_REFERENCE)):
        block = trace.get(section)
        for hit in block.get("hits", []) if isinstance(block, Mapping) else []:
            key = (str(hit.get("document_id")), kind)
            score = hit.get("score")
            if isinstance(score, (int, float)) and score > scores.get(key, -1.0):
                scores[key] = float(score)
    return scores


def _timing(state: Mapping[str, object], key: str) -> int | None:
    value = state.get(key)
    return value if isinstance(value, int) and value >= 0 else None
