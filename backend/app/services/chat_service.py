"""고객 챗봇: 질문 → 기존 RAG Agent 그래프 실행 → 답변 또는 1:1 문의 안내.

AI 쪽 코드는 바꾸지 않고, 이미 있는 그래프(build_rag_agent_graph)의 최종 상태에서
결과(result)와 사용한 근거(context)를 꺼내 쓴다.
"""
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.ai.answerability import infer_query_categories
from app.ai.clarification import extract_safe_collected_information
from app.ai.context import ContextBuildResult
from app.ai.guardrails import evaluate_input_guardrail
from app.ai.handoff_ticket import HandoffTicketPayload, build_handoff_ticket
from app.ai.models import DraftAction, DraftResult, EvidenceKind, GenerationStatus
from app.core.errors import AppError, ErrorCode
from app.db.models import (
    AiGenerationLog,
    AiGenerationSource,
    ChatConversation,
    ChatDecision,
    ChatMessage,
    ChatRole,
    GenerationPurpose,
)

logger = logging.getLogger(__name__)

HANDOFF_ANSWER = "정확한 확인이 필요한 문의예요. 1:1 문의를 남겨 주시면 담당자가 확인한 뒤 답변드릴게요."
QUALITY_COMPLAINT_HANDOFF_ANSWER = (
    "이용에 불편을 드려 죄송합니다. 음식 품질 관련 내용은 주문 및 매장 확인이 필요합니다. "
    "1:1 문의를 남겨 주시면 담당자가 확인 후 안내드리겠습니다."
)
INQUIRY_URL = "/inquiries/new"
EXCERPT_LENGTH = 200


class ChatAgent(Protocol):
    """build_rag_agent_graph()가 만든 LangGraph 그래프와 같은 모양."""

    def invoke(self, input: Mapping[str, object]) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class ChatEvidence:
    document_id: str
    chunk_id: str
    title: str
    excerpt: str
    cited: bool


@dataclass(frozen=True)
class ChatReply:
    conversation: ChatConversation
    answered: bool
    clarifying: bool
    answer: str
    sources: list[ChatEvidence]  # 고객에게 보여줄 근거 (실제로 인용한 것만)
    handoff_reason: str | None
    handoff_ticket: HandoffTicketPayload | None
    handoff_message_id: int | None
    request_id: str


# ---------- 대화 ----------

def find_conversation(db: Session, *, conversation_id: int | None, session_key: str) -> ChatConversation | None:
    """ID와 세션 키가 모두 맞는 대화만 돌려준다."""
    if conversation_id is None:
        return None
    conversation = db.get(ChatConversation, conversation_id)
    if conversation is None or conversation.session_key != session_key:
        return None
    return conversation


def _start_or_continue(
    db: Session, *, brand_id: int, session_key: str, conversation_id: int | None, continuing: bool
) -> ChatConversation:
    if not continuing:
        conversation = ChatConversation(brand_id=brand_id, session_key=session_key)
        db.add(conversation)
        db.flush()
        return conversation
    conversation = find_conversation(db, conversation_id=conversation_id, session_key=session_key)
    if conversation is None or conversation.brand_id != brand_id:
        raise AppError(ErrorCode.INVALID_INPUT, "잘못된 conversationId입니다.")
    return conversation


# ---------- 결과 해석 ----------

def _evidence_of(state: Mapping[str, Any], result: DraftResult) -> list[ChatEvidence]:
    context = state.get("context")
    if not isinstance(context, ContextBuildResult):
        return []
    cited = set(result.cited_source_ids)
    return [
        ChatEvidence(
            document_id=evidence.source_id,
            chunk_id=chunk_id,
            title=evidence.title,
            excerpt=evidence.excerpt[:EXCERPT_LENGTH],
            cited=evidence.source_id in cited,
        )
        for evidence, chunk_id in zip(context.official_evidence, context.selected_chunk_ids)
    ]


def handoff_reason_code(question: str, result: DraftResult, evidence: list[ChatEvidence]) -> str:
    """명세 예시(INSUFFICIENT_EVIDENCE, SAFETY_ISSUE)와 같은 형태의 이관 사유 코드."""
    guardrail = evaluate_input_guardrail(question)
    if guardrail.should_handoff and guardrail.reason_code:
        return guardrail.reason_code  # PROMPT_INJECTION, ACCOUNT_VERIFICATION, INDIVIDUAL_ORDER, ...
    if result.event.status is GenerationStatus.INVALID_MODEL_OUTPUT:
        return "AI_OUTPUT_REJECTED"
    if result.event.status is GenerationStatus.RULE_ESCALATED and evidence:
        return "SAFETY_ISSUE"  # 근거는 있었지만 안전·긴급 규칙으로 이관
    return "INSUFFICIENT_EVIDENCE"


def handoff_answer(reason: str) -> str:
    """Use a reviewed customer message for handoffs that do not need an LLM."""
    if reason == "QUALITY_COMPLAINT":
        return QUALITY_COMPLAINT_HANDOFF_ANSWER
    return HANDOFF_ANSWER


def with_previous_question(db: Session, conversation: ChatConversation, message: str) -> str:
    """'그럼 예약도 돼요?'처럼 주제가 빠진 후속 질문에 직전 질문을 붙여 검색·답변에 쓴다.

    질문만으로 업무 주제(주문·쿠폰·멤버십 등)가 드러나면 그대로 둔다. LLM 호출 없이
    결정적으로 동작하며, 이관 사유 판단과 DB 저장은 항상 원래 질문을 기준으로 한다.
    """
    previous_assistant_decision = db.scalar(
        select(ChatMessage.decision)
        .where(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.role == ChatRole.ASSISTANT,
        )
        .order_by(ChatMessage.id.desc())
        .limit(1)
    )
    # A clarification reply establishes the topic.  Its answer may itself
    # contain another business keyword (for example, "온라인 주문"), but it
    # must still be combined with the question that requested the detail.
    if infer_query_categories(message) and previous_assistant_decision is not ChatDecision.CLARIFY:
        return message
    previous = db.scalars(
        select(ChatMessage.content)
        .where(ChatMessage.conversation_id == conversation.id, ChatMessage.role == ChatRole.USER)
        .order_by(ChatMessage.id.desc())
        .offset(1)  # 방금 저장한 현재 질문은 건너뜀
        .limit(1)
    ).first()
    if not previous:
        return message
    return f"이전 질문: {previous}\n후속 질문: {message}"


def _clarification_count(db: Session, conversation: ChatConversation) -> int:
    """A customer gets at most one clarification per conversation."""
    return int(
        db.scalar(
            select(func.count())
            .select_from(ChatMessage)
            .where(
                ChatMessage.conversation_id == conversation.id,
                ChatMessage.role == ChatRole.ASSISTANT,
                ChatMessage.decision == ChatDecision.CLARIFY,
            )
        )
        or 0
    )


def _intent_of(question: str) -> str:
    categories = infer_query_categories(question)
    return f"{categories[0]}_POLICY" if categories else "UNKNOWN"


def _attempted_evidence(evidence: list[ChatEvidence]) -> tuple[str, ...]:
    """Keep document titles, never internal source IDs, in the handoff packet."""
    return tuple(dict.fromkeys(item.title for item in evidence if item.title))[:3]


# ---------- 질문 처리 ----------

def ask(
    db: Session,
    *,
    brand_id: int,
    session_key: str,
    conversation_id: int | None,
    continuing: bool,
    message: str,
    agent: ChatAgent,
) -> ChatReply:
    request_id = f"req_{uuid.uuid4().hex[:12]}"

    # 1) 질문을 먼저 저장한다. AI가 실패해도 대화 이력에는 질문이 남는다.
    conversation = _start_or_continue(
        db, brand_id=brand_id, session_key=session_key, conversation_id=conversation_id, continuing=continuing
    )
    db.add(ChatMessage(conversation_id=conversation.id, role=ChatRole.USER, content=message))
    db.commit()

    # 2) AI 실행 (Chroma·Ollama가 수 초 걸릴 수 있어 DB 트랜잭션 밖에서 실행)
    #    후속 질문이면 직전 질문을 함께 넘겨 문맥이 필요한 질문도 검색되게 한다.
    inquiry_text = with_previous_question(db, conversation, message) if continuing else message
    clarification_count = _clarification_count(db, conversation)
    agent_input: dict[str, object] = {"inquiry_text": inquiry_text}
    if clarification_count:
        agent_input["clarification_count"] = clarification_count
    state = agent.invoke(agent_input)

    clarification_question = state.get("clarification_question")
    if isinstance(clarification_question, str) and clarification_question.strip():
        reply_message = ChatMessage(
            conversation_id=conversation.id,
            role=ChatRole.ASSISTANT,
            content=clarification_question,
            decision=ChatDecision.CLARIFY,
        )
        db.add(reply_message)
        db.commit()
        return ChatReply(
            conversation=conversation,
            answered=False,
            clarifying=True,
            answer=clarification_question,
            sources=[],
            handoff_reason=None,
            handoff_ticket=None,
            handoff_message_id=None,
            request_id=request_id,
        )

    result = state.get("result")
    if not isinstance(result, DraftResult):
        raise TypeError("RAG Agent completed without a DraftResult")
    evidence = _evidence_of(state, result)
    log = _new_log(request_id, result, evidence, state)

    # 3) 검색·모델 장애는 오류로 응답한다. 실행 기록은 지표 계산을 위해 남긴다.
    if state.get("retrieval_failed"):
        _save_log_only(db, log)
        raise AppError(ErrorCode.RAG_SEARCH_FAILED)
    if result.event.status is GenerationStatus.MODEL_ERROR:
        _save_log_only(db, log)
        raise AppError(ErrorCode.LLM_UNAVAILABLE)

    answered = result.action is DraftAction.DRAFT_FOR_REVIEW and bool(result.draft_text)
    reason = None if answered else handoff_reason_code(message, result, evidence)
    ticket = None if answered else build_handoff_ticket(
        reason,
        intent=str(state.get("intent") or _intent_of(inquiry_text)),
        collected_information=extract_safe_collected_information(inquiry_text),
        attempted_evidence=_attempted_evidence(evidence),
    )
    answer = result.draft_text if answered else handoff_answer(reason)

    # 4) 답변 저장
    reply_message = ChatMessage(
        conversation_id=conversation.id,
        role=ChatRole.ASSISTANT,
        content=answer,
        decision=ChatDecision.ANSWER if answered else ChatDecision.HANDOFF,
        handoff_reason=reason,
        handoff_ticket=ticket.as_storage_dict() if ticket else None,
    )
    db.add(reply_message)
    db.flush()
    log.chat_message_id = reply_message.id
    db.add(log)
    db.commit()

    return ChatReply(
        conversation=conversation,
        answered=answered,
        clarifying=False,
        answer=answer,
        sources=[e for e in evidence if e.cited] if answered else [],
        handoff_reason=reason,
        handoff_ticket=ticket,
        handoff_message_id=reply_message.id if ticket else None,
        request_id=request_id,
    )


def _timing_from_state(state: Mapping[str, Any], key: str) -> int | None:
    value = state.get(key)
    return value if isinstance(value, int) and value >= 0 else None


def _new_log(
    request_id: str,
    result: DraftResult,
    evidence: list[ChatEvidence],
    state: Mapping[str, Any],
) -> AiGenerationLog:
    log = AiGenerationLog(
        request_id=request_id,
        purpose=GenerationPurpose.CHAT_ANSWER,
        model=result.event.model,
        prompt_version=result.event.prompt_version,
        status=result.event.status,
        action=result.action,
        latency_ms=result.event.latency_ms,
        retrieval_latency_ms=_timing_from_state(state, "retrieval_latency_ms"),
        context_latency_ms=_timing_from_state(state, "context_latency_ms"),
        orchestration_latency_ms=_timing_from_state(state, "orchestration_latency_ms"),
    )
    log.sources = [
        AiGenerationSource(
            source_id=e.chunk_id,
            document_id=e.document_id,
            title=e.title,
            excerpt=e.excerpt,
            kind=EvidenceKind.OFFICIAL,
            cited=e.cited,
        )
        for e in evidence
    ]
    return log


def _save_log_only(db: Session, log: AiGenerationLog) -> None:
    db.add(log)
    db.commit()


# ---------- 대화 이력 ----------

@dataclass(frozen=True)
class HistoryPage:
    conversation: ChatConversation
    messages: list[ChatMessage]
    sources_by_message: dict[int, list[AiGenerationSource]]
    next_cursor: int | None  # 더 오래된 메시지가 있으면 이번 페이지에서 가장 오래된 메시지 ID


def list_messages(
    db: Session, *, conversation_id: int | None, session_key: str, limit: int, before: int | None
) -> HistoryPage:
    conversation = find_conversation(db, conversation_id=conversation_id, session_key=session_key)
    if conversation is None:
        raise AppError(ErrorCode.CONVERSATION_NOT_FOUND)

    stmt = select(ChatMessage).where(ChatMessage.conversation_id == conversation.id)
    if before is not None:
        stmt = stmt.where(ChatMessage.id < before)
    newest_first = list(db.scalars(stmt.order_by(ChatMessage.id.desc()).limit(limit + 1)))
    has_more = len(newest_first) > limit
    messages = list(reversed(newest_first[:limit]))  # 화면에는 오래된 순서로

    assistant_ids = [m.id for m in messages if m.role is ChatRole.ASSISTANT]
    sources_by_message: dict[int, list[AiGenerationSource]] = {}
    if assistant_ids:
        logs = db.scalars(
            select(AiGenerationLog)
            .options(selectinload(AiGenerationLog.sources))
            .where(AiGenerationLog.chat_message_id.in_(assistant_ids))
        )
        for log in logs:
            sources_by_message[log.chat_message_id] = [s for s in log.sources if s.cited]

    return HistoryPage(
        conversation=conversation,
        messages=messages,
        sources_by_message=sources_by_message,
        next_cursor=messages[0].id if has_more and messages else None,
    )
