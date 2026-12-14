from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.context import ContextBuildResult
from app.ai.models import DraftAction, DraftResult, GenerationEvent, GenerationStatus
from app.db.models import Brand, ChatDecision, ChatMessage
from app.services.chat_service import ask


def _handoff_result() -> DraftResult:
    return DraftResult(
        action=DraftAction.ESCALATE,
        draft_text=None,
        escalation_reason="공식 근거가 부족합니다.",
        cited_source_ids=[],
        event=GenerationEvent(
            model="test-model",
            prompt_version="test",
            official_source_ids=[],
            voc_reference_ids=[],
            latency_ms=1,
            status=GenerationStatus.RULE_ESCALATED,
        ),
    )


class ClarifyingAgent:
    def __init__(self) -> None:
        self.calls: list[Mapping[str, object]] = []

    def invoke(self, input: Mapping[str, object]) -> Mapping[str, Any]:
        self.calls.append(input)
        if input.get("clarification_count") == 1:
            return {"context": ContextBuildResult([], [], []), "result": _handoff_result()}
        return {
            "intent": "COUPON_POLICY",
            "missing_slots": ["coupon_type", "order_channel"],
            "clarification_question": "어떤 쿠폰인지와 온라인 주문인지 매장 주문인지 알려주세요.",
        }


def test_chat_asks_once_then_hands_off_with_a_structured_packet(db_session: Session) -> None:
    brand = Brand(code="brand_a", name="브랜드 A")
    db_session.add(brand)
    db_session.commit()
    agent = ClarifyingAgent()

    first = ask(
        db_session,
        brand_id=brand.id,
        session_key="test-session",
        conversation_id=None,
        continuing=False,
        message="쿠폰 적용이 궁금해요.",
        agent=agent,
    )
    assert first.clarifying and not first.answered
    assert first.handoff_ticket is None

    second = ask(
        db_session,
        brand_id=brand.id,
        session_key="test-session",
        conversation_id=first.conversation.id,
        continuing=True,
        message="온라인 주문이에요.",
        agent=agent,
    )
    assert not second.clarifying
    assert second.handoff_ticket is not None
    assert second.handoff_ticket.intent == "COUPON_POLICY"
    assert second.handoff_ticket.collected_information["order_channel"] == "ONLINE"
    assert agent.calls[1]["clarification_count"] == 1

    decisions = list(db_session.scalars(select(ChatMessage.decision).where(ChatMessage.decision.is_not(None))))
    assert decisions == [ChatDecision.CLARIFY, ChatDecision.HANDOFF]
