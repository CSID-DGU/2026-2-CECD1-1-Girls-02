from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.context import ContextBuildResult
from app.ai.models import DraftAction, DraftResult, GenerationEvent, GenerationStatus
from app.db.models import Brand, ChatMessage
from app.schemas.chat import ChatReplyData
from app.services.chat_service import ask


class FakeAgent:
    def __init__(self, state: Mapping[str, Any]) -> None:
        self.state = state

    def invoke(self, _: Mapping[str, object]) -> Mapping[str, Any]:
        return self.state


def test_handoff_ticket_is_returned_and_persisted_with_chat_message(db_session: Session) -> None:
    brand = Brand(code="brand_a", name="브랜드 A")
    db_session.add(brand)
    db_session.commit()
    result = DraftResult(
        action=DraftAction.ESCALATE,
        draft_text=None,
        escalation_reason="식품 안전 관련 사실 확인이 필요합니다.",
        cited_source_ids=[],
        event=GenerationEvent(
            model="test-model",
            prompt_version="v3",
            official_source_ids=[],
            voc_reference_ids=[],
            latency_ms=1,
            status=GenerationStatus.RULE_ESCALATED,
        ),
    )

    reply = ask(
        db_session,
        brand_id=brand.id,
        session_key="test-session",
        conversation_id=None,
        continuing=False,
        message="음식에서 이물질이 나왔어요.",
        agent=FakeAgent({"context": ContextBuildResult([], [], []), "result": result}),
    )

    message = db_session.scalar(
        select(ChatMessage).where(ChatMessage.role == "ASSISTANT")
    )
    assert reply.handoff_ticket is not None
    assert reply.handoff_ticket.reason_code == "FOOD_SAFETY_INCIDENT"
    assert reply.handoff_ticket.priority == "HIGH"
    assert message is not None
    assert message.handoff_ticket == reply.handoff_ticket.as_storage_dict()
    response = ChatReplyData.from_reply(reply).model_dump(by_alias=True)
    assert response["handoffTicket"] == {
        "handoffMessageId": f"msg_{message.id:03d}",
        "inquiryType": "SAFETY",
        "priority": "HIGH",
        "reasonCode": "FOOD_SAFETY_INCIDENT",
        "summary": "식품 안전 관련 사실 확인이 필요한 문의입니다.",
        "requiredFollowUp": ["주문 내역 확인", "매장 확인", "안전 조치 여부 확인"],
        "intent": "UNKNOWN",
        "collectedInformation": {},
        "attemptedEvidence": [],
    }
