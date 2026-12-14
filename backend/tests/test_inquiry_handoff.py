import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.db.models import (
    Brand,
    ChatConversation,
    ChatDecision,
    ChatMessage,
    ChatRole,
    Inquiry,
    InquiryStatus,
)
from app.services import inquiry_service


def test_verified_handoff_is_copied_to_inquiry_and_skips_ai_draft(
    db_session: Session,
) -> None:
    brand = Brand(code="brand_a", name="브랜드 A")
    db_session.add(brand)
    db_session.flush()
    conversation = ChatConversation(brand_id=brand.id, session_key="own-session")
    db_session.add(conversation)
    db_session.flush()
    message = ChatMessage(
        conversation_id=conversation.id,
        role=ChatRole.ASSISTANT,
        content="1:1 문의를 남겨 주세요.",
        decision=ChatDecision.HANDOFF,
        handoff_ticket={
            "inquiry_type": "SAFETY",
            "priority": "HIGH",
            "reason_code": "FOOD_SAFETY_INCIDENT",
            "summary": "식품 안전 관련 사실 확인이 필요한 문의입니다.",
            "required_follow_up": ["주문 내역 확인", "매장 확인"],
        },
    )
    db_session.add(message)
    db_session.commit()

    handoff = inquiry_service.resolve_handoff_message(
        db_session,
        message_id=message.id,
        session_key="own-session",
    )
    inquiry_service.create_inquiry(
        db_session,
        inquiry_service.NewInquiry(
            brand_id=brand.id,
            category_path=None,
            title="음식 안전 문의",
            content="확인이 필요합니다.",
            customer_name="가상 고객",
            store_name=None,
            handoff_message_id=handoff[0],
            handoff_summary=handoff[1],
            handoff_category_suggestion=handoff[2],
            handoff_admin_memo=handoff[3],
            handoff_packet=handoff[4],
        ),
    )

    inquiry = db_session.scalar(select(Inquiry))
    assert inquiry is not None
    assert inquiry.status is InquiryStatus.PENDING_REVIEW
    assert inquiry.handoff_message_id == message.id
    assert inquiry.summary == "식품 안전 관련 사실 확인이 필요한 문의입니다."
    assert inquiry.category_suggestion == ["SAFETY"]
    assert "HIGH" in (inquiry.admin_memo or "")
    assert inquiry.handoff_packet == {
        "intent": "UNKNOWN",
        "collected_information": {},
        "attempted_evidence": [],
        "reason_code": "FOOD_SAFETY_INCIDENT",
        "priority": "HIGH",
        "summary": "식품 안전 관련 사실 확인이 필요한 문의입니다.",
        "required_follow_up": ["주문 내역 확인", "매장 확인"],
    }


def test_handoff_message_from_another_session_is_rejected(db_session: Session) -> None:
    brand = Brand(code="brand_a", name="브랜드 A")
    db_session.add(brand)
    db_session.flush()
    conversation = ChatConversation(brand_id=brand.id, session_key="owner")
    db_session.add(conversation)
    db_session.flush()
    db_session.add(
        ChatMessage(
            conversation_id=conversation.id,
            role=ChatRole.ASSISTANT,
            content="이관",
            decision=ChatDecision.HANDOFF,
            handoff_ticket={
                "inquiry_type": "UNKNOWN",
                "priority": "NORMAL",
                "reason_code": "INSUFFICIENT_EVIDENCE",
                "summary": "담당자 확인이 필요합니다.",
                "required_follow_up": [],
            },
        )
    )
    db_session.commit()
    message = db_session.scalar(select(ChatMessage))

    with pytest.raises(AppError):
        inquiry_service.resolve_handoff_message(
            db_session,
            message_id=message.id,
            session_key="other-session",
        )
