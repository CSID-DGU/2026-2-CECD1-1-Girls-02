"""Translate a safe AI handoff into an operational ticket payload.

The payload intentionally contains no raw customer text or direct identifier.
The chat frontend may use it to pre-fill the 1:1 inquiry screen, while a later
inquiry service can persist the same fields after the customer submits one.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class HandoffInquiryType(StrEnum):
    POLICY_GUIDE = "POLICY_GUIDE"
    INDIVIDUAL_REQUEST = "INDIVIDUAL_REQUEST"
    COMPLAINT = "COMPLAINT"
    SAFETY = "SAFETY"
    UNKNOWN = "UNKNOWN"


class HandoffPriority(StrEnum):
    NORMAL = "NORMAL"
    HIGH = "HIGH"


@dataclass(frozen=True)
class HandoffTicketPayload:
    inquiry_type: HandoffInquiryType
    priority: HandoffPriority
    reason_code: str
    summary: str
    required_follow_up: tuple[str, ...]
    intent: str
    collected_information: dict[str, str]
    attempted_evidence: tuple[str, ...]

    def as_storage_dict(self) -> dict[str, object]:
        """Use JSON primitives so the payload can be stored with a chat message."""
        return {
            "inquiry_type": self.inquiry_type.value,
            "priority": self.priority.value,
            "reason_code": self.reason_code,
            "summary": self.summary,
            "required_follow_up": list(self.required_follow_up),
            "intent": self.intent,
            "collected_information": dict(self.collected_information),
            "attempted_evidence": list(self.attempted_evidence),
        }


_TICKET_RULES: dict[str, tuple[HandoffInquiryType, HandoffPriority, str, tuple[str, ...]]] = {
    "FOOD_SAFETY_INCIDENT": (
        HandoffInquiryType.SAFETY,
        HandoffPriority.HIGH,
        "식품 안전 관련 사실 확인이 필요한 문의입니다.",
        ("주문 내역 확인", "매장 확인", "안전 조치 여부 확인"),
    ),
    "QUALITY_COMPLAINT": (
        HandoffInquiryType.COMPLAINT,
        HandoffPriority.NORMAL,
        "음식 품질 관련 사실 확인이 필요한 문의입니다.",
        ("주문 내역 확인", "매장 확인"),
    ),
    "INDIVIDUAL_ORDER": (
        HandoffInquiryType.INDIVIDUAL_REQUEST,
        HandoffPriority.NORMAL,
        "개별 주문 또는 배송 확인이 필요한 문의입니다.",
        ("주문 내역 확인",),
    ),
    "ACCOUNT_VERIFICATION": (
        HandoffInquiryType.INDIVIDUAL_REQUEST,
        HandoffPriority.NORMAL,
        "개인 계정·포인트·쿠폰 내역 확인이 필요한 문의입니다.",
        ("고객 계정 및 이용 내역 확인",),
    ),
    "INDIVIDUAL_FRANCHISE": (
        HandoffInquiryType.INDIVIDUAL_REQUEST,
        HandoffPriority.NORMAL,
        "개별 창업 상담이 필요한 문의입니다.",
        ("창업 상담 담당자 확인",),
    ),
    "UNANNOUNCED_INFORMATION": (
        HandoffInquiryType.POLICY_GUIDE,
        HandoffPriority.NORMAL,
        "공지되지 않은 향후 정보의 확인이 필요한 문의입니다.",
        ("최신 공지 및 운영 계획 확인",),
    ),
}


def build_handoff_ticket(
    reason_code: str,
    *,
    intent: str = "UNKNOWN",
    collected_information: dict[str, str] | None = None,
    attempted_evidence: tuple[str, ...] = (),
) -> HandoffTicketPayload:
    """Return a deterministic, privacy-safe ticket handoff payload."""
    rule = _TICKET_RULES.get(reason_code)
    if rule is None:
        return HandoffTicketPayload(
            HandoffInquiryType.UNKNOWN,
            HandoffPriority.NORMAL,
            reason_code,
            "공식 근거 또는 AI 출력 확인이 필요한 문의입니다.",
            ("문의 내용 및 관련 정책 확인",),
            intent,
            dict(collected_information or {}),
            attempted_evidence,
        )
    inquiry_type, priority, summary, required_follow_up = rule
    return HandoffTicketPayload(
        inquiry_type,
        priority,
        reason_code,
        summary,
        required_follow_up,
        intent,
        dict(collected_information or {}),
        attempted_evidence,
    )
