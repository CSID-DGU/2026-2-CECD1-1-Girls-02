"""Deterministic one-turn clarification for safe, general-policy questions.

The customer chatbot may ask one scoped follow-up only when official retrieval
cannot yet establish an answer. It never asks for an order number, contact
details, account details, or a health-related fact; those paths are handed off
by the input guardrail before this module runs.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.ai.answerability import infer_query_categories


@dataclass(frozen=True)
class ClarificationRequest:
    intent: str
    missing_slots: tuple[str, ...]
    question: str


_REQUESTS: dict[str, ClarificationRequest] = {
    "COUPON": ClarificationRequest(
        intent="COUPON_POLICY",
        missing_slots=("coupon_type", "order_channel"),
        question="어떤 쿠폰 또는 할인인지와 온라인 주문인지 매장 주문인지 알려주시면 공식 정책을 다시 확인해 드릴게요.",
    ),
    "MEMBERSHIP": ClarificationRequest(
        intent="MEMBERSHIP_POLICY",
        missing_slots=("membership_topic",),
        question="멤버십 등급, 적립, 쿠폰 중 어떤 내용이 궁금하신지 알려주시면 공식 정책을 다시 확인해 드릴게요.",
    ),
    "DELIVERY": ClarificationRequest(
        intent="DELIVERY_POLICY",
        missing_slots=("order_channel",),
        question="배달 또는 포장 중 어떤 이용 방식에 관한 정책인지 알려주시면 공식 안내를 다시 확인해 드릴게요.",
    ),
}


def clarification_for(inquiry_text: str, *, clarification_count: int) -> ClarificationRequest | None:
    """Return one safe follow-up for a recognised general-policy domain."""
    if clarification_count >= 1:
        return None
    categories = infer_query_categories(inquiry_text)
    return _REQUESTS.get(categories[0]) if categories else None


def extract_safe_collected_information(inquiry_text: str) -> dict[str, str]:
    """Extract only non-identifying context that can help a human reviewer."""
    normalized = inquiry_text.casefold()
    details: dict[str, str] = {}
    if "온라인" in normalized or "앱" in normalized or "웹" in normalized:
        details["order_channel"] = "ONLINE"
    elif "매장" in normalized:
        details["order_channel"] = "STORE"
    elif "포장" in normalized:
        details["order_channel"] = "PICKUP"
    elif "배달" in normalized:
        details["order_channel"] = "DELIVERY"
    if "비회원" in normalized:
        details["membership_status"] = "GUEST"
    elif "회원" in normalized:
        details["membership_status"] = "MEMBER"
    if "쿠폰" in normalized or "할인" in normalized:
        details["topic"] = "COUPON_OR_DISCOUNT"
    return details
