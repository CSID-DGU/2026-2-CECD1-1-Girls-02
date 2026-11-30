import pytest

from app.ai.handoff_ticket import (
    HandoffInquiryType,
    HandoffPriority,
    build_handoff_ticket,
)


@pytest.mark.parametrize(
    ("reason_code", "inquiry_type", "priority"),
    [
        ("QUALITY_COMPLAINT", HandoffInquiryType.COMPLAINT, HandoffPriority.NORMAL),
        ("FOOD_SAFETY_INCIDENT", HandoffInquiryType.SAFETY, HandoffPriority.HIGH),
        ("INDIVIDUAL_ORDER", HandoffInquiryType.INDIVIDUAL_REQUEST, HandoffPriority.NORMAL),
        ("ACCOUNT_VERIFICATION", HandoffInquiryType.INDIVIDUAL_REQUEST, HandoffPriority.NORMAL),
        ("UNANNOUNCED_INFORMATION", HandoffInquiryType.POLICY_GUIDE, HandoffPriority.NORMAL),
        ("INSUFFICIENT_EVIDENCE", HandoffInquiryType.UNKNOWN, HandoffPriority.NORMAL),
    ],
)
def test_build_handoff_ticket_maps_reason_to_operational_payload(
    reason_code: str,
    inquiry_type: HandoffInquiryType,
    priority: HandoffPriority,
) -> None:
    ticket = build_handoff_ticket(reason_code)

    assert ticket.reason_code == reason_code
    assert ticket.inquiry_type is inquiry_type
    assert ticket.priority is priority
    assert ticket.summary
    assert ticket.required_follow_up
    assert ticket.as_storage_dict()["reason_code"] == reason_code
