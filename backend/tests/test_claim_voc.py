from app.rag.pipeline.claim_voc import prepare_claim_row, summarize_claims


def _row(**overrides: str) -> dict[str, str]:
    value = {
        "접수 경로": "앱",
        "CS 등급": "일반",
        "구분": "상품",
        "유형": "품질",
        "고객 불만 내용": "피자가 식어서 왔습니다. 010-1234-5678로 연락 주세요.",
        "CS 처리 내용": "매장 확인 후 안내했습니다.",
        "CS 처리결과": "완료",
        "주문아이디": "must-not-be-used",
        "매장명": "must-not-be-used",
    }
    value.update(overrides)
    return value


def test_claim_voc_masks_identifiers_and_classifies_operational_topic() -> None:
    case = prepare_claim_row(
        _row(),
        source_name="october-claim",
        received_on="2026-10-01",
        sheet_name="1",
        row_number=3,
    )

    assert case is not None
    assert case.topic == "PRODUCT_QUALITY"
    assert case.severity == "HIGH"
    assert "010-1234-5678" not in case.complaint_summary
    assert "must-not-be-used" not in str(case.as_dict())
    assert case.usage_scope == "ADMIN_OPERATIONS_ONLY"
    reference = case.as_reference_row()
    assert reference is not None
    assert reference["review_status"] == "PENDING_REVIEW"


def test_safety_and_order_cases_do_not_become_reference_eligible() -> None:
    safety = prepare_claim_row(
        _row(**{"고객 불만 내용": "음식에서 이물질이 나왔습니다."}),
        source_name="october-claim",
        received_on="2026-10-02",
        sheet_name="2",
        row_number=3,
    )
    order = prepare_claim_row(
        _row(**{"고객 불만 내용": "주문번호 ABCD1234의 결제를 확인해 주세요."}),
        source_name="october-claim",
        received_on="2026-10-03",
        sheet_name="3",
        row_number=3,
    )

    assert safety is not None and safety.reference_eligible is False
    assert safety.severity == "CRITICAL"
    assert safety.as_reference_row() is None
    assert order is not None and order.reference_eligible is False
    assert order.exclusion_reason == "individual order or account context"


def test_claim_summary_exposes_aggregates_without_raw_complaint_text() -> None:
    cases = [
        prepare_claim_row(
            _row(), source_name="s", received_on="2026-10-01", sheet_name="1", row_number=3
        ),
        prepare_claim_row(
            _row(**{"고객 불만 내용": "쿠폰 적용이 안 됩니다."}),
            source_name="s", received_on="2026-10-02", sheet_name="2", row_number=3
        ),
    ]
    summary = summarize_claims([case for case in cases if case is not None])

    assert summary["total_cases"] == 2
    assert summary["by_topic"]["PRODUCT_QUALITY"] == 1
    assert summary["by_topic"]["COUPON"] == 1
    assert "피자가 식어서" not in str(summary)
