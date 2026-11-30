from app.rag.pipeline.voc import prepare_voc_case, prepare_voc_rows


def test_voc_uses_allow_list_and_never_emits_identity_or_internal_fields():
    case = prepare_voc_case(
        {
            "id": 10,
            "title": "쿠폰 문의",
            "content": "쿠폰 적용이 어렵습니다.",
            "answer": "적용 조건을 안내했습니다.",
            "categoryPath": "문의 > 쿠폰",
            "writerName": "홍길동",
            "email": "person@example.com",
            "phoneNumber": "010-1234-5678",
            "mbId": "member-1",
            "orderInfo": "private order",
            "memo": "internal note",
            "fileInfos": [{"name": "attachment"}],
        },
        source_name="web-voc",
    )

    row = case.as_quarantine_row()
    assert case.case_status == "READY_FOR_REVIEW"
    assert row["usage_scope"] == "AGENT_REFERENCE_ONLY"
    assert row["allowed_use"] == "AGENT_REFERENCE_ONLY"
    assert row["document_version"] == "voc-quarantined-v1"
    assert "홍길동" not in str(row)
    assert "person@example.com" not in str(row)
    assert "internal note" not in str(row)


def test_voc_masks_contact_identifiers_written_inside_customer_text():
    case = prepare_voc_case(
        {
            "id": 15,
            "title": "연락 요청 010-9876-5432",
            "content": "답변은 help@example.com 또는 010 9876 5432로 부탁드립니다.",
            "answer": "help@example.com으로 회신했습니다.",
        },
        source_name="web-voc",
    )

    row = case.as_quarantine_row()
    assert "010-9876-5432" not in str(row)
    assert "help@example.com" not in str(row)
    assert "[REDACTED_PHONE]" in str(row)
    assert "[REDACTED_EMAIL]" in str(row)


def test_order_and_safety_cases_are_excluded_from_voc_reference_artifacts():
    order = prepare_voc_case(
        {"id": 11, "title": "주문 문의", "content": "주문번호: ABCD1234", "answer": "확인"},
        source_name="web-voc",
    )
    safety = prepare_voc_case(
        {"id": 12, "title": "이물질", "content": "음식에서 이물질 발견", "answer": "담당자가 확인"},
        source_name="call-voc",
    )

    assert order.case_status == "EXCLUDED"
    assert order.exclusion_reason == "individual order or account context"
    assert safety.case_status == "EXCLUDED"
    assert safety.exclusion_reason == "safety or legal risk"
    assert "text" not in order.as_quarantine_row()


def test_voc_without_resolution_is_excluded_and_invalid_rows_are_rejected():
    cases, rejected = prepare_voc_rows(
        [
            {"id": 13, "title": "미완료", "content": "문의만 있음", "answer": ""},
            {"id": 14, "content": "제목 누락", "answer": "처리"},
        ],
        source_name="web-voc",
    )

    assert cases[0].case_status == "EXCLUDED"
    assert cases[0].exclusion_reason == "missing resolution"
    assert rejected == [{"line": 2, "reason": "missing required VOC title"}]


def _row(raw_id, **overrides):
    row = {
        "id": raw_id,
        "title": "포장 문의",
        "content": f"포장 용기 재질이 궁금합니다 {raw_id}",
        "answer": "재활용 가능한 용기를 사용하고 있다고 안내했습니다.",
        "categoryPath": "문의 > 제품 문의 > 기타",
        "status": "FINISHED",
        "modifiedTime": "2026-10-01T00:00:00Z",
    }
    row.update(overrides)
    return row


def test_deleted_and_unfinished_voc_are_excluded_with_reasons():
    deleted = prepare_voc_case(_row(20, deletedTime="2026-10-02T00:00:00Z"), source_name="web-voc")
    pending = prepare_voc_case(_row(21, status="IN_PROGRESS"), source_name="web-voc")
    checked = prepare_voc_case(_row(22, status="CHECKED"), source_name="web-voc")

    assert (deleted.case_status, deleted.exclusion_reason) == ("EXCLUDED", "deleted in source")
    assert (pending.case_status, pending.exclusion_reason) == ("EXCLUDED", "resolution not finished")
    assert checked.exclusion_reason == "resolution not finished"
    assert "text" not in deleted.as_quarantine_row()


def test_writer_name_member_id_and_labeled_identifiers_are_masked_in_text_and_answer():
    case = prepare_voc_case(
        _row(
            23,
            writerName="김하늘",
            mbId="sky_member77",
            content="김하늘입니다. 아이디 sky_member77 쿠폰번호 : AB12CD34EF 사용이 안돼요",
            answer="김하늘 고객님, 승인번호는 99887766 입니다.",
        ),
        source_name="web-voc",
    )

    text = case.as_quarantine_row()["text"]
    assert "김하늘" not in text and "sky_member77" not in text
    assert "AB12CD34EF" not in text and "99887766" not in text
    assert "[REDACTED_NAME]" in text and "[REDACTED_ACCOUNT]" in text
    assert text.count("[REDACTED_IDENTIFIER]") == 2
    assert case.case_status == "READY_FOR_REVIEW"


def test_possible_identifiers_are_separated_for_privacy_review_not_deleted():
    digits = prepare_voc_case(_row(24, content="문의드린 건 1234567 관련입니다"), source_name="web-voc")
    signed = prepare_voc_case(_row(25, answer="안내드렸습니다. 박서준 드림"), source_name="web-voc")
    org_signed = prepare_voc_case(_row(26, answer="안내드렸습니다. 고객센터 드림"), source_name="web-voc")

    assert digits.case_status == "NEEDS_PRIVACY_REVIEW"
    assert digits.review_flags == ("long_digit_sequence",)
    assert "1234567" in digits.text  # kept for the reviewer; never auto-approvable
    assert signed.review_flags == ("possible_person_name",)
    assert org_signed.case_status == "READY_FOR_REVIEW"
    row = digits.as_quarantine_row()
    assert row["review_status"] == "PENDING_REVIEW" and row["review_flags"] == ["long_digit_sequence"]


def test_another_customers_name_in_text_is_flagged_across_rows():
    cases, _ = prepare_voc_rows(
        [_row(27, writerName="이도윤"), _row(28, writerName="최지우", content="이도윤 님과 같은 문제가 있어요")],
        source_name="web-voc",
    )

    assert cases[0].case_status == "READY_FOR_REVIEW"
    assert cases[1].review_flags == ("possible_other_customer_name",)


def test_repeated_inquiry_keeps_first_case_and_records_duplicate_reason():
    cases, rejected = prepare_voc_rows(
        [
            _row(30, content="포장 용기 재질이 궁금합니다."),
            _row(31, content="포장 용기   재질이 궁금합니다!!"),
            _row(32, content="다른 문의입니다"),
        ],
        source_name="web-voc",
    )

    assert rejected == []
    assert [case.case_status for case in cases] == ["READY_FOR_REVIEW", "EXCLUDED", "READY_FOR_REVIEW"]
    assert cases[1].exclusion_reason == "duplicate case"
    assert cases[1].duplicate_of == cases[0].source_id
    assert "text" not in cases[1].as_quarantine_row()


def test_quarantine_row_keeps_agent_only_use_and_historical_case_trust_level():
    row = prepare_voc_case(_row(33), source_name="web-voc").as_quarantine_row()

    assert row["allowed_use"] == row["usage_scope"] == "AGENT_REFERENCE_ONLY"
    assert row["authority_level"] == "HISTORICAL_CASE"
    assert row["review_status"] == "PENDING_REVIEW"
    assert row["raw_status"] == "ACTIVE"


def test_partially_masked_contacts_and_customer_links_are_masked():
    case = prepare_voc_case(
        _row(
            34,
            content="ab****@corp-mail.com 또는 name1029@ 1028 로 회신 부탁, 010****9929, 사진 https://img.example/a1",
            answer="cs*****@brand.co.kr 로 다시 보내주세요",
        ),
        source_name="web-voc",
    )

    text = case.as_quarantine_row()["text"]
    for leaked in ("corp-mail.com", "name1029", "9929", "img.example", "brand.co.kr"):
        assert leaked not in text
    assert "[REDACTED_URL]" in text


def test_reused_canned_resolution_is_kept_but_linked_to_first_case():
    cases, _ = prepare_voc_rows(
        [
            _row(35, content="테스트 알림이 계속 와요", answer="일시적인 오류로 알림이 반복 발송되었습니다. 죄송합니다."),
            _row(36, content="푸시가 너무 많이 옵니다", answer="일시적인 오류로 알림이 반복 발송되었습니다. 죄송합니다."),
        ],
        source_name="web-voc",
    )

    assert [case.case_status for case in cases] == ["READY_FOR_REVIEW", "READY_FOR_REVIEW"]
    assert cases[1].same_resolution_as == cases[0].source_id
    assert cases[0].as_quarantine_row()["same_resolution_as"] == ""


def test_foreign_object_and_health_effects_without_keyword_are_safety_excluded():
    plastic = prepare_voc_case(_row(37, content="피자에서 비닐이 나왔어요"), source_name="web-voc")
    pet = prepare_voc_case(_row(38, content="펫피자를 먹은 강아지가 바로 구토했습니다"), source_name="web-voc")
    allergy = prepare_voc_case(_row(39, content="먹고 나서 두드러기가 났어요"), source_name="web-voc")

    for case in (plastic, pet, allergy):
        assert (case.case_status, case.exclusion_reason) == ("EXCLUDED", "safety or legal risk")
        assert "text" not in case.as_quarantine_row()


def test_voc_uses_the_same_demo_brand_terminology_as_the_official_corpus():
    case = prepare_voc_case(
        _row(40, title="피자알볼로 문의", content="알볼로 퍼스트클래스 혜택이 궁금해요", answer="피자알볼로 입니다. 목동피자는 판매중입니다."),
        source_name="web-voc",
    )

    row = case.as_quarantine_row()
    assert "알볼로" not in str(row) and "목동피자" not in row["text"]
    assert "동국피자" in row["title"] and "VIP" in row["text"]


def test_grouped_numbers_plates_masked_fragments_and_staff_names_need_privacy_review():
    cases = {
        "grouped_identifier_number": "교환권 번호 7121 6745 3174 가 이미 등록됐대요",
        "vehicle_plate": "153하5181 차량이 불법 우회전을 합니다",
        "partially_masked_identifier": "해당 교환권은 ne***fe7 계정에 등록되어 있습니다",
        "possible_person_name": "마케팅팀 한영빈 팀장님이 맞습니다",
    }
    for index, (flag, content) in enumerate(cases.items()):
        case = prepare_voc_case(_row(50 + index, content=content), source_name="web-voc")
        assert case.case_status == "NEEDS_PRIVACY_REVIEW", flag
        assert flag in case.review_flags
    masked_name = prepare_voc_case(_row(60, answer="이O형 고객님 계정으로 확인됩니다. 감사합니다 고객님."), source_name="web-voc")
    assert "partially_masked_identifier" in masked_name.review_flags
    sizes = prepare_voc_case(_row(61, content="L은 13인치, XL은 14인치이고 1~2인분입니다"), source_name="web-voc")
    assert sizes.case_status == "READY_FOR_REVIEW"
