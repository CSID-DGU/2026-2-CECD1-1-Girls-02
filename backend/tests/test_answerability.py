import unicodedata

from app.ai.answerability import AnswerabilityDecision, assess_answerability, infer_query_categories
from app.ai.context import RetrievedChunk


def _hit(chunk_id: str, category: str, text: str | None = None) -> RetrievedChunk:
    default_text = {
        "MEMBERSHIP": "멤버십 혜택 공식 안내",
        "GENERAL": "멤버십 혜택 공통 공식 안내",
        "COUPON": "쿠폰 사용 공식 안내",
        "ORDER": "온라인 주문 가능 시간 공식 안내",
        "PRODUCT": "핫소스 제공 기준 공식 안내",
    }.get(category, "공식 안내")
    return RetrievedChunk(chunk_id, text or default_text, 0.9, {"category": category})


def test_infers_only_explicit_categories():
    assert infer_query_categories("멤버십 쿠폰 혜택이 궁금해요") == ("MEMBERSHIP",)
    assert infer_query_categories("배달 주문의 최소 금액이 궁금해요") == ("DELIVERY",)
    assert infer_query_categories("핫소스 제공 기준이 궁금해요") == ("PRODUCT",)
    assert infer_query_categories("피자 주문은 언제 가능한가요?") == ("ORDER",)
    assert infer_query_categories("영업시간을 알려주세요") == ()


def test_infers_category_from_decomposed_hangul_input():
    inquiry = unicodedata.normalize("NFD", "멤버십 혜택이 궁금해요")

    assert infer_query_categories(inquiry) == ("MEMBERSHIP",)


def test_keeps_matching_and_general_hits_but_excludes_unrelated_category():
    result = assess_answerability(
        "멤버십 혜택이 궁금해요",
        [_hit("coupon", "COUPON"), _hit("membership", "MEMBERSHIP"), _hit("general", "GENERAL")],
    )

    assert result.decision is AnswerabilityDecision.GENERATE
    assert [hit.chunk_id for hit in result.eligible_hits] == ["membership", "general"]
    assert result.rejected_chunk_ids == ("coupon",)


def test_handoffs_when_explicit_category_has_no_matching_official_evidence():
    result = assess_answerability("멤버십 혜택이 궁금해요", [_hit("product", "PRODUCT")])

    assert result.decision is AnswerabilityDecision.HANDOFF
    assert result.eligible_hits == ()
    assert "일치하는 공식 근거" in (result.reason or "")


def test_handoffs_when_category_matches_but_evidence_does_not_cover_topic():
    result = assess_answerability(
        "비건 피자를 판매하나요?",
        [_hit("hot-sauce", "PRODUCT", "핫소스 제공 기준과 추가 구매 안내")],
    )

    assert result.decision is AnswerabilityDecision.HANDOFF
    assert result.eligible_hits == ()
    assert "핵심어" in (result.reason or "")


def test_unknown_category_also_requires_topic_overlap() -> None:
    unrelated = assess_answerability(
        "고객센터 운영 시간은 언제인가요?",
        [_hit("membership", "MEMBERSHIP", "멤버십 등급별 혜택 안내")],
    )
    matching = assess_answerability(
        "고객센터 운영 시간은 언제인가요?",
        [_hit("hours", "GENERAL", "고객센터 운영 시간 공식 안내")],
    )

    assert unrelated.decision is AnswerabilityDecision.HANDOFF
    assert matching.decision is AnswerabilityDecision.GENERATE


# A2 regression: questions the previous exact-match rule rejected although the
# matching official answer was retrieved (augmented dev GT).  Evidence texts are
# synthetic paraphrases with the same structure as the official chunks.
A2_IMPROVED_CASES = [
    ("배달비 빼고 18000원 넘으면 배달 되는 거죠?", "DELIVERY", "FAQ: 배달 주문 최소 금액",
     "배달 주문은 최소 주문금액 18,000원 이상이면 가능하며 기준은 매장마다 다를 수 있습니다."),
    ("전화주문,포장주문에도멤버십쿠폰사용이가능한가요", "MEMBERSHIP", "FAQ: 전화 주문과 포장 주문의 멤버십 쿠폰",
     "멤버십 쿠폰은 자사 온라인 회원 주문에만 사용할 수 있습니다."),
    ("배달주문시,배달료가추가되나요", "DELIVERY", "FAQ: 배달 주문 시, 배달료가 추가되나요?",
     "배달료는 매장과 배달 거리에 따라 다르게 책정될 수 있습니다."),
    ("주문하면 확인 전화 와요?", "ORDER", "FAQ: 온라인 주문 후 확인 전화",
     "온라인 주문을 완료하면 전화 대신 알림톡으로 주문 확인을 안내합니다."),
    ("주문 들어갔는지 전화로는 안 알려줘요?", "ORDER", "FAQ: 온라인 주문 후 확인 전화",
     "온라인 주문을 완료하면 전화 대신 알림톡으로 주문 확인을 알려드립니다."),
    ("피클추가하면얼마에요", "ORDER", "FAQ: 피클 제공 기준",
     "피클은 기본 제공되며 추가 피클은 매장에서 별도 금액으로 판매합니다."),
    ("18000원 안 넘으면 앱으로 못 시켜요?", "ORDER", "FAQ: 온라인 포장 주문",
     "온라인 주문은 최소 주문금액 18,000원 이상이면 가능하며, 미만이면 매장에 전화로 시켜 주세요."),
    ("창업 문의하면 어떤 순서로 진행돼요?", "FRANCHISE", "창업 안내 - 문의 절차",
     "창업 문의는 접수, 상담, 상권 검토, 계약, 교육, 오픈의 절차로 진행할 수 있습니다."),
]


def _titled_hit(category: str, title: str, text: str) -> RetrievedChunk:
    return RetrievedChunk("evidence", text, 0.6, {"category": category, "title": title})


def test_a2_accepts_spacing_free_and_inflected_questions_with_matching_evidence():
    for question, category, title, text in A2_IMPROVED_CASES:
        result = assess_answerability(question, [_titled_hit(category, title, text)])
        assert result.decision is AnswerabilityDecision.GENERATE, question


def test_a2_still_rejects_evidence_on_a_different_topic():
    for question, category, _, _ in A2_IMPROVED_CASES:
        unrelated = _titled_hit(category, "FAQ: 매장 영업시간", "매장별 영업시간은 매장 찾기에서 확인할 수 있습니다.")
        result = assess_answerability(question, [unrelated])
        assert result.decision is AnswerabilityDecision.HANDOFF, question


def test_a2_stemming_keeps_at_least_two_characters():
    from app.ai.answerability import _stem_term

    assert _stem_term("배달료가") == "배달료"
    assert _stem_term("추가되나요") == "추가"
    assert _stem_term("문의하면") == "문의"
    assert _stem_term("배달") == "배달"
