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
