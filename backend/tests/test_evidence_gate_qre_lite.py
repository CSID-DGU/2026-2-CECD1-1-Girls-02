"""QRE-Lite unit tests.

Queries are synthetic and vary the same patterns (no Dev questions are
hard-coded).  The tests check literal extraction and offsets only; they do not
assume QRE-Lite understands meaning.
"""

import time
import unicodedata

import pytest

from app.ai.evidence_gate import ConstraintType, QueryAnalysis, analyze_query
from app.ai.evidence_gate.query import extract_constraints, normalize_query


def kinds(analysis: QueryAnalysis) -> list[tuple[str, object, str | None, str | None]]:
    return [
        (c.constraint_type.value, c.normalized_value, c.unit, c.operator)
        for c in analysis.explicit_constraints
    ]


def assert_offsets(analysis: QueryAnalysis) -> None:
    for c in analysis.explicit_constraints:
        assert analysis.normalized_query[c.start_offset:c.end_offset] == c.source_span
        assert analysis.original_query[c.original_start_offset:c.original_end_offset] == c.raw_text


# ---------------------------------------------------------------- preservation


@pytest.mark.parametrize(
    "query",
    [
        "주문 취소는 어떻게 하나요?",
        "포장 주문할 때 쿠폰 쓸 수 있어요?",
        "멤버십 등급은 언제 바뀌나요",
    ],
)
def test_plain_korean_question_is_kept_as_is(query: str) -> None:
    analysis = analyze_query(query)
    assert analysis.original_query == query
    assert analysis.normalized_query == query
    assert analysis.explicit_constraints == ()
    assert analysis.warnings == ()


def test_no_constraint_question_is_normal_input_not_rejection() -> None:
    analysis = analyze_query("피자 도우는 무엇으로 만드나요?")
    assert isinstance(analysis, QueryAnalysis)
    assert analysis.explicit_constraints == ()
    assert "empty_query" not in analysis.warnings


def test_empty_and_blank_query() -> None:
    for query in ("", "   \t\n"):
        analysis = analyze_query(query)
        assert analysis.original_query == query
        assert analysis.normalized_query == ""
        assert analysis.explicit_constraints == ()
        assert "empty_query" in analysis.warnings


def test_non_string_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        analyze_query(None)  # type: ignore[arg-type]


def test_nfc_composes_decomposed_hangul_and_keeps_original() -> None:
    composed = "쿠폰 20% 할인돼요?"
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed
    analysis = analyze_query(decomposed)
    assert analysis.original_query == decomposed
    assert analysis.normalized_query == composed
    assert "normalization:unicode_nfc_applied" in analysis.warnings
    assert kinds(analysis) == [("RATIO", 20, "percent", None)]
    assert_offsets(analysis)
    raw = analysis.explicit_constraints[0].raw_text
    assert unicodedata.normalize("NFC", raw) == "20%"


def test_nfc_does_not_apply_compatibility_folding() -> None:
    # NFKC would turn full-width digits and ㎏ into ASCII; NFC must not.
    analysis = analyze_query("１８０００원 ㎏")
    assert analysis.normalized_query == "１８０００원 ㎏"


def test_zero_width_and_control_characters_are_removed() -> None:
    query = "배​달‍ 최소⁠금액﻿\x07 얼마?"
    analysis = analyze_query(query)
    assert analysis.normalized_query == "배달 최소금액 얼마?"
    assert "normalization:zero_width_removed" in analysis.warnings
    assert "normalization:control_char_removed" in analysis.warnings


def test_whitespace_runs_are_collapsed_and_trimmed() -> None:
    query = "　 포장\t\t주문\n\n가능 시간은?  "
    analysis = analyze_query(query)
    assert analysis.normalized_query == "포장 주문 가능 시간은?"
    assert "normalization:whitespace_normalized" in analysis.warnings


def test_normalization_keeps_negation_numbers_and_punctuation() -> None:
    query = "쿠폰을 못 쓰나요?! (18,000원 미만 & 비회원) — 안 되죠…"
    analysis = analyze_query(query)
    assert analysis.normalized_query == query
    assert "못" in analysis.normalized_query
    assert "18,000원" in analysis.normalized_query


def test_offset_map_points_back_through_removed_characters() -> None:
    query = "  쿠폰​  3개   이상 "
    analysis = analyze_query(query)
    (constraint,) = analysis.explicit_constraints
    assert constraint.source_span == "3개 이상"
    assert constraint.raw_text == "3개   이상"
    assert_offsets(analysis)


# ---------------------------------------------------------------- amounts


@pytest.mark.parametrize(
    "text,value",
    [
        ("18,000원", 18000),
        ("18000원", 18000),
        ("18,000 원", 18000),
        ("2만원", 20000),
        ("2만 원", 20000),
        ("1.5만원", 15000),
        ("5천원", 5000),
        ("1만 5천원", 15000),
        ("1,250,000원", 1250000),
    ],
)
def test_amounts(text: str, value: int) -> None:
    analysis = analyze_query(f"주문 금액이 {text}인데 가능해요?")
    assert kinds(analysis) == [("AMOUNT", value, "KRW", None)]
    assert_offsets(analysis)


@pytest.mark.parametrize("text", ["1,8000원", "１８，０００원"])
def test_malformed_grouping_is_not_guessed(text: str) -> None:
    analysis = analyze_query(f"{text} 결제")
    assert analysis.explicit_constraints == ()
    assert "unitless_number_not_typed" in analysis.warnings


def test_word_numeral_amount_is_not_converted() -> None:
    analysis = analyze_query("만오천원어치만 포장하고 싶어요")
    assert analysis.explicit_constraints == ()
    assert "word_numeral_not_normalized" in analysis.warnings


# ---------------------------------------------------------------- quantities


@pytest.mark.parametrize(
    "text,value,unit",
    [("2개", 2, "개"), ("3판", 3, "판"), ("10 판", 10, "판"), ("4조각", 4, "조각"), ("1회", 1, "회"), ("15g", 15, "g")],
)
def test_quantities(text: str, value: int, unit: str) -> None:
    analysis = analyze_query(f"{text} 주문하면 돼요?")
    assert kinds(analysis) == [("QUANTITY", value, unit, None)]


@pytest.mark.parametrize("query", ["두세 개 정도 시키면 돼요?", "몇 판까지 되나요?", "여러 장 쓸 수 있어요?"])
def test_vague_quantities_are_not_turned_into_numbers(query: str) -> None:
    analysis = analyze_query(query)
    assert all(c.constraint_type is not ConstraintType.QUANTITY for c in analysis.explicit_constraints)
    assert "vague_quantity_not_normalized" in analysis.warnings


def test_word_numeral_quantity_is_flagged_not_converted() -> None:
    analysis = analyze_query("피자 한 판만 시켜도 돼요?")
    assert analysis.explicit_constraints == ()
    assert "word_numeral_not_normalized" in analysis.warnings


def test_hedged_numeric_quantity_keeps_value_but_marks_approx() -> None:
    for query in ("3판 정도 주문할게요", "약 3판 주문할게요", "3판쯤 주문할게요"):
        (c,) = analyze_query(query).explicit_constraints
        assert (c.normalized_value, c.unit, c.operator) == (3, "판", "approx")


def test_explicit_numeric_range() -> None:
    (c,) = analyze_query("2~3개 남았어요").explicit_constraints
    assert (c.constraint_type, c.normalized_value, c.operator) == (
        ConstraintType.QUANTITY, {"min": 2, "max": 3}, "range")


# ---------------------------------------------------------------- dates & durations


@pytest.mark.parametrize(
    "text,value",
    [
        ("2026년 12월 31일", {"year": 2026, "month": 12, "day": 31}),
        ("2026년12월31일", {"year": 2026, "month": 12, "day": 31}),
        ("2026-01-05", {"year": 2026, "month": 1, "day": 5}),
        ("2026.1.5", {"year": 2026, "month": 1, "day": 5}),
        ("3월 2일", {"year": None, "month": 3, "day": 2}),
        ("2027년 3월", {"year": 2027, "month": 3, "day": None}),
    ],
)
def test_dates(text: str, value: dict) -> None:
    analysis = analyze_query(f"쿠폰이 {text}까지인가요?")
    assert kinds(analysis) == [("DATE", value, None, None)]
    assert_offsets(analysis)


def test_two_digit_year_is_not_expanded() -> None:
    analysis = analyze_query("19년 5월 1일 이전 쿠폰")
    assert kinds(analysis) == [("DATE", {"year": None, "month": 5, "day": 1}, None, None)]
    assert "two_digit_year_not_expanded" in analysis.warnings


def test_invalid_calendar_values_are_not_dates() -> None:
    analysis = analyze_query("13월 40일")
    assert all(c.constraint_type is not ConstraintType.DATE for c in analysis.explicit_constraints)


def test_relative_dates_are_not_resolved() -> None:
    assert analyze_query("내일 예약 주문 돼요?").explicit_constraints == ()


@pytest.mark.parametrize(
    "text,value,unit",
    [("3개월", 3, "month"), ("2주", 2, "week"), ("24시간", 24, "hour"), ("1년간", 1, "year"),
     ("30분", 30, "minute"), ("90일", 90, "day")],
)
def test_durations(text: str, value: int, unit: str) -> None:
    analysis = analyze_query(f"{text} 지나면 어떻게 돼요?")
    assert kinds(analysis) == [("DURATION", value, unit, None)]


def test_bare_day_count_is_flagged_as_possibly_calendar_day() -> None:
    analysis = analyze_query("30일 지나면 소멸돼요?")
    assert "day_count_may_be_calendar_day" in analysis.warnings


def test_month_and_day_counts_are_not_converted_into_each_other() -> None:
    analysis = analyze_query("3개월(90일) 유지되나요?")
    assert kinds(analysis) == [("DURATION", 3, "month", None), ("DURATION", 90, "day", None)]


def test_clock_time_is_not_a_duration() -> None:
    assert analyze_query("밤 11시까지 주문 돼요?").explicit_constraints == ()


# ---------------------------------------------------------------- ratios


@pytest.mark.parametrize("text,value", [("20%", 20), ("15 %", 15), ("3.5%", 3.5), ("10퍼센트", 10), ("10프로", 10)])
def test_ratios(text: str, value: float) -> None:
    analysis = analyze_query(f"{text} 할인이에요?")
    assert kinds(analysis) == [("RATIO", value, "percent", None)]


# ---------------------------------------------------------------- comparisons


@pytest.mark.parametrize(
    "word,op", [("이상", "gte"), ("이하", "lte"), ("초과", "gt"), ("미만", "lt"), ("이내", "lte")]
)
def test_comparison_words_attach_to_adjacent_value(word: str, op: str) -> None:
    analysis = analyze_query(f"18,000원 {word}이면 되나요?")
    (c,) = analysis.explicit_constraints
    assert (c.constraint_type, c.normalized_value, c.operator) == (ConstraintType.AMOUNT, 18000, op)
    assert c.source_span == f"18,000원 {word}"


def test_colloquial_exceed_is_kept_unspecified() -> None:
    for query in ("2만원 넘으면 배달돼요?", "2만원이 넘게 시켰어요"):
        (c,) = analyze_query(query).explicit_constraints
        assert c.operator == "exceeds_unspecified"


def test_standalone_comparison_word_without_value() -> None:
    analysis = analyze_query("최소 금액 미만이면 어떻게 돼요?")
    assert kinds(analysis) == [("COMPARISON", None, None, "lt")]


def test_isang_meaning_strange_is_not_a_comparison() -> None:
    assert analyze_query("맛이 이상해요").explicit_constraints == ()
    assert analyze_query("포장 상태가 이상한데요").explicit_constraints == ()


# ---------------------------------------------------------------- negation


@pytest.mark.parametrize(
    "query,cue",
    [
        ("쿠폰을 사용할 수 없는 경우가 있나요?", "없는"),
        ("회원이 아닌 경우에도 되나요?", "아닌"),
        ("스탬프를 못 받나요?", "못"),
        ("적립이 되지 않아요", "않아요"),
        ("배달 안 되나요?", "안"),
        ("환불 불가인가요?", "불가"),
        ("배달불가지역이라고뜨는데요", "불가"),
    ],
)
def test_negation_cues(query: str, cue: str) -> None:
    analysis = analyze_query(query)
    negations = [c for c in analysis.explicit_constraints if c.constraint_type is ConstraintType.NEGATION]
    assert [c.source_span for c in negations] == [cue]
    # A cue only: no value, no operator, and the scope is explicitly unresolved.
    assert negations[0].normalized_value is None and negations[0].operator is None
    assert "negation_scope_unresolved" in analysis.warnings


@pytest.mark.parametrize("query", ["주문 안내 부탁해요", "매장 안에서 먹어도 되나요?", "잘못 주문했어요", "안전한가요?"])
def test_words_containing_negation_syllables_are_not_cues(query: str) -> None:
    analysis = analyze_query(query)
    assert all(c.constraint_type is not ConstraintType.NEGATION for c in analysis.explicit_constraints)


# ---------------------------------------------------------------- combinations


def test_multiple_constraints_in_one_question() -> None:
    query = "VIP는 2026년 12월 31일까지 2만원 이상 주문하면 20% 할인을 3회 받을 수 없나요?"
    analysis = analyze_query(query)
    assert [k[0] for k in kinds(analysis)] == ["DATE", "AMOUNT", "RATIO", "QUANTITY", "NEGATION"]
    assert_offsets(analysis)
    spans = [(c.start_offset, c.end_offset) for c in analysis.explicit_constraints]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))  # no overlaps


def test_mixed_english_and_korean() -> None:
    analysis = analyze_query("KT membership 15% 할인은 1일 1회 limit 있나요? App order only?")
    assert ("RATIO", 15, "percent", None) in kinds(analysis)
    assert ("QUANTITY", 1, "회", None) in kinds(analysis)
    assert analysis.normalized_query == analysis.original_query
    assert_offsets(analysis)


def test_unitless_numbers_are_reported_not_typed() -> None:
    analysis = analyze_query("1688-1234 번호로 전화하면 되나요?")
    assert analysis.explicit_constraints == ()
    assert "unitless_number_not_typed" in analysis.warnings


def test_extract_constraints_offsets_are_on_given_text() -> None:
    found, _ = extract_constraints("A 18,000원 이상 B")
    (c,) = found
    assert (c.start_offset, c.end_offset, c.source_span) == (2, 12, "18,000원 이상")


def test_normalized_offset_mapping_roundtrip() -> None:
    norm = normalize_query("a​  b")
    assert norm.text == "a b"
    assert norm.to_original_span(0, 3) == (0, 5)


def test_to_dict_is_json_ready() -> None:
    import json

    data = analyze_query("18,000원 이상 안 되나요?").to_dict()
    json.dumps(data, ensure_ascii=False)
    assert data["explicit_constraints"][0]["constraint_type"] == "AMOUNT"


def test_runs_without_models_and_quickly() -> None:
    import sys

    start = time.perf_counter()
    for _ in range(200):
        analyze_query("2026년 12월 31일까지 18,000원 이상 주문하면 20% 할인 안 되나요?")
    per_query_ms = (time.perf_counter() - start) * 1000 / 200
    assert per_query_ms < 5  # generous bound; measured values are in the Phase 3 report
    for heavy in ("torch", "transformers", "sentence_transformers", "kiwipiepy", "chromadb"):
        assert heavy not in sys.modules
