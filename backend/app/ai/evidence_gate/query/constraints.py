"""Explicit constraint detection for QRE-Lite.

Only literal, unambiguous patterns written with digits are extracted: amounts,
quantities, dates, durations, ratios, comparison words and negation cues.  The
module deliberately does **not**:

* parse Korean word numerals ("두 개", "만오천원") or vague amounts ("두세 개");
  those raise a warning instead of a guessed value,
* decide what a number or a negation applies to,
* decide the polarity of the whole question (negation cues are hints only),
* resolve relative dates ("내일") or expand two-digit years.

Offsets returned here index the text passed in (the normalized query).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from typing import Any

from ..contracts import ConstraintType, ExplicitConstraint

# Full-width separators are boundaries too, so "１８，０００원" is not read as "０００원".
_NUM = r"(?<![\d.,，．])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d,，]|[.．]\d)"
_VALUE = rf"(?P<v1>{_NUM})(?:\s?[~∼〜\-–]\s?(?P<v2>{_NUM}))?"

_DURATION_UNITS = {
    "개월": "month", "달": "month", "주일": "week", "주": "week", "일": "day",
    "시간": "hour", "분": "minute", "초": "second", "년": "year",
}
_COUNTERS = ("개", "판", "장", "조각", "명", "회", "건", "매", "박스", "잔", "인분", "세트",
             "봉지", "병", "캔", "kg", "g", "ml")

# Comparison words written right after a value.  "넘다" does not say whether the
# boundary is included, so it is kept as its own operator instead of guessing.
_ATTACHED_OPERATOR = re.compile(
    r"\s?(?:(?P<op>이상(?![하한해했])|이하|초과|미만|이내)"
    r"|(?:(?:이|가|을|를)\s?)?(?P<over>넘(?:게|는|으면|어|은|을|었|지)?))"
)
_APPROX_SUFFIX = re.compile(r"\s?(?P<approx>정도|쯤|가량|남짓|안팎|내외)")
_APPROX_PREFIX = re.compile(r"(?:약|대략)\s?$")
_OPERATORS = {"이상": "gte", "이하": "lte", "초과": "gt", "미만": "lt", "이내": "lte"}

# Standalone comparison words (no adjacent digit value).  "이상" is excluded
# because it also means "strange"; "넘다" is excluded because it also means
# "to fall / cross".
_STANDALONE_COMPARISON = re.compile(r"(?P<op>초과|미만|이하|이내)")

# Cue spans are capped so unspaced text ("배달불가지역이라고뜨는데") does not swallow
# the rest of the sentence.
_NEGATION = re.compile(
    r"않[가-힣]{0,3}"
    r"|(?<![가-힣])못(?=\s?[가-힣])"
    r"|없[가-힣]{0,3}"
    r"|아니[가-힣]{0,2}|아닌|아냐"
    r"|불가(?:능)?"
    r"|(?<![가-힣])안(?=\s[가-힣]|돼|되)"
)

_VAGUE_QUANTITY = re.compile(
    r"(?:한두|두세|두어|서너|너덧|몇|여러)\s?(?:개|판|장|번|명|일|시간|달|주|분|조각|박스|잔|인분|세트)"
)
_WORD_NUMERAL = re.compile(
    r"(?<![가-힣])(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무)\s?(?:개|판|장|명|조각|박스|잔|세트|달|시간)"
    r"(?=$|[^가-힣]|만|도|은|는|이|을|를|에|씩|까지|짜리)"
    r"|(?<![가-힣\d])[일이삼사오육칠팔구십백천만]{2,}\s?원"
)
_DIGIT_RUN = re.compile(r"\d+")


def _to_number(text: str) -> int | float:
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:  # pragma: no cover - regex guarantees digits
        raise ValueError(text) from exc
    return int(value) if value == value.to_integral_value() else float(value)


def _scaled(text: str, multiplier: int) -> int | float:
    value = Decimal(text.replace(",", "")) * multiplier
    return int(value) if value == value.to_integral_value() else float(value)


def _value(m: re.Match[str], multiplier: int = 1) -> tuple[Any, str | None]:
    v1 = _scaled(m.group("v1"), multiplier)
    if m.group("v2"):
        return {"min": v1, "max": _scaled(m.group("v2"), multiplier)}, "range"
    return v1, None


Builder = Callable[[re.Match[str]], tuple[Any, str | None, str | None] | None]


def _date_full(m: re.Match[str]) -> tuple[Any, str | None, str | None] | None:
    year, month, day = int(m.group("y")), int(m.group("m")), int(m.group("d"))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return {"year": year, "month": month, "day": day}, None, None


def _date_two_digit_year(m: re.Match[str]) -> tuple[Any, str | None, str | None] | None:
    month, day = int(m.group("m")), int(m.group("d"))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    # The century is not inferred; the raw year stays in raw_text.
    return {"year": None, "month": month, "day": day}, None, None


def _date_year_month(m: re.Match[str]) -> tuple[Any, str | None, str | None] | None:
    month = int(m.group("m"))
    if not 1 <= month <= 12:
        return None
    return {"year": int(m.group("y")), "month": month, "day": None}, None, None


def _date_month_day(m: re.Match[str]) -> tuple[Any, str | None, str | None] | None:
    month, day = int(m.group("m")), int(m.group("d"))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return {"year": None, "month": month, "day": day}, None, None


def _date_year(m: re.Match[str]) -> tuple[Any, str | None, str | None] | None:
    return {"year": int(m.group("y")), "month": None, "day": None}, None, None


def _duration(m: re.Match[str]) -> tuple[Any, str | None, str | None]:
    value, op = _value(m)
    return value, _DURATION_UNITS[m.group("u")], op


def _ratio(m: re.Match[str]) -> tuple[Any, str | None, str | None]:
    value, op = _value(m)
    return value, "percent", op


def _amount_compound(m: re.Match[str]) -> tuple[Any, str | None, str | None]:
    return int(m.group("man")) * 10000 + int(m.group("cheon")) * 1000, "KRW", None


def _amount(m: re.Match[str]) -> tuple[Any, str | None, str | None]:
    multiplier = {"만": 10000, "천": 1000}.get(m.group("mul") or "", 1)
    value, op = _value(m, multiplier)
    return value, "KRW", op


def _quantity(m: re.Match[str]) -> tuple[Any, str | None, str | None]:
    value, op = _value(m)
    return value, m.group("u"), op


_D = r"(?<!\d)"
_PATTERNS: tuple[tuple[ConstraintType, re.Pattern[str], Builder], ...] = (
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<y>\d{{4}})\s?년\s?(?P<m>\d{{1,2}})\s?월\s?(?P<d>\d{{1,2}})\s?일"), _date_full),
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<y>\d{{4}})[-./](?P<m>\d{{1,2}})[-./](?P<d>\d{{1,2}})(?!\d)"), _date_full),
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<y>\d{{2}})\s?년\s?(?P<m>\d{{1,2}})\s?월\s?(?P<d>\d{{1,2}})\s?일"), _date_two_digit_year),
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<y>\d{{4}})\s?년\s?(?P<m>\d{{1,2}})\s?월(?!\s?\d)"), _date_year_month),
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<m>\d{{1,2}})\s?월\s?(?P<d>\d{{1,2}})\s?일"), _date_month_day),
    (ConstraintType.DATE, re.compile(rf"{_D}(?P<y>\d{{4}})\s?년(?!\s?(?:간|동안|\d))"), _date_year),
    (ConstraintType.DURATION, re.compile(rf"{_VALUE}\s?(?P<u>개월|주일|시간|달|주|일|분|초|년)(?:간)?"), _duration),
    (ConstraintType.RATIO, re.compile(rf"{_VALUE}\s?(?:%|％|퍼센트|프로)"), _ratio),
    (ConstraintType.AMOUNT, re.compile(rf"{_D}(?P<man>\d+)\s?만\s?(?P<cheon>\d)\s?천\s?원"), _amount_compound),
    (ConstraintType.AMOUNT, re.compile(rf"{_VALUE}\s?(?P<mul>만|천)?\s?원"), _amount),
    (ConstraintType.QUANTITY, re.compile(rf"{_VALUE}\s?(?P<u>{'|'.join(_COUNTERS)})(?![a-zA-Z])"), _quantity),
)


def _free(occupied: list[bool], start: int, end: int) -> bool:
    return not any(occupied[start:end])


def _make(ctype: ConstraintType, text: str, start: int, end: int, value: Any,
          unit: str | None, operator: str | None) -> ExplicitConstraint:
    span = text[start:end]
    return ExplicitConstraint(
        constraint_type=ctype, raw_text=span, source_span=span,
        start_offset=start, end_offset=end,
        original_start_offset=start, original_end_offset=end,
        normalized_value=value, unit=unit, operator=operator,
    )


def extract_constraints(text: str) -> tuple[list[ExplicitConstraint], list[str]]:
    """Return constraints (sorted by offset) and warning codes for ``text``."""
    occupied = [False] * len(text)
    found: list[ExplicitConstraint] = []
    warnings: list[str] = []

    for ctype, pattern, build in _PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span()
            if not _free(occupied, start, end):
                continue
            built = build(m)
            if built is None:
                continue
            value, unit, operator = built
            if ctype is not ConstraintType.DATE and operator is None:
                op = _ATTACHED_OPERATOR.match(text, end)
                if op and _free(occupied, end, op.end()):
                    operator = _OPERATORS[op.group("op")] if op.group("op") else "exceeds_unspecified"
                    end = op.end()
                else:
                    approx = _APPROX_SUFFIX.match(text, end)
                    prefix = _APPROX_PREFIX.search(text, 0, start)
                    if approx and _free(occupied, end, approx.end()):
                        operator, end = "approx", approx.end()
                    elif prefix and _free(occupied, prefix.start(), start):
                        operator, start = "approx", prefix.start()
            if ctype is ConstraintType.DATE and unit is None and value.get("year") is None \
                    and re.match(r"\d{2}\s?년", m.group(0)):
                warnings.append("two_digit_year_not_expanded")
            if ctype is ConstraintType.DURATION and unit == "day":
                warnings.append("day_count_may_be_calendar_day")
            for i in range(start, end):
                occupied[i] = True
            found.append(_make(ctype, text, start, end, value, unit, operator))

    for m in _STANDALONE_COMPARISON.finditer(text):
        if _free(occupied, *m.span()):
            for i in range(*m.span()):
                occupied[i] = True
            found.append(_make(ConstraintType.COMPARISON, text, m.start(), m.end(), None, None,
                               _OPERATORS[m.group("op")]))

    negation_found = False
    for m in _NEGATION.finditer(text):
        if _free(occupied, *m.span()):
            negation_found = True
            found.append(_make(ConstraintType.NEGATION, text, m.start(), m.end(), None, None, None))
    if negation_found:
        warnings.append("negation_scope_unresolved")

    if _VAGUE_QUANTITY.search(text):
        warnings.append("vague_quantity_not_normalized")
    if _WORD_NUMERAL.search(text):
        warnings.append("word_numeral_not_normalized")
    covered = [False] * len(text)
    for c in found:
        for i in range(c.start_offset, c.end_offset):
            covered[i] = True
    if any(not any(covered[m.start():m.end()]) for m in _DIGIT_RUN.finditer(text)):
        warnings.append("unitless_number_not_typed")

    found.sort(key=lambda c: (c.start_offset, c.end_offset))
    return found, list(dict.fromkeys(warnings))
