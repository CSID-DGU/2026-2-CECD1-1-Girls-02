"""Deterministic evidence-sufficiency checks before customer draft generation.

This layer does not try to improve retrieval ranking.  It answers a narrower
question: may the retrieved official evidence be used for this inquiry at all?
Keeping the check independent from dense/RRF/reranker scores avoids treating
incomparable retrieval scores as a universal confidence value.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from app.ai.context import RetrievedChunk


class AnswerabilityDecision(StrEnum):
    GENERATE = "GENERATE"
    HANDOFF = "HANDOFF"


@dataclass(frozen=True)
class AnswerabilityAssessment:
    """Explain which retrieved chunks may become LLM context."""

    decision: AnswerabilityDecision
    inferred_categories: tuple[str, ...]
    eligible_hits: tuple[RetrievedChunk, ...]
    rejected_chunk_ids: tuple[str, ...]
    reason: str | None = None


# This is deliberately small and explainable.  Unknown wording is not forced
# into a category; retrieval can still serve an exact general-policy query.
_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("MEMBERSHIP", ("멤버십", "회원가입", "가입", "회원 등급", "스탬프", "VIP", "GOLD", "SILVER")),
    ("DELIVERY", ("배달", "배송")),
    ("FRANCHISE", ("창업", "가맹")),
    ("COUPON", ("쿠폰", "할인", "프로모션", "제휴")),
    ("ORDER", ("주문", "결제", "취소", "변경")),
    ("PRODUCT", ("메뉴", "피자", "토핑", "사이드", "핫소스", "치즈", "알레르기", "칼로리")),
)
_TERM_PATTERN = re.compile(r"[가-힣A-Za-z0-9]{2,}")
_TERM_SUFFIXES = ("으로", "에서", "에게", "까지", "부터", "처럼", "이라", "이나", "으로", "하고", "한테", "에는", "에는", "으로", "보다", "마다", "에게", "께서", "으로", "은", "는", "이", "가", "을", "를", "에", "도", "만", "와", "과", "로", "의")
_GENERIC_TERMS = frozenset({
    "궁금", "알려", "주세요", "무엇", "무슨", "어떻게", "어떤", "언제", "가능", "기준", "정책",
    "안내", "관련", "대해", "대한", "사용", "적용", "확인", "문의", "있나요", "없나요", "인가요",
})


_PREDICATE_ENDING = re.compile(
    r"(?:되나요|돼요|되죠|되는|됩니까|거죠|건가요|나요|까요|가요|하나요|해요|합니까|있나요|있어요|없나요|인가요|"
    r"줘요|주나요|내요|받아요|써도|시켜도|시키면|하면|으면|면|는데|은데|어요|아요|에요|예요|이요|요)$"
)
_PARTICLE = re.compile(r"(?:에서는|에서도|으로는|에서|에게|으로|에는|에도|까지|부터|처럼|보다|마다|만|은|는|이|가|을|를|에|도|와|과|로|의)$")
_WHITESPACE = re.compile(r"\s+")
_EVIDENCE_WORD = re.compile(r"[가-힣a-z0-9]{2,}")


def infer_query_categories(inquiry_text: str) -> tuple[str, ...]:
    """Infer only explicit business-domain hints from a customer inquiry."""
    # Browser, mobile keyboard, and copy/paste inputs can carry decomposed
    # Hangul (NFD) or zero-width characters.  Normalize before keyword
    # matching so an equivalent customer word never silently bypasses a gate.
    normalized = unicodedata.normalize("NFC", inquiry_text).replace("\u200b", "").casefold()
    # The first matching domain is the primary intent.  A delivery-order
    # question should search DELIVERY, not mix every ORDER document into its
    # answer context merely because the word "order" is present.
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(unicodedata.normalize("NFC", keyword).casefold() in normalized for keyword in keywords):
            return (category,)
    return ()


def _meaningful_terms(text: str) -> set[str]:
    """Extract a small, explainable set of Korean topic terms for grounding."""
    normalized = unicodedata.normalize("NFC", text).replace("\u200b", "").casefold()
    terms: set[str] = set()
    for matched in _TERM_PATTERN.findall(normalized):
        term = matched
        for suffix in _TERM_SUFFIXES:
            if term.endswith(suffix) and len(term) - len(suffix) >= 2:
                term = term[: -len(suffix)]
                break
        if term not in _GENERIC_TERMS:
            terms.add(term)
    return terms


def _has_topic_overlap(inquiry_text: str, hit: RetrievedChunk) -> bool:
    """Require the evidence itself to mention the inquiry's non-generic topic.

    Category metadata alone is too broad: a PRODUCT document about hot sauce
    must not be used to answer an unsupported question about a different pizza.
    Two topic matches are required where the inquiry supplies two or more
    terms; one is enough for a short, specific query such as "핫소스 기준".
    """
    # A2 (validated on the augmented dev GT): strip Korean predicate endings and
    # particles from each term, and match regardless of spacing.
    query_terms = set()
    for term in _meaningful_terms(inquiry_text):
        term = _stem_term(term)
        if len(term) >= 2 and term not in _GENERIC_TERMS:
            query_terms.add(term)
    if not query_terms:
        return False
    title = hit.metadata.get("title")
    evidence_text = f"{title if isinstance(title, str) else ''} {hit.text}"
    normalized_evidence = unicodedata.normalize("NFC", evidence_text).replace("​", "").casefold()
    squeezed_evidence = _WHITESPACE.sub("", normalized_evidence)
    evidence_words = set(_EVIDENCE_WORD.findall(normalized_evidence))
    matched = 0
    for term in query_terms:
        if term in normalized_evidence or term in squeezed_evidence:
            matched += 1
        elif len(term) >= 6:
            # A question typed without spaces ("포장주문에도멤버십쿠폰...") is one long
            # term; count up to two evidence words it contains.
            inner = {word for word in evidence_words if word in term and word not in _GENERIC_TERMS}
            matched += min(len(inner), 2)
    return matched >= min(2, len(query_terms))


def _stem_term(term: str) -> str:
    """Remove one predicate ending, then one particle, keeping at least two characters."""
    for pattern in (_PREDICATE_ENDING, _PARTICLE):
        stripped = pattern.sub("", term)
        if len(stripped) >= 2:
            term = stripped
    return term


def assess_answerability(
    inquiry_text: str, hits: Iterable[RetrievedChunk]
) -> AnswerabilityAssessment:
    """Remove category-mismatched hits and block generation when none remain.

    A category hint is a safety constraint, not a retrieval-rank adjustment.
    `GENERAL` stays eligible as the agreed fallback category for official
    documents that legitimately apply across business domains.
    """
    candidates = tuple(hits)
    inferred = infer_query_categories(inquiry_text)
    allowed = set(inferred) | {"GENERAL"}
    category_eligible: list[RetrievedChunk] = []
    rejected: list[str] = []
    for hit in candidates:
        category = hit.metadata.get("category")
        if not inferred or (
            isinstance(category, str) and category.strip().upper() in allowed
        ):
            category_eligible.append(hit)
        else:
            rejected.append(hit.chunk_id)

    if not category_eligible:
        return AnswerabilityAssessment(
            AnswerabilityDecision.HANDOFF,
            inferred,
            (),
            tuple(rejected),
            "질문 카테고리와 일치하는 공식 근거가 부족합니다.",
        )

    eligible = [hit for hit in category_eligible if _has_topic_overlap(inquiry_text, hit)]
    rejected.extend(hit.chunk_id for hit in category_eligible if hit not in eligible)
    if eligible:
        return AnswerabilityAssessment(
            AnswerabilityDecision.GENERATE,
            inferred,
            tuple(eligible),
            tuple(rejected),
        )
    return AnswerabilityAssessment(
        AnswerabilityDecision.HANDOFF,
        inferred,
        (),
        tuple(rejected),
        "질문의 핵심어를 뒷받침하는 공식 근거가 부족합니다.",
    )
