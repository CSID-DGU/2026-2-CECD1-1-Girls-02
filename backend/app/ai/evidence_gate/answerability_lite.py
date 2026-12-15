"""Answerability-Lite: FAQ question/answer split as optional FEG features.

Official FAQ chunks are written as ``카테고리: … 질문: … 답변: …``.  When a chunk has exactly one
``질문:`` marker followed by exactly one ``답변:`` marker the two parts are split by character
offsets; the multi-vector scores of each part come from the chunk's own (already computed) token
vectors.  Anything else (policy sections, continuation chunks, repeated markers) is not split:
NOT_APPLICABLE when the chunk is not an FAQ, UNKNOWN when it is an FAQ we cannot split.

A low answer-part score is not a rejection reason: these values are inputs to FEG only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ecm import (
    FAQ_ANSWER,
    FAQ_QUESTION,
    FAQ_STRUCTURE,
    Feature,
    FeatureKind,
    FeatureStatus,
    measured,
    missing,
)

QUESTION_MARK = "질문:"
ANSWER_MARK = "답변:"


@dataclass(frozen=True)
class FaqSegments:
    question: tuple[int, int]
    answer: tuple[int, int]


def faq_segments(text: str, *, is_faq: bool) -> tuple[FaqSegments | None, FeatureStatus, str | None]:
    q = [m.start() for m in re.finditer(re.escape(QUESTION_MARK), text)]
    a = [m.start() for m in re.finditer(re.escape(ANSWER_MARK), text)]
    if len(q) == 1 and len(a) == 1 and q[0] < a[0]:
        qs, qe = q[0] + len(QUESTION_MARK), a[0]
        as_, ae = a[0] + len(ANSWER_MARK), len(text)
        if text[qs:qe].strip() and text[as_:ae].strip():
            return FaqSegments((qs, qe), (as_, ae)), FeatureStatus.MEASURED, None
        return None, FeatureStatus.UNKNOWN, "empty FAQ part"
    if not is_faq and not q and not a:
        return None, FeatureStatus.NOT_APPLICABLE, "not an FAQ"
    return None, FeatureStatus.UNKNOWN, f"FAQ markers not splittable (질문:{len(q)}, 답변:{len(a)})"


def answerability_features(segments: FaqSegments | None, status: FeatureStatus, note: str | None,
                           question_score: float | None, answer_score: float | None) -> dict[str, Feature]:
    if segments is None:
        f = missing(status, FeatureKind.FACT, note or "no FAQ split")
        g = missing(status, FeatureKind.SCORE, note or "no FAQ split")
        return {FAQ_STRUCTURE: f, FAQ_QUESTION: g, FAQ_ANSWER: g}
    out = {FAQ_STRUCTURE: measured(True, FeatureKind.FACT)}
    for key, val in ((FAQ_QUESTION, question_score), (FAQ_ANSWER, answer_score)):
        out[key] = measured(val, FeatureKind.SCORE) if val is not None else missing(
            FeatureStatus.FAILED, FeatureKind.SCORE, "no token with an exact offset inside this part")
    return out
