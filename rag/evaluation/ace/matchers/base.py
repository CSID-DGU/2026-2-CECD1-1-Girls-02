"""Minimal common interface for semantic matcher candidates (experiment only, not the final ECM design).

A matcher receives the question text and the retrieved chunks (cache hit dicts with ``chunk_id``
and ``text``) and returns one :class:`MatcherOutput` per chunk.  Scores keep their native meaning:

* ``relevance_score``     similarity-type score (dense cosine, ColBERT late interaction).
* ``answerability_score`` only for extractive QA; ``best span score - null score`` when the
                          checkpoint was trained with no-answer examples, otherwise the raw best
                          span score (see ``warnings``).  Never a calibrated probability.
* ``no_answer_score``     the model's null (CLS) score, reported only when no-answer training is verified.

Unsupported outputs stay ``None`` / empty.  No score is forced into a shared probability scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Mapping, Protocol, Sequence


@dataclass
class MatcherOutput:
    chunk_id: str
    model_name: str
    relevance_score: float | None = None
    answerability_score: float | None = None
    no_answer_score: float | None = None
    candidate_spans: list[dict[str, Any]] = field(default_factory=list)  # {text, start, end, score}
    latency_ms: float | None = None  # share of the batch time, see matcher docstrings
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class SemanticMatcher(Protocol):
    name: str

    def load(self) -> dict[str, Any]:
        """Load the model; return load metadata (cold load seconds, device, revision, size)."""
        ...

    def match_batch(self, query: str, chunks: Sequence[Mapping[str, Any]]) -> list[MatcherOutput]: ...


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
