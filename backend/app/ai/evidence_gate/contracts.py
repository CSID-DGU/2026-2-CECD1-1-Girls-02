"""ACE-Gate shared data contracts (model independent).

These types are the minimum shared vocabulary for QRE-Lite, the future ECM
(Evidence Coverage Matcher), FEG and Decision Trace.  They do not depend on the
Semantic Matcher choice (Korean extractive QA or BGE-M3 multi-vector) and they
carry no judgement logic: deciding a CoverageStatus or a GateDecision is the job
of modules that are not implemented yet.

Definitions are documented in ``docs/ace-gate/phase3-common-contracts.md``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

CONTRACT_VERSION = "ace-contracts-0.2"  # 0.2: ApplicabilityStatus, ScopeAssessment, WeakAlignment


class CoverageStatus(StrEnum):
    """How one piece of evidence relates to what the question needs.

    SUPPORTED: the evidence lets us decide the answer for the asked target and
        scope.  A clear negative answer, or a statement that refutes the user's
        premise, is SUPPORTED as well.
    MISSING: the needed information is not in the evidence.  Sharing words or the
        topic only is MISSING.  Evidence whose rule is scoped to a different
        target or condition is also MISSING for this question (it does not
        contradict anything; it just does not answer).
    UNKNOWN: whether the evidence resolves the need cannot be decided, e.g. the
        meaning or the applicable scope is unclear.
    CONFLICT: within the same applicable scope, pieces of evidence state facts
        that cannot both hold.  A user condition that differs from a policy
        condition is not CONFLICT.
    """

    SUPPORTED = "SUPPORTED"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


class GateDecision(StrEnum):
    """Final evidence-gate verdict for a question and its evidence set.

    SUFFICIENT: some evidence set settles everything the question needs.
    UNCERTAIN: it cannot be settled automatically (UNKNOWN or CONFLICT remains);
        the caller should verify or hand off.
    INSUFFICIENT: the needed information is not in the evidence.

    Not to be confused with ``rag.evaluation.experiment_ace.GateDecision``, the
    evaluation harness record (selected chunks, trace, latency).
    """

    SUFFICIENT = "SUFFICIENT"
    UNCERTAIN = "UNCERTAIN"
    INSUFFICIENT = "INSUFFICIENT"


class ApplicabilityStatus(StrEnum):
    """Whether a piece of evidence is scoped to the target the question asks about.

    Independent of :class:`CoverageStatus`: coverage says whether the needed information is
    there, applicability whether the evidence's rule applies to the asked target at all.

    MATCH: the evidence applies to the asked target.
    MISMATCH: the evidence is scoped to a different target (product, member grade, channel,
        policy period ...).
    UNKNOWN: not decided.  The Phase 3.2a Scope Validator always returns UNKNOWN: its signals
        (token alignment, KB IDF) are not validated as a MATCH/MISMATCH decision, so it reports a
        mismatch *candidate* and its reasons and leaves the decision to the ECM policy.
    """

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    UNKNOWN = "UNKNOWN"


class ConstraintType(StrEnum):
    AMOUNT = "AMOUNT"
    QUANTITY = "QUANTITY"
    DATE = "DATE"
    DURATION = "DURATION"
    RATIO = "RATIO"
    COMPARISON = "COMPARISON"
    NEGATION = "NEGATION"


@dataclass(frozen=True)
class ExplicitConstraint:
    """A condition stated literally in the question.

    Offsets: ``start_offset``/``end_offset`` index ``QueryAnalysis.normalized_query``
    and ``source_span`` is that slice.  ``original_start_offset``/
    ``original_end_offset`` index ``QueryAnalysis.original_query`` and
    ``raw_text`` is that slice, so the user's own characters are kept.

    ``operator`` only records an operator written next to the value (or the
    cue kind for NEGATION).  It never says what the constraint applies to.
    """

    constraint_type: ConstraintType
    raw_text: str
    source_span: str
    start_offset: int
    end_offset: int
    original_start_offset: int
    original_end_offset: int
    normalized_value: Any = None
    unit: str | None = None
    operator: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_type": str(self.constraint_type),
            "raw_text": self.raw_text,
            "normalized_value": self.normalized_value,
            "unit": self.unit,
            "operator": self.operator,
            "source_span": self.source_span,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "original_start_offset": self.original_start_offset,
            "original_end_offset": self.original_end_offset,
        }


@dataclass(frozen=True)
class QueryAnalysis:
    """QRE-Lite output handed to ECM.  An empty constraint list is normal input."""

    original_query: str
    normalized_query: str
    explicit_constraints: tuple[ExplicitConstraint, ...] = ()
    warnings: tuple[str, ...] = ()
    version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "explicit_constraints": [c.to_dict() for c in self.explicit_constraints],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class EvidenceSpan:
    """A verbatim span of a retrieved chunk.

    Offsets index the chunk text exactly as retrieval returned it.  Use
    :meth:`check` to confirm the span really exists in that text before it is
    used as evidence.
    """

    chunk_id: str
    document_id: str
    text: str
    start_offset: int
    end_offset: int
    source_sha256: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError("EvidenceSpan offsets must satisfy 0 <= start <= end")
        if self.end_offset - self.start_offset != len(self.text):
            raise ValueError("EvidenceSpan text length does not match its offsets")

    def check(self, source_text: str) -> list[str]:
        """Return problems found against ``source_text``; an empty list means grounded."""
        problems: list[str] = []
        if self.source_sha256 is not None:
            actual = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
            if actual != self.source_sha256:
                problems.append("source_sha256_mismatch")
        if self.end_offset > len(source_text):
            problems.append("offset_out_of_range")
        elif source_text[self.start_offset:self.end_offset] != self.text:
            problems.append("text_not_at_offsets" if self.text in source_text else "text_not_in_source")
        return problems

    def is_grounded_in(self, source_text: str) -> bool:
        return not self.check(source_text)


@dataclass(frozen=True)
class WeakAlignment:
    """An important query token whose best match in the chunk is weak.

    Offsets: ``query_offset`` indexes the original query, ``matched_document_offset`` the chunk
    text; ``None`` when the tokenizer gives no exact position.  The matched position is only the
    most similar token, not evidence that answers the question.
    """

    query_token: str
    query_offset: tuple[int, int] | None
    similarity: float
    importance: float
    matched_document_token: str
    matched_document_offset: tuple[int, int] | None

    def to_dict(self) -> dict[str, Any]:
        return {"query_token": self.query_token, "query_offset": list(self.query_offset) if self.query_offset else None,
                "similarity": self.similarity, "importance": self.importance,
                "matched_document_token": self.matched_document_token,
                "matched_document_offset": list(self.matched_document_offset) if self.matched_document_offset else None}


@dataclass(frozen=True)
class ScopeAssessment:
    """Scope Validator output for one query-chunk pair (signals, not a verdict).

    ``relevance_score`` is the unchanged multi-vector score.  ``weighted_relevance_score`` (SV-1)
    and the coverage signals (SV-2) are separate values computed from the same alignment.
    ``applicability`` stays UNKNOWN until an ECM policy is decided (see ApplicabilityStatus).
    """

    chunk_id: str
    relevance_score: float
    weighted_relevance_score: float | None
    important_token_coverage: float | None
    top_important_coverage: float | None
    weakest_important_similarity: float | None
    weak_alignment_tokens: tuple[WeakAlignment, ...] = ()
    token_importance: tuple[float, ...] = ()
    matched_document_positions: tuple[tuple[int, int] | None, ...] = ()
    mismatch_candidate: bool = False
    applicability: ApplicabilityStatus = ApplicabilityStatus.UNKNOWN
    uncertainty_reasons: tuple[str, ...] = ()
    latency_ms: float | None = None
    warnings: tuple[str, ...] = ()
    version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "chunk_id": self.chunk_id,
            "relevance_score": self.relevance_score,
            "weighted_relevance_score": self.weighted_relevance_score,
            "important_token_coverage": self.important_token_coverage,
            "top_important_coverage": self.top_important_coverage,
            "weakest_important_similarity": self.weakest_important_similarity,
            "weak_alignment_tokens": [w.to_dict() for w in self.weak_alignment_tokens],
            "token_importance": list(self.token_importance),
            "matched_document_positions": [list(p) if p else None for p in self.matched_document_positions],
            "mismatch_candidate": self.mismatch_candidate,
            "applicability": str(self.applicability),
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "latency_ms": self.latency_ms,
            "warnings": list(self.warnings),
        }

