"""Scope Validator (Phase 3.2a): target-mismatch *signals* from a multi-vector alignment.

Inputs are the alignment the multi-vector matcher already computed for the relevance score
(per query token: best similarity in the chunk and where it is) and the offline KB IDF table.
Nothing is re-encoded.  Three signals, all kept separate from the unchanged relevance score:

* SV-1 ``weighted_relevance_score`` = sum(w_i * s_i) / sum(w_i)
* SV-2a ``important_token_coverage`` = sum(w_i * [s_i >= tau]) / sum(w_i)
* SV-2b ``top_important_coverage``   = share of the top-k weight tokens with s_i >= tau
* SV-2c ``weakest_important_similarity`` = min s_i over the top-k weight tokens

w_i is the token importance (IDF for content tokens, 0 for special and punctuation tokens).

Whether these signals decide applicability was not validated, so the result never says MATCH or
MISMATCH: ``applicability`` is UNKNOWN, ``mismatch_candidate`` marks a top-k important token
aligned below ``tau``, and ``uncertainty_reasons`` lists why the signal may be unreliable.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from ..contracts import ApplicabilityStatus, ScopeAssessment, WeakAlignment
from .idf import IdfTable
from .importance import token_importance, top_important

Offset = tuple[int, int] | None


class AlignmentLike(Protocol):
    """What the validator reads from ``rag.app.semantic.multivector.MultiVectorAlignment``."""

    chunk_id: str
    relevance_score: float
    query_token_ids: Sequence[int]
    query_tokens: Sequence[str]
    query_token_offsets: Sequence[Offset]
    query_token_is_special: Sequence[bool]
    token_max_similarity: Sequence[float]
    matched_document_token: Sequence[str]
    matched_document_token_offset: Sequence[Offset]
    query_truncated: bool
    document_truncated: bool


@dataclass(frozen=True)
class ScopeConfig:
    """Experimental defaults; not a validated decision policy (see the Phase 3.2a report)."""

    token_threshold: float = 0.5
    top_k: int = 3
    oov_policy: str = "formula"


def assess(alignment: AlignmentLike, idf: IdfTable, config: ScopeConfig = ScopeConfig(),
           *, idf_problems: Sequence[str] = ()) -> ScopeAssessment:
    t0 = perf_counter()
    sims = list(alignment.token_max_similarity)
    n = len(alignment.query_token_ids)
    if not (len(sims) == len(alignment.query_tokens) == len(alignment.query_token_is_special) == n):
        raise ValueError("alignment fields have different lengths")
    imp = token_importance(alignment.query_token_ids, alignment.query_tokens, alignment.query_token_is_special, idf,
                           oov_policy=config.oov_policy)
    weights = [t.weight for t in imp]
    reasons = list(idf_problems)
    if alignment.query_truncated:
        reasons.append("query_truncated")
    if alignment.document_truncated:
        reasons.append("document_truncated")
    oov = sum(1 for t in imp if t.in_kb is False)
    if oov:
        reasons.append(f"query_tokens_out_of_kb:{oov}")
    total = sum(weights)
    positions = tuple(alignment.matched_document_token_offset)
    if total <= 0:
        return ScopeAssessment(
            chunk_id=alignment.chunk_id, relevance_score=alignment.relevance_score, weighted_relevance_score=None,
            important_token_coverage=None, top_important_coverage=None, weakest_important_similarity=None,
            token_importance=tuple(weights), matched_document_positions=positions,
            applicability=ApplicabilityStatus.UNKNOWN, uncertainty_reasons=tuple([*reasons, "no_weighted_tokens"]),
            latency_ms=(perf_counter() - t0) * 1000)
    tau = config.token_threshold
    weighted = sum(w * s for w, s in zip(weights, sims)) / total
    coverage = sum(w for w, s in zip(weights, sims) if s >= tau) / total
    top = top_important(imp, config.top_k)
    top_cov = sum(1 for i in top if sims[i] >= tau) / len(top)
    weakest = min(sims[i] for i in top)
    weak_idx = sorted((i for i in range(n) if weights[i] > 0 and sims[i] < tau), key=lambda i: (-weights[i], i))
    weak = tuple(WeakAlignment(alignment.query_tokens[i], alignment.query_token_offsets[i], round(sims[i], 6), round(weights[i], 6),
                               alignment.matched_document_token[i], alignment.matched_document_token_offset[i]) for i in weak_idx)
    candidate = any(sims[i] < tau for i in top)
    if candidate:
        reasons.append("important_token_weakly_aligned")
    if len(top) < config.top_k:
        reasons.append("few_weighted_tokens")
    return ScopeAssessment(
        chunk_id=alignment.chunk_id, relevance_score=alignment.relevance_score, weighted_relevance_score=weighted,
        important_token_coverage=coverage, top_important_coverage=top_cov, weakest_important_similarity=weakest,
        weak_alignment_tokens=weak, token_importance=tuple(weights), matched_document_positions=positions,
        mismatch_candidate=candidate, applicability=ApplicabilityStatus.UNKNOWN, uncertainty_reasons=tuple(reasons),
        latency_ms=(perf_counter() - t0) * 1000)
