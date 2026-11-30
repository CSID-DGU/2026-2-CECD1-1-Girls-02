"""Official-first conditional fallback to approved historical VOC cases.

The fallback runs only for an agent-reviewed inquiry draft, only after the
official answerability gate found no usable official evidence, and never for
the customer chatbot.  VOC cases are references for the human agent: they are
labelled separately in the prompt and never become policy evidence.

Score semantics (from ``ChromaDenseRetriever``): ``score = 1 / (1 + d)`` where
``d`` is Chroma's default squared-L2 distance between normalised BGE-M3
vectors, so ``cosine = 1 - d / 2``.  ``score >= 0.55`` is cosine ``>= ~0.64``.
The threshold is provisional (26 seed cases) and lives in settings.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from app.ai.answerability import _has_topic_overlap
from app.ai.context import RetrievedChunk
from app.ai.models import Evidence, EvidenceKind

VOC_USAGE = "AGENT_REFERENCE_ONLY"
VOC_AUTHORITY_LEVEL = "HISTORICAL_CASE"
_RESOLUTION_MARKER = "처리 요약:"
# Amounts, rates and dates in past cases are time-bound; a reference draft may
# state one only when the official evidence states the same value.
_TIME_BOUND_FACT = re.compile(
    r"\d[\d,]*\s*(?:원|%|퍼센트)|\d{1,2}\s*월\s*\d{1,2}\s*일|(?:19|20)\d{2}\s*년|\d{1,2}\s*/\s*\d{1,2}(?!\d)"
)


class FallbackReason(StrEnum):
    """Why the VOC fallback did or did not run; stored in the agent trace."""

    OFFICIAL_SUFFICIENT = "official_evidence_sufficient"
    RULE_HANDOFF = "rule_or_safety_handoff"
    OFFICIAL_RETRIEVAL_FAILED = "official_retrieval_failed"
    SAFETY_PRECHECK = "voc_safety_precheck"
    NOT_AGENT_DRAFT = "not_agent_draft_request"
    NOT_CONFIGURED = "voc_search_not_configured"
    COLLECTION_UNAVAILABLE = "voc_collection_unavailable"
    COLLECTION_EMPTY = "voc_collection_empty"
    SEARCH_ERROR = "voc_search_error"
    NO_RELEVANT_CASE = "voc_no_relevant_case"
    REFERENCES_FOUND = "voc_references_found"


class VocReferenceUnavailable(RuntimeError):
    """An expected VOC failure; the caller falls back to the normal handoff."""

    def __init__(self, reason: FallbackReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


@dataclass(frozen=True)
class VocFallbackSettings:
    """Tunable after full VOC ingestion and GT evaluation."""

    min_score: float = 0.55
    max_references: int = 3
    min_resolution_chars: int = 20
    # Brand isolation: every chunk records the collection it was indexed into.
    collection: str = "brand_a_voc_cases"

    def __post_init__(self) -> None:
        if not 0.0 < self.min_score < 1.0:
            raise ValueError("min_score must be between 0 and 1")
        if self.max_references < 1 or self.min_resolution_chars < 1:
            raise ValueError("max_references and min_resolution_chars must be positive")


@dataclass(frozen=True)
class VocAssessment:
    eligible_hits: tuple[RetrievedChunk, ...]
    rejected: tuple[tuple[str, str], ...]  # (chunk_id, reason)


def _metadata_rejection(metadata: Mapping[str, object], collection: str) -> str | None:
    """Re-apply the ingestion and filter policy at query time (defence in depth)."""
    expected = {
        "collection": collection,
        "knowledge_scope": "voc",
        "review_status": "APPROVED",
        "allowed_use": VOC_USAGE,
        "authority_level": VOC_AUTHORITY_LEVEL,
        "case_status": "READY_FOR_REVIEW",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            return f"metadata:{key}"
    if metadata.get("is_active") is not True:
        return "metadata:is_active"
    return None


def _resolution_of(text: str) -> str:
    _, marker, resolution = text.partition(_RESOLUTION_MARKER)
    return resolution.strip() if marker else ""


def assess_voc_references(
    inquiry_text: str, hits: Iterable[RetrievedChunk], settings: VocFallbackSettings
) -> VocAssessment:
    """Keep only cases that are permitted, similar, on-topic and have a real answer.

    A similarity score alone never qualifies a case: dense retrieval always
    returns neighbours, even for unrelated questions.
    """
    eligible: list[RetrievedChunk] = []
    rejected: list[tuple[str, str]] = []
    for hit in hits:
        reason = _metadata_rejection(hit.metadata, settings.collection)
        if reason is None and hit.score < settings.min_score:
            reason = "low_similarity"
        if reason is None and len(_resolution_of(hit.text)) < settings.min_resolution_chars:
            reason = "no_reusable_resolution"
        if reason is None and not _has_topic_overlap(inquiry_text, hit):
            reason = "no_topic_overlap"
        if reason is None and len(eligible) >= settings.max_references:
            reason = "over_reference_limit"
        if reason:
            rejected.append((hit.chunk_id, reason))
        else:
            eligible.append(hit)
    return VocAssessment(tuple(eligible), tuple(rejected))


def is_safety_risk(inquiry_text: str) -> bool:
    """Extra pre-check for the VOC path only, reusing the VOC ingestion safety terms.

    The main input guardrail runs first; this keeps a foreign-object or health
    complaint it missed from ever being drafted from historical cases.
    """
    from app.rag.pipeline.voc import _contains_high_risk

    return _contains_high_risk(inquiry_text, "")


def unsupported_time_bound_facts(draft_text: str, official_evidence: Iterable[Evidence]) -> list[str]:
    """Amounts/rates/dates in a reference draft that no official evidence states."""
    official_text = " ".join(item.excerpt for item in official_evidence)
    official = {re.sub(r"\s+", "", match) for match in _TIME_BOUND_FACT.findall(official_text)}
    return [match for match in _TIME_BOUND_FACT.findall(draft_text) if re.sub(r"\s+", "", match) not in official]


def build_voc_references(hits: Iterable[RetrievedChunk]) -> list[Evidence]:
    references = []
    for hit in hits:
        source_id = hit.metadata.get("source_id")
        title = hit.metadata.get("title")
        if isinstance(source_id, str) and source_id.strip() and isinstance(title, str):
            references.append(Evidence(source_id.strip(), title.strip(), hit.text.strip(), EvidenceKind.VOC_REFERENCE))
    return references


class VocReferenceSearch:
    """Lazily connected VOC search; failures become a typed fallback reason."""

    def __init__(self, connect: Callable[[], object]) -> None:
        self._connect = connect
        self._service: object | None = None

    def _ensure(self):
        if self._service is None:
            from rag.app.retrieval.voc import VocCollectionNotFoundError, VocSearchError

            try:
                self._service = self._connect()
            except VocCollectionNotFoundError as error:
                raise VocReferenceUnavailable(FallbackReason.COLLECTION_UNAVAILABLE) from error
            except (VocSearchError, OSError) as error:
                raise VocReferenceUnavailable(FallbackReason.SEARCH_ERROR) from error
        return self._service

    def search_voc(self, query: str, *, top_k: int) -> tuple[RetrievedChunk, ...]:
        from rag.app.retrieval.contracts import KnowledgeScope, SearchFilter, SearchRequest

        service = self._ensure()
        try:
            if service.count() == 0:  # type: ignore[attr-defined]
                raise VocReferenceUnavailable(FallbackReason.COLLECTION_EMPTY)
            response = service.search(  # type: ignore[attr-defined]
                SearchRequest(
                    query=query,
                    filters=SearchFilter(scope=KnowledgeScope.VOC, active_only=True),
                    top_k=top_k,
                    caller="agent_draft",
                )
            )
        except VocReferenceUnavailable:
            raise
        except Exception as error:
            # A dropped connection must not keep a broken client cached.
            self._service = None
            raise VocReferenceUnavailable(FallbackReason.SEARCH_ERROR) from error
        return tuple(
            RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                score=hit.score,
                metadata={**hit.metadata, "document_id": hit.metadata.get("document_id", hit.document_id)},
            )
            for hit in response.hits
        )
