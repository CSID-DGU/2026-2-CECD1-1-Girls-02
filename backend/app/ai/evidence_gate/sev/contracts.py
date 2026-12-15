"""SEV (Selective Evidence Verification) input / output contracts.

SEV-local on purpose: the Lite session owns ``evidence_gate/contracts.py`` and is still changing it.
``SevDecision`` uses the same three values as ``evidence_gate.contracts.GateDecision`` so a later
adapter is a value-for-value mapping.  Lite's real output (ECM signals, UNCERTAIN reasons) enters
through the optional fields of :class:`SevRequest`; SEV runs without them.

SEV is a verifier, not an answer generator.  ``SUFFICIENT`` means "an answer grounded only in the
given official evidence is possible"; whether an answer is sent automatically is decided above SEV.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
import hashlib
from typing import Any

SEV_CONTRACT_VERSION = "sev-contracts-0.1"


class SevDecision(StrEnum):
    SUFFICIENT = "SUFFICIENT"
    UNCERTAIN = "UNCERTAIN"
    INSUFFICIENT = "INSUFFICIENT"


class AnswerMode(StrEnum):
    DIRECT = "DIRECT"
    CONDITIONAL = "CONDITIONAL"
    NONE = "NONE"


REASON_CODES = frozenset({
    "ANSWER_PRESENT", "NEGATIVE_ANSWER", "CONDITIONAL_ANSWER", "DOCUMENT_ONLY_RESTRICTION", "MULTI_EVIDENCE",
    "MISSING_INFORMATION", "TARGET_MISMATCH", "CONDITION_MISMATCH", "POLICY_CONFLICT", "PERSONAL_DATA_REQUIRED",
    "OFF_TOPIC", "AMBIGUOUS",
})

# decision -> answer modes that are consistent with it
CONSISTENT_MODES = {
    SevDecision.SUFFICIENT: frozenset({AnswerMode.DIRECT, AnswerMode.CONDITIONAL}),
    SevDecision.INSUFFICIENT: frozenset({AnswerMode.NONE}),
    SevDecision.UNCERTAIN: frozenset({AnswerMode.NONE, AnswerMode.CONDITIONAL}),
}


class SevStatus(StrEnum):
    """How the verification ended (independent of the decision)."""

    OK = "OK"                          # valid response, decision taken from the model
    DOWNGRADED = "DOWNGRADED"          # parsed, but a validation rule forced UNCERTAIN
    INVALID_RESPONSE = "INVALID_RESPONSE"  # unparsable / missing fields / bad enums -> UNCERTAIN
    TRANSPORT_ERROR = "TRANSPORT_ERROR"    # timeout, connection, HTTP error -> UNCERTAIN


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvidenceCandidate:
    """One official evidence candidate.  Upstream must already have applied the official-evidence
    eligibility policy (``build_official_context``); SEV refuses anything not marked official."""

    evidence_id: str
    text: str
    document_id: str | None = None
    source_scope: str = "official"
    relevance_score: float | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("evidence_id must be non-empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError(f"evidence {self.evidence_id!r} has no text")
        if self.source_scope != "official":
            raise ValueError(f"evidence {self.evidence_id!r} is not official evidence; SEV never verifies other sources")

    @property
    def text_sha256(self) -> str:
        return sha256_text(self.text)


@dataclass(frozen=True)
class SevRequest:
    query_id: str
    query: str
    evidence: tuple[EvidenceCandidate, ...]
    # optional Lite signals: never required, never treated as verified facts
    ecm_signals: Mapping[str, Any] | None = None
    uncertain_reasons: tuple[str, ...] = ()
    explicit_conditions: tuple[str, ...] = ()
    evidence_mode: str = "E0"  # Evidence Composer mode that produced ``evidence`` (part of the cache key)

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be non-empty")
        ids = [e.evidence_id for e in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate evidence_id in request")

    @property
    def uses_lite_signals(self) -> bool:
        return bool(self.ecm_signals or self.uncertain_reasons or self.explicit_conditions)


@dataclass(frozen=True)
class SevQuote:
    evidence_id: str
    quote: str
    id_known: bool
    quote_found: bool | None  # None: the prompt version does not ask for quotes
    match: str | None = None  # "exact" | "whitespace_normalized" | None


@dataclass(frozen=True)
class ValidationReport:
    json_parsed: bool
    required_fields_present: bool
    enums_valid: bool
    evidence_ids_valid: bool
    quotes_verified: bool | None
    sufficient_has_evidence: bool | None
    mode_consistent: bool
    failures: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def schema_valid(self) -> bool:
        return self.json_parsed and self.required_fields_present and self.enums_valid


@dataclass(frozen=True)
class SevResult:
    """Final, validated SEV output.  ``model_decision`` is what the model said; ``decision`` is what
    SEV reports after validation (fail-safe: never more permissive than the model)."""

    query_id: str
    decision: SevDecision
    answer_mode: AnswerMode
    status: SevStatus
    model_decision: str | None
    reason_codes: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    applicable_conditions: tuple[str, ...] = ()
    evidence: tuple[SevQuote, ...] = ()
    reason: str = ""
    validation: ValidationReport | None = None
    supported_evidence_ids: tuple[str, ...] = ()  # validated ids used for a SUFFICIENT decision
    error: str | None = None
    attempts: int = 0
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    total_ms: float | None = None
    done_reason: str | None = None
    raw_response: str | None = None
    note: str = field(default="quote checks prove the quote exists in the evidence, not that the evidence is sufficient")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
