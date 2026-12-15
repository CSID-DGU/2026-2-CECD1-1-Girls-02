"""ECM (Evidence Coverage Matrix) — Lite: one row of verification signals per (query, evidence).

The name is kept from the ACE-Gate design, but this structure is an **Evidence Feature Matrix**:
it does not decide whether each information need of the question is covered.  It records what
was measured or extracted about each retrieved chunk so FEG can decide and a later SEV can verify.

Every value carries a status, so "not applicable", "unknown", "unsupported" and "failed" are never
collapsed into one value (and never into 0):

* MEASURED         a value was computed (``kind`` says whether it is a model score or an extracted fact)
* NOT_APPLICABLE   the feature does not apply (e.g. FAQ split for a policy section)
* UNKNOWN          applicable but could not be decided (e.g. a constraint relation was not established)
* UNSUPPORTED      the pipeline has no way to compute it for this input
* FAILED           computing it raised an error (see ``note``)

A token alignment is a semantic correspondence, never a verified answer span; evaluation labels
(Phase 2 coverage, counterfactual drafts) are never features.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

ECM_VERSION = "ace-ecm-lite-0.1"

# feature keys
DENSE = "dense_cosine"
MV = "mv_score"
SV1 = "sv1_score"
FAQ_STRUCTURE = "faq_structure"
FAQ_QUESTION = "faq_question_mv"
FAQ_ANSWER = "faq_answer_mv"
QUERY_VALUES = "query_value_constraints"
VALUE_IN_EVIDENCE = "query_value_in_evidence"
CONSTRAINT_RELATION = "constraint_relation"
QUERY_NEGATION = "query_negation"
EVIDENCE_CONSTRAINTS = "evidence_constraints"
OFFICIAL = "official_eligible"


class FeatureStatus(StrEnum):
    MEASURED = "MEASURED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"
    UNSUPPORTED = "UNSUPPORTED"
    FAILED = "FAILED"


class FeatureKind(StrEnum):
    SCORE = "measured_score"      # model similarity score
    FACT = "extracted_fact"       # literal extraction / document structure / metadata check
    ESTIMATE = "estimate"         # classifier output


@dataclass(frozen=True)
class Feature:
    value: Any
    status: FeatureStatus
    kind: FeatureKind
    note: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is FeatureStatus.MEASURED

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "status": str(self.status), "kind": str(self.kind), "note": self.note}


def measured(value: Any, kind: FeatureKind, note: str | None = None) -> Feature:
    return Feature(value, FeatureStatus.MEASURED, kind, note)


def missing(status: FeatureStatus, kind: FeatureKind, note: str) -> Feature:
    if status is FeatureStatus.MEASURED:
        raise ValueError("use measured() for measured values")
    return Feature(None, status, kind, note)


@dataclass
class EvidenceRow:
    query_id: str
    evidence_id: str
    document_id: str
    rank: int
    score_type: str
    features: dict[str, Feature] = field(default_factory=dict)
    truncated: bool = False
    failures: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)

    def value(self, key: str) -> Any:
        f = self.features.get(key)
        return f.value if f is not None and f.ok else None

    def status(self, key: str) -> FeatureStatus:
        f = self.features.get(key)
        return f.status if f is not None else FeatureStatus.UNSUPPORTED

    @property
    def official_eligible(self) -> bool:
        return self.value(OFFICIAL) is True

    def to_dict(self) -> dict[str, Any]:
        return {"query_id": self.query_id, "evidence_id": self.evidence_id, "document_id": self.document_id,
                "rank": self.rank, "score_type": self.score_type,
                "features": {k: f.to_dict() for k, f in sorted(self.features.items())},
                "truncated": self.truncated, "failures": list(self.failures), "trace": self.trace,
                "versions": {**self.versions, "ecm": ECM_VERSION}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EvidenceRow:
        feats = {k: Feature(f["value"], FeatureStatus(f["status"]), FeatureKind(f["kind"]), f.get("note"))
                 for k, f in d["features"].items()}
        return cls(d["query_id"], d["evidence_id"], d["document_id"], d["rank"], d["score_type"], feats,
                   d.get("truncated", False), list(d.get("failures", [])), dict(d.get("trace", {})),
                   {k: v for k, v in d.get("versions", {}).items() if k != "ecm"})


@dataclass
class EvidenceMatrix:
    query_id: str
    query: str
    rows: list[EvidenceRow]
    versions: dict[str, str] = field(default_factory=dict)

    def row(self, evidence_id: str) -> EvidenceRow:
        return next(r for r in self.rows if r.evidence_id == evidence_id)

    def to_dict(self) -> dict[str, Any]:
        return {"query_id": self.query_id, "rows": [r.to_dict() for r in self.rows],
                "versions": {**self.versions, "ecm": ECM_VERSION}}
