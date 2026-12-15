"""FEG -> SEV handoff (Lite side).  Builds what SEV needs for an UNCERTAIN decision; calls no model.

The SEV verifier itself lives in ``evidence_gate/sev/`` (separate work).  This module does not import
it: :meth:`SevHandoff.request_fields` returns plain keyword arguments named after that package's
``SevRequest`` / ``EvidenceCandidate`` fields, so the adapter is a one-line construction.

Responsibility boundary (enforced by :func:`apply_sev_verdict`):
* SEV is consulted only for UNCERTAIN; SUFFICIENT and INSUFFICIENT from FEG are not sent to SEV.
* Only official-eligible candidates that FEG/CDC kept are handed over; SEV cannot add evidence.
  A SUFFICIENT verdict must cite ids from those candidates, otherwise it is ignored (stays UNCERTAIN).
* Guardrail, routing, customer/admin permission and the official-evidence policy run before
  ACE-Gate; SEV neither sees nor overrides them.
* Without SEV (``verdict=None``) UNCERTAIN stays UNCERTAIN and the caller applies the existing
  fallback / handoff policy.
* ECM signals are hints, not verified facts; a token alignment is never an answer span.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .contracts import GateDecision
from .ecm import (
    CONSTRAINT_RELATION,
    FAQ_ANSWER,
    FAQ_QUESTION,
    MV,
    SV1,
    VALUE_IN_EVIDENCE,
    EvidenceRow,
)

SEV_HANDOFF_VERSION = "ace-sev-handoff-0.1"
SIGNAL_KEYS = (MV, SV1, FAQ_QUESTION, FAQ_ANSWER, VALUE_IN_EVIDENCE, CONSTRAINT_RELATION)


@dataclass(frozen=True)
class SevHandoff:
    query_id: str
    query: str
    candidates: tuple[tuple[str, str, str, float | None], ...]  # (evidence_id, document_id, text, feg score)
    signals: dict[str, dict[str, Any]]                         # evidence_id -> ECM feature dicts (with status)
    uncertain_reasons: tuple[str, ...]
    potential_condition_mismatch: tuple[str, ...]              # evidence ids whose question value was not found
    insufficiency_suspicions: tuple[str, ...]
    explicit_conditions: tuple[str, ...]                       # QRE-Lite spans of the question
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def candidate_ids(self) -> frozenset[str]:
        return frozenset(c[0] for c in self.candidates)

    def request_fields(self) -> dict[str, Any]:
        """Keyword arguments for ``evidence_gate.sev.SevRequest`` (evidence given as dicts)."""
        return {"query_id": self.query_id, "query": self.query,
                "evidence": [{"evidence_id": e, "text": t, "document_id": d, "source_scope": "official", "relevance_score": s}
                             for e, d, t, s in self.candidates],
                "ecm_signals": {"per_evidence": self.signals, "potential_condition_mismatch": list(self.potential_condition_mismatch),
                                "insufficiency_suspicions": list(self.insufficiency_suspicions), "versions": self.versions},
                "uncertain_reasons": self.uncertain_reasons, "explicit_conditions": self.explicit_conditions}


def build_handoff(query_id: str, query: str, rows: Sequence[EvidenceRow], selected: Sequence[str],
                  scores: dict[str, float | None], reasons: Sequence[str], explicit_conditions: Sequence[str],
                  texts: dict[str, str], versions: dict[str, str] | None = None) -> SevHandoff:
    keep = [r for r in rows if r.evidence_id in set(selected) and r.official_eligible]
    return SevHandoff(
        query_id=query_id, query=query,
        candidates=tuple((r.evidence_id, r.document_id, texts[r.evidence_id], scores.get(r.evidence_id)) for r in keep),
        signals={r.evidence_id: {k: r.features[k].to_dict() for k in SIGNAL_KEYS if k in r.features} for r in keep},
        uncertain_reasons=tuple(reasons),
        potential_condition_mismatch=tuple(r.evidence_id for r in keep if r.value(VALUE_IN_EVIDENCE) == 0),
        insufficiency_suspicions=tuple(x for x in reasons if x.startswith("risk:") or x == "score_between_thresholds"),
        explicit_conditions=tuple(explicit_conditions),
        versions={**(versions or {}), "sev_handoff": SEV_HANDOFF_VERSION})


def apply_sev_verdict(feg_decision: GateDecision, handoff: SevHandoff | None, verdict: str | None,
                      supporting_ids: Sequence[str] = ()) -> tuple[GateDecision, str]:
    """Combine FEG with an (optional) SEV verdict under the responsibility boundary above."""
    if feg_decision is not GateDecision.UNCERTAIN:
        return feg_decision, "sev_not_consulted"
    if handoff is None or verdict is None:
        return GateDecision.UNCERTAIN, "sev_not_connected"
    decision = GateDecision(verdict)
    if decision is GateDecision.SUFFICIENT:
        if not supporting_ids or not set(supporting_ids) <= handoff.candidate_ids:
            return GateDecision.UNCERTAIN, "sev_support_outside_candidates_ignored"
        return GateDecision.SUFFICIENT, "sev_verified"
    return decision, "sev_verdict"
