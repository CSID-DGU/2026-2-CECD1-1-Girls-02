"""Phase 3-C: SEV integration on top of ACE-Gate Lite (selector, evidence composer, decision fusion).

Pipeline (the Semantic Verifier and Output Validator are ``verifier.py`` / ``response_validation.py``)::

    FEG/CDC (Lite, unchanged) -> Verification Target Selector -> Evidence Composer
        -> Semantic Verifier -> Output Validator -> Decision Fusion

Rules kept here, independent of any model:

* The selector sees runtime signals only (FEG decision and score, thresholds, ECM observations, a
  risk score computed from those).  GT and SEV outputs are never selector inputs.
* The composer only takes official-eligible candidates that Lite already holds; SEV cannot add evidence.
* Fusion: SEV SUFFICIENT with verified evidence -> answer with exactly that evidence;
  SEV INSUFFICIENT -> reject; SEV UNCERTAIN (incl. invalid output / transport error) -> hold;
  SEV not called -> FEG decision unchanged.  A policy block (guardrail, privacy, official-evidence
  policy) always wins.  The evidence handed to the answer step is the SEV-verified set; CDC
  redundancy removal is not applied to it, so no verified evidence or stated condition is dropped.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .contracts import AnswerMode, SevDecision, SevResult, SevStatus

INTEGRATION_VERSION = "ace-sev-integration-0.1"


class Policy(StrEnum):
    P0 = "P0"  # no SEV
    P1 = "P1"  # UNCERTAIN only
    P2 = "P2"  # UNCERTAIN + SUFFICIENT near t_high
    P3 = "P3"  # UNCERTAIN + SUFFICIENT with high risk score
    P4 = "P4"  # decision-aware: SUFFICIENT->correction, UNCERTAIN->recovery, INSUFFICIENT->selective recovery
    P5 = "P5"  # SUFFICIENT + UNCERTAIN
    P6 = "P6"  # every question with official evidence


class Role(StrEnum):
    CORRECTION = "correction"            # FEG SUFFICIENT re-checked
    RECOVERY = "recovery"                # FEG UNCERTAIN verified
    SELECTIVE_RECOVERY = "selective_recovery"  # FEG INSUFFICIENT re-checked


@dataclass(frozen=True)
class SelectorInput:
    """Runtime-only view of one question after Lite."""
    query_id: str
    feg_decision: str                    # GateDecision value
    top_score: float | None
    t_low: float
    t_high: float
    has_official_evidence: bool = True
    risk: float | None = None            # decision-specific risk score from runtime signals (see evaluation)

    @property
    def margin_high(self) -> float | None:
        return None if self.top_score is None else self.top_score - self.t_high


@dataclass(frozen=True)
class SelectorConfig:
    boundary_margin: float = 0.0         # P2: SUFFICIENT with top_score - t_high <= margin is called
    risk_threshold: float = 1.0          # P3/P4: SUFFICIENT with risk >= threshold is called
    recovery_threshold: float = 1.0      # P4: INSUFFICIENT with risk >= threshold is called


@dataclass(frozen=True)
class Selection:
    call: bool
    role: Role | None
    reason: str


def _role(decision: str) -> Role:
    return {"SUFFICIENT": Role.CORRECTION, "UNCERTAIN": Role.RECOVERY}.get(decision, Role.SELECTIVE_RECOVERY)


def select(policy: Policy | str, x: SelectorInput, cfg: SelectorConfig = SelectorConfig()) -> Selection:
    policy = Policy(policy)
    d = x.feg_decision
    if policy is Policy.P0:
        return Selection(False, None, "policy_P0")
    if not x.has_official_evidence:
        return Selection(False, None, "no_official_evidence")
    if policy is Policy.P6:
        return Selection(True, _role(d), "all")
    if d == "UNCERTAIN":
        return Selection(True, Role.RECOVERY, "uncertain")
    if policy is Policy.P1:
        return Selection(False, None, "not_uncertain")
    if policy is Policy.P5:
        return Selection(d == "SUFFICIENT", Role.CORRECTION if d == "SUFFICIENT" else None, "sufficient_or_uncertain")
    if policy is Policy.P2:
        m = x.margin_high
        hit = d == "SUFFICIENT" and m is not None and m <= cfg.boundary_margin
        return Selection(hit, Role.CORRECTION if hit else None, "sufficient_near_t_high" if hit else "outside_boundary")
    risk = x.risk
    if d == "SUFFICIENT":
        hit = policy in (Policy.P3, Policy.P4) and risk is not None and risk >= cfg.risk_threshold
        return Selection(hit, Role.CORRECTION if hit else None, "sufficient_high_risk" if hit else "sufficient_low_risk")
    if policy is Policy.P4 and risk is not None and risk >= cfg.recovery_threshold:
        return Selection(True, Role.SELECTIVE_RECOVERY, "insufficient_recovery_risk")
    return Selection(False, None, "insufficient_skip")


# ---------------------------------------------------------------- evidence composer


class EvidenceMode(StrEnum):
    E0 = "E0"  # official Top-5 (every official-eligible candidate)
    E1 = "E1"  # Lite-selected evidence (CDC output); fallback: top-2 by FEG score
    E2 = "E2"  # E1 + up to ``extra`` alternative candidates from other documents


@dataclass(frozen=True)
class Candidate:
    evidence_id: str
    document_id: str
    text: str
    score: float | None = None           # FEG score (relevance estimate)


def compose(mode: EvidenceMode | str, candidates: Sequence[Candidate], lite_selected: Sequence[str], *,
            fallback: int = 2, extra: int = 2) -> tuple[Candidate, ...]:
    """``candidates``: official-eligible Lite candidates in retrieval order.  Never adds anything else."""
    mode = EvidenceMode(mode)
    if mode is EvidenceMode.E0:
        return tuple(candidates)
    by_id = {c.evidence_id: c for c in candidates}
    ranked = sorted(candidates, key=lambda c: -(c.score if c.score is not None else float("-inf")))
    base = [e for e in lite_selected if e in by_id] or [c.evidence_id for c in ranked[:fallback]]
    if mode is EvidenceMode.E2:
        docs = {by_id[e].document_id for e in base}
        for c in ranked:
            if extra <= 0:
                break
            if c.evidence_id not in base and c.document_id not in docs:
                base.append(c.evidence_id)
                docs.add(c.document_id)
                extra -= 1
    keep = set(base)
    return tuple(c for c in candidates if c.evidence_id in keep)


# ---------------------------------------------------------------- decision fusion


@dataclass(frozen=True)
class FusionResult:
    decision: str                        # SUFFICIENT / UNCERTAIN / INSUFFICIENT (final)
    evidence_ids: tuple[str, ...]        # evidence handed to the answer step (empty unless SUFFICIENT)
    source: str                          # policy_block | feg | sev
    answer_mode: str | None = None
    applicable_conditions: tuple[str, ...] = ()
    role: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def fuse(feg_decision: str, feg_evidence: Sequence[str], sev: SevResult | None, sent_ids: Sequence[str], *,
         role: Role | None = None, policy_block: str | None = None) -> FusionResult:
    if policy_block:
        return FusionResult("INSUFFICIENT", (), "policy_block", notes=(policy_block,))
    if sev is None:
        ev = tuple(feg_evidence) if feg_decision == "SUFFICIENT" else ()
        return FusionResult(feg_decision, ev, "feg")
    r = str(role) if role else None
    if sev.status is SevStatus.TRANSPORT_ERROR:
        return FusionResult("UNCERTAIN", (), "sev", role=r, notes=("sev_transport_error_hold",))
    if sev.decision is SevDecision.SUFFICIENT:
        sent = set(sent_ids)
        verified = tuple(e for e in sent_ids if e in set(sev.supported_evidence_ids))
        if not verified or not set(sev.supported_evidence_ids) <= sent:
            return FusionResult("UNCERTAIN", (), "sev", role=r, notes=("sev_support_not_verifiable_hold",))
        return FusionResult("SUFFICIENT", verified, "sev", str(sev.answer_mode), tuple(sev.applicable_conditions), r)
    if sev.decision is SevDecision.INSUFFICIENT:
        return FusionResult("INSUFFICIENT", (), "sev", str(AnswerMode.NONE), role=r)
    return FusionResult("UNCERTAIN", (), "sev", str(sev.answer_mode), tuple(sev.applicable_conditions), r,
                        (f"sev_status:{sev.status}",))


def verified_context_ok(final_ids: Sequence[str], verified_ids: Sequence[str]) -> bool:
    """CDC/answer hand-off check: the answer step must receive exactly the SEV-verified evidence."""
    return list(final_ids) == list(verified_ids)


def describe() -> Mapping[str, Any]:
    return {"version": INTEGRATION_VERSION, "policies": [p.value for p in Policy], "evidence_modes": [m.value for m in EvidenceMode]}
