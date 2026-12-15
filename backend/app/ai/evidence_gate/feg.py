"""FEG (Final Evidence Gate) — Lite: three-way decision from ECM rows.

Two scorers produce one score per evidence row; one decision policy turns scores into
SUFFICIENT / UNCERTAIN / INSUFFICIENT with two thresholds (``t_low <= t_high``):

* official-ineligible rows never count;
* no eligible row with score >= t_low                      -> INSUFFICIENT
* some eligible row with score >= t_high and no risk flag   -> SUFFICIENT (auto-answer candidate)
* otherwise                                                 -> UNCERTAIN (needs semantic verification)

Scores are evidence-relevance estimates.  They are trained / tuned against reviewed GT document
relevance, which does not certify that a document is sufficient, so a high score is never called a
sufficiency probability.  A risk flag can hold a row at UNCERTAIN but never rejects it.

FEG-R  rule score = mean(MV, SV-1) (or MV alone) with risk flags:
       * ``query_value_not_in_evidence``  a numeric question value was not extracted from the evidence
       * ``faq_question_matches_not_answer`` FAQ question-part score exceeds the answer-part score by
         more than ``faq_gap_limit`` (set on training folds)
       * ``truncated``  the chunk was truncated before encoding
FEG-LR logistic regression over a fixed, small feature list (weights trained offline, inference here).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .contracts import GateDecision
from .ecm import (
    DENSE,
    FAQ_ANSWER,
    FAQ_QUESTION,
    FAQ_STRUCTURE,
    MV,
    SV1,
    VALUE_IN_EVIDENCE,
    EvidenceRow,
)

FEG_VERSION = "ace-feg-lite-0.1"

RISK_VALUE = "query_value_not_in_evidence"
RISK_FAQ = "faq_question_matches_not_answer"
RISK_TRUNC = "truncated"


@dataclass(frozen=True)
class RuleConfig:
    use_sv1: bool = True
    use_constraint: bool = True
    use_answerability: bool = True
    faq_gap_limit: float | None = None


def rule_scores(rows: Sequence[EvidenceRow], cfg: RuleConfig) -> tuple[dict[str, float | None], dict[str, list[str]]]:
    scores: dict[str, float | None] = {}
    risks: dict[str, list[str]] = {}
    for r in rows:
        mv, sv1 = r.value(MV), r.value(SV1)
        if mv is None:
            scores[r.evidence_id] = None
        elif cfg.use_sv1 and sv1 is not None:
            scores[r.evidence_id] = (mv + sv1) / 2
        else:
            scores[r.evidence_id] = mv
        risk = []
        if cfg.use_constraint and r.value(VALUE_IN_EVIDENCE) == 0:
            risk.append(RISK_VALUE)
        if cfg.use_answerability and cfg.faq_gap_limit is not None and r.value(FAQ_STRUCTURE) is True:
            q, a = r.value(FAQ_QUESTION), r.value(FAQ_ANSWER)
            if q is not None and a is not None and q - a > cfg.faq_gap_limit:
                risk.append(RISK_FAQ)
        if r.truncated:
            risk.append(RISK_TRUNC)
        risks[r.evidence_id] = risk
    return scores, risks


# ---------------------------------------------------------------- logistic regression (inference)

LR_FEATURES = ("mv", "sv1", "dense", "faq_answer", "faq_gap", "has_faq", "value_missing", "rank")


def lr_vector(r: EvidenceRow, names: Sequence[str]) -> list[float] | None:
    """Fixed feature mapping with explicit missing-value rules (documented, not learned):
    SV-1 missing -> MV; FAQ answer score missing -> MV and gap 0 (``has_faq`` tells the model);
    ``value_missing`` is 1 only when a question value was measured as absent from the evidence."""
    mv = r.value(MV)
    if mv is None:
        return None
    sv1, dense = r.value(SV1), r.value(DENSE)
    has_faq = r.value(FAQ_STRUCTURE) is True and r.value(FAQ_ANSWER) is not None and r.value(FAQ_QUESTION) is not None
    a = r.value(FAQ_ANSWER) if has_faq else mv
    gap = (r.value(FAQ_QUESTION) - r.value(FAQ_ANSWER)) if has_faq else 0.0
    table = {"mv": mv, "sv1": sv1 if sv1 is not None else mv, "dense": dense if dense is not None else 0.0,
             "faq_answer": a, "faq_gap": gap, "has_faq": 1.0 if has_faq else 0.0,
             "value_missing": 1.0 if r.value(VALUE_IN_EVIDENCE) == 0 else 0.0, "rank": float(r.rank)}
    return [float(table[n]) for n in names]


@dataclass(frozen=True)
class LogisticModel:
    names: tuple[str, ...]
    weights: tuple[float, ...]
    bias: float
    means: tuple[float, ...]
    scales: tuple[float, ...]
    l2: float
    version: str = FEG_VERSION

    def score(self, r: EvidenceRow) -> float | None:
        x = lr_vector(r, self.names)
        if x is None:
            return None
        z = self.bias + sum(w * (v - m) / s for w, v, m, s in zip(self.weights, x, self.means, self.scales, strict=True))
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> dict:
        return {"names": list(self.names), "weights": list(self.weights), "bias": self.bias, "means": list(self.means),
                "scales": list(self.scales), "l2": self.l2, "version": self.version}


# ---------------------------------------------------------------- decision


@dataclass
class FegResult:
    decision: GateDecision
    accepted: list[str]                 # eligible rows with score >= t_low, retrieval order
    supporting: list[str]               # eligible rows with score >= t_high and no risk
    scores: dict[str, float | None]
    risks: dict[str, list[str]]
    reasons: list[str] = field(default_factory=list)
    top_score: float | None = None
    t_low: float = math.inf
    t_high: float = math.inf


def decide(rows: Sequence[EvidenceRow], scores: Mapping[str, float | None], risks: Mapping[str, Sequence[str]],
           t_low: float, t_high: float) -> FegResult:
    if t_high < t_low:
        raise ValueError("t_high must be >= t_low")
    ordered = sorted(rows, key=lambda r: r.rank)
    reasons: list[str] = []
    eligible = []
    for r in ordered:
        if not r.official_eligible:
            reasons.append(f"official_ineligible:{r.evidence_id}")
        elif scores.get(r.evidence_id) is None:
            reasons.append(f"no_score:{r.evidence_id}")
        else:
            eligible.append(r)
    accepted = [r.evidence_id for r in eligible if scores[r.evidence_id] >= t_low]
    high = [r.evidence_id for r in eligible if scores[r.evidence_id] >= t_high]
    supporting = [e for e in high if not risks.get(e)]
    top = max((scores[r.evidence_id] for r in eligible), default=None)
    if not accepted:
        decision = GateDecision.INSUFFICIENT
        reasons.append("no_evidence_above_low_threshold")
    elif supporting:
        decision = GateDecision.SUFFICIENT
    else:
        decision = GateDecision.UNCERTAIN
        if high:
            reasons.extend(sorted({f"risk:{x}" for e in high for x in risks.get(e, [])}))
        else:
            reasons.append("score_between_thresholds")
    return FegResult(decision, accepted, supporting, dict(scores), {k: list(v) for k, v in risks.items()},
                     reasons, top, t_low, t_high)
