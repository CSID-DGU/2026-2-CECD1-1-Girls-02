"""Constraint-Lite: QRE-Lite extraction on the question *and* the evidence, plus a pure comparison.

What it does:
* extracts explicit constraints (amount, quantity, duration, date, ratio, comparison words,
  negation cues) from both texts with the unchanged QRE-Lite extractor, keeping offsets;
* reports, as an extracted fact, whether each numeric value written in the question also
  appears among the evidence's extracted values (same type, normalized value and unit);
* offers :func:`compare` for two constraints *whose relation has been confirmed by the caller*.

What it does not do: decide what a number refers to, or relate a question value to an evidence
value because they share a unit or look similar.  No pipeline step confirms such a relation yet,
so the operational ``constraint_relation`` feature is always UNKNOWN (or NOT_APPLICABLE).
An unsatisfied condition is not missing evidence (it may support a correct "no"), so nothing
here rejects evidence.
"""
from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum

from .contracts import ConstraintType, ExplicitConstraint
from .ecm import (
    CONSTRAINT_RELATION,
    EVIDENCE_CONSTRAINTS,
    QUERY_NEGATION,
    QUERY_VALUES,
    VALUE_IN_EVIDENCE,
    Feature,
    FeatureKind,
    FeatureStatus,
    measured,
    missing,
)
from .query import analyze_query

VALUE_TYPES = (ConstraintType.AMOUNT, ConstraintType.QUANTITY, ConstraintType.DATE, ConstraintType.DURATION,
               ConstraintType.RATIO)


class ConstraintStatus(StrEnum):
    SATISFIED = "SATISFIED"
    UNSATISFIED = "UNSATISFIED"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


def extract(text: str) -> tuple[ExplicitConstraint, ...]:
    """QRE-Lite constraints of any text; offsets index ``text`` (``original_*`` fields)."""
    return analyze_query(text).explicit_constraints


def _key(c: ExplicitConstraint) -> tuple[str, str, str | None] | None:
    v = c.normalized_value
    if c.constraint_type not in VALUE_TYPES or v is None or isinstance(v, (list, tuple, bool)):
        return None
    if isinstance(v, dict):  # date parts or a range: exact structural identity only
        return (str(c.constraint_type), repr(sorted(v.items())), c.unit)
    return (str(c.constraint_type), str(Decimal(str(v)).normalize()), c.unit)


def _number(v: object) -> Decimal | None:
    if v is None or isinstance(v, (list, tuple, dict, bool)):
        return None
    try:
        return Decimal(str(v))
    except Exception:  # noqa: BLE001 - any unparsable value is simply not comparable
        return None


def compare(user: ExplicitConstraint, policy: ExplicitConstraint, *, relation_confirmed: bool) -> ConstraintStatus:
    """Does the user's stated value meet the policy constraint?  Only for a confirmed relation.

    ``policy.operator`` gives the rule (gte, lte, gt, lt; none = equality).  Different types or
    units, missing values, ranges and approximate values are UNKNOWN, never guessed.
    """
    if not relation_confirmed:
        return ConstraintStatus.UNKNOWN
    if ConstraintType.NEGATION in (user.constraint_type, policy.constraint_type):
        return ConstraintStatus.NOT_APPLICABLE
    if user.constraint_type != policy.constraint_type or user.unit != policy.unit:
        return ConstraintStatus.UNKNOWN
    if "approx" in (user.operator, policy.operator) or "range" in (user.operator, policy.operator):
        return ConstraintStatus.UNKNOWN
    u, p = _number(user.normalized_value), _number(policy.normalized_value)
    if u is None or p is None:
        return ConstraintStatus.UNKNOWN
    rule = {"gte": u >= p, "lte": u <= p, "gt": u > p, "lt": u < p, None: u == p}
    if policy.operator not in rule:
        return ConstraintStatus.UNKNOWN
    return ConstraintStatus.SATISFIED if rule[policy.operator] else ConstraintStatus.UNSATISFIED


def constraint_features(query_constraints: Sequence[ExplicitConstraint],
                        evidence_constraints: Sequence[ExplicitConstraint]) -> dict[str, Feature]:
    qvals = [c for c in query_constraints if _key(c) is not None]
    evals = {_key(c) for c in evidence_constraints} - {None}
    out = {
        QUERY_VALUES: measured(len(qvals), FeatureKind.FACT),
        QUERY_NEGATION: measured(any(c.constraint_type is ConstraintType.NEGATION for c in query_constraints), FeatureKind.FACT),
        EVIDENCE_CONSTRAINTS: measured([c.to_dict() for c in evidence_constraints], FeatureKind.FACT),
    }
    if qvals:
        found = sum(_key(c) in evals for c in qvals)
        out[VALUE_IN_EVIDENCE] = measured(found / len(qvals), FeatureKind.FACT,
                                          f"{found}/{len(qvals)} question values also extracted from the evidence")
        out[CONSTRAINT_RELATION] = missing(FeatureStatus.UNKNOWN, FeatureKind.FACT,
                                           "no step confirms which evidence value a question value refers to")
    else:
        out[VALUE_IN_EVIDENCE] = missing(FeatureStatus.NOT_APPLICABLE, FeatureKind.FACT, "no numeric value in the question")
        out[CONSTRAINT_RELATION] = missing(FeatureStatus.NOT_APPLICABLE, FeatureKind.FACT, "no numeric value in the question")
    return out


def constraint_signature(evidence_constraints: Sequence[ExplicitConstraint]) -> frozenset[tuple]:
    """Typed values and negation cues of a text (used by CDC to keep chunks that add conditions)."""
    sig = {_key(c) for c in evidence_constraints} - {None}
    sig |= {("NEGATION", c.source_span) for c in evidence_constraints if c.constraint_type is ConstraintType.NEGATION}
    return frozenset(sig)
