"""ACE-Gate (evidence sufficiency gate) building blocks.

Standalone package: nothing in the A2 answerability path, the Agent or the VOC
fallback imports it yet.  So far: the shared contracts, QRE-Lite and the Scope Validator signals (``scope``).
"""

from .contracts import (
    CONTRACT_VERSION,
    ApplicabilityStatus,
    ConstraintType,
    CoverageStatus,
    EvidenceSpan,
    ExplicitConstraint,
    GateDecision,
    QueryAnalysis,
    ScopeAssessment,
    WeakAlignment,
)
from .query import analyze_query

__all__ = [
    "CONTRACT_VERSION",
    "ApplicabilityStatus",
    "ConstraintType",
    "CoverageStatus",
    "EvidenceSpan",
    "ExplicitConstraint",
    "GateDecision",
    "QueryAnalysis",
    "ScopeAssessment",
    "WeakAlignment",
    "analyze_query",
]
