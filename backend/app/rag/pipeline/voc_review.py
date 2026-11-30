"""Explicit human approval for agent-only VOC cases.

Official documents keep using ``review.apply_review_decisions`` (DRAFT_ONLY).
VOC has its own path because it must stay ``AGENT_REFERENCE_ONLY`` with the
``HISTORICAL_CASE`` authority level; it is never promoted to customer-draft
evidence.  Only cases with an explicit APPROVED decision leave this step.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .normalization import NormalizationError
from .review import ReviewDecision
from .voc import VOC_AUTHORITY_LEVEL, VOC_USAGE

APPROVABLE_CASE_STATUS = "READY_FOR_REVIEW"


def _approval_error(case: Mapping[str, Any]) -> str | None:
    if case.get("source_type") != "voc":
        return "only voc records can be approved here"
    if case.get("case_status") != APPROVABLE_CASE_STATUS:
        return f"case_status {case.get('case_status')!r} cannot be approved"
    if case.get("review_status") != "PENDING_REVIEW":
        return "only PENDING_REVIEW cases can be approved"
    if case.get("usage_scope") != VOC_USAGE or case.get("allowed_use") != VOC_USAGE:
        return "VOC must remain AGENT_REFERENCE_ONLY"
    if case.get("authority_level") != VOC_AUTHORITY_LEVEL:
        return "VOC must remain HISTORICAL_CASE"
    if case.get("raw_status") != "ACTIVE":
        return "inactive case cannot be approved"
    if case.get("review_flags"):
        return "case with privacy review flags cannot be approved"
    if not str(case.get("text") or "").strip() or not str(case.get("title") or "").strip():
        return "case without text cannot be approved"
    return None


def apply_voc_review_decisions(
    cases: Iterable[Mapping[str, Any]],
    decisions: Iterable[ReviewDecision],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return approved ingestion rows and an audit row for every case.

    Unknown source IDs and approvals of ineligible cases are errors, so a typo
    or a stale decision file can never approve the wrong record silently.
    Cases without a decision stay PENDING_REVIEW and are not returned.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for case in cases:
        source_id = str(case.get("source_id", "")).strip()
        if not source_id or source_id in by_id:
            raise NormalizationError("VOC cases must have unique, non-empty source_id values")
        by_id[source_id] = dict(case)

    for decision in decisions:
        case = by_id.get(decision.source_id)
        if case is None:
            raise NormalizationError(f"review decision references unknown source_id {decision.source_id}")
        if decision.review_status == "APPROVED":
            error = _approval_error(case)
            if error:
                raise NormalizationError(f"{decision.source_id}: {error}")
        elif case.get("review_status") == "EXCLUDED" and decision.review_status != "EXCLUDED":
            raise NormalizationError(f"{decision.source_id}: an excluded case cannot be reopened")
        case.update(
            {
                "review_status": decision.review_status,
                "review_reason": decision.reason,
                "reviewed_by": decision.reviewed_by,
                "reviewed_at": decision.reviewed_at,
            }
        )
        if decision.review_status == "EXCLUDED" and case.get("case_status") != "EXCLUDED":
            case["case_status"] = "EXCLUDED"
            case["exclusion_reason"] = "excluded by review"

    approved = []
    for source_id, case in by_id.items():
        if case.get("review_status") != "APPROVED":
            continue
        row = dict(case)
        row["document_id"] = source_id
        # The approval never widens use: re-assert the agent-only policy.
        row["usage_scope"] = VOC_USAGE
        row["allowed_use"] = VOC_USAGE
        row["authority_level"] = VOC_AUTHORITY_LEVEL
        approved.append(row)
    return approved, list(by_id.values())
