"""Privacy-first preparation and operational analysis for daily claim workbooks.

This module intentionally produces *operational* VOC data.  It is not part of
the official-knowledge RAG collection and its records must never support a
customer-facing answer.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zipfile import ZipFile

from .normalization import _clean_text, _optional
from .voc import _contains_high_risk, _contains_order_context, _mask_direct_identifiers

_DAY_SHEET = re.compile(r"^\d{1,2}$")
_QUALITY_TERMS = ("맛없", "짜", "싱거", "식어", "눅눅", "탄", "상했", "누락", "품질")
_DELIVERY_TERMS = ("배달", "라이더", "도착", "지연")
_COUPON_TERMS = ("쿠폰", "할인", "프로모션", "제휴")
_MEMBERSHIP_TERMS = ("멤버십", "포인트", "스탬프", "등급")
_PAYMENT_TERMS = ("결제", "환불", "취소", "중복 결제")
_STORE_TERMS = ("매장", "직원", "응대", "친절")


@dataclass(frozen=True)
class PreparedClaimVoc:
    """Sanitized case retained only for operational review."""

    source_id: str
    received_on: str
    channel: str
    cs_grade: str
    issue_group: str
    issue_type: str
    topic: str
    severity: str
    complaint_summary: str
    handling_summary: str
    handling_result: str
    reference_eligible: bool
    exclusion_reason: str | None
    usage_scope: str = "ADMIN_OPERATIONS_ONLY"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def as_reference_row(self) -> dict[str, str] | None:
        """Return a reviewable row for the isolated agent-only VOC collection."""
        if not self.reference_eligible:
            return None
        return {
            "source_id": self.source_id,
            "source_type": "voc",
            "title": f"VOC 운영 참고: {self.topic}",
            "text": (
                f"문의 요약: {self.complaint_summary}\n"
                f"처리 요약: {self.handling_summary or self.handling_result}"
            ),
            "document_version": self.received_on,
            "raw_status": "ACTIVE",
            "review_status": "PENDING_REVIEW",
            "allowed_use": "AGENT_REFERENCE_ONLY",
            "usage_scope": "AGENT_REFERENCE_ONLY",
            "category_path": self.topic,
            "case_status": "READY_FOR_REVIEW",
            "doc_type": "VOC_CASE",
        }


def _value(row: Mapping[str, Any], *keys: str) -> str:
    return _optional(row, *keys) or ""


def _topic_of(*texts: str) -> str:
    combined = " ".join(texts)
    if _contains_high_risk(combined, ""):
        return "FOOD_SAFETY"
    if any(term in combined for term in _MEMBERSHIP_TERMS):
        return "MEMBERSHIP"
    if any(term in combined for term in _COUPON_TERMS):
        return "COUPON"
    if any(term in combined for term in _PAYMENT_TERMS):
        return "PAYMENT_ORDER"
    if any(term in combined for term in _DELIVERY_TERMS):
        return "DELIVERY"
    if any(term in combined for term in _QUALITY_TERMS):
        return "PRODUCT_QUALITY"
    if any(term in combined for term in _STORE_TERMS):
        return "STORE_SERVICE"
    return "GENERAL"


def _severity_of(topic: str, *texts: str) -> str:
    combined = " ".join(texts)
    if topic == "FOOD_SAFETY" or _contains_high_risk(combined, ""):
        return "CRITICAL"
    if topic in {"PRODUCT_QUALITY", "PAYMENT_ORDER"}:
        return "HIGH"
    return "NORMAL"


def _case_id(source_name: str, sheet_name: str, row_number: int) -> str:
    digest = sha256(f"{source_name}:{sheet_name}:{row_number}".encode()).hexdigest()[:20]
    return f"claim:{source_name}:{digest}"


def prepare_claim_row(
    row: Mapping[str, Any],
    *,
    source_name: str,
    received_on: str,
    sheet_name: str,
    row_number: int,
) -> PreparedClaimVoc | None:
    """Prepare one daily-claim row without retaining customer/order identifiers."""
    complaint = _value(row, "고객 불만 내용", "원문")
    if not complaint:
        return None

    channel = _clean_text(_value(row, "접수\n경로", "접수 경로"))
    cs_grade = _clean_text(_value(row, "CS\n등급", "CS 등급"))
    issue_group = _clean_text(_value(row, "구분"))
    issue_type = _clean_text(_value(row, "유형"))
    handling = _value(row, "CS 처리 내용")
    result = _value(row, "CS 처리결과", "CS 처리 결과")

    safe_complaint = _mask_direct_identifiers(_clean_text(complaint))
    safe_handling = _mask_direct_identifiers(_clean_text(handling)) if handling else ""
    safe_result = _mask_direct_identifiers(_clean_text(result)) if result else ""
    topic = _topic_of(issue_group, issue_type, safe_complaint)
    severity = _severity_of(topic, safe_complaint)

    is_order_or_account = _contains_order_context(
        f"{safe_complaint} {safe_handling} {safe_result}", issue_group
    )
    has_resolution = bool(safe_handling or safe_result)
    reference_eligible = (
        has_resolution
        and severity != "CRITICAL"
        and not is_order_or_account
    )
    exclusion_reason = None
    if not has_resolution:
        exclusion_reason = "missing handling result"
    elif severity == "CRITICAL":
        exclusion_reason = "safety or legal risk"
    elif is_order_or_account:
        exclusion_reason = "individual order or account context"

    return PreparedClaimVoc(
        source_id=_case_id(source_name, sheet_name, row_number),
        received_on=received_on,
        channel=channel or "UNKNOWN",
        cs_grade=cs_grade or "UNKNOWN",
        issue_group=issue_group or "GENERAL",
        issue_type=issue_type or "GENERAL",
        topic=topic,
        severity=severity,
        complaint_summary=safe_complaint,
        handling_summary=safe_handling,
        handling_result=safe_result,
        reference_eligible=reference_eligible,
        exclusion_reason=exclusion_reason,
    )


def summarize_claims(cases: Iterable[PreparedClaimVoc]) -> dict[str, object]:
    """Return aggregates only; raw complaint text is deliberately omitted."""
    values = list(cases)
    count = lambda items: dict(sorted(Counter(items).items()))
    gap_candidates = [
        case for case in values
        if case.topic == "GENERAL" or not case.reference_eligible
    ]
    return {
        "total_cases": len(values),
        "reference_eligible_cases": sum(case.reference_eligible for case in values),
        "by_topic": count(case.topic for case in values),
        "by_severity": count(case.severity for case in values),
        "by_received_on": count(case.received_on for case in values),
        "by_channel": count(case.channel for case in values),
        "faq_gap_candidates": {
            "count": len(gap_candidates),
            "by_topic": count(case.topic for case in gap_candidates),
            "reasons": count(
                case.exclusion_reason or "unclassified topic"
                for case in gap_candidates
            ),
        },
    }


def _cell_value(cell: ElementTree.Element, shared: list[str], namespace: str) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(node.text or "" for node in cell.iter(namespace + "t"))
    value = cell.find(namespace + "v")
    if value is None:
        return ""
    if cell_type == "s":
        return shared[int(value.text)]
    return value.text or ""


def _column_index(reference: str) -> int:
    letters = "".join(char for char in reference if char.isalpha())
    result = 0
    for letter in letters:
        result = result * 26 + ord(letter.upper()) - ord("A") + 1
    return result - 1


def read_daily_claim_workbook(
    path: Path,
    *,
    year_month: str,
) -> Iterator[tuple[str, int, dict[str, str]]]:
    """Read the known daily-claim XLSX layout using the standard library.

    Each day sheet has its field labels in row 2, and data begins at row 3.
    It reads only daily sheets (``1`` through ``31``), not the monthly summary.
    """
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    relationship = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with ZipFile(path) as workbook:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared = [
                "".join(node.text or "" for node in item.iter(namespace + "t"))
                for item in root
            ]
        book = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        relations = ElementTree.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relations}

        for sheet in book.findall(".//" + namespace + "sheet"):
            sheet_name = sheet.attrib["name"]
            if not _DAY_SHEET.fullmatch(sheet_name):
                continue
            target = targets[sheet.attrib[relationship]].lstrip("/")
            root = ElementTree.fromstring(workbook.read("xl/" + target))
            rows = root.findall(".//" + namespace + "row")
            if len(rows) < 3:
                continue

            headers = {
                _column_index(cell.attrib["r"]): _cell_value(cell, shared, namespace).strip()
                for cell in rows[1].findall(namespace + "c")
            }
            for row in rows[2:]:
                values = {
                    headers[index]: _cell_value(cell, shared, namespace).strip()
                    for cell in row.findall(namespace + "c")
                    if (index := _column_index(cell.attrib["r"])) in headers
                    and headers[index]
                }
                if values:
                    yield sheet_name, int(row.attrib["r"]), values

