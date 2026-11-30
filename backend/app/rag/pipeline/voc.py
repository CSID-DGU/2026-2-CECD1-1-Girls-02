"""Privacy-first preparation of historical VOC cases.

VOC is never emitted as official knowledge and must not be used for customer
answer drafts.  The output is a quarantined review artifact for a later,
agent-only workflow.

Case states:

* ``READY_FOR_REVIEW`` - may be approved by an explicit human VOC decision.
* ``NEEDS_PRIVACY_REVIEW`` - kept apart because a possible identifier (a long
  digit run or a name-like string) could not be ruled out automatically.  The
  indexer and the VOC approval step never accept this state.
* ``EXCLUDED`` - never indexed; ``exclusion_reason`` records why.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
import re
from typing import Any, Literal

from .branding import rebrand_text
from .normalization import NormalizationError, _clean_text, _optional, _required


VOC_USAGE = "AGENT_REFERENCE_ONLY"
VOC_AUTHORITY_LEVEL = "HISTORICAL_CASE"
FINISHED_STATUS = "FINISHED"

EXCLUDED_DELETED = "deleted in source"
EXCLUDED_NOT_FINISHED = "resolution not finished"
EXCLUDED_MISSING_RESOLUTION = "missing resolution"
EXCLUDED_HIGH_RISK = "safety or legal risk"
EXCLUDED_ORDER_CONTEXT = "individual order or account context"
EXCLUDED_DUPLICATE = "duplicate case"

FLAG_LONG_DIGITS = "long_digit_sequence"
FLAG_PERSON_NAME = "possible_person_name"
FLAG_OTHER_CUSTOMER_NAME = "possible_other_customer_name"
FLAG_GROUPED_NUMBER = "grouped_identifier_number"
FLAG_VEHICLE_PLATE = "vehicle_plate"
FLAG_PARTIAL_IDENTIFIER = "partially_masked_identifier"

CaseStatus = Literal["READY_FOR_REVIEW", "NEEDS_PRIVACY_REVIEW", "EXCLUDED"]

_ORDER_OR_ACCOUNT = re.compile(
    r"(?i)(?:주문\s*(?:번호|내역)?|order\s*(?:id|number|no\.?)?|회원\s*(?:번호|id)?|mb\s*id)\s*[:#]?\s*[a-z0-9_-]{3,}"
)
_EMAIL = re.compile(r"(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+82[-\s]?)?0?1[016789][-\s]?\d{3,4}[-\s]?\d{4}(?!\d)")
# Source systems sometimes pre-mask part of an address ("ab****@host") or a
# customer breaks it with a space ("name@ 1234"); the rest is still identifying.
_PARTIAL_EMAIL = re.compile(r"(?i)[A-Z0-9._%+*-]+@\s?[A-Z0-9*-]+(?:\.[A-Z0-9*-]+)*")
_PARTIAL_PHONE = re.compile(r"(?<![\d*])0\d{1,2}[-\s]?[\d*]{3,4}[-\s]?[\d*]{4}(?![\d*])")
# Customer-supplied links (image hosts, shared files) can identify the uploader.
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
# A value written right after an identifier label is an identifier, whatever its shape.
_LABELED_IDENTIFIER = re.compile(
    r"(?:(?:쿠폰|승인|인증|카드|핸드폰|휴대폰|휴대전화|전화|폰|계좌|사업자(?:등록)?)\s*번호|"
    r"(?:쿠폰|승인|인증)\s*코드)"
    r"(\s*(?:는|은|가|이|:|：)?\s*)[A-Za-z0-9][A-Za-z0-9-]{5,}"
)
_LONG_DIGITS = re.compile(r"(?<!\d)\d{6,}(?!\d)")
# Coupon/gift numbers written in groups ("7120 8046 2808") evade the run check.
_GROUPED_NUMBER = re.compile(r"(?<!\d)\d{3,4}(?:[\s-]\d{3,4}){2,}(?!\d)")
_VEHICLE_PLATE = re.compile(r"(?<!\d)\d{2,3}\s?[가-힣]\s?\d{4}(?!\d)")
# Source-masked fragments still identify someone: "ne***fe7", "이O형".
_PARTIAL_IDENTIFIER = re.compile(r"[A-Za-z0-9]{2,}\*{2,}[A-Za-z0-9]+|(?<![가-힣])[가-힣][O○◯]\s?[가-힣](?![가-힣])")
_ROLE = r"(?:과장|대리|부장|차장|팀장|사원|매니저|이사|대표|실장|주임|본부장|점장)"
_NAME_LIKE = (
    re.compile(rf"{_ROLE}\s+([가-힣]{{2,4}})(?=\s*(?:입니다|이라고|드림|올림|$))", re.MULTILINE),
    re.compile(rf"([가-힣]{{2,4}})\s+{_ROLE}(?=\s*(?:입니다|드림|올림|$))", re.MULTILINE),
    re.compile(r"([가-힣]{2,4})\s*(?:드림|올림)(?![가-힣])"),
    re.compile(r"(?:제\s*이름은|저는)\s+([가-힣]{2,4})(?:이라고|라고|입니다)"),
    # "홍길동 팀장님이", "담당 김민수 대리님" — a staff member's real name.
    re.compile(rf"([가-힣]{{3}})\s*{_ROLE}님"),
)
# Organisation words that legitimately sign an answer ("고객센터 드림").
_ORG_SUFFIX = re.compile(r"(?:팀|센터|실|부|본부|사|점|국|과|처|원|단|측|일동|고객|직원|담당)$")
_HIGH_RISK_TERMS = (
    "이물질", "식중독", "장염", "상해", "응급", "소송", "법적", "경찰",
    # Foreign objects described without the word "이물질".
    "비닐", "플라스틱", "철사", "쇳조각", "유리 조각", "유리조각", "벌레", "머리카락", "곰팡이",
    # Health effects on a person or a pet after eating.
    "구토", "토했", "토함", "복통", "배탈", "설사", "두드러기", "알레르기", "알러지",
    "화상", "다쳤", "부상", "병원",
)
_ORDER_TERMS = ("주문", "결제", "배달", "취소", "환불")
_DUPLICATE_NOISE = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class PreparedVocCase:
    """A non-authoritative case; this object has no customer-draft eligibility."""

    source_id: str
    title: str
    text: str | None
    category_path: str
    case_status: CaseStatus
    exclusion_reason: str | None
    source_updated_at: str | None
    review_flags: tuple[str, ...] = ()
    duplicate_of: str | None = None
    same_resolution_as: str | None = None

    def as_quarantine_row(self) -> dict[str, Any]:
        """Return only fields that are approved for the isolated VOC store."""
        row: dict[str, Any] = {
            "source_id": self.source_id,
            "source_type": "voc",
            # This corpus is for an administrator/agent's case-reference view.
            # It is deliberately not eligible as evidence for a customer draft.
            "usage_scope": VOC_USAGE,
            "allowed_use": VOC_USAGE,
            "authority_level": VOC_AUTHORITY_LEVEL,
            "category_path": self.category_path,
            "case_status": self.case_status,
            "exclusion_reason": self.exclusion_reason or "",
            "review_flags": list(self.review_flags),
            "duplicate_of": self.duplicate_of or "",
            # A canned answer reused for many inquiries; kept, but a reviewer
            # should usually approve only one representative case per group.
            "same_resolution_as": self.same_resolution_as or "",
            # Only an explicit VOC review decision may move a case to APPROVED.
            "review_status": "EXCLUDED" if self.case_status == "EXCLUDED" else "PENDING_REVIEW",
            # Deleted source rows are excluded before this point, so every
            # emitted case is still active in its source system.
            "raw_status": "ACTIVE",
            "source_updated_at": self.source_updated_at or "",
            "document_version": self.source_updated_at or "voc-quarantined-v1",
            "doc_type": "VOC_CASE",
        }
        if self.text:
            row["title"] = self.title
            row["text"] = self.text
        return row


def _case_id(source_name: str, raw_id: str) -> str:
    """Avoid placing a source-system ticket ID in the prepared artifact."""
    digest = sha256(f"{source_name}:{raw_id}".encode("utf-8")).hexdigest()[:20]
    return f"voc:{source_name}:{digest}"


def _contains_high_risk(text: str, category_path: str) -> bool:
    combined = f"{text} {category_path}"
    return any(term in combined for term in _HIGH_RISK_TERMS)


def _contains_order_context(text: str, category_path: str) -> bool:
    combined = f"{text} {category_path}"
    return bool(_ORDER_OR_ACCOUNT.search(combined)) or any(term in combined for term in _ORDER_TERMS)


def _mask_direct_identifiers(text: str) -> str:
    normalized = text.replace("[EMAIL_REDACTED]", "[REDACTED_EMAIL]").replace(
        "[PHONE_REDACTED]", "[REDACTED_PHONE]"
    )
    masked = _EMAIL.sub("[REDACTED_EMAIL]", normalized)
    masked = _PARTIAL_EMAIL.sub("[REDACTED_EMAIL]", masked)
    masked = _PHONE.sub("[REDACTED_PHONE]", masked)
    masked = _PARTIAL_PHONE.sub("[REDACTED_PHONE]", masked)
    return _URL.sub("[REDACTED_URL]", masked)


def _row_identities(row: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Identity values of the row itself; used only to mask, never emitted."""
    name = row.get("writerName")
    member = row.get("mbId")
    name = name.strip() if isinstance(name, str) and len(name.strip()) >= 2 else None
    member = member.strip() if isinstance(member, str) and len(member.strip()) >= 4 else None
    return name, member


def _mask_text(text: str, *, writer_name: str | None, member_id: str | None) -> str:
    masked = _ORDER_OR_ACCOUNT.sub("[REDACTED_ORDER_OR_ACCOUNT]", text)
    masked = _LABELED_IDENTIFIER.sub(
        lambda match: match.group(0)[: match.start(1) - match.start(0)] + match.group(1) + "[REDACTED_IDENTIFIER]",
        masked,
    )
    if member_id:
        masked = masked.replace(member_id, "[REDACTED_ACCOUNT]")
    if writer_name:
        masked = masked.replace(writer_name, "[REDACTED_NAME]")
    return _mask_direct_identifiers(masked)


def _is_other_customer_name(name: str) -> bool:
    """Only names distinctive enough to be meaningful as a cross-record match."""
    return bool(re.fullmatch(r"[가-힣]{3,4}", name) or re.fullmatch(r"[A-Za-z][A-Za-z .'-]{3,}", name))


def privacy_review_flags(text: str, *, other_customer_names: Collection[str] = ()) -> tuple[str, ...]:
    """Possible identifiers that need a person to decide; nothing is deleted here."""
    flags: list[str] = []
    if _LONG_DIGITS.search(text):
        flags.append(FLAG_LONG_DIGITS)
    if _GROUPED_NUMBER.search(text):
        flags.append(FLAG_GROUPED_NUMBER)
    if _VEHICLE_PLATE.search(text):
        flags.append(FLAG_VEHICLE_PLATE)
    if _PARTIAL_IDENTIFIER.search(text):
        flags.append(FLAG_PARTIAL_IDENTIFIER)
    for pattern in _NAME_LIKE:
        if any(not _ORG_SUFFIX.search(match.group(1)) for match in pattern.finditer(text)):
            flags.append(FLAG_PERSON_NAME)
            break
    if other_customer_names and any(name in text for name in other_customer_names):
        flags.append(FLAG_OTHER_CUSTOMER_NAME)
    return tuple(flags)


def _source_status(row: Mapping[str, Any]) -> str | None:
    value = row.get("status")
    return value.strip().upper() if isinstance(value, str) and value.strip() else None


def prepare_voc_case(
    row: Mapping[str, Any],
    *,
    source_name: str,
    other_customer_names: Collection[str] = (),
) -> PreparedVocCase:
    """Prepare one VOC row using an allow-list of non-identity fields only.

    Deliberately ignored source fields include writerName, email, phoneNumber,
    mbId, orderInfo, orderedMenu, storeCode, storeName, memo, and fileInfos.
    writerName and mbId are read only to mask the same values inside the text.
    """
    raw_id = _required(row, "VOC id", "id")
    title = _required(row, "VOC title", "title")
    inquiry = _required(row, "VOC content", "content")
    resolution = _optional(row, "answer")
    category_path = _optional(row, "categoryPath") or "GENERAL"
    updated_at = _optional(row, "modifiedTime")
    source_id = _case_id(source_name, raw_id)
    writer_name, member_id = _row_identities(row)
    # Same demo-brand terminology as the official corpus (see branding.py).
    safe_title = rebrand_text(_mask_text(_clean_text(title), writer_name=writer_name, member_id=member_id))

    def excluded(reason: str) -> PreparedVocCase:
        return PreparedVocCase(source_id, safe_title, None, category_path, "EXCLUDED", reason, updated_at)

    if row.get("deletedTime"):
        return excluded(EXCLUDED_DELETED)
    # Sources without a status field (older exports) rely on the answer check below.
    status = _source_status(row)
    if status is not None and status != FINISHED_STATUS:
        return excluded(EXCLUDED_NOT_FINISHED)

    safe_inquiry = _mask_text(_clean_text(inquiry), writer_name=writer_name, member_id=member_id)
    safe_resolution = (
        _mask_text(_clean_text(resolution), writer_name=writer_name, member_id=member_id) if resolution else None
    )
    if not safe_resolution:
        return excluded(EXCLUDED_MISSING_RESOLUTION)
    case_text = rebrand_text(f"문의 요약: {safe_inquiry}\n처리 요약: {safe_resolution}")
    if _contains_high_risk(case_text, category_path):
        return excluded(EXCLUDED_HIGH_RISK)
    if _contains_order_context(case_text, category_path):
        return excluded(EXCLUDED_ORDER_CONTEXT)

    others = [name for name in other_customer_names if name != writer_name]
    flags = privacy_review_flags(f"{safe_title}\n{case_text}", other_customer_names=others)
    status_label: CaseStatus = "NEEDS_PRIVACY_REVIEW" if flags else "READY_FOR_REVIEW"
    return PreparedVocCase(
        source_id, safe_title, case_text, category_path, status_label, None, updated_at, review_flags=flags
    )


def _duplicate_key(case: PreparedVocCase) -> str:
    inquiry = (case.text or "").split("\n처리 요약:", 1)[0]
    return _DUPLICATE_NOISE.sub("", inquiry).lower()


def _resolution_key(case: PreparedVocCase) -> str:
    resolution = (case.text or "").split("\n처리 요약:", 1)[-1]
    return _DUPLICATE_NOISE.sub("", resolution).lower()


def prepare_voc_rows(
    rows: Iterable[Mapping[str, Any]], *, source_name: str
) -> tuple[list[PreparedVocCase], list[dict[str, str | int]]]:
    """Prepare cases without exposing raw rejected text in diagnostics.

    A repeated inquiry (same text after removing whitespace and punctuation)
    keeps only its first occurrence; later ones are excluded with
    ``duplicate_of`` pointing at the kept case.  A repeated resolution with a
    different inquiry is kept and marked with ``same_resolution_as``.
    """
    rows = list(rows)
    writer_names = (row.get("writerName") for row in rows)
    other_customer_names = {
        name.strip() for name in writer_names if isinstance(name, str) and _is_other_customer_name(name.strip())
    }
    cases: list[PreparedVocCase] = []
    rejected: list[dict[str, str | int]] = []
    seen: set[str] = set()
    first_by_inquiry: dict[str, str] = {}
    first_by_resolution: dict[str, str] = {}
    for line_number, row in enumerate(rows, start=1):
        try:
            case = prepare_voc_case(row, source_name=source_name, other_customer_names=other_customer_names)
            if case.source_id in seen:
                raise NormalizationError("duplicate VOC id")
            seen.add(case.source_id)
        except NormalizationError as error:
            rejected.append({"line": line_number, "reason": str(error)})
            continue
        if case.case_status != "EXCLUDED":
            key = _duplicate_key(case)
            if key in first_by_inquiry:
                case = replace(
                    case,
                    text=None,
                    case_status="EXCLUDED",
                    exclusion_reason=EXCLUDED_DUPLICATE,
                    review_flags=(),
                    duplicate_of=first_by_inquiry[key],
                )
            else:
                first_by_inquiry[key] = case.source_id
                resolution = _resolution_key(case)
                if resolution in first_by_resolution:
                    case = replace(case, same_resolution_as=first_by_resolution[resolution])
                else:
                    first_by_resolution[resolution] = case.source_id
        cases.append(case)
    return cases, rejected
