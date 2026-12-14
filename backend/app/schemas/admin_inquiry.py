from datetime import datetime

from pydantic import Field, field_validator

from app.core.public_id import INQUIRY, format_public_id
from app.db.models import (
    AiGenerationSource,
    AnswerDraft,
    Inquiry,
    InquiryStatus,
)
from app.schemas.common import CamelModel


def _not_blank(value: str) -> str:
    value = value.strip()

    if not value:
        raise ValueError("비어 있을 수 없습니다.")

    return value


# ---------- 목록 ----------

class AdminInquirySummary(CamelModel):
    inquiry_id: str
    title: str
    category_path: list[str]
    status: InquiryStatus
    created_at: datetime

    @classmethod
    def from_model(
        cls, inquiry: Inquiry
    ) -> "AdminInquirySummary":
        return cls(
            inquiry_id=format_public_id(INQUIRY, inquiry.id),
            title=inquiry.title,
            category_path=inquiry.category_path or [],
            status=inquiry.status,
            created_at=inquiry.created_at,
        )


# ---------- 상세 ----------

class SourceItem(CamelModel):
    document_id: str
    title: str | None
    excerpt: str | None

    @classmethod
    def from_model(
        cls, source: AiGenerationSource
    ) -> "SourceItem":
        return cls(
            document_id=source.document_id or source.source_id,
            title=source.title,
            excerpt=source.excerpt,
        )


class DraftData(CamelModel):
    answer_text: str | None
    sources: list[SourceItem]


class HandoffPacketData(CamelModel):
    intent: str
    collected_information: dict[str, str]
    attempted_evidence: list[str]
    reason_code: str
    priority: str
    summary: str
    required_follow_up: list[str]

    @classmethod
    def from_storage(cls, value: dict[str, object]) -> "HandoffPacketData":
        raw_details = value.get("collected_information", {})
        details = (
            {str(key): str(item) for key, item in raw_details.items()}
            if isinstance(raw_details, dict)
            else {}
        )
        raw_evidence = value.get("attempted_evidence", [])
        evidence = [str(item) for item in raw_evidence] if isinstance(raw_evidence, list) else []
        raw_follow_up = value.get("required_follow_up", [])
        follow_up = [str(item) for item in raw_follow_up] if isinstance(raw_follow_up, list) else []
        return cls(
            intent=str(value.get("intent") or "UNKNOWN"),
            collected_information=details,
            attempted_evidence=evidence,
            reason_code=str(value.get("reason_code") or "UNKNOWN"),
            priority=str(value.get("priority") or "NORMAL"),
            summary=str(value.get("summary") or ""),
            required_follow_up=follow_up,
        )


class AdminInquiryDetail(CamelModel):
    inquiry_id: str
    title: str
    content: str
    customer_name: str
    store_name: str | None
    category_path: list[str]
    summary: str | None
    category_suggestion: list[str] | None
    admin_memo: str | None
    handoff_packet: HandoffPacketData | None
    status: InquiryStatus
    draft: DraftData
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(
        cls,
        inquiry: Inquiry,
        *,
        answer_text: str | None,
        sources: list[AiGenerationSource],
    ) -> "AdminInquiryDetail":
        return cls(
            inquiry_id=format_public_id(INQUIRY, inquiry.id),
            title=inquiry.title,
            content=inquiry.content,
            customer_name=inquiry.customer_name,
            store_name=inquiry.store_name,
            category_path=inquiry.category_path or [],
            summary=inquiry.summary,
            category_suggestion=inquiry.category_suggestion,
            admin_memo=inquiry.admin_memo,
            handoff_packet=(HandoffPacketData.from_storage(inquiry.handoff_packet) if inquiry.handoff_packet else None),
            status=inquiry.status,
            draft=DraftData(
                answer_text=answer_text,
                sources=[
                    SourceItem.from_model(s)
                    for s in sources
                ],
            ),
            created_at=inquiry.created_at,
            updated_at=inquiry.updated_at,
        )


# ---------- 초안 수정 ----------

class DraftUpdateRequest(CamelModel):
    answer_text: str = Field(max_length=5000)

    @field_validator("answer_text")
    @classmethod
    def _required(cls, value: str) -> str:
        return _not_blank(value)


class DraftUpdatedData(CamelModel):
    inquiry_id: str
    status: InquiryStatus
    answer_text: str
    updated_at: datetime

    @classmethod
    def from_models(
        cls,
        inquiry: Inquiry,
        draft: AnswerDraft,
    ) -> "DraftUpdatedData":
        return cls(
            inquiry_id=format_public_id(INQUIRY, inquiry.id),
            status=inquiry.status,
            answer_text=draft.edited_text or "",
            updated_at=draft.updated_at,
        )


# ---------- 답변 승인 ----------

class ApproveRequest(CamelModel):
    approved_answer: str = Field(max_length=5000)

    @field_validator("approved_answer")
    @classmethod
    def _required(cls, value: str) -> str:
        return _not_blank(value)


class ApprovedData(CamelModel):
    inquiry_id: str
    status: InquiryStatus
    answered_at: datetime

    @classmethod
    def from_model(
        cls, inquiry: Inquiry
    ) -> "ApprovedData":
        return cls(
            inquiry_id=format_public_id(INQUIRY, inquiry.id),
            status=inquiry.status,
            answered_at=inquiry.answered_at,
        )


# ---------- 상태 변경 ----------

class StatusChangeRequest(CamelModel):
    status: str = Field(
        description="변경할 문의 상태"
    )
    memo: str | None = Field(
        default=None,
        max_length=1000,
        description="담당자 내부 메모",
    )


class StatusChangedData(CamelModel):
    inquiry_id: str
    previous_status: InquiryStatus
    status: InquiryStatus
    updated_at: datetime
