"""관리자 ACE-Gate Decision Inspector API.

- 기본 비활성(ACE_GATE_INSPECTOR_ENABLED=false). 활성화해도 X-Admin-Token이 서버 설정값과 일치해야 한다.
  (기존 관리자 API는 시연용으로 인증을 생략하지만, 이 API는 기업 문서 발췌와 판정 내부를 다루므로 서버에서 검사한다.)
- 읽기 전용: 공식 검색 1회, A2·동결 ACE-Gate 판정, P3가 선택한 경우에만 SEV. 답변 생성, VOC 검색, DB 쓰기는 하지 않는다.
- 고객 챗봇과 관리자 초안의 ACE_GATE_MODE는 바꾸지 않는다.
"""
from __future__ import annotations

import hmac
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, Field, field_validator

from app.core.config import get_settings
from app.core.errors import AppError, ErrorCode
from app.core.response import ApiResponse, ok

router = APIRouter(prefix="/api/v1/admin/ace-gate", tags=["관리자 ACE-Gate 분석"])


class AceGateAnalyzeRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, description="분석할 질문 (저장하지 않음)")
    request_type: Literal["CUSTOMER_CHAT", "AGENT_DRAFT"] = Field(alias="requestType", default="CUSTOMER_CHAT")

    model_config = {"populate_by_name": True}

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


def require_inspector_admin(x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None) -> None:
    settings = get_settings()
    if not settings.ace_gate_inspector_enabled:
        raise AppError(ErrorCode.ACE_GATE_INSPECTOR_DISABLED)
    expected = settings.ace_gate_inspector_admin_token
    if not x_admin_token:
        raise AppError(ErrorCode.ADMIN_UNAUTHORIZED)
    if not expected or not hmac.compare_digest(x_admin_token.encode(), expected.encode()):
        raise AppError(ErrorCode.ADMIN_FORBIDDEN)


def get_inspector() -> Any:
    from app.ai.runtime import get_ace_gate_inspector

    return get_ace_gate_inspector()


AdminOnly = Annotated[None, Depends(require_inspector_admin)]


@router.post("/analyze", response_model=ApiResponse[dict[str, Any]])
def analyze(body: AceGateAnalyzeRequest, _: AdminOnly, inspector: Annotated[Any, Depends(get_inspector)]) -> ApiResponse[dict[str, Any]]:
    from app.ai.evidence_gate.runtime.inspector import AnalysisBusy

    try:
        data = inspector.analyze(body.question, body.request_type)
    except AnalysisBusy as exc:
        raise AppError(ErrorCode.ACE_GATE_ANALYSIS_BUSY) from exc
    return ok(data, code="ACE_GATE_ANALYSIS_SUCCESS", message="ACE-Gate 분석이 완료되었습니다.")
