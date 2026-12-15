from __future__ import annotations

import json
from dataclasses import dataclass

from app.ai.guardrails import evaluate_input_guardrail, is_korean_internal_note, validate_customer_draft_text
from app.ai.handoff import requires_franchise_handoff
from app.ai.models import DraftAction, DraftRequest, DraftResult, GenerationEvent, GenerationStatus
from app.ai.ollama import OllamaClient, OllamaError
from app.ai.voc_fallback import unsupported_time_bound_facts
from app.ai.prompting import (
    PROMPT_VERSION,
    VOC_REFERENCE_PROMPT_VERSION,
    build_prompt,
    build_voc_reference_prompt,
    prompt_version_for,
)

_RISK_TERMS = ("응급", "긴급", "위험", "안전", "자해", "폭력", "사고")


@dataclass(frozen=True)
class _ValidatedOutput:
    action: DraftAction
    draft_text: str | None
    escalation_reason: str | None
    cited_source_ids: list[str]


class DraftOrchestrator:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def create_draft(self, request: DraftRequest) -> DraftResult:
        official_ids = [item.source_id for item in request.official_evidence]
        voc_ids = [item.source_id for item in request.voc_references]
        version = prompt_version_for(request)
        rule_reason = self._required_escalation_reason(request)
        if rule_reason:
            return self._escalated(rule_reason, official_ids, voc_ids, GenerationStatus.RULE_ESCALATED, 0, version)
        try:
            generation = self.client.generate_json(build_prompt(request))
        except OllamaError:
            return self._escalated("AI 응답 생성에 실패하여 담당자 검토가 필요합니다.", official_ids, voc_ids, GenerationStatus.MODEL_ERROR, 0, version)
        try:
            output = self._validate_model_output(
                generation.text, set(official_ids), [item.title for item in request.official_evidence]
            )
        except ValueError:
            return self._escalated("AI 응답이 안전 형식 검증을 통과하지 않아 담당자 검토가 필요합니다.", official_ids, voc_ids, GenerationStatus.INVALID_MODEL_OUTPUT, generation.latency_ms, version)
        return DraftResult(output.action, output.draft_text, output.escalation_reason, output.cited_source_ids, self._event(official_ids, voc_ids, generation.latency_ms, GenerationStatus.COMPLETED, version))

    def create_reference_draft(self, request: DraftRequest) -> DraftResult:
        """Agent-reviewed draft from VOC references after the official gate found nothing.

        Every safety and routing rule of ``create_draft`` still applies first.
        The result is always DRAFT_FOR_REVIEW-for-an-agent or ESCALATE; the
        chatbot never calls this path.
        """
        official_ids = [item.source_id for item in request.official_evidence]
        voc_ids = [item.source_id for item in request.voc_references]
        rule_reason = self._required_escalation_reason(request, allow_voc_only=True)
        if rule_reason:
            return self._escalated(rule_reason, official_ids, voc_ids, GenerationStatus.RULE_ESCALATED, 0, VOC_REFERENCE_PROMPT_VERSION)
        try:
            generation = self.client.generate_json(build_voc_reference_prompt(request))
        except OllamaError:
            return self._escalated("AI 응답 생성에 실패하여 담당자 검토가 필요합니다.", official_ids, voc_ids, GenerationStatus.MODEL_ERROR, 0, VOC_REFERENCE_PROMPT_VERSION)
        titles = [item.title for item in (*request.official_evidence, *request.voc_references)]
        try:
            output = self._validate_model_output(generation.text, {*official_ids, *voc_ids}, titles)
            if output.action is DraftAction.DRAFT_FOR_REVIEW and not set(output.cited_source_ids) & set(voc_ids):
                raise ValueError("a reference draft must cite the VOC case it relied on")
            if output.draft_text and unsupported_time_bound_facts(output.draft_text, request.official_evidence):
                raise ValueError("a past case's amount, rate or date is not current policy")
        except ValueError:
            return self._escalated("AI 응답이 안전 형식 검증을 통과하지 않아 담당자 검토가 필요합니다.", official_ids, voc_ids, GenerationStatus.INVALID_MODEL_OUTPUT, generation.latency_ms, VOC_REFERENCE_PROMPT_VERSION)
        return DraftResult(output.action, output.draft_text, output.escalation_reason, output.cited_source_ids, self._event(official_ids, voc_ids, generation.latency_ms, GenerationStatus.COMPLETED, VOC_REFERENCE_PROMPT_VERSION))

    def _required_escalation_reason(self, request: DraftRequest, *, allow_voc_only: bool = False) -> str | None:
        guardrail = evaluate_input_guardrail(request.inquiry_text)
        if guardrail.should_handoff:
            return guardrail.reason
        if request.has_individual_order_context:
            return "개별 주문 또는 계정 확인이 필요합니다."
        if requires_franchise_handoff(request.inquiry_text):
            return "개별 창업 상담은 담당자 검토가 필요합니다."
        if request.is_sensitive:
            return "민감한 문의는 담당자 검토가 필요합니다."
        if request.is_safety_related or any(term in request.inquiry_text for term in _RISK_TERMS):
            return "안전 또는 긴급 위험 관련 문의는 담당자가 즉시 처리해야 합니다."
        if request.is_urgent:
            return "긴급 문의는 담당자 확인이 필요합니다."
        if request.retrieval_failed:
            return "공식 지식 검색을 사용할 수 없어 담당자 검토가 필요합니다."
        if not request.official_evidence and not (allow_voc_only and request.voc_references):
            return "공식 근거가 부족하여 담당자 검토가 필요합니다."
        return None

    def _validate_model_output(
        self, raw: str, official_ids: set[str], document_titles: list[str]
    ) -> _ValidatedOutput:
        try:
            value = json.loads(raw)
            action = DraftAction(value["action"])
            draft_text, reason, citations = value.get("draft_text"), value.get("escalation_reason"), value.get("cited_source_ids")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid JSON contract") from exc
        if not isinstance(citations, list) or not all(isinstance(item, str) for item in citations) or not set(citations).issubset(official_ids):
            raise ValueError("invalid or non-official citations")
        if action is DraftAction.DRAFT_FOR_REVIEW:
            if not isinstance(draft_text, str) or not draft_text.strip() or not citations or reason is not None:
                raise ValueError("unsupported draft")
            validate_customer_draft_text(draft_text, document_titles=document_titles)
        elif (
            draft_text is not None
            or citations != []
            or not isinstance(reason, str)
            or not reason.strip()
            or not is_korean_internal_note(reason)
        ):
            raise ValueError("invalid escalation")
        return _ValidatedOutput(action, draft_text, reason, citations)

    def _event(self, official: list[str], voc: list[str], latency_ms: int, status: GenerationStatus, prompt_version: str = PROMPT_VERSION) -> GenerationEvent:
        return GenerationEvent(self.client.model, prompt_version, official, voc, latency_ms, status)

    def _escalated(self, reason: str, official: list[str], voc: list[str], status: GenerationStatus, latency_ms: int, prompt_version: str = PROMPT_VERSION) -> DraftResult:
        return DraftResult(DraftAction.ESCALATE, None, reason, [], self._event(official, voc, latency_ms, status, prompt_version))
