"""SEV verifier: build prompt -> one LLM call (bounded retries) -> validate -> fail-safe result.

* Transport failures (timeout, connection, HTTP) and invalid responses end in UNCERTAIN with the
  failure recorded; they are never turned into INSUFFICIENT or SUFFICIENT.
* Retries: at most ``max_attempts`` calls (default 1, cap 3) and only after a transport failure or an
  unparsable response.  A valid answer is never re-asked to get a different decision.
* SEV only judges the official candidates it was given; it cannot add evidence, so it cannot bypass
  ``build_official_context`` or the guardrails that run before and after it.
"""
from __future__ import annotations

from .client import LlmFailure, SevLlmClient
from .contracts import AnswerMode, SevDecision, SevRequest, SevResult, SevStatus
from .prompt import DEFAULT_PROMPT_VERSION, BuiltPrompt, build_prompt
from .response_validation import validate_response


class SelectiveEvidenceVerifier:
    def __init__(self, client: SevLlmClient, *, prompt_version: str = DEFAULT_PROMPT_VERSION, max_attempts: int = 1) -> None:
        if not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be 1..3")
        self.client = client
        self.prompt_version = prompt_version
        self.max_attempts = max_attempts

    def build(self, request: SevRequest) -> BuiltPrompt:
        return build_prompt(request, self.prompt_version)

    def verify(self, request: SevRequest, built: BuiltPrompt | None = None) -> SevResult:
        built = built or self.build(request)
        if not request.evidence:
            return SevResult(request.query_id, SevDecision.INSUFFICIENT, AnswerMode.NONE, SevStatus.OK, None,
                             reason_codes=("MISSING_INFORMATION",), reason="no official evidence candidate", attempts=0)
        last_error, raw, call = None, None, None
        total_latency = 0.0
        attempts = 0
        validated = None
        for attempts in range(1, self.max_attempts + 1):
            try:
                call = (self.client.generate(built.text, schema=built.output_schema) if built.output_schema is not None
                        else self.client.generate(built.text))
            except LlmFailure as exc:
                last_error = exc.kind
                continue
            total_latency += call.latency_ms
            raw = call.text
            validated = validate_response(raw, built)
            if validated.report.json_parsed and validated.report.required_fields_present:
                break  # a parsed answer is final; only unparsable output is retried
        if validated is None:
            return SevResult(request.query_id, SevDecision.UNCERTAIN, AnswerMode.NONE, SevStatus.TRANSPORT_ERROR, None,
                             reason_codes=(), reason="LLM call failed", error=last_error, attempts=attempts,
                             latency_ms=None)
        status = (SevStatus.INVALID_RESPONSE if not validated.report.schema_valid
                  else SevStatus.DOWNGRADED if validated.downgraded else SevStatus.OK)
        return SevResult(
            query_id=request.query_id, decision=validated.decision, answer_mode=validated.answer_mode, status=status,
            model_decision=validated.model_decision, reason_codes=validated.reason_codes,
            missing_information=validated.missing_information, applicable_conditions=validated.applicable_conditions,
            evidence=validated.quotes, reason=validated.reason, validation=validated.report,
            supported_evidence_ids=validated.supported_ids, error=last_error if status is not SevStatus.OK else None,
            attempts=attempts, latency_ms=round(total_latency, 3),
            prompt_tokens=call.prompt_tokens if call else None, completion_tokens=call.completion_tokens if call else None,
            load_ms=getattr(call, "load_ms", None), prompt_eval_ms=getattr(call, "prompt_eval_ms", None),
            eval_ms=getattr(call, "eval_ms", None), total_ms=getattr(call, "total_ms", None),
            done_reason=getattr(call, "done_reason", None), raw_response=raw)
