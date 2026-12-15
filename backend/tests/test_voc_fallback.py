"""Official-first conditional VOC fallback (fake search and Ollama, no network)."""
import importlib.util
import json
import unittest

import pytest

from app.ai.agent import AGENT_DRAFT_PURPOSE, build_rag_agent_graph
from app.ai.context import RetrievedChunk
from app.ai.models import DraftAction, DraftRequest, Evidence, EvidenceKind, GenerationStatus
from app.ai.ollama import OllamaGeneration
from app.ai.orchestrator import DraftOrchestrator
from app.ai.prompting import PROMPT_VERSION, VOC_REFERENCE_PROMPT_VERSION
from app.ai.retrieval_adapter import OfficialRetrievalUnavailable
from app.ai.voc_fallback import (
    FallbackReason,
    VocFallbackSettings,
    VocReferenceSearch,
    VocReferenceUnavailable,
    assess_voc_references,
)

needs_langgraph = pytest.mark.skipif(not importlib.util.find_spec("langgraph"), reason="langgraph is not installed")

OFFICIAL_DRAFT = '{"action":"DRAFT_FOR_REVIEW","draft_text":"쿠폰 유효기간은 발급 후 3개월입니다.","escalation_reason":null,"cited_source_ids":["faq:124"]}'
VOC_DRAFT = '{"action":"DRAFT_FOR_REVIEW","draft_text":"회원 탈퇴는 마이페이지 화면 하단에서 진행하실 수 있습니다.","escalation_reason":null,"cited_source_ids":["voc:case-1"]}'


def official_hit(text="쿠폰 유효기간은 발급 후 3개월입니다.", title="FAQ: 쿠폰 유효기간", category="COUPON"):
    return RetrievedChunk("faq-124#0", text, 0.62, {
        "source_id": "faq:124", "document_id": "faq:124", "title": title, "knowledge_scope": "official",
        "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY", "category": category,
    })


def voc_hit(source_id="voc:case-1", score=0.70, text=None, **overrides):
    metadata = {
        "source_id": source_id, "document_id": source_id, "title": "회원가입 탈퇴문의",
        "collection": "brand_a_voc_cases", "knowledge_scope": "voc", "is_active": True,
        "review_status": "APPROVED", "allowed_use": "AGENT_REFERENCE_ONLY",
        "authority_level": "HISTORICAL_CASE", "case_status": "READY_FOR_REVIEW",
    }
    metadata.update(overrides)
    body = text or "문의 요약: 회원 탈퇴 방법 문의드립니다.\n처리 요약: 회원 탈퇴는 마이페이지 화면 우측 하단에서 진행하실 수 있습니다."
    return RetrievedChunk(f"{source_id}#0", body, score, metadata)


class OfficialSearch:
    def __init__(self, hits=(), error=False):
        self.hits, self.error, self.calls = list(hits), error, 0

    def search_official(self, query, *, top_k):
        self.calls += 1
        if self.error:
            raise OfficialRetrievalUnavailable("down")
        return self.hits


class VocSearch:
    def __init__(self, hits=(), error=None):
        self.hits, self.error, self.calls = list(hits), error, 0

    def search_voc(self, query, *, top_k):
        self.calls += 1
        self.top_k = top_k
        if self.error:
            raise VocReferenceUnavailable(self.error)
        return self.hits


class Ollama:
    model = "test-model"

    def __init__(self, text=VOC_DRAFT):
        self.text, self.prompts = text, []

    def generate_json(self, prompt):
        self.prompts.append(prompt)
        return OllamaGeneration(text=self.text, latency_ms=5)


def run(query, *, official, voc=None, ollama=None, purpose=AGENT_DRAFT_PURPOSE, **flags):
    ollama = ollama or Ollama()
    graph = build_rag_agent_graph(search=official, orchestrator=DraftOrchestrator(ollama), voc_search=voc)
    state = {"inquiry_text": query, **flags}
    if purpose:
        state["request_purpose"] = purpose
    return graph.invoke(state), ollama


@needs_langgraph
class TestOfficialFirstFallback:
    def test_sufficient_official_evidence_never_calls_voc(self):
        voc = VocSearch([voc_hit()])
        state, ollama = run("쿠폰 유효기간이 지나면 못 쓰나요?", official=OfficialSearch([official_hit()]), voc=voc, ollama=Ollama(OFFICIAL_DRAFT))

        assert voc.calls == 0
        assert state["result"].action is DraftAction.DRAFT_FOR_REVIEW
        assert state["result"].event.prompt_version == PROMPT_VERSION
        assert state["retrieval_trace"]["voc_fallback"] == {"executed": False, "reason": "official_evidence_sufficient", "hits": [], "latency_ms": None}
        assert '"voc_references_non_authoritative":[]' in ollama.prompts[0]

    def test_conflicting_voc_is_unused_when_official_policy_covers_the_question(self):
        conflicting = voc_hit(text="문의 요약: 쿠폰 유효기간\n처리 요약: 쿠폰 유효기간은 1년이라고 안내했습니다.")
        voc = VocSearch([conflicting])
        state, ollama = run("쿠폰 유효기간이 지나면 못 쓰나요?", official=OfficialSearch([official_hit()]), voc=voc, ollama=Ollama(OFFICIAL_DRAFT))

        assert voc.calls == 0
        assert "1년" not in ollama.prompts[0]
        assert state["result"].cited_source_ids == ["faq:124"]

    def test_insufficient_official_evidence_on_agent_draft_uses_voc_reference(self):
        voc = VocSearch([voc_hit()])
        state, ollama = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch([official_hit()]), voc=voc)

        result = state["result"]
        assert voc.calls == 1 and voc.top_k == 5
        assert result.action is DraftAction.DRAFT_FOR_REVIEW
        assert result.cited_source_ids == ["voc:case-1"]
        assert result.event.prompt_version == VOC_REFERENCE_PROMPT_VERSION
        assert result.event.voc_reference_ids == ["voc:case-1"] and result.event.official_source_ids == []
        prompt = ollama.prompts[0]
        assert '"voc_references_historical_cases":[{"source_id":"voc:case-1"' in prompt
        assert "Official evidence, when present, always overrides past cases" in prompt
        trace = state["retrieval_trace"]
        assert trace["official"]["sufficient"] is False and trace["official"]["hits"][0]["document_id"] == "faq:124"
        assert trace["voc_fallback"]["executed"] is True
        assert trace["voc_fallback"]["reason"] == "voc_references_found"
        assert trace["voc_fallback"]["hits"] == [{"chunk_id": "voc:case-1#0", "document_id": "voc:case-1", "score": 0.7, "eligible": True, "reject_reason": None}]
        assert trace["context"] == {"official_source_ids": [], "voc_source_ids": ["voc:case-1"]}
        assert "마이페이지" not in json.dumps(trace, ensure_ascii=False)  # no case text in the trace

    def test_chatbot_request_never_calls_voc_and_hands_off(self):
        voc = VocSearch([voc_hit()])
        state, ollama = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch([official_hit()]), voc=voc, purpose=None)

        assert voc.calls == 0 and ollama.prompts == []
        assert state["result"].action is DraftAction.ESCALATE
        assert state["result"].escalation_reason == "공식 근거가 부족하여 담당자 검토가 필요합니다."
        assert state["retrieval_trace"]["voc_fallback"]["reason"] == "not_agent_draft_request"

    @pytest.mark.parametrize(
        "hit, reason",
        [
            (voc_hit(score=0.50), "low_similarity"),
            (voc_hit(title="주차 문의", text="문의 요약: 주차장 문의\n처리 요약: 매장 주변 공영주차장을 이용하시도록 안내했습니다."), "no_topic_overlap"),
            (voc_hit(text="문의 요약: 회원 탈퇴 문의\n처리 요약: 확인"), "no_reusable_resolution"),
        ],
        ids=["low-score", "off-topic", "no-answer"],
    )
    def test_irrelevant_voc_falls_back_to_handoff_without_llm(self, hit, reason):
        state, ollama = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=VocSearch([hit]))

        assert ollama.prompts == []
        assert state["result"].action is DraftAction.ESCALATE
        fallback = state["retrieval_trace"]["voc_fallback"]
        assert fallback["reason"] == "voc_no_relevant_case"
        assert fallback["hits"][0]["reject_reason"] == reason

    def test_safety_inquiry_is_handed_off_before_any_search(self):
        official, voc = OfficialSearch([official_hit()]), VocSearch([voc_hit()])
        state, ollama = run("피자에 이물질이 나왔어요", official=official, voc=voc)

        assert official.calls == 0 and voc.calls == 0 and ollama.prompts == []
        assert state["result"].action is DraftAction.ESCALATE
        assert state["retrieval_trace"]["voc_fallback"]["reason"] == "rule_or_safety_handoff"

    def test_manual_safety_flag_also_precedes_voc(self):
        voc = VocSearch([voc_hit()])
        state, _ = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=voc, is_safety_related=True)

        assert voc.calls == 0 and state["result"].action is DraftAction.ESCALATE

    def test_official_outage_is_not_treated_as_missing_evidence(self):
        voc = VocSearch([voc_hit()])
        state, _ = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(error=True), voc=voc)

        assert voc.calls == 0
        assert state["retrieval_failed"] is True
        assert state["result"].escalation_reason == "공식 지식 검색을 사용할 수 없어 담당자 검토가 필요합니다."
        assert state["retrieval_trace"]["voc_fallback"]["reason"] == "official_retrieval_failed"

    @pytest.mark.parametrize(
        "reason", [FallbackReason.COLLECTION_UNAVAILABLE, FallbackReason.COLLECTION_EMPTY, FallbackReason.SEARCH_ERROR]
    )
    def test_voc_unavailability_becomes_a_normal_handoff(self, reason):
        state, ollama = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=VocSearch(error=reason))

        assert ollama.prompts == []
        assert state["result"].action is DraftAction.ESCALATE
        assert state["result"].escalation_reason == "공식 근거가 부족하여 담당자 검토가 필요합니다."
        assert state["retrieval_trace"]["voc_fallback"]["reason"] == reason.value

    def test_missing_voc_configuration_is_recorded(self):
        state, _ = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=None)

        assert state["retrieval_trace"]["voc_fallback"]["reason"] == "voc_search_not_configured"
        assert state["result"].action is DraftAction.ESCALATE

    def test_reference_draft_must_cite_a_voc_case(self):
        uncited = '{"action":"DRAFT_FOR_REVIEW","draft_text":"마이페이지에서 진행하실 수 있습니다.","escalation_reason":null,"cited_source_ids":[]}'
        unknown = '{"action":"DRAFT_FOR_REVIEW","draft_text":"마이페이지에서 진행하실 수 있습니다.","escalation_reason":null,"cited_source_ids":["voc:other"]}'
        for text in (uncited, unknown):
            state, _ = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=VocSearch([voc_hit()]), ollama=Ollama(text))
            assert state["result"].action is DraftAction.ESCALATE
            assert state["result"].event.status is GenerationStatus.INVALID_MODEL_OUTPUT


class TestVocAssessment:
    @pytest.mark.parametrize(
        "overrides, reason",
        [
            ({"review_status": "PENDING_REVIEW"}, "metadata:review_status"),
            ({"allowed_use": "DRAFT_ONLY"}, "metadata:allowed_use"),
            ({"authority_level": "OFFICIAL_FAQ"}, "metadata:authority_level"),
            ({"is_active": False}, "metadata:is_active"),
            ({"collection": "brand_b_voc_cases"}, "metadata:collection"),
            ({"knowledge_scope": "official"}, "metadata:knowledge_scope"),
        ],
        ids=["unapproved", "draft-use", "official-trust", "inactive", "other-brand", "official-scope"],
    )
    def test_unapproved_or_other_brand_cases_are_excluded(self, overrides, reason):
        assessment = assess_voc_references("회원 탈퇴는 어디서 하나요?", [voc_hit(**overrides)], VocFallbackSettings())

        assert assessment.eligible_hits == ()
        assert assessment.rejected == (("voc:case-1#0", reason),)

    def test_reference_limit_and_threshold_come_from_settings(self):
        hits = [voc_hit(source_id=f"voc:case-{index}", score=0.60) for index in range(4)]

        default = assess_voc_references("회원 탈퇴는 어디서 하나요?", hits, VocFallbackSettings())
        strict = assess_voc_references("회원 탈퇴는 어디서 하나요?", hits, VocFallbackSettings(min_score=0.65))

        assert len(default.eligible_hits) == 3 and default.rejected[-1][1] == "over_reference_limit"
        assert strict.eligible_hits == ()

    def test_invalid_settings_are_rejected(self):
        with pytest.raises(ValueError):
            VocFallbackSettings(min_score=1.5)


class TestVocReferenceSearch:
    def test_missing_collection_is_a_typed_reason(self):
        from rag.app.retrieval.voc import VocCollectionNotFoundError

        def connect():
            raise VocCollectionNotFoundError("missing")

        with pytest.raises(VocReferenceUnavailable) as error:
            VocReferenceSearch(connect).search_voc("질문", top_k=5)
        assert error.value.reason is FallbackReason.COLLECTION_UNAVAILABLE

    def test_empty_collection_and_query_error_are_typed_reasons(self):
        class Service:
            def __init__(self, size, fail=False):
                self.size, self.fail = size, fail

            def count(self):
                return self.size

            def search(self, request):
                assert request.caller == "agent_draft"
                assert request.filters.scope.value == "voc"
                raise RuntimeError("query failed")

        with pytest.raises(VocReferenceUnavailable) as empty:
            VocReferenceSearch(lambda: Service(0)).search_voc("질문", top_k=5)
        with pytest.raises(VocReferenceUnavailable) as failed:
            VocReferenceSearch(lambda: Service(3)).search_voc("질문", top_k=5)
        assert empty.value.reason is FallbackReason.COLLECTION_EMPTY
        assert failed.value.reason is FallbackReason.SEARCH_ERROR


def test_chatbot_caller_cannot_request_voc_scope():
    from rag.app.retrieval.contracts import KnowledgeScope, SearchFilter, SearchRequest

    with pytest.raises(PermissionError):
        SearchRequest("질문", SearchFilter(scope=KnowledgeScope.VOC), caller="chatbot")


def test_voc_chroma_filter_requires_approved_agent_only_historical_cases():
    from rag.app.retrieval.contracts import KnowledgeScope, SearchFilter
    from rag.app.retrieval.filters import chroma_where

    assert chroma_where(SearchFilter(scope=KnowledgeScope.VOC)) == {"$and": [
        {"knowledge_scope": "voc"}, {"is_active": True}, {"review_status": "APPROVED"},
        {"allowed_use": "AGENT_REFERENCE_ONLY"}, {"authority_level": "HISTORICAL_CASE"},
    ]}


def test_reference_draft_keeps_every_rule_handoff():
    orchestrator = DraftOrchestrator(Ollama())
    reference = [Evidence("voc:case-1", "회원가입 탈퇴문의", "문의 요약: ...\n처리 요약: ...", EvidenceKind.VOC_REFERENCE)]
    for request in (
        DraftRequest("회원 탈퇴는 어디서 하나요?", voc_references=reference, has_individual_order_context=True),
        DraftRequest("회원 탈퇴는 어디서 하나요?", voc_references=reference, is_urgent=True),
        DraftRequest("회원 탈퇴는 어디서 하나요?", voc_references=[]),
    ):
        result = orchestrator.create_reference_draft(request)
        assert result.action is DraftAction.ESCALATE
        assert result.event.status is GenerationStatus.RULE_ESCALATED


def test_official_only_draft_still_requires_official_evidence():
    reference = [Evidence("voc:case-1", "회원가입 탈퇴문의", "...", EvidenceKind.VOC_REFERENCE)]
    result = DraftOrchestrator(Ollama()).create_draft(DraftRequest("회원 탈퇴는 어디서 하나요?", voc_references=reference))

    assert result.action is DraftAction.ESCALATE
    assert result.escalation_reason == "공식 근거가 부족하여 담당자 검토가 필요합니다."


@needs_langgraph
def test_health_or_foreign_object_complaint_never_reaches_voc_even_if_guardrail_misses_it(monkeypatch):
    import app.ai.agent as agent_module
    from app.ai.guardrails import InputGuardrailDecision

    # The input guardrail now catches this text first (main c2ffd71).
    voc = VocSearch([voc_hit()])
    state, ollama = run("피자 먹고 배탈이 났어요", official=OfficialSearch(), voc=voc)
    assert voc.calls == 0 and ollama.prompts == []
    assert state["result"].action is DraftAction.ESCALATE
    assert state["retrieval_trace"]["voc_fallback"]["reason"] == "rule_or_safety_handoff"

    # Simulate a guardrail miss: the VOC safety precheck is still the second line of defence.
    monkeypatch.setattr(agent_module, "evaluate_input_guardrail", lambda _text: InputGuardrailDecision(False))
    voc = VocSearch([voc_hit()])
    state, ollama = run("피자 먹고 배탈이 났어요", official=OfficialSearch(), voc=voc)
    assert voc.calls == 0 and ollama.prompts == []
    assert state["result"].action is DraftAction.ESCALATE
    assert state["retrieval_trace"]["voc_fallback"]["reason"] == "voc_safety_precheck"


@needs_langgraph
@pytest.mark.parametrize("fact", ["추가 금액은 4,000원입니다", "최대 30% 할인됩니다", "3월 1일까지 사용 가능합니다", "2025년에 종료되었습니다"])
def test_reference_draft_with_past_amount_rate_or_date_is_rejected(fact):
    text = json.dumps({"action": "DRAFT_FOR_REVIEW", "draft_text": f"회원 탈퇴는 마이페이지에서 가능합니다. {fact}.",
                       "escalation_reason": None, "cited_source_ids": ["voc:case-1"]}, ensure_ascii=False)
    state, _ = run("회원 탈퇴는 어디서 하나요?", official=OfficialSearch(), voc=VocSearch([voc_hit()]), ollama=Ollama(text))

    assert state["result"].action is DraftAction.ESCALATE
    assert state["result"].event.status is GenerationStatus.INVALID_MODEL_OUTPUT


def test_time_bound_fact_stated_by_official_evidence_is_allowed():
    from app.ai.voc_fallback import unsupported_time_bound_facts

    official = [Evidence("faq:1", "FAQ", "추가 금액은 4,000원입니다.", EvidenceKind.OFFICIAL)]
    assert unsupported_time_bound_facts("사이즈 업 추가 금액은 4,000 원입니다.", official) == []
    assert unsupported_time_bound_facts("L은 13인치, XL은 14인치입니다.", []) == []


@needs_langgraph
@pytest.mark.parametrize("purpose", [None, AGENT_DRAFT_PURPOSE], ids=["chatbot", "agent-draft"])
def test_spacing_free_question_now_uses_official_evidence_on_both_paths(purpose):
    """A2: an unspaced question matches its official FAQ, so neither path needs VOC."""
    faq = RetrievedChunk("faq-138#0", "배달료는 매장과 배달 거리에 따라 다르게 책정될 수 있습니다.", 0.72, {
        "source_id": "faq:138", "document_id": "faq:138", "title": "FAQ: 배달 주문 시, 배달료가 추가되나요?",
        "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY", "category": "DELIVERY",
    })
    draft = '{"action":"DRAFT_FOR_REVIEW","draft_text":"배달료는 매장과 거리에 따라 달라질 수 있습니다.","escalation_reason":null,"cited_source_ids":["faq:138"]}'
    voc = VocSearch([voc_hit()])
    state, _ = run("배달주문시,배달료가추가되나요", official=OfficialSearch([faq]), voc=voc, ollama=Ollama(draft), purpose=purpose)

    assert voc.calls == 0
    assert state["result"].action is DraftAction.DRAFT_FOR_REVIEW
    assert state["result"].event.prompt_version == PROMPT_VERSION
    assert state["retrieval_trace"]["voc_fallback"]["reason"] == "official_evidence_sufficient"
