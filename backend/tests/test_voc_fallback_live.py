"""Live integration: real official Chroma, real local VOC Chroma, real BGE-M3.

Skipped unless RUN_LIVE_VOC_FALLBACK=1.  The LLM is replaced by a recorder so
routing and retrieval are checked deterministically; use
``scripts/check_voc_fallback.py`` for an end-to-end run with Ollama.

    RUN_LIVE_VOC_FALLBACK=1 CHROMA_VOC_HOST=localhost CHROMA_VOC_PORT=8001 pytest tests/test_voc_fallback_live.py
"""
import json
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LIVE_VOC_FALLBACK") != "1", reason="live Chroma test")


class RecordingOllama:
    model = "recording"

    def __init__(self):
        self.prompts = []

    def generate_json(self, prompt):
        from app.ai.ollama import OllamaGeneration

        self.prompts.append(prompt)
        context = json.loads(prompt.split("INPUT CONTEXT:\n", 1)[1])
        evidence = context.get("official_evidence_authoritative") or context.get("voc_references_historical_cases")
        cited = [evidence[0]["source_id"]] if evidence else []
        return OllamaGeneration(json.dumps({"action": "DRAFT_FOR_REVIEW", "draft_text": "확인 후 안내드리겠습니다.",
                                            "escalation_reason": None, "cited_source_ids": cited}), 1)


@pytest.fixture(scope="module")
def runtime():
    from app.ai.agent import build_rag_agent_graph
    from app.ai.orchestrator import DraftOrchestrator
    from app.ai.runtime import build_rag_agent_runtime
    from app.ai.voc_fallback import VocFallbackSettings
    from app.core.config import Settings

    settings = Settings()
    real = build_rag_agent_runtime(settings)
    real.warmup()
    ollama = RecordingOllama()
    graph = build_rag_agent_graph(
        search=real.search, orchestrator=DraftOrchestrator(ollama), top_k=settings.rag_top_k,
        voc_search=_voc_search_of(settings),
        voc_settings=VocFallbackSettings(collection=settings.chroma_voc_collection),
    )
    return graph, ollama


def _voc_search_of(settings):
    from rag.app.retrieval.dense import BgeM3Embedder

    from app.ai.runtime import build_voc_reference_search

    return build_voc_reference_search(settings, BgeM3Embedder(model_name=settings.rag_embedding_model))


def invoke(graph, question, purpose="INQUIRY_DRAFT"):
    state = {"inquiry_text": question}
    if purpose:
        state["request_purpose"] = purpose
    return graph.invoke(state)


def test_official_evidence_sufficient_skips_voc(runtime):
    state = invoke(runtime[0], "쿠폰 유효기간은 얼마나 되나요?")
    trace = state["retrieval_trace"]
    assert trace["official"]["sufficient"] is True
    assert trace["voc_fallback"]["executed"] is False
    assert trace["context"]["voc_source_ids"] == []


@pytest.mark.parametrize("question", ["라지랑 엑스라지 크기 차이가 얼마나 나요?", "등록한 E쿠폰을 다른 계정으로 옮길 수 있나요?", "콜라보 이벤트 쿠폰이 등록이 안 돼요"])
def test_insufficient_official_evidence_uses_local_voc_for_agent_draft(runtime, question):
    graph, ollama = runtime
    state = invoke(graph, question)
    trace = state["retrieval_trace"]
    assert trace["official"]["sufficient"] is False
    assert trace["voc_fallback"]["reason"] == "voc_references_found"
    assert trace["context"]["voc_source_ids"] and trace["context"]["official_source_ids"] == []
    assert state["result"].event.prompt_version == "agent-voc-reference-v1"
    assert all(hit["document_id"].startswith("voc:") for hit in trace["voc_fallback"]["hits"])
    assert "voc_references_historical_cases" in ollama.prompts[-1]


def test_same_question_from_chatbot_does_not_search_voc(runtime):
    state = invoke(runtime[0], "라지랑 엑스라지 크기 차이가 얼마나 나요?", purpose=None)
    assert state["retrieval_trace"]["voc_fallback"] == {"executed": False, "reason": "not_agent_draft_request", "hits": [], "latency_ms": None}
    assert state["result"].action.value == "ESCALATE"


@pytest.mark.parametrize("question", ["아르바이트 모집하나요?", "피자 먹고 배가 아파요"])
def test_unrelated_question_finds_no_valid_voc_case(runtime, question):
    state = invoke(runtime[0], question)
    fallback = state["retrieval_trace"]["voc_fallback"]
    assert fallback["executed"] is True and fallback["reason"] == "voc_no_relevant_case"
    assert state["result"].action.value == "ESCALATE"
