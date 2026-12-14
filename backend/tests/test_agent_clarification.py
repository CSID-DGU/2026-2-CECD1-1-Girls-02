from app.ai.agent import build_rag_agent_graph
from app.ai.models import DraftAction, DraftResult, GenerationEvent, GenerationStatus


class EmptyOfficialSearch:
    def search_official(self, _: str, *, top_k: int):
        assert top_k == 5
        return []


class EscalatingOrchestrator:
    def create_draft(self, _):
        return DraftResult(
            action=DraftAction.ESCALATE,
            draft_text=None,
            escalation_reason="공식 근거가 부족합니다.",
            cited_source_ids=[],
            event=GenerationEvent("test", "test", [], [], 0, GenerationStatus.RULE_ESCALATED),
        )


def test_safe_coupon_question_gets_one_clarification_before_handoff() -> None:
    graph = build_rag_agent_graph(search=EmptyOfficialSearch(), orchestrator=EscalatingOrchestrator())

    first = graph.invoke({"inquiry_text": "쿠폰 적용이 궁금해요."})
    assert first["intent"] == "COUPON_POLICY"
    assert first["missing_slots"] == ["coupon_type", "order_channel"]
    assert "온라인 주문" in first["clarification_question"]
    assert "result" not in first

    second = graph.invoke({"inquiry_text": "쿠폰 적용이 궁금해요. 온라인 주문이에요.", "clarification_count": 1})
    assert "clarification_question" not in second
    assert second["result"].action is DraftAction.ESCALATE
