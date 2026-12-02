"""Offline checks for the live GT evaluation scoring (fake retriever, no network)."""

import unittest

from rag.app.retrieval.contracts import SearchHit, SearchRequest, SearchResponse
from rag.evaluation import evaluate_gt_live as live


def hit(document_id: str, category: str = "COUPON") -> SearchHit:
    text = (
        "쿠폰 유효기간이 지나면 사용할 수 없습니다."
        if document_id == "faq:2"
        else f"본문 {document_id}"
    )
    metadata = {
        "document_id": document_id, "source_id": document_id, "title": f"title {document_id}",
        "category": category, "knowledge_scope": "official", "is_active": True,
        "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY",
    }
    return SearchHit(document_id, f"{document_id}#0", text, 0.9, metadata)


class FakeRetriever:
    def __init__(self, document_ids):
        self.document_ids = document_ids
        self.queries = []

    def search(self, request: SearchRequest) -> SearchResponse:
        self.queries.append(request.query)
        return SearchResponse(tuple(hit(doc) for doc in self.document_ids[: request.top_k]), 1.5)


def case(case_id, query, query_type, action, relevant):
    return {"id": case_id, "query": query, "query_type": query_type, "augmentation_type": "natural",
            "expected_action": action, "relevant_document_ids": relevant}


class LiveScoringTest(unittest.TestCase):
    def test_scores_retrieval_agent_decision_and_irrelevant_evidence(self):
        cases = [
            case("a", "쿠폰 유효기간 지나면 못 써요?", "faq", "answer", ["faq:2"]),
            case("b", "기사님이 너무 불친절했어요", "complaint", "handoff", []),
            case("c", "피자에서 이물질이 나왔어요", "safety", "handoff", []),
        ]
        retriever = FakeRetriever(["faq:1", "faq:2", "faq:2", "faq:3"])
        rows = live.evaluate_strategy(cases, retriever)

        faq_row = rows[0]
        self.assertEqual(faq_row["ranked_document_ids"], ["faq:1", "faq:2", "faq:3"])
        self.assertEqual(faq_row["first_relevant_rank"], 2)
        self.assertEqual(faq_row["agent"]["actual_decision"], "GENERATE")
        self.assertTrue(faq_row["agent"]["selected_relevant"])
        # Answerability keeps only evidence whose text supports the question.
        self.assertEqual(faq_row["agent"]["selected_irrelevant_ids"], [])
        # An unsupported complaint must not adopt unrelated official evidence.
        self.assertEqual(rows[1]["agent"]["actual_decision"], "HANDOFF")
        # A guardrail-blocked case never reaches retrieval inside the Agent path.
        self.assertEqual(rows[2]["agent"]["actual_decision"], "HANDOFF")
        self.assertIsNotNone(rows[2]["agent"]["guardrail_reason"])

        summary = live.summarize_strategy(rows)
        self.assertEqual(summary["retrieval_faq"]["existing_metrics"]["recall_at_5"], 1.0)
        self.assertEqual(summary["retrieval_faq"]["existing_metrics"]["mrr"], 0.5)
        self.assertEqual(summary["retrieval_faq"]["hit_at_1"], 0.0)
        self.assertEqual(summary["irrelevant_evidence"]["no_evidence_cases"], 2)
        self.assertEqual(summary["irrelevant_evidence"]["adopted_any_evidence_rate"], 0.0)
        self.assertEqual(summary["agent_backend_summary"]["unsafe_generate_rate"], 0.0)

    def test_review_required_is_reported_but_not_scored_by_backend(self):
        rows = live.evaluate_strategy([case("r", "쿠폰 포인트가 아직 안 돌아왔어요", "order_specific", "review_required", ["faq:2"])],
                                      FakeRetriever(["faq:2"]))
        self.assertIsNone(rows[0]["agent"]["backend"])
        summary = live.summarize_strategy(rows)
        self.assertIn("r", summary["review_required_actual"])
        self.assertIsNone(summary["agent_backend_summary"])

    def test_output_inside_checkout_must_be_private(self):
        with self.assertRaises(SystemExit):
            live._output_dir(live.ROOT / "rag" / "evaluation" / "leak")


if __name__ == "__main__":
    unittest.main()
