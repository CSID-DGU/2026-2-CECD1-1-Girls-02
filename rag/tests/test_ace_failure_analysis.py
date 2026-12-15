"""Offline checks for the ACE-Gate Phase 1 failure analysis (synthetic data only)."""

import json
import tempfile
import unittest
from pathlib import Path

from rag.evaluation import ace_failure_analysis as fa


def hit(doc, text, category="DELIVERY", title="FAQ: 배달 주문 시, 배달료가 별도로 있나요?"):
    return {"chunk_id": f"{doc}#0", "document_id": doc, "score": 0.6, "text": text,
            "metadata": {"source_id": doc, "document_id": doc, "title": title, "category": category,
                         "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"}}


class OutcomeTest(unittest.TestCase):
    def test_outcomes_cover_answerable_and_unanswerable_cases(self):
        self.assertEqual(fa.outcome(set(), ["a"], []), "correct_rejection")
        self.assertEqual(fa.outcome(set(), ["a"], ["a"]), "false_acceptance")
        self.assertEqual(fa.outcome({"x"}, ["a"], ["a"]), "retrieval_failure")
        self.assertEqual(fa.outcome({"x"}, ["x", "a"], ["a"]), "false_rejection")
        self.assertEqual(fa.outcome({"x"}, ["x", "a"], ["x", "a"]), "accepted_with_unlabeled")
        self.assertEqual(fa.outcome({"x"}, ["x", "a"], ["x"]), "clean")


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.item = {"id": "q1", "query": "배달 주문 시 배달료가 별도로 있나요?", "relevant": ["faq:138"],
                     "hits": [hit("faq:138", "카테고리: DELIVERY 질문: 배달 주문 시, 배달료가 별도로 있나요? 답변: 배달료는 매장마다 다릅니다."),
                              hit("faq:63", "카테고리: ORDER 질문: 최소 주문금액 답변: 18,000원", category="ORDER", title="FAQ: 최소 주문금액")]}

    def test_trace_records_filters_and_matches_production_gate(self):
        record = fa.trace_item(self.item, {"query_type": "faq", "review_status": "pending"})
        self.assertEqual(record["outcome"], "clean")
        self.assertEqual(record["selected_document_ids"], ["faq:138"])
        self.assertEqual(record["review_status_file"], "pending")
        self.assertTrue(record["human_reviewed"])
        first, second = record["top5"]
        self.assertTrue(first["category_pass"] and first["keyword_pass"])
        self.assertFalse(second["category_pass"])  # ORDER chunk under an inferred DELIVERY query
        self.assertEqual(first["keyword_pass"], first["keyword_pass_production"])
        self.assertIn("chatbot_route_estimate", record["service_routing"])
        report = fa.verify([record], {"q1": ["faq:138"]})
        self.assertTrue(report["reproduced"])

    def test_ablation_keeps_shape_and_counts_regressions(self):
        summary, per_query = fa.run_ablation([self.item], {"q1": {}})
        self.assertEqual(set(summary["variants"]), set(fa.VARIANTS))
        self.assertEqual(summary["variants"]["no_gate"]["false_rejection_rate"], 0.0)
        self.assertEqual(len(per_query), 1)


class AnnotationTest(unittest.TestCase):
    def test_duplicate_annotation_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "a.jsonl"), Path(tmp, "b.jsonl")
            a.write_text(json.dumps({"id": "q"}) + "\n// comment\n", encoding="utf-8")
            b.write_text(json.dumps({"id": "q"}) + "\n", encoding="utf-8")
            self.assertEqual(list(fa.load_annotations([a])), ["q"])
            with self.assertRaises(ValueError):
                fa.load_annotations([a, b])


if __name__ == "__main__":
    unittest.main()
