"""Offline checks for the dynamic Top-K experiment (fake hits, no network)."""

import unittest

from rag.app.retrieval.contracts import SearchHit
from rag.evaluation import experiment_dynamic_topk as exp


def hit(doc, score, text="쿠폰 유효기간은 발급 후 3개월입니다."):
    metadata = {"source_id": doc, "document_id": doc, "title": f"FAQ: 쿠폰 유효기간 {doc}", "category": "COUPON",
                "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"}
    return SearchHit(doc, f"{doc}#0", text, score, metadata)


def item(case_id, query, relevant, hits):
    return {"id": case_id, "query": query, "relevant": set(relevant), "hits": tuple(hits)}


VARIANTS = {v.name: v for v in exp.variants()}


class DynamicTopKTest(unittest.TestCase):
    def setUp(self):
        self.items = [
            item("a", "쿠폰 유효기간이 얼마나 되나요?", ["faq:1"],
                 [hit("faq:1", 0.70), hit("faq:2", 0.66), hit("faq:3", 0.55), hit("faq:4", 0.50), hit("faq:5", 0.45)]),
            item("b", "쿠폰 유효기간 지나면 연장되나요?", ["faq:6", "faq:7"],
                 [hit("faq:6", 0.62), hit("faq:8", 0.60), hit("faq:7", 0.53), hit("faq:9", 0.49), hit("faq:10", 0.47)]),
            item("c", "주차장 있나요?", [],
                 [hit("faq:11", 0.51, "매장 위치 안내"), hit("faq:12", 0.50, "매장 위치 안내"), hit("faq:13", 0.49, "영업시간")]),
        ]

    def test_variant_rules_keep_expected_chunks_including_zero(self):
        hits = self.items[0]["hits"]
        self.assertEqual(len(VARIANTS["R0:top5"].keep(hits)), 5)
        self.assertEqual(len(VARIANTS["R1-A:top3"].keep(hits)), 3)
        self.assertEqual([h.document_id for h in VARIANTS["R1-C:k5:m0.06"].keep(hits)], ["faq:1", "faq:2"])
        self.assertEqual(VARIANTS["R1-B:k5:t0.6"].keep(self.items[2]["hits"]), [])

    def test_metrics_report_retention_multi_evidence_and_blocking(self):
        summary, rows = exp.evaluate_variant(VARIANTS["R1-B:k5:t0.52"], self.items, tokens_of=len)
        retrieval = summary["retrieval"]
        self.assertEqual(retrieval["query_hit"], 1.0)
        self.assertEqual(retrieval["multi_evidence_full_coverage"], 1.0)
        self.assertEqual(retrieval["unanswerable_block_rate"], 1.0)
        self.assertEqual(retrieval["zero_chunk_queries"], 1)
        margin, _ = exp.evaluate_variant(VARIANTS["R1-C:k5:m0.04"], self.items, tokens_of=len)
        self.assertEqual(margin["retrieval"]["multi_evidence_full_coverage"], 0.0)  # faq:7 (0.53) dropped
        self.assertIn(rows[2]["outcome"], {"correct_rejection", "false_acceptance"})

    def test_choice_never_trades_away_hit_rate(self):
        results = [exp.evaluate_variant(VARIANTS[name], self.items, tokens_of=len)[0]
                   for name in ("R0:top5", "R1-B:k5:t0.6", "R1-B:k5:t0.52")]
        choice = exp.choose(results, results[0])
        # t0.6 keeps every hit but drops faq:7 (0.53), so multi-evidence coverage falls and the rule rejects it.
        self.assertNotEqual(choice["selected"], "R1-B:k5:t0.6")
        self.assertIn(choice["selected"], {"R0:top5", "R1-B:k5:t0.52"})


if __name__ == "__main__":
    unittest.main()
