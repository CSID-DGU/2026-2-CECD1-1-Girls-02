"""Offline checks for the pure retrieval evaluation metrics (no network, no Agent)."""

import unittest

from rag.app.retrieval.contracts import SearchHit, SearchResponse
from rag.evaluation import evaluate_retrieval_pure as pure


def response(*scored):
    hits = tuple(SearchHit(doc, f"{doc}#{i}", f"본문 {doc}", score, {"category": "ORDER"}) for i, (doc, score) in enumerate(scored))
    return SearchResponse(hits, 12.0)


def case(case_id, relevant):
    return {"id": case_id, "query": "질문", "query_type": "faq", "augmentation_type": "natural",
            "expected_action": "answer" if relevant else "handoff", "relevant_document_ids": relevant}


class PureRetrievalMetricsTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            pure.retrieval_record(case("a", ["faq:1"]), response(("faq:9", 0.70), ("faq:1", 0.65), ("faq:8", 0.50))),
            pure.retrieval_record(case("b", ["faq:2", "faq:3"]), response(("faq:2", 0.80), ("faq:7", 0.60), ("faq:3", 0.58))),
            pure.retrieval_record(case("c", []), response(("faq:5", 0.55), ("faq:6", 0.54), ("faq:4", 0.40))),
        ]

    def test_record_keeps_ranks_scores_and_relevance(self):
        a = self.records[0]
        self.assertEqual(a["first_relevant_chunk_rank"], 2)
        self.assertEqual(a["unlabeled_above_first_relevant"], 1)
        self.assertEqual(a["top1_top2_gap"], 0.05)
        self.assertFalse(self.records[2]["answerable"])

    def test_metrics_separate_hit_recall_and_precision(self):
        metrics = pure.retrieval_metrics(self.records)["chunk_level_by_k"]
        self.assertEqual(metrics["@1"]["hit"], 0.5)
        self.assertEqual(metrics["@3"]["hit"], 1.0)
        self.assertEqual(metrics["@1"]["recall"], 0.25)  # b found 1 of 2 relevant documents at K=1
        self.assertEqual(metrics["@3"]["precision_lower_bound"], round((1 / 3 + 2 / 3) / 2, 4))
        self.assertEqual(metrics["@3"]["mrr"], 0.75)

    def test_filter_simulation_counts_retention_and_unanswerable_blocking(self):
        sim = pure.filter_simulation(self.records)
        strict = sim["absolute_threshold"]["0.6"]
        self.assertEqual(strict["unanswerable_block_rate"], 1.0)
        self.assertEqual(strict["relevant_evidence_loss_rate"], 0.0)
        self.assertEqual(sim["top_k_only"]["1"]["query_hit_after_filter"], 0.5)

    def test_results_inside_checkout_must_stay_private(self):
        with self.assertRaises(SystemExit):
            pure._output_dir(pure.ROOT / "rag" / "evaluation" / "leak")


if __name__ == "__main__":
    unittest.main()
