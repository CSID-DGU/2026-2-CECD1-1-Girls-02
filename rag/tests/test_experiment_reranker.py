"""Offline checks for the R2 reranker experiment (fake retriever and reranker, no model)."""

import unittest

from rag.app.retrieval.contracts import SearchHit, SearchResponse
from rag.evaluation import experiment_reranker as exp

V = {v.name: v for v in exp.VARIANTS}


def hit(doc, score, text):
    metadata = {"source_id": doc, "document_id": doc, "title": f"FAQ {doc}", "category": "ORDER",
                "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"}
    return SearchHit(doc, f"{doc}#0", text, score, metadata)


class FakeDense:
    def __init__(self, hits):
        self.hits = hits

    def search(self, request):
        return SearchResponse(tuple(self.hits[: request.top_k]), 3.0)


class FakeReranker:
    """Scores by a fixed lookup so the expected reordering is explicit."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        return [self.scores[text] for text in texts]


def case(case_id, query, relevant):
    return {"id": case_id, "query": query, "relevant_document_ids": relevant, "query_style": "paraphrase",
            "expected_route": "official_answer", "review_status": "pending"}


class RerankerExperimentTest(unittest.TestCase):
    def setUp(self):
        texts = [f"단체 주문 안내 {n}" for n in range(30)]
        hits = [hit(f"faq:{n}", 0.9 - n * 0.01, texts[n]) for n in range(30)]
        # The relevant document sits at dense rank 8; the reranker puts it first.
        scores = {text: -float(n) for n, text in enumerate(texts)}
        scores[texts[7]] = 5.0
        self.reranker = FakeReranker(scores)
        self.items = exp.collect([case("a", "단체 주문 취소 가능한가요?", ["faq:7"])], FakeDense(hits), self.reranker, tokens_of=len)

    def test_dense_and_rerank_scores_are_kept_separately_and_scored_once(self):
        candidate = self.items[0]["candidates"][7]
        self.assertEqual((candidate["dense_rank"], candidate["rerank_rank_in_top30"]), (8, 1))
        self.assertEqual(candidate["rerank_score"], 5.0)
        self.assertAlmostEqual(candidate["dense_score"], 0.83)
        self.assertEqual(self.reranker.calls, 1)

    def test_variants_slice_candidates_before_reranking(self):
        item = self.items[0]
        self.assertNotIn("faq:7", [c["document_id"] for c in exp.returned_chunks(item, V["R0"])])
        self.assertEqual(exp.returned_chunks(item, V["R2-C"])[0]["document_id"], "faq:7")
        self.assertEqual(len(exp.returned_chunks(item, V["R2-E"])), 3)
        self.assertEqual(len(exp.returned_chunks(item, V["R2-F"])), 10)

    def test_metrics_separate_candidate_misses_from_reranking_failures(self):
        r0 = exp.retrieval_metrics(self.items, V["R0"])
        rc = exp.retrieval_metrics(self.items, V["R2-C"])
        self.assertEqual(r0["candidate_missing_queries"], 1)          # rank 8 is outside 5 candidates
        self.assertEqual(rc["candidate_missing_queries"], 0)
        self.assertEqual(rc["in_candidates_but_not_returned_queries"], 0)
        self.assertEqual(rc["by_k"]["@1"]["hit"], 1.0)
        self.assertEqual(r0["by_k"]["@5"]["hit"], 0.0)

    def test_change_report_counts_improvement(self):
        _, selections = exp.evaluate(self.items)
        report = exp.changes(self.items, V["R0"], V["R2-C"], selections)
        self.assertEqual((report["improved"], report["regressed"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
