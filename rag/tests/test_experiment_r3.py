"""Offline checks for the R3 cache-based experiments (no model, no network)."""

import unittest

from rag.evaluation import experiment_r3 as r3


def hit(doc, text, title="FAQ: 배달 주문 시, 배달료가 추가되나요?", category="DELIVERY"):
    return {"chunk_id": f"{doc}#0", "document_id": doc, "score": 0.6, "text": text,
            "metadata": {"source_id": doc, "document_id": doc, "title": title, "category": category,
                         "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"}}


class R3Test(unittest.TestCase):
    def test_stem_removes_endings_and_particles_but_keeps_content(self):
        self.assertEqual(r3._stem("배달료가"), "배달료")
        self.assertEqual(r3._stem("추가되나요"), "추가")
        self.assertEqual(r3._stem("배달"), "배달")

    def test_spacing_insensitive_overlap_accepts_unspaced_question(self):
        item = {"id": "q", "query": "배달주문시,배달료가추가되나요", "relevant": ["faq:138"],
                "hits": [hit("faq:138", "카테고리: DELIVERY 질문: 배달 주문 시, 배달료가 추가되나요? 답변: 배달료는 매장마다 다릅니다.")]}
        # Production answerability now implements A2, so it matches the experiment variant.
        self.assertEqual(r3.rule_selection(item), ["faq:138"])
        with r3.patched_overlap(r3.make_overlap(spacing=True, normalise=True)):
            self.assertEqual(r3.rule_selection(item), ["faq:138"])
        with r3.patched_overlap(r3.make_overlap(spacing=False, normalise=False)):
            self.assertEqual(r3.rule_selection(item), [])  # exact matching misses the unspaced run

    def test_selection_metrics_count_false_acceptance_and_rejection(self):
        items = [{"id": "a", "relevant": ["faq:1"], "hits": [hit("faq:1", "x")]},
                 {"id": "b", "relevant": [], "hits": [hit("faq:2", "y")]}]
        metrics = r3.selection_metrics(items, {"a": [], "b": ["faq:2"]})
        self.assertEqual(metrics["false_rejection_given_retrieved"], 1.0)
        self.assertEqual(metrics["false_acceptance_unanswerable"], 1.0)

    def test_sample_is_stratified_and_deterministic(self):
        items = [{"id": f"m{n}", "relevant": ["faq:1", "faq:2"]} for n in range(10)] + \
                [{"id": f"p{n}", "relevant": ["policy:x"]} for n in range(10)] + \
                [{"id": f"f{n}", "relevant": ["faq:3"]} for n in range(10)] + [{"id": f"n{n}", "relevant": []} for n in range(10)]
        first, second = r3.pick_sample(items, 25), r3.pick_sample(items, 25)
        self.assertEqual([i["id"] for i in first], [i["id"] for i in second])
        self.assertEqual(sum(i["id"].startswith("n") for i in first), 5)


if __name__ == "__main__":
    unittest.main()
