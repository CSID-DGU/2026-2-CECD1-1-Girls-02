"""Synthetic checks for the ACE-Gate Phase 2 evaluation runner (no GT, no KB text, no model)."""

import json
from pathlib import Path
import tempfile
import unittest

from rag.evaluation import experiment_ace as ea


def hit(doc, text, category="DELIVERY"):
    return {"chunk_id": f"{doc}#0", "document_id": doc, "score": 0.6, "text": text,
            "metadata": {"source_id": doc, "document_id": doc, "title": "FAQ: 배달 주문 시, 배달료가 별도로 있나요?", "category": category,
                         "knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"}}


ITEM = {"id": "gt-a", "query": "배달 주문 시 배달료가 별도로 있나요?", "relevant": ["faq:1"], "route": "x", "review_status": "pending",
        "hits": [hit("faq:1", "답변: 배달료는 매장마다 다릅니다."), hit("faq:2", "답변: 최소 주문금액", category="ORDER")]}


class ContractTest(unittest.TestCase):
    def test_gate_request_carries_no_labels(self):
        req = ea.gate_request(ITEM)
        self.assertEqual(set(vars(req)), {"query", "hits", "sidecar", "oracle_requirements"})
        self.assertNotIn("relevant", json.dumps(req.hits, ensure_ascii=False))
        self.assertIsNone(req.oracle_requirements)

    def test_pending_gates_are_not_run(self):
        decisions, _, status = ea.run_gate(ea.registry()["ACE_RCV"], {"gt-a": ea.gate_request(ITEM)})
        self.assertIsNone(decisions)
        self.assertEqual(status, "not_implemented")

    def test_production_gate_selects_matching_chunk(self):
        d = ea.registry()["PROD_A2"].decide(ea.gate_request(ITEM))
        self.assertEqual(d.selected_document_ids, ["faq:1"])
        self.assertTrue(d.is_sufficient)
        self.assertEqual(ea.registry()["NOGATE"].decide(ea.gate_request(ITEM)).selected_document_ids, ["faq:1", "faq:2"])

    def test_overlay_applies_only_approved_rows(self):
        rows = [{"query_id": "gt-a", "user_review_status": "pending_user_review", "proposed_overlay": {"add_relevant_document_ids": ["faq:2"]}}]
        items, info = ea.apply_label_overlay([ITEM], rows)
        self.assertEqual(items[0]["relevant"], ["faq:1"])
        self.assertEqual(info["label_set"], "original")
        rows[0]["user_review_status"] = "approved"
        items, info = ea.apply_label_overlay([ITEM], rows)
        self.assertEqual(items[0]["relevant"], ["faq:1", "faq:2"])
        self.assertEqual(ITEM["relevant"], ["faq:1"])  # original untouched


class MetricTest(unittest.TestCase):
    def test_requirement_alignment_by_span_or_canonical(self):
        gold = {"q": [{"requirement_id": "R1", "requirement_type": "ENTITY", "canonical_value": "배달료", "query_span": {"start": 0, "end": 3}, "required": True},
                      {"requirement_id": "R2", "requirement_type": "CHANNEL", "canonical_value": "포장", "query_span": None, "required": True}]}
        pred = {"q": [ea.PredictedRequirement("ENTITY", "다른 이름", (1, 2)), ea.PredictedRequirement("NUMERIC", "1")]}
        m = ea.requirement_metrics(gold, pred)
        self.assertEqual((m["micro"]["tp"], m["micro"]["fp"], m["micro"]["fn"]), (1, 1, 1))
        self.assertEqual(ea.requirement_metrics(gold, {"q": None})["status"], "not_applicable")

    def test_classification_report_macro_f1(self):
        rep = ea.classification_report([("SUPPORTED", "SUPPORTED"), ("MISSING", "SUPPORTED"), ("MISSING", "MISSING")])
        self.assertEqual(rep["per_status"]["SUPPORTED"]["precision"], 0.5)
        self.assertEqual(rep["macro_f1"], round((2 / 3 + 2 / 3) / 2, 4))

    def test_counterfactual_and_risk_coverage(self):
        rows = [{"cf_id": "o", "variant_type": "original", "expected_sufficient": True},
                {"cf_id": "t", "variant_type": "target_change", "expected_sufficient": False}]
        m = ea.counterfactual_metrics(rows, {"o": True, "t": True})
        self.assertEqual(m["condition_mismatch_rejection_rate"]["value"], 0.0)
        self.assertEqual(m["accuracy"]["value"], 0.5)
        items = [ITEM, {**ITEM, "id": "gt-b", "relevant": []}]
        dec = {"gt-a": ea.GateDecision(["faq:1#0"], ["faq:1"], confidence=0.9), "gt-b": ea.GateDecision(["faq:2#0"], ["faq:2"], confidence=0.2)}
        rc = ea.risk_coverage(items, dec)
        self.assertEqual(rc["curve"][0], {"threshold": 0.9, "coverage": 0.5, "risk": 0.0})
        self.assertEqual(rc["operating_point"], {"coverage": 1.0, "risk": 0.5})

    def test_success_criteria_use_a2_bounds(self):
        ok = ea.check_success({"relevant_evidence_adoption": 0.6, "false_acceptance_rate": 0.2963, "false_rejection_rate": 0.39})
        self.assertTrue(all(ok["minimum"].values()))
        self.assertFalse(ea.check_success({"relevant_evidence_adoption": 0.5955, "false_acceptance_rate": 0.1,
                                           "false_rejection_rate": 0.1})["minimum"]["relevant_evidence_adoption"])


class RunnerTest(unittest.TestCase):
    def test_run_writes_manifest_and_refuses_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cache, gt = tmp / "cache.jsonl", tmp / "gt_dev.jsonl"
            cache.write_text(json.dumps(ITEM, ensure_ascii=False) + "\n", encoding="utf-8")
            gt.write_text(json.dumps({"id": "gt-a"}) + "\n", encoding="utf-8")
            s = ea.run(cache, gt, tmp / "out", labels=None, phase1=None, gate_names=["PROD_A2", "ACE_R"])
            self.assertEqual(s["gates"]["ACE_R"]["status"], "not_implemented")
            self.assertEqual(s["gates"]["PROD_A2"]["selection"]["relevant_evidence_adoption"], 1.0)
            manifest = json.loads((tmp / "out" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["inputs"]["gt"]["split"], "dev")
            self.assertIn("sha256", manifest["inputs"]["cache"])
            test_gt = tmp / "gt_test.jsonl"
            test_gt.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit):
                ea.run(cache, test_gt, tmp / "out2", labels=None, phase1=None, gate_names=["PROD_A2"])


if __name__ == "__main__":
    unittest.main()
