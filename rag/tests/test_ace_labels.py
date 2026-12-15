"""Synthetic checks for ACE-Gate Phase 2 label tooling (no GT, no KB text)."""

import unittest

from rag.evaluation import ace_labels as al

QUERY = "모바일로 포장 주문할 때도 최소 금액이 있어요?"
TEXT = "모바일 포장주문 가능하며, 최소 주문금액 12,000원 이상부터 가능합니다."


def hit(cid="c1", doc="faq:1", text=TEXT):
    return {"chunk_id": cid, "document_id": doc, "score": 0.6, "text": text,
            "metadata": {"content_sha256": al.sha256_text(text), "document_type": "FAQ", "authority_level": "OFFICIAL_FAQ",
                         "category": "ORDER", "title": "t"}}


CACHE = {"gt-q": {"id": "gt-q", "query": QUERY, "relevant": ["faq:1"], "hits": [hit(), hit("c2", "faq:2", "배달 주문은 최소 15,000원입니다.")]}}


def requirements():
    _, rows = al.parse_requirement_line("q|INTENT=policy_fact@있어요;ENTITY=최소 주문금액@최소 금액;CHANNEL=포장@포장 주문;NUMERIC=x[ctx,opt]", QUERY)
    return rows


class RequirementTest(unittest.TestCase):
    def test_dsl_computes_offsets_and_modifiers(self):
        rows = requirements()
        self.assertEqual([r["requirement_id"] for r in rows], ["R1", "R2", "R3", "R4"])
        span = rows[1]["query_span"]
        self.assertEqual(QUERY[span["start"]:span["end"]], "최소 금액")
        self.assertIsNone(rows[3]["query_span"])
        self.assertFalse(rows[3]["required"])
        self.assertEqual(rows[3]["explicitness"], "contextual")

    def test_span_must_exist_in_query(self):
        with self.assertRaises(ValueError):
            al.parse_requirement_line("q|ENTITY=x@없는 말", QUERY)

    def test_validator_flags_bad_intent_and_offsets(self):
        rows = [dict(r, review_status="pending") for r in requirements()]
        self.assertEqual(al.validate_requirements(rows, CACHE)["errors"], [])
        bad = [dict(rows[0], canonical_value="guess"), dict(rows[1], query_span={"text": "최소 금액", "start": 0, "end": 5})]
        errors = al.validate_requirements(bad, CACHE)["errors"]
        self.assertTrue(any("intent" in e for e in errors) and any("offset" in e for e in errors))

    def test_reviewed_status_requires_reviewer(self):
        rows = [dict(r, review_status="reviewed") for r in requirements()]
        self.assertTrue(any("reviewer" in e for e in al.validate_requirements(rows, CACHE)["errors"]))


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.reqs = [dict(r, review_status="pending") for r in requirements()]
        cells = lambda span: [{"requirement_id": r["requirement_id"], "status": "SUPPORTED" if span and r["requirement_id"] == "R2" else "MISSING",
                               "evidence_span": span if r["requirement_id"] == "R2" else None, "applicability": "applies", "reason": "x"}
                              for r in self.reqs]
        self.draft = [{"query_id": "gt-q", "chunks": [{"chunk_id": "C1", "cells": cells("최소 주문금액 12,000원 이상")},
                                                       {"chunk_id": "C2", "cells": cells(None)}],
                       "set": {"all_required_supported": False, "supporting_chunk_sets": [],
                               "cross_document": {"needed": False, "compatibility": "not_applicable", "note": ""}}}]

    def test_compile_resolves_alias_offset_and_hash(self):
        cells, sets = al.compile_coverage(self.draft, CACHE, source="t", selection={})
        c = next(c for c in cells if c["coverage_status"] == "SUPPORTED")
        self.assertEqual(c["chunk_id"], "c1")
        self.assertEqual(TEXT[c["evidence_span_offset"][0]:c["evidence_span_offset"][1]], c["evidence_span"])
        self.assertEqual(c["review_status"], "pending")
        self.assertEqual(al.validate_coverage(cells, sets, self.reqs, CACHE)["errors"], [])

    def test_paraphrased_span_and_missing_cell_are_errors(self):
        self.draft[0]["chunks"][0]["cells"][1]["evidence_span"] = "최소 주문 금액은 18000원"
        self.draft[0]["chunks"][1]["cells"].pop()
        cells, sets = al.compile_coverage(self.draft, CACHE, source="t", selection={})
        errors = al.validate_coverage(cells, sets, self.reqs, CACHE)["errors"]
        self.assertTrue(any("verbatim" in e for e in errors))
        self.assertTrue(any("missing cell" in e for e in errors))

    def test_check_draft_uses_packet_text(self):
        packet = [{"query_id": "gt-q", "requirements": self.reqs,
                   "chunks": [{"alias": "C1", "text": TEXT}, {"alias": "C2", "text": "배달 주문은 최소 15,000원입니다."}]}]
        self.assertEqual(al.check_draft("coverage", packet, self.draft), [])


class SidecarAndCounterfactualTest(unittest.TestCase):
    def test_sidecar_spans_and_hash(self):
        chunks = {"c1": hit()}
        rows = al.compile_sidecar([{"chunk_id": "c1", "supported_intents": ["availability:order"],
                                    "source_spans": [{"field": "numeric_conditions", "text": "12,000원 이상"}, {"field": "x", "text": "없는 문장"}]}],
                                  chunks, source="t")
        result = al.validate_sidecar(rows, chunks)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(rows[0]["live_collection_status"], "unverified")

    def test_counterfactual_edit_must_be_unique_and_change_text(self):
        reqs = [dict(r, review_status="pending") for r in requirements()]
        drafts = [{"cf_id": "a", "query_id": "gt-q", "base_chunk_id": "c1", "variant_type": "condition_change",
                   "edits": [{"find": "포장주문", "replace": "배달주문"}], "expected_coverage": {"R3": "CONFLICT"}, "expected_sufficient": False},
                  {"cf_id": "b", "query_id": "gt-q", "base_chunk_id": "c1", "variant_type": "info_removal",
                   "edits": [{"find": "가능", "replace": ""}], "expected_coverage": {}, "expected_sufficient": False}]
        rows, errors = al.compile_counterfactual(drafts, CACHE, {"c1": hit()}, reqs, source="t")
        self.assertEqual(len(rows), 1)
        self.assertIn("배달주문", rows[0]["text"])
        self.assertTrue(rows[0]["synthetic"] and rows[0]["never_index"])
        self.assertTrue(any("occurs 2 times" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
