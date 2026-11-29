"""GT generation and validation with a synthetic FAQ fixture (no company data)."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag.app.evaluation import gt_dataset as gt
from rag.app.evaluation.schema import GroundTruthCase
from rag.scripts import generate_gt

FIXTURE = {
    "items": [
        {"id": "1", "categoryName": "주문", "categorySortOrder": 1, "active": True,
         "title": "포장 주문도 가능한가요?",
         "content": "<p>포장 주문은 최소 주문금액 10,000원 이상 시 가능합니다.</p> ( ※ 최소 주문금액은 배달료 미포함된 금액입니다. )"},
        {"id": "2", "categoryName": "주문", "categorySortOrder": 1, "active": True,
         "title": "주문 취소는 어떻게 하나요?",
         "content": "조리가 시작된 경우 취소가 불가할 수 있습니다. 문의는 [010-****-0000]으로 연락 바랍니다."},
        {"id": "3", "categoryName": "쿠폰", "categorySortOrder": 2, "active": True,
         "title": "쿠폰을 변경할 수 있나요?",
         "content": "이미 발급받은 쿠폰은 변경이 불가능합니다. 자세한 내용은 https://example.invalid 참고 바랍니다."},
        {"id": "4", "categoryName": "쿠폰", "categorySortOrder": 2, "active": True,
         "title": "쿠폰을 변경할 수 있나요?",
         "content": "발급된 쿠폰은 변경할 수 없습니다."},
        {"id": "5", "categoryName": "쿠폰", "categorySortOrder": 2, "active": False,
         "title": "종료된 이벤트 쿠폰은 언제 들어오나요?",
         "content": "이벤트 쿠폰은 신청 다음 날 발송됩니다."},
    ]
}


def documents():
    return gt.parse_faq_source(FIXTURE)


def answer_case(**overrides):
    values = dict(
        query="포장 주문 돼요?", query_type="faq", augmentation_type="colloquial",
        source_document_ids=["faq:1"], relevant_document_ids=["faq:1"], expected_action="answer",
        required_facts=["최소 주문금액 10,000원 이상 시 가능"], forbidden_claims=[], generation_method="curated",
    )
    values.update(overrides)
    return gt.make_case(**values)


def validate(*cases, **kwargs):
    return gt.validate_cases(list(enumerate(cases, start=1)), documents(), **kwargs)


def codes(report):
    return {issue.code for issue in report.issues}


class SourceParsingTest(unittest.TestCase):
    def test_parses_real_export_fields_and_cleans_html(self):
        docs = documents()
        self.assertEqual([d.document_id for d in docs], ["faq:1", "faq:2", "faq:3", "faq:4", "faq:5"])
        self.assertTrue(docs[0].answer.startswith("포장 주문은 최소 주문금액 10,000원"))
        self.assertNotIn("<p>", docs[0].answer)
        self.assertEqual(docs[0].title, "포장 주문도 가능한가요?")

    def test_rejects_missing_fields_and_non_boolean_active(self):
        with self.assertRaises(gt.GTSourceError):
            gt.parse_faq_source({"items": [{"id": "1", "title": "t", "content": "c", "active": True}]})
        with self.assertRaises(gt.GTSourceError):
            gt.parse_faq_source({"items": [{"id": "1", "title": "t", "content": "c", "active": "Y", "categoryName": "x"}]})
        with self.assertRaises(gt.GTSourceError):
            gt.parse_faq_source([])

    def test_inactive_faq_is_never_sampled_or_relevant(self):
        sampled = gt.sample_documents(documents(), 10, seed=1)
        self.assertNotIn("faq:5", {d.document_id for d in sampled})
        cases = gt.build_rule_cases(documents(), sample_size=10, seed=1)
        self.assertFalse(any("faq:5" in c["relevant_document_ids"] for c in cases))
        report = validate(answer_case(relevant_document_ids=["faq:5"], source_document_ids=["faq:5"], required_facts=[]))
        self.assertIn("inactive_relevant_document", codes(report))


class AugmentationTest(unittest.TestCase):
    def test_original_question_is_preserved(self):
        cases = gt.build_rule_cases(documents(), sample_size=4, seed=1)
        originals = {c["query"] for c in cases if c["augmentation_type"] == "original"}
        self.assertTrue(originals <= {d.title for d in documents() if d.active})

    def test_rule_variants_change_only_ending_or_spacing(self):
        self.assertEqual(gt.colloquial_variant("포장 주문도 가능한가요?"), "포장 주문도 가능해요?")
        self.assertEqual(gt.colloquial_variant("주문 취소는 어떻게 하나요?"), "주문 취소는 어떻게 해요?")
        self.assertIsNone(gt.colloquial_variant("쿠폰 유효기간이 궁금해요."))
        self.assertEqual(gt.typo_spacing_variant("포장 주문도 가능한가요?"), "포장주문도가능한가요")
        self.assertTrue(gt.preserves_question_content("포장 주문도 가능한가요?", "포장 주문도 가능해요?"))
        self.assertTrue(gt.preserves_question_content("포장 주문도 가능한가요?", "포장주문도가능한가요"))
        self.assertFalse(gt.preserves_question_content("포장 주문도 가능한가요?", "배달 주문도 가능해요?"))

    def test_rule_generation_is_deterministic(self):
        first = gt.build_rule_cases(documents(), sample_size=3, seed=7)
        second = gt.build_rule_cases(documents(), sample_size=3, seed=7)
        self.assertEqual(first, second)
        self.assertTrue(all(c["review_status"] == "pending" and c["generation_method"] == "rule" for c in first))


class DuplicateTest(unittest.TestCase):
    def test_surface_duplicates_are_removed_but_spacing_variants_are_kept(self):
        a = answer_case(query="포장 주문 돼요?")
        b = answer_case(query="포장  주문 돼요")
        c = answer_case(query="포장주문돼요", augmentation_type="typo_spacing")
        kept, dropped = gt.dedupe_cases([a, b, c])
        self.assertEqual([k["query"] for k in kept], ["포장 주문 돼요?", "포장주문돼요"])
        self.assertEqual(len(dropped), 1)
        self.assertNotEqual(a["id"], c["id"])

    def test_validator_reports_duplicates(self):
        a = answer_case(query="포장 주문 돼요?")
        report = validate(a, dict(a))
        self.assertIn("duplicate_id", codes(report))
        self.assertIn("duplicate_query", codes(report))
        near = validate(a, answer_case(query="포장주문 돼요?"))
        self.assertIn("near_duplicate_query", codes(near))
        self.assertFalse(near.errors)


class DocumentMappingTest(unittest.TestCase):
    def test_identical_titles_become_a_multi_answer_set(self):
        self.assertEqual(gt.duplicate_title_groups(documents())["faq:3"], ["faq:3", "faq:4"])
        cases = gt.build_rule_cases(documents(), sample_size=10, seed=1)
        coupon = [c for c in cases if c["source_document_ids"] in (["faq:3"], ["faq:4"])]
        self.assertTrue(coupon)
        self.assertTrue(all(c["relevant_document_ids"] == ["faq:3", "faq:4"] for c in coupon))

    def test_unknown_and_unverified_policy_ids_are_errors(self):
        self.assertIn("unknown_document_id", codes(validate(answer_case(relevant_document_ids=["faq:99"]))))
        policy = answer_case(relevant_document_ids=["faq:1", "policy:abc:s001"])
        self.assertIn("unknown_document_id", codes(validate(policy)))
        self.assertFalse(validate(policy, extra_document_ids=["policy:abc:s001"]).errors)


class FactAndClaimTest(unittest.TestCase):
    def test_facts_are_verbatim_and_skip_contact_and_url_sentences(self):
        facts = gt.extract_required_facts(documents()[0].answer)
        self.assertIn("포장 주문은 최소 주문금액 10,000원 이상 시 가능합니다", facts)
        self.assertTrue(all(gt.query_key(f) in gt.query_key(documents()[0].answer) for f in facts))
        self.assertFalse(any("****" in f for f in gt.extract_required_facts(documents()[1].answer)))
        self.assertFalse(any("https" in f for f in gt.extract_required_facts(documents()[2].answer)))

    def test_unconditional_fact_is_flipped(self):
        self.assertEqual(gt.derive_forbidden_claims(["이미 발급받은 쿠폰은 변경이 불가능합니다"], []),
                         ["이미 발급받은 쿠폰은 변경이 가능합니다"])
        self.assertEqual(gt.derive_forbidden_claims(["최소 주문금액은 배달료 미포함된 금액입니다"], []),
                         ["최소 주문금액은 배달료 포함된 금액입니다"])

    def test_hedged_conditional_or_compound_facts_are_not_flipped(self):
        for fact in (
            "조리가 시작된 경우 취소가 불가할 수 있습니다",
            "매장 사정에 따라 예약이 가능할 수 있습니다",
            "배달료는 매장마다 다를 수 있습니다",
            "주문 시간은 매장에 따라 불가합니다",
            "쿠폰은 사용 불가, 단, 생일 쿠폰은 가능합니다",
            "포장은 가능하며 배달은 불가합니다",
        ):
            with self.subTest(fact=fact):
                self.assertEqual(gt.derive_forbidden_claims([fact], []), [])

    def test_flip_stated_by_a_relevant_answer_is_dropped(self):
        self.assertEqual(gt.derive_forbidden_claims(["쿠폰 변경이 불가합니다"], ["예외적으로 쿠폰 변경이 가능합니다."]), [])

    def test_validator_checks_grounding_and_conflicts(self):
        self.assertIn("ungrounded_fact_number", codes(validate(answer_case(required_facts=["최소 20,000원"]))))
        stated = answer_case(forbidden_claims=["포장 주문은 최소 주문금액 10,000원 이상 시 가능합니다"])
        self.assertIn("claim_stated_by_source", codes(validate(stated)))
        conflict = answer_case(required_facts=["가능"], forbidden_claims=["가능"])
        self.assertIn("fact_claim_conflict", codes(validate(conflict)))


class LabelConsistencyTest(unittest.TestCase):
    def handoff(self, **overrides):
        values = dict(query="피자가 식어서 왔어요", query_type="complaint", augmentation_type="none",
                      expected_action="handoff", handoff_reason="quality_complaint",
                      no_answer_reason="not_covered_by_faq", generation_method="curated")
        values.update(overrides)
        return gt.make_case(**values)

    def test_no_answer_requires_explicit_reason(self):
        self.assertFalse(validate(self.handoff()).errors)
        self.assertIn("missing_no_answer_reason", codes(validate(self.handoff(no_answer_reason=None))))
        self.assertIn("missing_no_answer_reason", codes(validate(self.handoff(no_answer_reason="unknown"))))
        with_doc = self.handoff(relevant_document_ids=["faq:1"])
        self.assertIn("contradictory_no_answer_reason", codes(validate(with_doc)))

    def test_complaint_with_related_faq_may_reference_it_without_answering(self):
        case = self.handoff(relevant_document_ids=["faq:1"], no_answer_reason=None, expected_action="review_required")
        self.assertFalse(validate(case).errors)

    def test_invalid_labels_are_errors(self):
        self.assertIn("non_faq_answer_action", codes(validate(self.handoff(expected_action="answer"))))
        self.assertIn("missing_handoff_reason", codes(validate(self.handoff(handoff_reason=None))))
        bad = self.handoff()
        bad.update(query_type="angry", augmentation_type="shout", review_status="done")
        self.assertTrue({"invalid_query_type", "invalid_augmentation_type", "invalid_review_status"} <= codes(validate(bad)))
        self.assertIn("faq_without_relevant", codes(validate(answer_case(relevant_document_ids=[], no_answer_reason="not_covered_by_faq", required_facts=[]))))
        self.assertIn("empty_query", codes(validate(answer_case(query=" "))))


class PolicyOverlapTest(unittest.TestCase):
    def write(self, payload):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, handle, ensure_ascii=False)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return Path(handle.name)

    def test_hold_and_add_relevant_are_applied_by_source_document(self):
        overlap = gt.load_policy_overlap(self.write({
            "faq:1": {"action": "hold", "reason": "policy_conflict", "policy_document_ids": ["policy:x:s001"], "note": "등급 체계 상이"},
            "faq:3": {"action": "add_relevant", "policy_document_ids": ["policy:x:s002"]},
        }))
        held, added, other = gt.apply_policy_overlap([
            answer_case(),
            answer_case(query="쿠폰 바꿀 수 있어요?", source_document_ids=["faq:3"], relevant_document_ids=["faq:3"], required_facts=[]),
            answer_case(query="취소 방법", source_document_ids=["faq:2"], relevant_document_ids=["faq:2"], required_facts=[]),
        ], overlap)
        self.assertEqual(held["hold_reason"], "policy_conflict")
        self.assertEqual(held["relevant_document_ids"], ["faq:1"])
        self.assertTrue(any("평가 보류" in note for note in held["notes"]))
        self.assertEqual(added["relevant_document_ids"], ["faq:3", "policy:x:s002"])
        self.assertIsNone(added["hold_reason"])
        self.assertIsNone(other["hold_reason"])

    def test_invalid_overlap_decisions_are_rejected(self):
        for payload in (
            {"faq:1": {"action": "hold", "reason": "guess", "policy_document_ids": ["policy:x"]}},
            {"faq:1": {"action": "hold", "reason": "policy_conflict", "policy_document_ids": []}},
            {"faq:1": {"action": "merge", "policy_document_ids": ["policy:x"]}},
        ):
            with self.subTest(payload=payload), self.assertRaises(gt.GTSourceError):
                gt.load_policy_overlap(self.write(payload))

    def test_held_case_cannot_be_reviewed_or_used(self):
        held = answer_case(hold_reason="policy_conflict")
        self.assertFalse(validate(held).errors)
        reviewed = dict(held, review_status="reviewed")
        self.assertIn("reviewed_while_held", codes(validate(reviewed)))
        self.assertFalse(gt.evaluation_ready(reviewed))
        self.assertIn("invalid_hold_reason", codes(validate(answer_case(hold_reason="maybe"))))

    def test_unconfirmed_answer_key_is_not_a_no_answer_case(self):
        unconfirmed = answer_case(relevant_document_ids=[], required_facts=[], hold_reason="policy_relevance_unverified",
                                  query_type="complaint", expected_action="review_required", handoff_reason="policy_check")
        self.assertNotIn("missing_no_answer_reason", codes(validate(unconfirmed)))


class ReviewStatusTest(unittest.TestCase):
    def test_curated_input_cannot_mark_itself_reviewed(self):
        [case] = gt.build_curated_cases([{
            "query": "포장 돼요?", "query_type": "faq", "augmentation_type": "colloquial",
            "source_document_ids": ["faq:1"], "relevant_document_ids": ["faq:1"],
            "expected_action": "answer", "review_status": "reviewed",
        }], documents())
        self.assertEqual(case["review_status"], "pending")
        self.assertTrue(case["required_facts"])

    def test_reviewed_file_requires_reviewed_records_and_ready_filter(self):
        pending = answer_case()
        self.assertIn("not_reviewed", codes(validate(pending, require_reviewed=True)))
        reviewed = dict(pending, review_status="reviewed")
        self.assertFalse(validate(reviewed, require_reviewed=True).errors)
        self.assertTrue(gt.evaluation_ready(reviewed))
        self.assertFalse(gt.evaluation_ready(pending))


class StorageAndCompatibilityTest(unittest.TestCase):
    def test_jsonl_round_trip_and_invalid_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "gt.jsonl"
            cases = [answer_case(), answer_case(query="포장 되나요?")]
            gt.write_jsonl(path, cases)
            rows, issues = gt.read_jsonl(path)
            self.assertEqual([row for _, row in rows], cases)
            self.assertEqual(issues, [])
            path.write_text(path.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")
            _, issues = gt.read_jsonl(path)
            self.assertEqual([issue.code for issue in issues], ["invalid_json"])

    def test_converts_to_existing_ground_truth_schema(self):
        converted = gt.to_retrieval_case(answer_case(relevant_document_ids=["faq:1", "faq:3"]))
        parsed = GroundTruthCase.from_dict(converted)
        self.assertEqual(parsed.relevant_document_ids, frozenset({"faq:1", "faq:3"}))
        self.assertEqual(parsed.scope.value, "official")
        self.assertEqual(parsed.metadata["expected_action"], "answer")


class LlmOptionTest(unittest.TestCase):
    def test_llm_outputs_are_filtered_and_stay_pending(self):
        reply = json.dumps({"queries": [
            {"type": "natural", "query": "가게 가서 받아 가도 돼요?"},
            {"type": "natural", "query": "5,000원짜리도 포장 주문돼요?"},
            {"type": "free", "query": "아무거나"},
        ]}, ensure_ascii=False)
        cases, rejected = gt.build_llm_cases([documents()[0]], lambda prompt: reply, sample_size=1, seed=1, per_faq=3)
        self.assertEqual([c["query"] for c in cases], ["가게 가서 받아 가도 돼요?"])
        self.assertEqual(cases[0]["generation_method"], "llm")
        self.assertEqual(cases[0]["review_status"], "pending")
        self.assertEqual(rejected["number_not_in_source"], 1)
        self.assertEqual(rejected["invalid_item"], 1)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "faq.json"
        self.source.write_text(json.dumps(FIXTURE, ensure_ascii=False), encoding="utf-8")

    def run_cli(self, *extra):
        with redirect_stdout(StringIO()):
            return generate_gt.main(["--source", str(self.source), "--output", str(self.root / "out" / "gt_cases.jsonl"), *extra])

    def test_default_mode_makes_no_network_call_and_is_reproducible(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")) as urlopen, \
                patch("socket.socket", side_effect=AssertionError("network")):
            self.assertEqual(self.run_cli("--rule-sample-size", "4"), 0)
            first = (self.root / "out" / "gt_cases.jsonl").read_bytes()
            self.assertEqual(self.run_cli("--rule-sample-size", "4"), 0)
        urlopen.assert_not_called()
        self.assertEqual((self.root / "out" / "gt_cases.jsonl").read_bytes(), first)
        self.assertTrue(first)
        self.assertEqual(json.loads(self.source.read_text(encoding="utf-8")), FIXTURE)

    def test_generator_refuses_to_overwrite_reviewed_or_source_files(self):
        for output in (self.root / "gt_reviewed.jsonl", self.source):
            with self.subTest(output=output), redirect_stdout(StringIO()), patch("sys.stderr", StringIO()), \
                    self.assertRaises(SystemExit):
                generate_gt.main(["--source", str(self.source), "--output", str(output)])


if __name__ == "__main__":
    unittest.main()
