"""Validator tests with fictional documents only (no company KB text)."""

import copy

from rag.evaluation.cross_document_dataset import sha256_text, validate, validate_case

KB = {
    "faq:1": "질문: 가입 쿠폰은? 답변: 가입하면 3,000원 할인 쿠폰을 드립니다.",
    "faq:2": "질문: 쿠폰 기간은? 답변: 가입 쿠폰은 발급일로부터 30일간 사용할 수 있습니다.",
    "faq:3": "질문: 포장 할인? 답변: 포장 주문 시 10% 할인됩니다.",
}
DEV = {"gt-x": "가입 쿠폰 얼마고 기간은?"}


def doc(doc_id: str) -> dict:
    return {"document_id": doc_id, "chunk_id": f"c-{doc_id}", "origin": "official_kb",
            "text": KB[doc_id], "content_sha256": sha256_text(KB[doc_id])}


def span(need: str, doc_id: str, text: str, role: str = "supports", source: str | None = None) -> dict:
    body = source if source is not None else KB[doc_id]
    start = body.index(text)
    return {"need_id": need, "document_id": doc_id, "text": text, "start_offset": start,
            "end_offset": start + len(text), "role": role}


def case_a() -> dict:
    return {
        "schema_version": "ace-xdoc-0.1", "dataset_version": "t", "case_id": "T-A1",
        "case_type": "A_compatible_complementary", "data_origin": "real",
        "query": DEV["gt-x"], "query_origin": "dev", "derived_from_dev_id": "gt-x",
        "information_needs": [{"need_id": "N1", "description": "금액"}, {"need_id": "N2", "description": "기간"}],
        "evidence_documents": [doc("faq:1"), doc("faq:2"), doc("faq:3")],
        "expected_sufficiency": "SUFFICIENT", "expected_minimal_evidence_sets": [["faq:1", "faq:2"]],
        "expected_compatibility": "compatible", "expected_conflicts": [],
        "supporting_spans": [span("N1", "faq:1", "3,000원 할인 쿠폰"), span("N2", "faq:2", "발급일로부터 30일간")],
        "annotation_reason": "r", "annotation_source": "test", "review_status": "pending_review",
    }


def errors_of(case: dict) -> list[str]:
    return validate_case(case, KB, DEV)[0]


def test_valid_case_passes() -> None:
    assert errors_of(case_a()) == []


def test_missing_field_is_reported() -> None:
    case = case_a()
    del case["supporting_spans"]
    assert any("missing fields" in e for e in errors_of(case))


def test_duplicate_case_ids() -> None:
    report = validate([case_a(), case_a()], KB, DEV)
    assert any("duplicate case_id" in e for e in report["errors"])


def test_unknown_document_and_text_drift() -> None:
    case = case_a()
    case["evidence_documents"][0]["document_id"] = "faq:999"
    assert any("not an official KB document" in e for e in errors_of(case))
    case = case_a()
    case["evidence_documents"][1]["text"] += " "
    case["evidence_documents"][1]["content_sha256"] = sha256_text(case["evidence_documents"][1]["text"])
    assert any("differs from the official KB" in e for e in errors_of(case))


def test_span_must_be_verbatim_at_offsets() -> None:
    case = case_a()
    case["supporting_spans"][0]["start_offset"] += 1
    case["supporting_spans"][0]["end_offset"] += 1
    assert any("not found verbatim" in e for e in errors_of(case))


def test_minimal_set_ids_and_minimality() -> None:
    case = case_a()
    case["expected_minimal_evidence_sets"] = [["faq:1", "faq:9"]]
    assert any("unknown documents" in e for e in errors_of(case))
    case = case_a()
    case["expected_minimal_evidence_sets"] = [["faq:1", "faq:2"], ["faq:1", "faq:2", "faq:3"]]
    assert any("contains another minimal set" in e for e in errors_of(case))


def test_sufficient_set_must_cover_every_need() -> None:
    case = case_a()
    case["supporting_spans"] = case["supporting_spans"][:1]
    assert any("no 'supports' span" in e for e in errors_of(case))


def test_type_rules() -> None:
    case = case_a()
    case["expected_minimal_evidence_sets"] = [["faq:1"]]
    case["supporting_spans"].append(span("N2", "faq:1", "가입하면"))
    assert any("type A minimal sets" in e for e in errors_of(case))
    case = case_a()
    case.update(case_type="B_incompatible", expected_compatibility="incompatible")
    assert any("type B must not be SUFFICIENT" in e for e in errors_of(case))


def test_synthetic_document_rules() -> None:
    case = case_a()
    base = KB["faq:2"]
    text = base.replace("30일간", "60일간")
    case["evidence_documents"].append({
        "document_id": "synthetic:T:1", "chunk_id": "synthetic:T:1", "origin": "synthetic",
        "base_document_id": "faq:2", "edits": [{"find": "30일간", "replace": "60일간"}],
        "never_index": True, "text": text, "content_sha256": sha256_text(text)})
    assert any("data_origin does not match" in e for e in errors_of(case))
    case["data_origin"] = "synthetic"
    assert errors_of(case) == []
    bad = copy.deepcopy(case)
    bad["evidence_documents"][-1]["never_index"] = False
    assert any("never_index" in e for e in errors_of(bad))
    bad = copy.deepcopy(case)
    bad["evidence_documents"][-1]["edits"][0]["replace"] = "90일간"
    assert any("does not reproduce" in e for e in errors_of(bad))


def test_conflict_case_needs_conflict_spans() -> None:
    case = case_a()
    case.update(case_type="C_conflicting", expected_sufficiency="UNCERTAIN",
                expected_minimal_evidence_sets=[], expected_compatibility="conflicting",
                expected_conflicts=[{"need_id": "N2", "document_ids": ["faq:2", "faq:3"], "description": "d"}])
    errs = errors_of(case)
    assert any("has no 'conflicts' span" in e for e in errs)


def test_review_status_and_dev_derivation() -> None:
    case = case_a()
    case["review_status"] = "reviewed"
    assert any("review_status" in e for e in errors_of(case))
    case = case_a()
    case["derived_from_dev_id"] = "gt-missing"
    assert any("not in Dev split" in e for e in errors_of(case))
    case = case_a()
    case["query"] = "다른 질문"
    assert any("differs from the Dev question" in e for e in errors_of(case))


def test_report_counts_and_target_warning() -> None:
    report = validate([case_a()], KB, DEV)
    assert report["error_count"] == 0
    assert report["by_type"] == {"A_compatible_complementary": 1}
    assert any("target 10" in w for w in report["warnings"])
