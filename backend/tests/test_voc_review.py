import pytest

from app.rag.pipeline.normalization import NormalizationError
from app.rag.pipeline.review import parse_review_decisions
from app.rag.pipeline.voc import prepare_voc_case
from app.rag.pipeline.voc_review import apply_voc_review_decisions

REVIEWER = {"reviewed_by": "reviewer-1", "reviewed_at": "2026-11-30T00:00:00Z"}


def _case(raw_id, **overrides):
    row = {
        "id": raw_id,
        "title": "단체 행사 문의",
        "content": f"행사용 대량 구매가 가능한지 궁금합니다 {raw_id}",
        "answer": "가까운 매장에 사전 문의하시도록 안내했습니다.",
        "categoryPath": "문의 > 기타 문의 > 기타",
        "status": "FINISHED",
    }
    row.update(overrides)
    return prepare_voc_case(row, source_name="web-voc").as_quarantine_row()


def _decide(case, status, reason="검수 완료"):
    return parse_review_decisions([{"source_id": case["source_id"], "review_status": status, "reason": reason, **REVIEWER}])


def test_only_explicitly_approved_voc_is_exported_with_agent_only_policy():
    approved_case, undecided_case = _case(1), _case(2)

    approved, audit = apply_voc_review_decisions([approved_case, undecided_case], _decide(approved_case, "APPROVED", "참고 가치 있음"))

    assert [row["source_id"] for row in approved] == [approved_case["source_id"]]
    row = approved[0]
    assert row["review_status"] == "APPROVED"
    assert row["allowed_use"] == row["usage_scope"] == "AGENT_REFERENCE_ONLY"
    assert row["authority_level"] == "HISTORICAL_CASE"
    assert row["review_reason"] == "참고 가치 있음" and row["reviewed_by"] == "reviewer-1"
    assert row["document_id"] == row["source_id"]
    undecided = next(item for item in audit if item["source_id"] == undecided_case["source_id"])
    assert undecided["review_status"] == "PENDING_REVIEW"


def test_exclusion_decision_is_recorded_and_never_exported():
    case = _case(3)

    approved, audit = apply_voc_review_decisions([case], _decide(case, "EXCLUDED", "만료 프로모션"))

    assert approved == []
    assert audit[0]["case_status"] == "EXCLUDED"
    assert audit[0]["review_reason"] == "만료 프로모션"


@pytest.mark.parametrize(
    "case",
    [
        _case(4, deletedTime="2026-10-01T00:00:00Z"),
        _case(5, content="문의 번호 1234567 확인 부탁드립니다"),
        {**_case(6), "allowed_use": "DRAFT_ONLY"},
        {**_case(7), "authority_level": "OFFICIAL_FAQ"},
        {**_case(8), "review_status": "APPROVED"},
    ],
    ids=["excluded", "privacy-review", "draft-use", "official-trust", "already-approved"],
)
def test_ineligible_voc_cannot_be_approved(case):
    with pytest.raises(NormalizationError):
        apply_voc_review_decisions([case], _decide(case, "APPROVED"))


def test_unknown_source_id_is_an_error():
    decisions = parse_review_decisions([{"source_id": "voc:web-voc:missing", "review_status": "APPROVED", "reason": "x", **REVIEWER}])

    with pytest.raises(NormalizationError, match="unknown source_id"):
        apply_voc_review_decisions([_case(9)], decisions)


def test_approved_voc_passes_the_existing_voc_indexing_guard(tmp_path):
    import json

    from rag.app.ingestion import VOC_COLLECTION, _assert_indexable, build_artifacts, load_jsonl

    approved_case, pending_case = _case(10), _case(11)
    approved, _ = apply_voc_review_decisions([approved_case, pending_case], _decide(approved_case, "APPROVED"))
    approved_path = tmp_path / "approved.jsonl"
    approved_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in approved), encoding="utf-8")

    records, rejects = load_jsonl(approved_path, "voc")
    chunks, _ = build_artifacts(records, VOC_COLLECTION)
    _assert_indexable(chunks, VOC_COLLECTION)
    assert rejects == [] and len(records) == 1
    assert chunks[0].metadata["authority_level"] == "HISTORICAL_CASE"
    assert chunks[0].metadata["is_active"] is True

    # A pending case written to an "approved" file is still refused by the indexer.
    pending_chunks, _ = build_artifacts(load_jsonl(_write(tmp_path, pending_case), "voc")[0], VOC_COLLECTION)
    with pytest.raises(Exception, match="only approved"):
        _assert_indexable(pending_chunks, VOC_COLLECTION)


def _write(tmp_path, row):
    import json

    path = tmp_path / "pending.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_script_refuses_tracked_output_paths(tmp_path):
    from scripts.apply_voc_reviews import REPOSITORY, private_output

    with pytest.raises(SystemExit):
        private_output(REPOSITORY / "backend" / "voc.approved.jsonl")
    assert private_output(REPOSITORY / "data" / "private" / "voc" / "x.jsonl")
    assert private_output(tmp_path / "x.jsonl")
