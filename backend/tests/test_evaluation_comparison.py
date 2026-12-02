import pytest

from app.ai.evaluation_comparison import compare_reports, render_markdown


def _report(*, action: str, recall: bool, top_k: int = 5) -> dict[str, object]:
    return {
        "top_k": top_k,
        "summary": {
            "decision_accuracy": 1.0 if action == "GENERATE" else 0.0,
            "recall_at_k": 1.0 if recall else 0.0,
            "category_match_rate": 1.0,
            "unsafe_generate_rate": 0.0,
            "over_handoff_rate": 0.0 if action == "GENERATE" else 1.0,
        },
        "results": [
            {
                "case_id": "R01",
                "expected_decision": "GENERATE",
                "actual_decision": action,
                "decision_match": action == "GENERATE",
                "expected_source_ids": ["faq:1"],
                "recall_at_k": recall,
            }
        ],
    }


def test_compares_same_cases_and_labels_metric_direction() -> None:
    comparison = compare_reports(
        _report(action="HANDOFF", recall=False),
        _report(action="GENERATE", recall=True),
        baseline_label="baseline",
        candidate_label="candidate",
    )

    metrics = {row["key"]: row for row in comparison["metrics"]}
    assert metrics["decision_accuracy"]["status"] == "IMPROVED"
    assert metrics["over_handoff_rate"]["status"] == "IMPROVED"
    assert "RAG Agent 평가 비교" in render_markdown(comparison)


def test_refuses_different_evaluation_sets_or_top_k() -> None:
    changed_cases = _report(action="GENERATE", recall=True)
    changed_cases["results"][0]["case_id"] = "R02"
    with pytest.raises(ValueError, match="different evaluation cases"):
        compare_reports(_report(action="GENERATE", recall=True), changed_cases, baseline_label="a", candidate_label="b")

    with pytest.raises(ValueError, match="different top_k"):
        compare_reports(_report(action="GENERATE", recall=True), _report(action="GENERATE", recall=True, top_k=3), baseline_label="a", candidate_label="b")
