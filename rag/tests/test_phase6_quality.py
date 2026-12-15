"""Phase 6 evaluation helpers: fixed stratified selection and paired test (synthetic GT, no model calls)."""

import json

import pytest

from rag.evaluation.ace import phase6_quality as pq


def _gt(tmp_path):
    rows = []
    for i in range(40):
        route = ["official_answer", "handoff", "voc_reference", "safety_handoff"][i % 4]
        aug = ["natural", "colloquial", "situational", "none"][i // 10]
        rows.append({"id": f"gt-{i:03d}", "query": f"질문 {i}", "expected_route": route, "augmentation_type": aug,
                     "query_type": "order_specific" if i in (1, 5) else "faq", "review_status": "pending",
                     "required_facts": [], "forbidden_claims": [], "relevant_document_ids": [], "relevant_voc_document_ids": []})
    for q in pq.DIAGNOSTIC:
        rows.append({**rows[0], "id": q})
    p = tmp_path / "gt.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def test_selection_is_deterministic_disjoint_and_attribute_only(tmp_path):
    gt = _gt(tmp_path)
    a = pq.select(gt, tmp_path / "a")
    b = pq.select(gt, tmp_path / "b")
    assert [x["id"] for x in a] == [x["id"] for x in b]
    main = [x for x in a if not x["diagnostic"]]
    assert len({x["id"] for x in main}) == len(main)
    assert all(x["label_status"].startswith("provisional") for x in a)
    for x in main:
        if x["stratum"].startswith("M2"):
            assert x["purpose"] == pq.AGENT_DRAFT and x["expected_route"] == "voc_reference"
        if x["stratum"].startswith("C"):
            assert x["purpose"] is None
    with pytest.raises(SystemExit):
        pq.select(gt, tmp_path / "a")  # never overwrites a fixed manifest


@pytest.mark.parametrize("b,c,p", [(0, 0, None), (3, 0, 0.25), (5, 5, 1.0), (0, 6, 0.03125)])
def test_mcnemar_exact(b, c, p):
    assert pq._mcnemar(b, c) == p
