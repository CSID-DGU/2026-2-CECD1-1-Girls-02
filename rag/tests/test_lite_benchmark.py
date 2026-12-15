"""Phase 3-B Lite evaluation helpers (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pytest

from rag.evaluation.ace import lite_benchmark as lb
from rag.tests.test_scope_benchmark import _Gate


def _row(qid, k, mv, sv1, *, eligible=True, value_in=None, fq=None, fa=None):
    f = {"mv_score": {"value": mv, "status": "MEASURED", "kind": "measured_score"},
         "sv1_score": {"value": sv1, "status": "MEASURED", "kind": "measured_score"},
         "dense_cosine": {"value": mv, "status": "MEASURED", "kind": "measured_score"},
         "official_eligible": {"value": eligible, "status": "MEASURED", "kind": "extracted_fact"}}
    if value_in is not None:
        f["query_value_in_evidence"] = {"value": value_in, "status": "MEASURED", "kind": "extracted_fact"}
    if fq is not None:
        f["faq_structure"] = {"value": True, "status": "MEASURED", "kind": "extracted_fact"}
        f["faq_question_mv"] = {"value": fq, "status": "MEASURED", "kind": "measured_score"}
        f["faq_answer_mv"] = {"value": fa, "status": "MEASURED", "kind": "measured_score"}
    return {"query_id": qid, "evidence_id": f"{qid}-c{k}", "document_id": f"d{k}", "rank": k + 1, "score_type": "t", "features": f}


def _units(rows_by_q):
    ecm, *_ = lb._backend()
    return [lb.Unit(q, q, "", [ecm.EvidenceRow.from_dict(r) for r in rows], {"query_constraints": []}) for q, rows in rows_by_q.items()]


def test_matrix_rule_scores_and_risks_match_backend():
    _, feg, *_ = lb._backend()
    units = _units({"q0": [_row("q0", 0, 0.8, 0.6, value_in=0.0), _row("q0", 1, 0.5, 0.7, fq=0.9, fa=0.4)],
                    "q1": [_row("q1", 0, 0.3, 0.2, eligible=False), _row("q1", 1, 0.6, 0.6)]})
    M = lb.Matrix(units, 2)
    arm = lb.Arm("x", "rule")
    s, risk = lb.rule_matrix(M, arm, 0.3)
    for a, u in enumerate(units):
        bs, br = feg.rule_scores(u.rows, feg.RuleConfig(faq_gap_limit=0.3))
        for b, r in enumerate(u.rows):
            assert s[a, b] == pytest.approx(bs[r.evidence_id])
            assert bool(risk[a, b]) == bool(br[r.evidence_id])
    s2, _, _ = lb.score_risk(M, arm, np.zeros((2, 2), bool), np.ones(2, bool), {"gap_limit": 0.3})
    assert np.isnan(s2[1, 0])  # ineligible rows never get a score


def test_gap_limit_uses_training_relevant_faq_rows_only():
    units = _units({"q0": [_row("q0", 0, 0.8, 0.6, fq=0.9, fa=0.5)], "q1": [_row("q1", 0, 0.8, 0.6, fq=0.9, fa=0.1)]})
    M = lb.Matrix(units, 1)
    rel = np.array([[True], [True]])
    assert lb.gap_limit_of(M, rel, np.array([True, False])) == pytest.approx(0.4)
    assert lb.gap_limit_of(M, np.array([[False], [False]]), np.array([True, True])) is None


def test_lr_vectorised_scores_equal_backend_model():
    rows = {f"q{k}": [_row(f"q{k}", 0, 0.4 + 0.05 * k, 0.3 + 0.06 * k), _row(f"q{k}", 1, 0.3, 0.2)] for k in range(8)}
    units = _units(rows)
    M = lb.Matrix(units, 2)
    rel = np.array([[k >= 4, False] for k in range(8)])
    model = lb.fit_lr(M, rel, np.ones(8, bool), ("mv", "sv1"))
    s = lb.lr_matrix(M, model)
    for a, u in enumerate(units):
        for b, r in enumerate(u.rows):
            assert s[a, b] == pytest.approx(model.score(r), rel=1e-9)
    assert model.weights[1] > 0


def test_fit_thresholds_respects_auto_far_bound_on_training_rows():
    # q0, q1 answerable (chunk 0 relevant); q2, q3 unanswerable with mid scores
    gate = _Gate([True, True, False, False], [True, True, False, False])
    s = np.array([[0.9] + [np.nan] * 4, [0.7] + [np.nan] * 4, [0.75] + [np.nan] * 4, [0.2] + [np.nan] * 4])
    risk = np.zeros_like(s, dtype=bool)
    th = lb.fit_thresholds(gate, s, risk, np.ones(4, bool), far_auto=0.0)
    assert th["t_low"] <= th["t_high"]
    assert th["train_auto"][2] == 0.0  # no unanswerable question is auto-answered on training rows
    assert th["t_high"] > 0.75
    risk[0, 0] = True  # a risk flag removes the row from SUFFICIENT support
    th2 = lb.fit_thresholds(gate, s, risk, np.ones(4, bool), far_auto=0.0)
    assert th2["train_auto"][0] <= th["train_auto"][0]
