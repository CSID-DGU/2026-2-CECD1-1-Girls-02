"""Phase 3.2a benchmark helpers (synthetic data only)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rag.evaluation.ace import scope_benchmark as sb


def _cf(qid, vtype, text, edits=(), desc="", query="질문"):
    return {"cf_id": f"{qid}-{vtype}", "query_id": qid, "query": query, "variant_type": vtype, "base_chunk_id": f"c-{qid}",
            "text": text, "text_sha256": str(hash(text)), "edits": list(edits), "change_description": desc, "expected_sufficient": vtype == "original"}


def test_case_groups_rules_are_mechanical():
    base = "질문: 피클 추가 가격? 답변: 피클은 900원입니다."
    rows = [
        _cf("q1", "original", base),
        _cf("q1", "target_change", base.replace("피클은", "소스는"), [{"find": "피클은", "replace": "소스는"}], "대상 '피클'을 '소스'로", "피클 얼마"),
        _cf("q2", "original", base),
        _cf("q2", "target_change", base.replace("피클 추가", "콜라 추가").replace("피클은", "콜라는"),
            [{"find": "피클 추가", "replace": "콜라 추가"}], "대상 '피클'을 '콜라'로 (제목만)"),
        _cf("q3", "original", base),
        _cf("q3", "target_change", "질문: 피클 추가 가격? 답변: 콜라는 900원입니다.", [{"find": "피클은", "replace": "콜라는"}],
            "대상 '피클'을 '콜라'로. 목록 비망라 여부 불명"),
    ]
    g = sb.case_groups(rows)
    by = {r["query_id"]: r for r in g["rows"]}
    assert by["q1"]["flags"]["target_remains"] and not by["q1"]["clear"]
    assert by["q2"]["flags"]["title_only_edit"]
    assert by["q3"]["flags"]["completeness_unknown"] and by["q3"]["flags"]["target_remains"]
    assert by["q1"]["target_term_in_query"] and g["decided_before_scores"]


class _Gate(sb.Gate):
    """Gate with hand-made subset tables: question k adopts iff chunk 0 is eligible."""

    def __init__(self, answerable, retrieved):
        n = len(answerable)
        self.ids = [f"q{k}" for k in range(n)]
        self.items = [{"id": q, "relevant": ["d"] if a else [], "hits": []} for q, a in zip(self.ids, answerable)]
        masks = np.arange(32)
        self.adopt = np.array([(masks & 1).astype(bool) & a for a in answerable])
        self.nonempty = np.array([masks > 0 for _ in answerable])
        self.answerable = np.array(answerable)
        self.retrieved = np.array(retrieved)
        self.unanswerable = ~self.answerable
        self.docs = [[[] for _ in range(32)] for _ in range(n)]


def test_preserve_rule_keeps_training_adoption():
    # q0, q1 answerable; q2 unanswerable but scored high by MV and low by the signal; q3..q5 unanswerable, low MV
    gate = _Gate([True, True, False, False, False, False], [True, True, False, False, False, False])
    low = [0.2, 0.1, 0.1, 0.1, 0.1]
    mv = np.array([[0.9, 0.1, 0.1, 0.1, 0.1], [0.8, 0.1, 0.1, 0.1, 0.1], [0.85, 0.1, 0.1, 0.1, 0.1], low, low, low])
    sv = np.array([[0.9, 0, 0, 0, 0], [0.7, 0, 0, 0, 0], [0.3, 0, 0, 0, 0]] + [[0.1, 0, 0, 0, 0]] * 3, dtype=float)
    rows = np.ones(6, dtype=bool)
    base = sb.choose_mv(gate, mv, rows)
    assert base["rule"] == "feasible_max_adoption" and base["train"][:3] == [1.0, 0.0, 0.25]
    pres = sb.choose_preserve(gate, mv, sv, rows)
    assert pres["train"][0] == base["train"][0] and pres["train"][1] == base["train"][1]  # adoption and FRR kept
    assert pres["train"][2] == 0.0                                                       # q2 now rejected
    assert 0.3 < pres["t_sv"] <= 0.7                                                     # strictest value that keeps q1


def test_missing_signal_never_filters():
    gate = _Gate([True], [True])
    mv = np.array([[0.9, 0, 0, 0, 0]])
    sv = np.array([[np.nan, 0, 0, 0, 0]])
    m = gate.masks(np.where(np.isnan(sv), np.inf, sv), np.array([0.99]))[0]
    assert m[0] & 1
    assert sb._accept({"sv0": 0.9, "sv1": None}, "sv1|joint", {"t_mv": 0.5, "t_sv": 0.99})
    assert not sb._accept({"sv0": 0.4, "sv1": None}, "sv1|joint", {"t_mv": 0.5, "t_sv": -math.inf})
    assert mv.shape == sv.shape


def test_score_and_evaluate_refuse_test_split(tmp_path: Path):
    with pytest.raises(SystemExit):
        sb.score(tmp_path / "c.jsonl", tmp_path / "gt_v2_test.jsonl", tmp_path, tmp_path, None)
    with pytest.raises(SystemExit):
        sb.evaluate(tmp_path / "c.jsonl", tmp_path / "gt_v2_test.jsonl", tmp_path, tmp_path, tmp_path, tmp_path)


def test_query_tokens_for_uses_offsets():
    offsets = [(0, 2), (2, 4), (5, 7), None]
    assert sb._query_tokens_for("스탬", "결제스탬 프", offsets) == [1]
    assert sb._query_tokens_for("없음", "결제스탬 프", offsets) == []
