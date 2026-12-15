"""Phase 3.2a Scope Validator signals: KB IDF, token importance, coverage (synthetic alignments)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import pytest

from app.ai.evidence_gate import ApplicabilityStatus, CoverageStatus, ScopeAssessment
from app.ai.evidence_gate.scope import (
    IdfTable,
    ScopeConfig,
    assess,
    build_idf,
    corpus_sha256,
    idf_value,
    token_category,
    token_importance,
    top_important,
)

SPECIAL = [0, 1, 2]


def _idf() -> IdfTable:
    # 4 documents; 10 everywhere, 11 in two, 12 in one; doc "b" appears as two chunks
    docs = [("a", [10, 11, 0]), ("b", [10, 11]), ("b", [10, 12]), ("c", [10]), ("d", [10, 2])]
    return build_idf(docs, tokenizer_id="tok", tokenizer_revision="r1", excluded_token_ids=SPECIAL)


def test_idf_formula_and_document_level_counting():
    t = _idf()
    assert t.document_count == 4
    assert t.df == {10: 4, 11: 2, 12: 1}             # doc "b" chunks merged, specials never counted
    assert t.lookup(10) == (pytest.approx(math.log(5 / 5) + 1), True)
    assert t.lookup(12)[0] == pytest.approx(math.log(5 / 2) + 1)
    assert idf_value(4, 0) == pytest.approx(math.log(5) + 1)


def test_out_of_kb_token_gets_df0_value_and_is_flagged():
    t = _idf()
    value, in_kb = t.lookup(999)
    assert not in_kb and value == pytest.approx(t.out_of_kb_idf)
    assert value > t.lookup(12)[0]


def test_idf_version_checks_and_roundtrip(tmp_path):
    t = _idf()
    assert t.check(tokenizer_id="tok", tokenizer_revision="r1") == []
    assert t.check(tokenizer_id="tok", tokenizer_revision="r2") == ["idf_tokenizer_revision_mismatch"]
    assert t.check(tokenizer_id="other", tokenizer_revision="r1", corpus="x") == ["idf_tokenizer_mismatch", "idf_corpus_changed"]
    t.save(tmp_path / "idf.json")
    back = IdfTable.load(tmp_path / "idf.json")
    assert back.df == t.df and back.lookup(11) == t.lookup(11) and back.excluded_token_ids == frozenset(SPECIAL)
    (tmp_path / "bad.json").write_text('{"schema": "x"}', encoding="utf-8")
    with pytest.raises(ValueError):
        IdfTable.load(tmp_path / "bad.json")
    with pytest.raises(ValueError):
        build_idf([], tokenizer_id="tok", tokenizer_revision=None)
    assert corpus_sha256({"a": "x", "b": "y"}) == corpus_sha256({"b": "y", "a": "x"})


def test_token_category_uses_unicode_only():
    assert token_category("</s>", True) == "special"
    assert token_category("▁", False) == "punct"
    assert token_category("?", False) == "punct"
    assert token_category("▁,", False) == "punct"
    assert token_category("▁쿠폰", False) == "content"
    assert token_category("탬", False) == "content"           # subword pieces are content
    assert token_category("25", False) == "content"


def test_importance_weights_and_oov_policy():
    t = _idf()
    imp = token_importance([12, 10, 999, 5, 2], ["▁스탬프", "▁주문", "▁있어요", "?", "</s>"],
                           [False, False, False, False, True], t)
    assert [x.category for x in imp] == ["content", "content", "content", "punct", "special"]
    assert imp[2].in_kb is False and imp[2].weight == pytest.approx(t.out_of_kb_idf)
    assert imp[3].weight == 0 and imp[4].weight == 0
    assert top_important(imp, 2) == [2, 0]
    excl = token_importance([12, 10, 999], ["a", "b", "c"], [False] * 3, t, oov_policy="exclude")
    assert excl[2].weight == 0 and top_important(excl, 3) == [0, 1]
    with pytest.raises(ValueError):
        token_importance([1], ["a"], [False], t, oov_policy="drop")


@dataclass
class _A:
    query_token_ids: list[int]
    query_tokens: list[str]
    token_max_similarity: list[float]
    query_token_is_special: list[bool] = field(default_factory=list)
    chunk_id: str = "c1"
    relevance_score: float = 0.7
    query_truncated: bool = False
    document_truncated: bool = False

    def __post_init__(self):
        n = len(self.query_token_ids)
        self.query_token_is_special = self.query_token_is_special or [False] * n
        self.query_token_offsets = [(i, i + 1) for i in range(n)]
        self.matched_document_token = [f"d{i}" for i in range(n)]
        self.matched_document_token_offset = [(10 + i, 11 + i) for i in range(n)]


def test_signal_formulas():
    t = _idf()
    a = _A([12, 11, 10, 5, 2], ["▁스탬프", "▁적립", "▁주문", "?", "</s>"], [0.3, 0.8, 0.9, 0.1, 0.95],
           [False, False, False, False, True])
    w = [t.lookup(12)[0], t.lookup(11)[0], t.lookup(10)[0]]
    s = [0.3, 0.8, 0.9]
    r = assess(a, t, ScopeConfig(token_threshold=0.5, top_k=2))
    assert r.relevance_score == 0.7                               # MV score untouched
    assert r.weighted_relevance_score == pytest.approx(sum(x * y for x, y in zip(w, s)) / sum(w))
    assert r.important_token_coverage == pytest.approx((w[1] + w[2]) / sum(w))
    assert r.top_important_coverage == pytest.approx(0.5)         # top-2: 스탬프 (weak), 적립 (ok)
    assert r.weakest_important_similarity == pytest.approx(0.3)
    assert [x.query_token for x in r.weak_alignment_tokens] == ["▁스탬프"]
    assert r.weak_alignment_tokens[0].matched_document_offset == (10, 11)
    assert r.token_importance[3] == 0 and r.token_importance[4] == 0
    assert len(r.matched_document_positions) == 5


def test_low_coverage_is_a_candidate_never_mismatch():
    t = _idf()
    target_change = _A([12, 10], ["▁스탬프", "▁주문"], [0.2, 0.9])
    r = assess(target_change, t)
    assert r.mismatch_candidate
    assert r.applicability is ApplicabilityStatus.UNKNOWN
    assert "important_token_weakly_aligned" in r.uncertainty_reasons


def test_expression_mismatch_on_common_tokens_is_not_flagged():
    # important (rare) token aligned well; only a frequent token is weak -> no candidate with top_k=1
    t = _idf()
    r = assess(_A([12, 10], ["▁스탬프", "▁주문"], [0.9, 0.2]), t, ScopeConfig(top_k=1))
    assert not r.mismatch_candidate and r.applicability is ApplicabilityStatus.UNKNOWN


def test_no_content_tokens_and_bad_input():
    t = _idf()
    r = assess(_A([5, 2], ["?", "</s>"], [0.4, 0.9], [False, True]), t)
    assert r.weighted_relevance_score is None and r.important_token_coverage is None
    assert "no_weighted_tokens" in r.uncertainty_reasons and not r.mismatch_candidate
    empty = assess(_A([], [], []), t)
    assert empty.weighted_relevance_score is None
    bad = _A([12, 10], ["a", "b"], [0.5])
    with pytest.raises(ValueError):
        assess(bad, t)


def test_uncertainty_reasons_for_oov_truncation_and_idf_problems():
    t = _idf()
    a = _A([999, 10], ["▁있어요", "▁주문"], [0.9, 0.9], document_truncated=True)
    r = assess(a, t, idf_problems=["idf_corpus_changed"])
    assert set(r.uncertainty_reasons) >= {"idf_corpus_changed", "document_truncated", "query_tokens_out_of_kb:1"}


def test_contract_vocabulary_and_serialisation():
    assert [s.value for s in ApplicabilityStatus] == ["MATCH", "MISMATCH", "UNKNOWN"]
    assert "MISMATCH" not in [s.value for s in CoverageStatus]   # applicability is a separate axis
    r = ScopeAssessment("c", 0.5, None, None, None, None)
    d = r.to_dict()
    assert d["applicability"] == "UNKNOWN" and d["weak_alignment_tokens"] == [] and d["version"] == "ace-contracts-0.2"
