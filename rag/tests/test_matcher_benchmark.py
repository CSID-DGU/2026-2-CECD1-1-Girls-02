"""Phase 3.0b matcher benchmark: synthetic data only (no models, no GT, no KB text)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace.matchers.base import MatcherOutput, text_sha256
from rag.evaluation.ace.matchers.dense import cache_score_from_cosine
from rag.evaluation.ace.matchers.multivector import BgeM3Encoder, late_interaction


def _item(qid, relevant, docs):
    return {"id": qid, "query": "q", "relevant": relevant,
            "hits": [{"chunk_id": f"{qid}-c{n}", "document_id": d, "text": f"t{n}", "score": 0.5} for n, d in enumerate(docs)]}


def test_auroc_auprc_match_reference_values():
    sklearn = pytest.importorskip("sklearn.metrics")
    pos, neg = [0.9, 0.8, 0.4, 0.4], [0.7, 0.4, 0.2, 0.1, 0.05]
    y = [1] * len(pos) + [0] * len(neg)
    assert mm.auroc(pos, neg) == round(sklearn.roc_auc_score(y, pos + neg), 4)
    assert mm.auroc([], neg) is None and mm.auprc([], neg) is None
    assert mm.auprc([1.0], [0.0]) == 1.0


def test_late_interaction_matches_official_colbert_score():
    flag = pytest.importorskip("FlagEmbedding")
    rng = np.random.default_rng(0)
    q, p = rng.normal(size=(6, 8)).astype(np.float32), rng.normal(size=(11, 8)).astype(np.float32)
    ours, best, _ = late_interaction(q, p)
    official = float(flag.BGEM3FlagModel.colbert_score(None, q, p))
    assert abs(ours - official) < 1e-5 and best.shape == (6,)


def test_cache_score_is_monotonic_in_cosine():
    assert cache_score_from_cosine(1.0) == 1.0
    assert cache_score_from_cosine(0.6) > cache_score_from_cosine(0.5)


def test_doc_cache_is_keyed_by_text_hash_so_edited_text_is_reencoded():
    enc = BgeM3Encoder()
    calls = []
    enc._encode = lambda texts: [calls.append(t) or {"dense": np.zeros(2), "colbert": np.zeros((1, 2)), "tokens": [], "truncated": False} for t in texts]
    enc.doc({"chunk_id": "c1", "text": "원문"})
    enc.doc({"chunk_id": "c1", "text": "원문"})
    enc.doc({"chunk_id": "c1", "text": "수정된 원문"})
    assert calls == ["원문", "수정된 원문"]
    assert ("c1", text_sha256("수정된 원문")) in enc.doc_cache


def test_prefix_selection_keeps_rank_order_and_threshold_semantics():
    item = _item("q1", ["d1"], ["d0", "d1", "d2"])
    scores = {"q1-c0": 0.2, "q1-c1": 0.9, "q1-c2": None}
    seen = []

    def build(hits):
        seen.append([h["chunk_id"] for h in hits])
        return [h["chunk_id"] for h in hits]

    desc, sels = mm.prefix_selections(item, scores, build)
    assert desc == [0.9, 0.2] and sels == [[], ["d1"], ["d0", "d1"]]
    assert seen[-1] == ["q1-c0", "q1-c1"]  # retrieval order, not score order
    assert mm.select_at(desc, sels, 0.5) == ["d1"] and mm.select_at(desc, sels, 0.95) == []


def test_choose_threshold_prefers_feasible_max_adoption():
    items = [_item("a", ["d1"], ["d1"]), _item("b", ["d1"], ["d1"]), _item("u", [], ["d9"])]
    prefix = {"a": ([0.9], [[], ["d1"]]), "b": ([0.4], [[], ["d1"]]), "u": ([0.6], [[], ["d9"]])}
    ch = mm.choose_threshold(items, prefix)
    # accepting everything gives FAR 1.0 (infeasible); 0.6 < t <= 0.9 keeps FAR 0 but FRR 0.5 (infeasible);
    # so the fallback maximises adoption - FAR
    assert ch["rule"] == "infeasible_max_adoption_minus_far"
    items.append(_item("u2", [], ["d8"]))
    items.append(_item("u3", [], ["d7"]))
    items.append(_item("u4", [], ["d6"]))
    prefix.update({"u2": ([0.1], [[], ["d8"]]), "u3": ([0.1], [[], ["d7"]]), "u4": ([0.1], [[], ["d6"]])})
    ch = mm.choose_threshold(items, prefix)
    assert ch["rule"] == "feasible_max_adoption" and 0.1 < ch["threshold"] <= 0.4 and ch["train_adoption"] == 1.0


def test_folds_are_question_grouped_deterministic_and_stratified():
    items = [_item(f"q{i}", ["d"] if i % 3 else [], ["d"]) for i in range(30)]
    a, b = mm.folds(items, 5, 0), mm.folds(items, 5, 0)
    assert a == b and set(a) == {i["id"] for i in items} and set(a.values()) == set(range(5))
    una = [a[i["id"]] for i in items if not i["relevant"]]
    assert max(una.count(f) for f in range(5)) - min(una.count(f) for f in range(5)) <= 1


def test_cross_validation_scores_each_question_once_out_of_fold():
    items = [_item(f"q{i}", ["d1"] if i % 2 else [], ["d1"]) for i in range(20)]
    prefix = {i["id"]: ([0.8 if i["relevant"] else 0.3], [[], ["d1"]]) for i in items}
    cv = mm.cross_validate(items, prefix, k=4, repeats=2)
    run = cv["runs"][0]
    assert set(run["selected"]) == {i["id"] for i in items}
    assert run["adoption"]["value"] == 1.0 and run["far"]["value"] == 0.0


def test_chunk_classes_conversion_rule():
    reqs = {"q": [{"requirement_id": "R1", "requirement_type": "INTENT", "required": True, "applicability": "must_cover"},
                  {"requirement_id": "R2", "requirement_type": "ENTITY", "required": True, "applicability": "must_cover"},
                  {"requirement_id": "R3", "requirement_type": "NUMERIC", "required": True, "applicability": "must_cover"}]}
    cell = lambda r, c, s, app="applies": {"query_id": "q", "requirement_id": r, "chunk_id": c, "coverage_status": s,  # noqa: E731
                                           "applicability": app, "evidence_span": "x" if s == "SUPPORTED" else None}
    cells = [cell("R1", "a", "SUPPORTED"), cell("R2", "a", "SUPPORTED"), cell("R3", "a", "SUPPORTED"),
             cell("R1", "b", "MISSING"), cell("R2", "b", "SUPPORTED"), cell("R3", "b", "CONFLICT"),
             cell("R1", "c", "SUPPORTED"), cell("R2", "c", "CONFLICT", "scope_mismatch"), cell("R3", "c", "MISSING"),
             cell("R1", "d", "MISSING"), cell("R2", "d", "MISSING"), cell("R3", "d", "MISSING")]
    cls = mm.chunk_classes(cells, reqs)
    assert cls[("q", "a")]["class"] == "sufficient"
    assert cls[("q", "b")]["class"] == "topic_only" and cls[("q", "b")]["condition_mismatch"]
    assert cls[("q", "c")]["class"] == "partial" and cls[("q", "c")]["entity_mismatch"]
    assert cls[("q", "d")]["class"] == "unsupported"
    m = mm.provisional_chunk_metrics(cls, {("q", k): v for k, v in zip("abcd", (0.9, 0.5, 0.6, 0.1))}, 0.7)
    assert m["at_threshold"]["sufficient_acceptance"]["value"] == 1.0
    assert m["at_threshold"]["topic_only_rejection"]["value"] == 1.0
    assert m["label_basis"].startswith("provisional")


def test_evidence_prf_and_no_answer():
    items = [_item("a", ["d1"], ["d1", "d2"]), _item("u", [], ["d3"]), _item("m", ["d9"], ["d4"])]
    sel = {"a": ["d1", "d2"], "u": [], "m": []}
    prf = mm.evidence_prf(items, sel)
    assert (prf["tp"], prf["fp"], prf["fn"]) == (1, 1, 0)  # d9 not retrieved: not a gate miss
    na = mm.no_answer_metrics(items, sel)
    assert na["precision"]["numerator"] == 1 and na["precision"]["denominator"] == 2 and na["recall"]["value"] == 1.0


def test_span_agreement_and_matcher_output_defaults():
    assert mm.span_agreement("12,000원", ["최소 결제금액 12,000원 이상"])["contained"]
    assert mm.span_agreement(None, ["x"]) is None
    o = MatcherOutput("c", "m")
    assert o.answerability_score is None and o.no_answer_score is None and o.candidate_spans == []


def test_paired_bootstrap_detects_a_better_matcher():
    items = [_item(f"q{i}", ["d0"], ["d0", "d1", "d2"]) for i in range(15)]
    a = {i["id"]: {f"{i['id']}-c0": 0.5, f"{i['id']}-c1": 0.6, f"{i['id']}-c2": 0.4} for i in items}
    b = {i["id"]: {f"{i['id']}-c0": 0.9, f"{i['id']}-c1": 0.2, f"{i['id']}-c2": 0.1} for i in items}
    res = mm.paired_bootstrap(items, a, b, n=200)
    assert res["diff_b_minus_a"] > 0 and res["ci95"][0] > 0


def test_benchmark_refuses_test_split(tmp_path: Path):
    from rag.evaluation.ace import matcher_benchmark as mb

    with pytest.raises(SystemExit):
        mb.evaluate("dev", tmp_path / "cache.jsonl", tmp_path / "gt_v2_test.jsonl", None, None, tmp_path)
    with pytest.raises(SystemExit):
        mb.score("bge-m3", "dev", tmp_path / "cache.jsonl", tmp_path / "gt_v2_test.jsonl", None, tmp_path)


def test_poc_selection_is_deterministic_and_unique():
    from rag.evaluation.ace import matcher_benchmark as mb

    items = [_item(f"q{i}", ["d"], ["d"]) for i in range(10)]
    failure = {"q1": {"primary_reason": "lexical_mismatch", "secondary_reasons": [], "outcome": "false_rejection", "group": "g"},
               "q2": {"primary_reason": "topical_not_answer", "secondary_reasons": ["lexical_mismatch"], "outcome": "false_acceptance", "group": "g"}}
    sets = [{"query_id": "q3", "selection_reason": "control_clean"}]
    reqs = [{"query_id": "q4", "requirement_type": "NEGATION", "polarity": "negative"}]
    rows = mb.select_poc(items, failure, sets, reqs)
    assert rows == mb.select_poc(items, failure, sets, reqs)
    got = {r["id"]: r["stratum"] for r in rows}
    assert got == {"q1": "expression_mismatch", "q2": "topic_only_document", "q4": "negation_exception", "q3": "answerable_control"}
