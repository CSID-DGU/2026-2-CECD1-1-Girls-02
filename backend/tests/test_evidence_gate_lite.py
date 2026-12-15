"""Phase 3-B Lite modules: ECM contract, Constraint-Lite, Answerability-Lite, FEG, CDC, SEV handoff (synthetic data)."""
from __future__ import annotations

import pytest

from app.ai.evidence_gate import answerability_lite as al
from app.ai.evidence_gate import cdc, ecm, feg
from app.ai.evidence_gate import constraint_lite as cl
from app.ai.evidence_gate import sev_handoff as sh
from app.ai.evidence_gate.contracts import GateDecision

FAQ = "카테고리: ORDER 질문: 포장 주문도 할인되나요? 답변: 포장 주문 시 3,000원 할인됩니다."


def row(eid, doc, rank, mv, *, sv1=None, eligible=True, value_in=None, fq=None, fa=None, truncated=False):
    f = {ecm.MV: ecm.measured(mv, ecm.FeatureKind.SCORE),
         ecm.OFFICIAL: ecm.measured(eligible, ecm.FeatureKind.FACT),
         ecm.SV1: ecm.measured(sv1, ecm.FeatureKind.SCORE) if sv1 is not None
         else ecm.missing(ecm.FeatureStatus.UNKNOWN, ecm.FeatureKind.SCORE, "none")}
    f[ecm.VALUE_IN_EVIDENCE] = (ecm.measured(value_in, ecm.FeatureKind.FACT) if value_in is not None
                                else ecm.missing(ecm.FeatureStatus.NOT_APPLICABLE, ecm.FeatureKind.FACT, "no value"))
    if fq is not None:
        f[ecm.FAQ_STRUCTURE] = ecm.measured(True, ecm.FeatureKind.FACT)
        f[ecm.FAQ_QUESTION] = ecm.measured(fq, ecm.FeatureKind.SCORE)
        f[ecm.FAQ_ANSWER] = ecm.measured(fa, ecm.FeatureKind.SCORE)
    return ecm.EvidenceRow("q1", eid, doc, rank, "test", f, truncated=truncated)


# ---------------------------------------------------------------- ECM


def test_ecm_missing_states_are_distinct_and_never_zero():
    states = {s: ecm.missing(s, ecm.FeatureKind.FACT, "x") for s in ecm.FeatureStatus if s is not ecm.FeatureStatus.MEASURED}
    assert len({f.status for f in states.values()}) == 4
    assert all(f.value is None and not f.ok for f in states.values())
    with pytest.raises(ValueError):
        ecm.missing(ecm.FeatureStatus.MEASURED, ecm.FeatureKind.FACT, "x")
    r = row("c1", "faq:1", 1, 0.7)
    assert r.value(ecm.SV1) is None and r.status(ecm.SV1) is ecm.FeatureStatus.UNKNOWN
    assert r.status("never_computed") is ecm.FeatureStatus.UNSUPPORTED


def test_ecm_row_round_trip():
    r = row("c1", "faq:1", 2, 0.7, sv1=0.6, value_in=0.0, fq=0.8, fa=0.5)
    d = r.to_dict()
    assert d["versions"]["ecm"] == ecm.ECM_VERSION
    back = ecm.EvidenceRow.from_dict(d)
    assert back.to_dict() == d


# ---------------------------------------------------------------- Constraint-Lite


def test_constraint_extraction_on_evidence_keeps_offsets():
    cons = cl.extract(FAQ)
    amount = [c for c in cons if str(c.constraint_type) == "AMOUNT"]
    assert amount and FAQ[amount[0].original_start_offset:amount[0].original_end_offset] == amount[0].raw_text


def test_value_presence_is_a_fact_and_relation_stays_unknown():
    q = cl.extract("3,000원 할인되나요?")
    f = cl.constraint_features(q, cl.extract(FAQ))
    assert f[ecm.VALUE_IN_EVIDENCE].value == 1.0
    assert f[ecm.CONSTRAINT_RELATION].status is ecm.FeatureStatus.UNKNOWN
    f2 = cl.constraint_features(cl.extract("5,000원 할인되나요?"), cl.extract(FAQ))
    assert f2[ecm.VALUE_IN_EVIDENCE].value == 0.0
    f3 = cl.constraint_features(cl.extract("포장 할인되나요?"), cl.extract(FAQ))
    assert f3[ecm.VALUE_IN_EVIDENCE].status is ecm.FeatureStatus.NOT_APPLICABLE


def test_comparator_needs_confirmed_relation():
    user = cl.extract("20,000원 주문")[0]
    policy = cl.extract("18,000원 이상")[0]
    assert cl.compare(user, policy, relation_confirmed=False) is cl.ConstraintStatus.UNKNOWN
    assert cl.compare(user, policy, relation_confirmed=True) is cl.ConstraintStatus.SATISFIED
    low = cl.extract("15,000원 주문")[0]
    assert cl.compare(low, policy, relation_confirmed=True) is cl.ConstraintStatus.UNSATISFIED
    other_unit = cl.extract("2개")[0]
    assert cl.compare(other_unit, policy, relation_confirmed=True) is cl.ConstraintStatus.UNKNOWN
    approx = cl.extract("약 20,000원")[0]
    assert cl.compare(approx, policy, relation_confirmed=True) is cl.ConstraintStatus.UNKNOWN
    neg = cl.extract("안 돼요")[0]
    assert cl.compare(neg, policy, relation_confirmed=True) is cl.ConstraintStatus.NOT_APPLICABLE


# ---------------------------------------------------------------- Answerability-Lite


def test_faq_split_and_states():
    seg, st, _ = al.faq_segments(FAQ, is_faq=True)
    assert st is ecm.FeatureStatus.MEASURED
    assert FAQ[seg.question[0]:seg.question[1]].strip() == "포장 주문도 할인되나요?"
    assert FAQ[seg.answer[0]:seg.answer[1]].strip().startswith("포장 주문 시")
    assert al.faq_segments("배달 정책 3조 1항", is_faq=False)[1] is ecm.FeatureStatus.NOT_APPLICABLE
    assert al.faq_segments("질문: a 질문: b 답변: c", is_faq=True)[1] is ecm.FeatureStatus.UNKNOWN
    f = al.answerability_features(seg, st, None, 0.8, None)
    assert f[ecm.FAQ_ANSWER].status is ecm.FeatureStatus.FAILED and f[ecm.FAQ_QUESTION].value == 0.8


# ---------------------------------------------------------------- FEG


def test_feg_three_outcomes_and_ineligible_never_counts():
    rows = [row("a", "faq:1", 1, 0.9, eligible=False), row("b", "faq:2", 2, 0.5)]
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False))
    assert feg.decide(rows, s, r, 0.4, 0.8).decision is GateDecision.UNCERTAIN
    assert feg.decide(rows, s, r, 0.6, 0.8).decision is GateDecision.INSUFFICIENT
    assert feg.decide(rows, s, r, 0.4, 0.45).decision is GateDecision.SUFFICIENT
    res = feg.decide(rows, s, r, 0.4, 0.8)
    assert "a" not in res.accepted and "official_ineligible:a" in res.reasons
    with pytest.raises(ValueError):
        feg.decide(rows, s, r, 0.8, 0.4)


def test_feg_risk_holds_uncertain_but_never_rejects():
    rows = [row("a", "faq:1", 1, 0.9, value_in=0.0)]
    s, r = feg.rule_scores(rows, feg.RuleConfig())
    res = feg.decide(rows, s, r, 0.5, 0.8)
    assert res.decision is GateDecision.UNCERTAIN and "risk:query_value_not_in_evidence" in res.reasons
    assert res.accepted == ["a"]
    s2, r2 = feg.rule_scores(rows, feg.RuleConfig(use_constraint=False))
    assert feg.decide(rows, s2, r2, 0.5, 0.8).decision is GateDecision.SUFFICIENT


def test_feg_rule_score_and_faq_gap_risk():
    rows = [row("a", "faq:1", 1, 0.8, sv1=0.6, fq=0.9, fa=0.4)]
    s, r = feg.rule_scores(rows, feg.RuleConfig(faq_gap_limit=0.3))
    assert s["a"] == pytest.approx(0.7) and r["a"] == ["faq_question_matches_not_answer"]
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False, faq_gap_limit=None))
    assert s["a"] == pytest.approx(0.8) and r["a"] == []


def test_lr_vector_missing_rules_and_score():
    r = row("a", "faq:1", 1, 0.7)
    x = feg.lr_vector(r, ("mv", "sv1", "faq_answer", "faq_gap", "has_faq", "value_missing"))
    assert x == [0.7, 0.7, 0.7, 0.0, 0.0, 0.0]
    m = feg.LogisticModel(("mv",), (2.0,), 0.0, (0.5,), (0.1,), 1.0)
    assert m.score(r) == pytest.approx(1 / (1 + pow(2.718281828459045, -4.0)), rel=1e-6)
    assert feg.lr_vector(ecm.EvidenceRow("q", "x", "d", 1, "t", {}), ("mv",)) is None


# ---------------------------------------------------------------- CDC


def _cdc(rows, texts, sigs, sim=None, t_low=0.1, t_high=0.2):
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False))
    res = feg.decide(rows, s, r, t_low, t_high)
    return res, cdc.select_evidence(rows, res, texts=texts, signatures=sigs, similarity=sim or {})


def test_cdc_removes_same_document_and_contained_text_only():
    rows = [row("a", "faq:1", 1, 0.9), row("b", "faq:1", 2, 0.8), row("c", "faq:2", 3, 0.7), row("d", "faq:3", 4, 0.6)]
    texts = {"a": "포장 할인 3,000원", "b": "포장 할인", "c": "배달 최소 금액", "d": "배달 최소"}
    sigs = {k: frozenset() for k in texts}
    res, sel = _cdc(rows, texts, sigs)
    assert sel.selected == ["a", "c"]
    assert dict(sel.removed) == {"b": "same_document_as:a", "d": "text_contained_in:c"}
    assert not sel.cancelled and res.decision is GateDecision.SUFFICIENT


def test_cdc_keeps_chunks_with_different_conditions():
    rows = [row("a", "faq:1", 1, 0.9), row("b", "faq:1", 2, 0.8), row("c", "faq:2", 3, 0.85)]
    texts = {"a": "x", "b": "y", "c": "z"}
    sigs = {"a": frozenset({("AMOUNT", "3000", "KRW")}), "b": frozenset({("AMOUNT", "5000", "KRW")}),
            "c": frozenset({("AMOUNT", "7000", "KRW")})}
    _, sel = _cdc(rows, texts, sigs, sim={("a", "c"): 0.99})
    assert sel.selected == ["a", "b", "c"]  # same doc but adds a value; near duplicate but different values


def test_cdc_near_duplicate_with_same_signature_is_removed_and_off_switch():
    rows = [row("a", "faq:1", 1, 0.9), row("c", "faq:2", 2, 0.85)]
    texts = {"a": "x", "c": "z"}
    sigs = {"a": frozenset(), "c": frozenset()}
    _, sel = _cdc(rows, texts, sigs, sim={("a", "c"): 0.97})
    assert sel.selected == ["a"] and sel.removed[0][1] == "near_duplicate_of:a"
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False))
    res = feg.decide(rows, s, r, 0.1, 0.2)
    assert cdc.select_evidence(rows, res, texts=texts, signatures=sigs, similarity={("a", "c"): 0.97}, dedupe=False).selected == ["a", "c"]


def test_cdc_reverts_when_decision_would_change():
    # the only supporting (no-risk, high score) row is the later chunk of the same document
    rows = [row("a", "faq:1", 1, 0.9, value_in=0.0), row("b", "faq:1", 2, 0.85)]
    texts = {"a": "x", "b": "y"}
    sigs = {"a": frozenset(), "b": frozenset()}
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False))
    res = feg.decide(rows, s, r, 0.5, 0.8)
    assert res.decision is GateDecision.SUFFICIENT
    sel = cdc.select_evidence(rows, res, texts=texts, signatures=sigs, similarity={})
    assert sel.cancelled and sel.selected == ["a", "b"]


# ---------------------------------------------------------------- SEV handoff (not connected)


def _handoff():
    rows = [row("a", "faq:1", 1, 0.6, value_in=0.0), row("b", "faq:2", 2, 0.55, eligible=False)]
    s, r = feg.rule_scores(rows, feg.RuleConfig(use_sv1=False))
    res = feg.decide(rows, s, r, 0.5, 0.9)
    return res, sh.build_handoff("q1", "3,000원 할인?", rows, ["a", "b"], res.scores, res.reasons, ["3,000원"],
                                 {"a": "A", "b": "B"})


def test_handoff_contains_only_official_candidates_and_signals():
    res, h = _handoff()
    assert res.decision is GateDecision.UNCERTAIN
    assert h.candidate_ids == frozenset({"a"})
    assert h.potential_condition_mismatch == ("a",)
    fields = h.request_fields()
    assert set(fields) == {"query_id", "query", "evidence", "ecm_signals", "uncertain_reasons", "explicit_conditions"}
    assert all(e["source_scope"] == "official" for e in fields["evidence"])


def test_sev_boundary():
    res, h = _handoff()
    assert sh.apply_sev_verdict(GateDecision.UNCERTAIN, h, None) == (GateDecision.UNCERTAIN, "sev_not_connected")
    assert sh.apply_sev_verdict(GateDecision.INSUFFICIENT, h, "SUFFICIENT", ["a"])[0] is GateDecision.INSUFFICIENT
    assert sh.apply_sev_verdict(GateDecision.SUFFICIENT, h, "INSUFFICIENT")[0] is GateDecision.SUFFICIENT
    assert sh.apply_sev_verdict(GateDecision.UNCERTAIN, h, "SUFFICIENT", ["b"])[0] is GateDecision.UNCERTAIN
    assert sh.apply_sev_verdict(GateDecision.UNCERTAIN, h, "SUFFICIENT", [])[0] is GateDecision.UNCERTAIN
    assert sh.apply_sev_verdict(GateDecision.UNCERTAIN, h, "SUFFICIENT", ["a"]) == (GateDecision.SUFFICIENT, "sev_verified")
    assert sh.apply_sev_verdict(GateDecision.UNCERTAIN, h, "INSUFFICIENT")[0] is GateDecision.INSUFFICIENT
