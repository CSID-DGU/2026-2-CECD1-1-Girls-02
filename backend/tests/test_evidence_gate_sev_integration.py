"""Phase 3-C SEV integration: selector, composer, fusion (no model, synthetic data only)."""
from __future__ import annotations

import json

import httpx
import pytest

from app.ai.evidence_gate.sev import (
    AnswerMode,
    EvidenceCandidate,
    OllamaSevAdapter,
    SevConfig,
    SevDecision,
    SevRequest,
    SevResult,
    SevStatus,
    build_prompt,
    cache_key,
)
from app.ai.evidence_gate.sev import integration as ig
from app.ai.evidence_gate.sev.client import ollama_payload


def _x(d, top=0.8, risk=None, off=True):
    return ig.SelectorInput("q", d, top, 0.5, 0.7, off, risk)


@pytest.mark.parametrize(("policy", "decision", "expected"), [
    ("P0", "UNCERTAIN", False), ("P1", "UNCERTAIN", True), ("P1", "SUFFICIENT", False),
    ("P5", "SUFFICIENT", True), ("P5", "INSUFFICIENT", False), ("P6", "INSUFFICIENT", True),
])
def test_fixed_policies(policy, decision, expected):
    assert ig.select(policy, _x(decision)).call is expected


def test_boundary_and_risk_policies():
    cfg = ig.SelectorConfig(boundary_margin=0.05, risk_threshold=0.6, recovery_threshold=0.7)
    assert ig.select("P2", _x("SUFFICIENT", top=0.74), cfg).call
    assert not ig.select("P2", _x("SUFFICIENT", top=0.80), cfg).call
    assert ig.select("P3", _x("SUFFICIENT", risk=0.65), cfg).role is ig.Role.CORRECTION
    assert not ig.select("P3", _x("INSUFFICIENT", risk=0.99), cfg).call
    s = ig.select("P4", _x("INSUFFICIENT", risk=0.75), cfg)
    assert s.call and s.role is ig.Role.SELECTIVE_RECOVERY
    assert ig.select("P4", _x("UNCERTAIN"), cfg).role is ig.Role.RECOVERY


def test_no_official_evidence_never_called():
    assert not ig.select("P6", _x("SUFFICIENT", off=False)).call


CANDS = [ig.Candidate("c1", "d1", "t1", 0.9), ig.Candidate("c2", "d1", "t2", 0.8),
         ig.Candidate("c3", "d2", "t3", 0.4), ig.Candidate("c4", "d3", "t4", 0.6)]


def test_composer_modes_never_add_outside_candidates():
    assert [c.evidence_id for c in ig.compose("E0", CANDS, ["c1"])] == ["c1", "c2", "c3", "c4"]
    assert [c.evidence_id for c in ig.compose("E1", CANDS, ["c1", "zz"])] == ["c1"]
    assert [c.evidence_id for c in ig.compose("E1", CANDS, [])] == ["c1", "c2"]  # fallback top-2 by score
    assert [c.evidence_id for c in ig.compose("E2", CANDS, ["c1"])] == ["c1", "c3", "c4"]  # other documents


def _sev(decision, ids=(), status=SevStatus.OK, mode=AnswerMode.DIRECT, conds=()):
    return SevResult(query_id="q", decision=SevDecision(decision), answer_mode=mode, status=status, model_decision=decision,
                     supported_evidence_ids=tuple(ids), applicable_conditions=tuple(conds))


def test_fusion_rules():
    assert ig.fuse("UNCERTAIN", ["c1"], None, ["c1"]).decision == "UNCERTAIN"
    assert ig.fuse("SUFFICIENT", ["c1"], None, ["c1"]).evidence_ids == ("c1",)
    f = ig.fuse("UNCERTAIN", ["c1"], _sev("SUFFICIENT", ["c2"], mode=AnswerMode.CONDITIONAL, conds=("app only",)), ["c1", "c2"])
    assert (f.decision, f.evidence_ids, f.applicable_conditions) == ("SUFFICIENT", ("c2",), ("app only",))
    assert ig.verified_context_ok(f.evidence_ids, ("c2",))
    assert ig.fuse("SUFFICIENT", ["c1"], _sev("INSUFFICIENT", mode=AnswerMode.NONE), ["c1"]).decision == "INSUFFICIENT"
    assert ig.fuse("SUFFICIENT", ["c1"], _sev("UNCERTAIN", mode=AnswerMode.NONE), ["c1"]).decision == "UNCERTAIN"
    assert ig.fuse("SUFFICIENT", ["c1"], _sev("UNCERTAIN", status=SevStatus.TRANSPORT_ERROR, mode=AnswerMode.NONE), ["c1"]).decision == "UNCERTAIN"
    # support outside what was sent is not accepted
    assert ig.fuse("UNCERTAIN", [], _sev("SUFFICIENT", ["zz"]), ["c1"]).decision == "UNCERTAIN"
    # policy block wins over everything
    assert ig.fuse("SUFFICIENT", ["c1"], _sev("SUFFICIENT", ["c1"]), ["c1"], policy_block="privacy").decision == "INSUFFICIENT"


def test_evidence_mode_changes_cache_key():
    ev = (EvidenceCandidate("c1", "text one", "d1"),)
    keys = {cache_key(model="m", model_digest="x", built=build_prompt(SevRequest("q", "질문", ev, evidence_mode=m), "sev-v2"),
                      options={}) for m in ("E0", "E1")}
    assert len(keys) == 2


def test_sev_v2_prompt_has_six_checks_and_data_boundary():
    b = build_prompt(SevRequest("q", "질문", (EvidenceCandidate("c1", "근거", "d1"),)), "sev-v2")
    for word in ("Applicability", "Constraint", "Completeness", "Consistency", "Composability", "Answerability"):
        assert word in b.text
    assert "확신" not in b.text and "confidence" not in b.text  # no self-reported confidence


def test_timed_adapter_sends_same_payload_and_reads_durations(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        seen.update(url=url, json=json)
        body = {"response": '{"decision":"UNCERTAIN"}', "prompt_eval_count": 10, "eval_count": 3,
                "load_duration": 1_000_000, "prompt_eval_duration": 2_000_000, "eval_duration": 3_000_000,
                "total_duration": 6_000_000, "done_reason": "stop"}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    ad = OllamaSevAdapter(SevConfig("http://llm.invalid:11434", "m"), timed=True)
    call = ad.generate("p")
    assert seen["json"] == ollama_payload("m", "p") and seen["url"].endswith("/api/generate")
    assert (call.prompt_eval_ms, call.eval_ms, call.total_ms, call.done_reason) == (2.0, 3.0, 6.0, "stop")
    assert json.loads(call.text)["decision"] == "UNCERTAIN"


def test_ollama_payload_matches_project_client(monkeypatch):
    from app.ai import ollama

    seen = {}

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        seen["json"] = json
        return httpx.Response(200, json={"response": "{}"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(ollama.httpx, "post", fake_post)
    ollama.OllamaClient("http://x", "m").generate_json("p")
    assert seen["json"] == ollama_payload("m", "p")


# ---------------------------------------------------------------- sev-v3 (structured outputs)

from app.ai.evidence_gate.sev import SelectiveEvidenceVerifier, LlmCall  # noqa: E402
from app.ai.evidence_gate.sev.prompt import STRUCTURED_VERSIONS, output_schema  # noqa: E402


def test_v3_schema_restricts_decision_and_ids():
    s = output_schema("sev-v3", ["E1", "E2"])
    assert s["properties"]["decision"]["enum"] == ["SUFFICIENT", "UNCERTAIN", "INSUFFICIENT"]
    assert "NEGATIVE_ANSWER" not in s["properties"]["decision"]["enum"]
    assert "NEGATIVE_ANSWER" in s["properties"]["reason_codes"]["items"]["enum"]
    assert s["properties"]["evidence"]["items"]["properties"]["evidence_id"]["enum"] == ["E1", "E2"]
    assert "reason" not in s["properties"]
    assert output_schema("sev-v2", ["E1"]) is None and STRUCTURED_VERSIONS == {"sev-v3"}


def test_v3_prompt_rules_and_schema_in_cache_identity():
    req = SevRequest("q", "질문", (EvidenceCandidate("c1", "근거 문장", "d1"),))
    b3, b2 = build_prompt(req, "sev-v3"), build_prompt(req, "sev-v2")
    assert b3.output_schema is not None and b2.output_schema is None
    assert "output_schema_sha256" in b3.input_payload and b3.input_sha256 != b2.input_sha256
    for marker in ("NEGATIVE_ANSWER는 reason_codes에만", "PERSONAL_DATA_REQUIRED는", "CONDITIONAL", "POLICY_CONFLICT"):
        assert marker in b3.text


class _SchemaClient:
    model = "fake"

    def __init__(self, body):
        self.body, self.seen = body, None

    def options(self):
        return {}

    def generate(self, prompt, schema=None):
        self.seen = schema
        return LlmCall(json.dumps(self.body, ensure_ascii=False), 1.0, 10, 5)


def test_v3_verifier_sends_schema_and_accepts_output_without_reason():
    ev = (EvidenceCandidate("c1", "쿠폰은 앱 주문에 한해 적용됩니다.", "d1"),)
    body = {"reason_codes": ["NEGATIVE_ANSWER"], "evidence": [{"evidence_id": "E1", "quote": "앱 주문에 한해 적용"}],
            "missing_information": [], "applicable_conditions": [], "decision": "SUFFICIENT", "answer_mode": "DIRECT"}
    c = _SchemaClient(body)
    r = SelectiveEvidenceVerifier(c, prompt_version="sev-v3").verify(SevRequest("q", "전화 주문도 쿠폰 되나요?", ev))
    assert c.seen is not None and r.decision is SevDecision.SUFFICIENT and r.status is SevStatus.OK


def test_v3_quote_check_not_relaxed():
    ev = (EvidenceCandidate("c1", "쿠폰은 앱 주문에 한해 적용됩니다.", "d1"),)
    body = {"reason_codes": [], "evidence": [{"evidence_id": "E1", "quote": "전화 주문도 가능"}],
            "missing_information": [], "applicable_conditions": [], "decision": "SUFFICIENT", "answer_mode": "DIRECT"}
    r = SelectiveEvidenceVerifier(_SchemaClient(body), prompt_version="sev-v3").verify(SevRequest("q", "질문", ev))
    assert r.decision is SevDecision.UNCERTAIN and r.status is SevStatus.DOWNGRADED


def test_v3_negative_answer_as_decision_is_not_converted():
    ev = (EvidenceCandidate("c1", "판매하지 않습니다.", "d1"),)
    body = {"reason_codes": [], "evidence": [], "missing_information": [], "applicable_conditions": [],
            "decision": "NEGATIVE_ANSWER", "answer_mode": "DIRECT"}
    r = SelectiveEvidenceVerifier(_SchemaClient(body), prompt_version="sev-v3").verify(SevRequest("q", "질문", ev))
    assert r.decision is SevDecision.UNCERTAIN and r.status is SevStatus.INVALID_RESPONSE


def test_schema_payload_uses_format_schema():
    s = output_schema("sev-v3", ["E1"])
    assert ollama_payload("m", "p", s)["format"] == s and ollama_payload("m", "p")["format"] == "json"
