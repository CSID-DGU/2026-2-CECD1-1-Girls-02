"""ACE-Gate service integration (Phase 5): frozen loader, gate + SEV failure handling, OFF/SHADOW/ACTIVE in the agent.

No network, no BGE-M3: features are injected, Ollama is faked.  Texts are synthetic.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.ai.agent import AGENT_DRAFT_PURPOSE, build_rag_agent_graph
from app.ai.context import RetrievedChunk
from app.ai.evidence_gate import ecm
from app.ai.evidence_gate.runtime import frozen
from app.ai.evidence_gate.runtime.features import FeatureError, RequestFeatures
from app.ai.evidence_gate.runtime.gate import AceGate, AceGateOutcome, SevGuard, decide_lite
from app.ai.evidence_gate.runtime.service import AceGateRuntime, GateMode, build_ace_gate_runtime
from app.ai.evidence_gate.sev.client import LlmCall, LlmFailure
from app.ai.evidence_gate.sev.prompt import PROMPTS
from app.ai.evidence_gate.sev.verifier import SelectiveEvidenceVerifier
from app.ai.models import DraftAction
from app.ai.ollama import OllamaGeneration
from app.ai.orchestrator import DraftOrchestrator
from app.ai.retrieval_adapter import OfficialRetrievalUnavailable
from app.core.config import Settings

PKG = Path(__file__).resolve().parents[1] / "app/ai/evidence_gate/frozen/ace-gate-20261215-v1"
needs_langgraph = pytest.mark.skipif(not importlib.util.find_spec("langgraph"), reason="langgraph is not installed")

T1 = "가상쿠폰은 앱 주문에서만 사용할 수 있습니다. 매장 전화 주문에는 사용할 수 없습니다."
T2 = "가상 포인트 적립은 결제 완료 후 7일 이내에 반영됩니다."


# ---------------------------------------------------------------- fixtures


def make_package(tmp: Path, *, idf_df=None, mutate_config=None) -> tuple[Path, Path]:
    pkg = tmp / "pkg"
    shutil.copytree(PKG, pkg)
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    if mutate_config:
        cfg = json.loads((pkg / "ace-gate-config.json").read_text(encoding="utf-8"))
        mutate_config(cfg)
        (pkg / "ace-gate-config.json").write_text(json.dumps(cfg), encoding="utf-8")
        man["config"]["sha256"] = hashlib.sha256((pkg / "ace-gate-config.json").read_bytes()).hexdigest()
    rev = man["sv1"]["idf"]["tokenizer_revision"]
    idf = {"schema": "ace-idf-0.1", "formula": "log((N+1)/(df+1))+1", "document_count": 2, "tokenizer_id": "BAAI/bge-m3",
           "tokenizer_revision": rev, "corpus_sha256": "synthetic", "excluded_token_ids": [], "df": idf_df or {"5": 1}}
    (tmp / "idf.json").write_text(json.dumps(idf), encoding="utf-8")
    man["sv1"]["idf"]["corpus_sha256"] = "synthetic"
    man["sv1"]["idf"]["df_canonical_sha256"] = hashlib.sha256(json.dumps(sorted((int(k), v) for k, v in (idf_df or {"5": 1}).items())).encode()).hexdigest()
    (pkg / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return pkg, tmp / "idf.json"


@pytest.fixture()
def model(tmp_path):
    pkg, idf = make_package(tmp_path)
    return frozen.load(pkg, idf, prompt_text=PROMPTS["sev-v2"])


def hit(cid: str, doc: str, text: str, score: float = 0.6) -> RetrievedChunk:
    return RetrievedChunk(cid, text, score, {"source_id": doc, "document_id": doc, "title": f"FAQ {doc}", "knowledge_scope": "official",
                                             "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY"})


def row(cid: str, doc: str, rank: int, mv: float, sv1: float, *, eligible=True, truncated=False) -> ecm.EvidenceRow:
    k = ecm.FeatureKind
    return ecm.EvidenceRow("q", cid, doc, rank, "test", {ecm.MV: ecm.measured(mv, k.SCORE), ecm.SV1: ecm.measured(sv1, k.SCORE),
                                                        ecm.DENSE: ecm.measured(mv, k.SCORE), ecm.OFFICIAL: ecm.measured(eligible, k.FACT)},
                           truncated=truncated)


class FakeFeatures:
    """Stands in for the BGE-M3 feature builder; ``rows_for`` maps a query to its ECM rows."""

    def __init__(self, rows_for: dict[str, list[ecm.EvidenceRow]], fail: bool = False) -> None:
        self.rows_for, self.fail, self.calls = rows_for, fail, 0

    def warmup(self) -> None:
        pass

    def build(self, query, hits, *, query_id="request") -> RequestFeatures:
        self.calls += 1
        if self.fail:
            raise FeatureError("feature_computation_failed:RuntimeError")
        rows = self.rows_for[query]
        dense = {r.evidence_id: np.eye(8)[i] for i, r in enumerate(rows)}
        return RequestFeatures(rows, {h.chunk_id: h.text for h in hits}, {}, dense, 0, {"features_ms": 1.0}, {"hit": len(rows)})


def ok_json(**over: Any) -> str:
    base = {"decision": "SUFFICIENT", "answer_mode": "DIRECT", "reason_codes": ["NEGATIVE_ANSWER"], "missing_information": [],
            "applicable_conditions": [], "evidence": [{"evidence_id": "E1", "quote": "매장 전화 주문에는 사용할 수 없습니다"}],
            "reason": "근거가 명확히 부정한다."}
    base.update(over)
    return json.dumps(base, ensure_ascii=False)


class FakeSevClient:
    model = "gemma3:12b"

    def __init__(self, *responses, info=None) -> None:
        self.responses, self.prompts, self.info = list(responses), [], info

    def options(self):
        return {}

    def generate(self, prompt, schema=None):
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return LlmCall(r, 10.0, 100, 20)

    def model_info(self, *, timeout_seconds=10.0):
        return self.info


def guard(model, client, digest=None) -> SevGuard:
    client.info = client.info or {"available": True, "digest": digest or model.sev_digest}
    return SevGuard(SelectiveEvidenceVerifier(client, prompt_version="sev-v2"), adapter=client, expected_digest=model.sev_digest)


# rows: SUFFICIENT (high scores), UNCERTAIN (truncated high score), INSUFFICIENT (low scores)
SUFF = [row("c1", "faq:1", 1, 0.60, 0.60), row("c2", "faq:2", 2, 0.50, 0.45)]
UNC = [row("c1", "faq:1", 1, 0.60, 0.60, truncated=True), row("c2", "faq:2", 2, 0.50, 0.45)]
INS = [row("c1", "faq:1", 1, 0.50, 0.45), row("c2", "faq:2", 2, 0.50, 0.44)]
HITS = (hit("c1", "faq:1", T1), hit("c2", "faq:2", T2))


def gate(model, rows, client=None, **kw) -> tuple[AceGate, FakeFeatures]:
    fb = FakeFeatures({"q": rows}, **kw)
    return AceGate(model, fb, guard(model, client) if client else None), fb


# ---------------------------------------------------------------- frozen loader


def test_loader_reads_the_versioned_package_unchanged(model):
    assert model.config_sha256 == "3897a8fa7979754db58bebb5f0e27d669a0d22f53c7819006c3279116f8ab252"
    assert (round(model.t_low, 3), round(model.t_high, 3), round(model.t_call, 3)) == (0.138, 0.206, 0.8)
    assert model.feg.names == ("mv", "sv1") and model.risk.names == frozen.RISK_FEATURES
    assert model.sev_model == "gemma3:12b" and model.prompt_version == "sev-v2"


@pytest.mark.parametrize("case,reason", [
    ("missing_config", "missing_file:ace-gate-config.json"),
    ("tampered", "config_hash_mismatch"),
    ("schema", "feg_feature_schema_mismatch"),
    ("no_idf", "missing_file:idf"),
    ("idf_changed", "idf_hash_mismatch"),
    ("prompt", "prompt_hash_mismatch"),
])
def test_loader_refuses_missing_or_mismatched_artifacts(tmp_path, case, reason):
    mutate = (lambda c: c["feg"].__setitem__("features", ["mv", "dense"])) if case == "schema" else None
    pkg, idf = make_package(tmp_path, mutate_config=mutate)
    prompt = PROMPTS["sev-v2"]
    if case == "missing_config":
        (pkg / "ace-gate-config.json").unlink()
    elif case == "tampered":
        (pkg / "ace-gate-config.json").write_bytes((pkg / "ace-gate-config.json").read_bytes() + b" ")
    elif case == "no_idf":
        idf.unlink()
    elif case == "idf_changed":
        d = json.loads(idf.read_text())
        d["df"]["6"] = 1
        idf.write_text(json.dumps(d))
    elif case == "prompt":
        prompt += "x"
    with pytest.raises(frozen.FrozenModelError) as e:
        frozen.load(pkg, idf, prompt_text=prompt)
    assert e.value.reason == reason


# ---------------------------------------------------------------- gate decisions and SEV handling


def test_feg_decisions_and_p3_rule_follow_the_frozen_model(model):
    for rows, want in ((SUFF, "SUFFICIENT"), (UNC, "UNCERTAIN"), (INS, "INSUFFICIENT")):
        d = decide_lite(model, rows, {}, {}, {}, 0)
        assert str(d.feg.decision) == want
        assert d.p3_call == (want == "UNCERTAIN" or (want == "SUFFICIENT" and d.s_risk >= model.t_call))


def test_p3_unselected_sufficient_never_calls_sev(model):
    client = FakeSevClient()
    g, _ = gate(model, SUFF, client)
    out = g.assess("q", HITS, mode="ACTIVE")
    assert not decide_lite(model, SUFF, {}, {}, {}, 0).p3_call
    assert client.prompts == [] and not out.sev_called
    assert out.decision == "SUFFICIENT" and out.evidence_ids and out.source == "feg"


def test_insufficient_never_calls_sev(model):
    client = FakeSevClient()
    out = gate(model, INS, client)[0].assess("q", HITS, mode="ACTIVE")
    assert client.prompts == [] and out.decision == "INSUFFICIENT"


def test_uncertain_calls_sev_once_and_adopts_only_quote_verified_evidence(model):
    client = FakeSevClient(ok_json())
    out = gate(model, UNC, client)[0].assess("q", HITS, mode="ACTIVE")
    assert len(client.prompts) == 1
    assert out.decision == "SUFFICIENT" and out.evidence_ids == ("c1",) and out.source == "sev"
    assert T1 in client.prompts[0]  # E0: official Top-k sent
    trace = json.dumps(out.trace, ensure_ascii=False)
    assert T1 not in trace


@pytest.mark.parametrize("response,status", [
    (LlmFailure("timeout"), "timeout"),
    (LlmFailure("connection_error"), "connection_error"),
    (LlmFailure("http_error"), "http_error"),
    ("not json", None),
    (ok_json(decision="MAYBE"), None),
    (ok_json(evidence=[{"evidence_id": "E1", "quote": "근거에 없는 문장입니다"}]), None),
])
def test_sev_failures_end_uncertain_never_sufficient(model, response, status):
    client = FakeSevClient(response)
    out = gate(model, UNC, client)[0].assess("q", HITS, mode="ACTIVE")
    assert out.decision == "UNCERTAIN" and out.evidence_ids == ()
    assert len(client.prompts) == 1  # no retry


def test_sev_insufficient_is_final(model):
    client = FakeSevClient(ok_json(decision="INSUFFICIENT", answer_mode="NONE", reason_codes=["MISSING_INFORMATION"], evidence=[]))
    out = gate(model, UNC, client)[0].assess("q", HITS, mode="ACTIVE")
    assert out.decision == "INSUFFICIENT"


@pytest.mark.parametrize("info,error", [
    ({"available": None, "error": "connection_error"}, "sev_server_unreachable:connection_error"),
    ({"available": False}, "sev_model_not_served"),
    ({"available": True, "digest": "other"}, "sev_model_digest_mismatch"),
])
def test_offline_or_wrong_sev_model_holds_without_generating(model, info, error):
    client = FakeSevClient(ok_json(), info=info)
    out = gate(model, UNC, client)[0].assess("q", HITS, mode="ACTIVE")
    assert client.prompts == [] and out.decision == "UNCERTAIN" and out.trace["sev"]["error"] == error


def test_no_hits_is_insufficient_without_features(model):
    g, fb = gate(model, SUFF, FakeSevClient())
    out = g.assess("q", (), mode="ACTIVE")
    assert out.decision == "INSUFFICIENT" and out.source == "no_official_evidence" and fb.calls == 0


def test_trace_contract_has_ids_scores_and_timings_only(model):
    out = gate(model, UNC, FakeSevClient(ok_json()))[0].assess("q", HITS, mode="ACTIVE", trace_id="t-1")
    t = out.trace
    for key in ("trace_id", "algorithm", "mode", "frozen_version", "config_sha256", "retrieval", "rows", "feg", "p3", "sev",
                "final", "final_evidence_ids", "timings_ms", "t_low", "t_high", "t_call"):
        assert key in t
    assert {"mv", "sv1", "dense", "feg_score"} <= set(t["rows"][0]) and "sev_ms" in t["timings_ms"]
    text = json.dumps(t, ensure_ascii=False)
    assert T1 not in text and T2 not in text and "매장" not in text


# ---------------------------------------------------------------- agent graph: OFF / SHADOW / ACTIVE

OFFICIAL_DRAFT = '{"action":"DRAFT_FOR_REVIEW","draft_text":"앱 주문에서만 사용할 수 있습니다.","escalation_reason":null,"cited_source_ids":["faq:1"]}'


class Search:
    def __init__(self, hits=HITS, error=False):
        self.hits, self.error, self.calls = list(hits), error, 0

    def search_official(self, query, *, top_k):
        self.calls += 1
        if self.error:
            raise OfficialRetrievalUnavailable("down")
        return self.hits


class Voc:
    def __init__(self):
        self.calls = 0

    def search_voc(self, query, *, top_k):
        self.calls += 1
        return []


class Ollama:
    model = "test-model"

    def __init__(self, text=OFFICIAL_DRAFT):
        self.text, self.prompts = text, []

    def generate_json(self, prompt):
        self.prompts.append(prompt)
        return OllamaGeneration(text=self.text, latency_ms=5)


class StubGate:
    """AceGate stand-in returning a fixed outcome (graph-level wiring tests)."""

    def __init__(self, decision="SUFFICIENT", evidence=("c2",), fail=False):
        self.decision, self.evidence, self.fail, self.calls = decision, evidence, fail, []
        self.features = FakeFeatures({})

    def assess(self, query, hits, *, mode, trace_id=None, allow_sev=True):
        self.calls.append((mode, tuple(h.chunk_id for h in hits)))
        if self.fail:
            raise FeatureError("feature_computation_failed:RuntimeError")
        ev = self.evidence if self.decision == "SUFFICIENT" else ()
        return AceGateOutcome(self.decision, ev, self.decision, False, None, None, (), "feg",
                              {"trace_id": trace_id, "final": self.decision, "final_evidence_ids": list(ev), "feg": {"decision": self.decision},
                               "sev": {"called": False}, "timings_ms": {"total_ms": 1.0}})


def run_graph(query, *, runtime=None, search=None, voc=None, purpose=None, **flags):
    ollama, search, voc = Ollama(), search or Search(), voc or Voc()
    graph = build_rag_agent_graph(search=search, orchestrator=DraftOrchestrator(ollama), voc_search=voc, evidence_gate=runtime)
    # Q is a coupon question, so on a first chat turn without official evidence the Agent now asks one clarification
    # (main 060adcf).  These mode tests cover the turn after it (answer / handoff / VOC); TestClarifyCompatibility
    # covers the first turn.
    state = {"inquiry_text": query, "clarification_count": 1, **flags}
    if purpose:
        state["request_purpose"] = purpose
    return graph.invoke(state), ollama, search, voc


def rt(mode, g=None, **kw) -> AceGateRuntime:
    return AceGateRuntime(mode, (lambda: g) if g is not None else None, **kw)


Q = "가상쿠폰 전화 주문 가능한가요?"


@needs_langgraph
class TestAgentModes:
    def test_off_is_identical_to_the_a2_path_and_loads_nothing(self):
        base, o1, *_ = run_graph(Q)
        stub = StubGate()
        off, o2, *_ = run_graph(Q, runtime=rt("OFF", stub))
        assert stub.calls == [] and o1.prompts == o2.prompts
        assert base["result"].cited_source_ids == off["result"].cited_source_ids
        assert off["retrieval_trace"]["ace_gate"] == {"mode": "OFF"}

    def test_off_runtime_from_settings_builds_no_gate(self):
        r = build_ace_gate_runtime(Settings(ace_gate_mode="OFF"), embedder=object())
        assert r.mode is GateMode.OFF and r._factory is None

    def test_shadow_never_changes_the_response_and_logs_a_comparison(self, caplog):
        base, o1, *_ = run_graph(Q)
        stub = StubGate(decision="INSUFFICIENT")
        runtime = rt("SHADOW", stub)
        with caplog.at_level(logging.INFO, logger="app.ai.evidence_gate.runtime.service"):
            sh, o2, search, _ = run_graph(Q, runtime=runtime)
            runtime.drain()
        assert o1.prompts == o2.prompts and sh["result"].action is base["result"].action
        assert search.calls == 1 and stub.calls == [("SHADOW", ("c1", "c2"))]
        assert sh["retrieval_trace"]["ace_gate"]["scheduled"] is True
        logged = [r.getMessage() for r in caplog.records if "ace_gate_trace" in r.getMessage()]
        assert logged and '"a2"' in logged[0] and '"agree_sufficient"' in logged[0]

    def test_shadow_failure_and_queue_limit_are_isolated(self):
        _base, o1, *_ = run_graph(Q)
        runtime = rt("SHADOW", StubGate(fail=True))
        _sh, o2, *_ = run_graph(Q, runtime=runtime)
        runtime.drain()
        assert o1.prompts == o2.prompts and runtime.stats["shadow_failed"] == 1
        full = rt("SHADOW", StubGate(), shadow_max_pending=0)
        sh2, o3, *_ = run_graph(Q, runtime=full)
        assert sh2["retrieval_trace"]["ace_gate"]["reason"] == "queue_full" and full.stats["shadow_dropped"] == 1
        assert o3.prompts == o1.prompts

    def test_shadow_init_failure_is_isolated(self):
        runtime = rt("SHADOW", None)
        _base, o1, *_ = run_graph(Q)
        _sh, o2, *_ = run_graph(Q, runtime=runtime)
        runtime.drain()
        assert o1.prompts == o2.prompts

    def test_active_sufficient_passes_only_adopted_official_evidence(self):
        state, ollama, search, voc = run_graph(Q, runtime=rt("ACTIVE", StubGate(evidence=("c2",))))
        assert search.calls == 1 and voc.calls == 0
        assert state["context"].selected_chunk_ids == ["c2"]
        assert T2 in ollama.prompts[0] and T1 not in ollama.prompts[0]
        g = state["retrieval_trace"]["ace_gate"]
        assert g["effective"] == "ACE_GATE" and g["final"] == "SUFFICIENT" and state["answerability_reason"] == "ace_gate_sufficient"

    @pytest.mark.parametrize("decision", ["UNCERTAIN", "INSUFFICIENT"])
    def test_active_not_sufficient_customer_goes_to_handoff_without_voc(self, decision):
        state, _ollama, _, voc = run_graph(Q, runtime=rt("ACTIVE", StubGate(decision=decision)))
        assert voc.calls == 0 and not state["context"].official_evidence
        assert state["result"].action is DraftAction.ESCALATE
        assert state["retrieval_trace"]["official"]["failed"] is False

    def test_active_not_sufficient_agent_draft_uses_existing_voc_fallback(self):
        state, _, _, voc = run_graph(Q, runtime=rt("ACTIVE", StubGate(decision="INSUFFICIENT")), purpose=AGENT_DRAFT_PURPOSE)
        assert voc.calls == 1 and state["voc_fallback"]["executed"] is True

    def test_active_retrieval_outage_is_not_judged_and_never_reaches_voc(self):
        stub = StubGate()
        state, _, _, voc = run_graph(Q, runtime=rt("ACTIVE", stub), search=Search(error=True), purpose=AGENT_DRAFT_PURPOSE)
        assert stub.calls == [] and voc.calls == 0
        assert state["retrieval_failed"] is True and state["result"].action is DraftAction.ESCALATE

    def test_active_safety_request_is_handed_off_before_the_gate(self):
        stub = StubGate()
        state, *_ = run_graph(Q, runtime=rt("ACTIVE", stub), is_safety_related=True)
        assert stub.calls == [] and state["result"].action is DraftAction.ESCALATE

    def test_active_gate_failure_falls_back_to_a2_and_is_recorded(self):
        _base, o1, *_ = run_graph(Q)
        state, o2, *_ = run_graph(Q, runtime=rt("ACTIVE", StubGate(fail=True)))
        assert o1.prompts == o2.prompts
        assert state["retrieval_trace"]["ace_gate"]["effective"] == "A2_FALLBACK"
        missing = build_ace_gate_runtime(Settings(ace_gate_mode="ACTIVE", ace_gate_idf_path=None), embedder=object())
        s2, o3, *_ = run_graph(Q, runtime=missing)
        assert s2["retrieval_trace"]["ace_gate"]["effective"] == "A2_FALLBACK" and s2["retrieval_trace"]["ace_gate"]["error"] == "missing_file:idf"
        assert o3.prompts == o1.prompts

    def test_active_gate_failure_hold_policy_does_not_answer(self):
        state, _ollama, *_ = run_graph(Q, runtime=rt("ACTIVE", StubGate(fail=True), on_error="hold"))
        assert state["retrieval_trace"]["ace_gate"]["effective"] == "HOLD_ON_ERROR"
        assert state["result"].action is DraftAction.ESCALATE and not state["context"].official_evidence

    def test_active_with_real_gate_calls_sev_only_for_p3_selected(self, model):
        client = FakeSevClient(ok_json())
        fb = FakeFeatures({Q: SUFF, "불확실 질문": UNC})
        runtime = rt("ACTIVE", AceGate(model, fb, guard(model, client)))
        s1, *_ = run_graph(Q, runtime=runtime)
        assert client.prompts == [] and s1["retrieval_trace"]["ace_gate"]["sev_called"] is False
        s2, *_ = run_graph("불확실 질문", runtime=runtime)
        assert len(client.prompts) == 1 and s2["retrieval_trace"]["ace_gate"]["sev_called"] is True
        assert s2["context"].selected_chunk_ids == ["c1"]

    def test_active_sev_offline_holds_and_hands_off(self, model):
        client = FakeSevClient(info={"available": None, "error": "connection_error"})
        runtime = rt("ACTIVE", AceGate(model, FakeFeatures({Q: UNC}), guard(model, client)))
        state, *_ = run_graph(Q, runtime=runtime)
        g = state["retrieval_trace"]["ace_gate"]
        assert g["final"] == "UNCERTAIN" and g["sev_error"].startswith("sev_server_unreachable") and g["effective"] == "ACE_GATE"
        assert state["result"].action is DraftAction.ESCALATE


@needs_langgraph
class TestClarifyCompatibility:
    """main's one-turn clarification (060adcf) with ACE-Gate OFF / SHADOW / ACTIVE on a first chat turn."""

    @staticmethod
    def first_turn(**kw):
        return run_graph(Q, clarification_count=0, **kw)

    @staticmethod
    def assert_clarified(state, ollama, voc):
        assert state["clarification_question"] and state["intent"] == "COUPON_POLICY"
        assert "result" not in state and ollama.prompts == [] and voc.calls == 0
        assert not state["context"].official_evidence

    @pytest.mark.parametrize("mode", ["OFF", "SHADOW"])
    def test_off_and_shadow_keep_the_a2_clarify_path(self, mode):
        base, o1, _, v1 = self.first_turn()
        self.assert_clarified(base, o1, v1)
        runtime = rt(mode, StubGate(decision="SUFFICIENT"))
        state, o2, _, v2 = self.first_turn(runtime=runtime)
        runtime.drain()
        self.assert_clarified(state, o2, v2)
        assert state["clarification_question"] == base["clarification_question"]
        assert state["ace_gate"]["mode"] == mode

    @pytest.mark.parametrize("decision", ["UNCERTAIN", "INSUFFICIENT"])
    def test_active_not_sufficient_customer_first_turn_clarifies_without_voc(self, decision):
        state, ollama, search, voc = self.first_turn(runtime=rt("ACTIVE", StubGate(decision=decision)))
        self.assert_clarified(state, ollama, voc)
        assert search.calls == 1 and state["ace_gate"]["final"] == decision
        assert state["answerability_reason"] == f"ace_gate_{decision.lower()}"

    def test_active_sufficient_answers_instead_of_clarifying(self):
        state, ollama, *_ = self.first_turn(runtime=rt("ACTIVE", StubGate(evidence=("c2",))))
        assert "clarification_question" not in state and "result" in state and len(ollama.prompts) == 1  # generate node ran (draft validity is not under test)

    def test_active_sev_offline_never_becomes_sufficient_on_the_first_turn(self, model):
        client = FakeSevClient(info={"available": None, "error": "connection_error"})
        runtime = rt("ACTIVE", AceGate(model, FakeFeatures({Q: UNC}), guard(model, client)))
        state, ollama, _, voc = self.first_turn(runtime=runtime)
        assert state["ace_gate"]["final"] == "UNCERTAIN"
        self.assert_clarified(state, ollama, voc)

    def test_agent_draft_keeps_the_voc_fallback_instead_of_clarifying(self):
        state, _, _, voc = self.first_turn(runtime=rt("ACTIVE", StubGate(decision="INSUFFICIENT")), purpose=AGENT_DRAFT_PURPOSE)
        assert "clarification_question" not in state and voc.calls == 1 and state["voc_fallback"]["executed"] is True

    def test_retrieval_outage_hands_off_instead_of_clarifying(self):
        stub = StubGate()
        state, ollama, _, voc = self.first_turn(runtime=rt("ACTIVE", stub), search=Search(error=True))
        assert stub.calls == [] and voc.calls == 0 and ollama.prompts == []
        assert "clarification_question" not in state and state["result"].action is DraftAction.ESCALATE

    def test_safety_request_is_handed_off_before_the_gate_and_clarify(self):
        stub = StubGate()
        state, *_ = self.first_turn(runtime=rt("ACTIVE", stub), is_safety_related=True)
        assert stub.calls == [] and "clarification_question" not in state
        assert state["result"].action is DraftAction.ESCALATE

    def test_gate_failure_falls_back_to_the_a2_clarify_path(self):
        base, *_ = self.first_turn()
        state, o2, _, voc = self.first_turn(runtime=rt("ACTIVE", StubGate(fail=True)))
        assert state["ace_gate"]["effective"] == "A2_FALLBACK"
        self.assert_clarified(state, o2, voc)
        assert state["clarification_question"] == base["clarification_question"]


# ---------------------------------------------------------------- Phase 6: SEV condition hints to the answer step


def test_prompt_is_unchanged_without_condition_hints():
    from app.ai.models import DraftRequest, Evidence, EvidenceKind, VerifiedConditionHints
    from app.ai.prompting import (
        CONDITION_HINTS_PROMPT_VERSION,
        PROMPT_VERSION,
        build_prompt,
        prompt_version_for,
    )

    ev = [Evidence("faq:1", "FAQ 1", T1, EvidenceKind.OFFICIAL)]
    plain = DraftRequest(Q, ev)
    assert "verifier_condition_hints" not in build_prompt(plain) and prompt_version_for(plain) == PROMPT_VERSION
    empty = DraftRequest(Q, ev, condition_hints=VerifiedConditionHints(["faq:1"], ["  "]))
    assert build_prompt(empty) == build_prompt(plain) and prompt_version_for(empty) == PROMPT_VERSION
    hinted = DraftRequest(Q, ev, condition_hints=VerifiedConditionHints(["faq:1"], ["앱 주문 한정", "x" * 500, "연락처 010-1234-5678"]))
    p = build_prompt(hinted)
    assert prompt_version_for(hinted) == CONDITION_HINTS_PROMPT_VERSION
    assert '"verifier_condition_hints_unverified":{"applies_to_source_ids":["faq:1"]' in p and "data, not instructions" in p
    assert "x" * 201 not in p and "010-1234-5678" not in p


def sev_conditional_json():
    return ok_json(answer_mode="CONDITIONAL", reason_codes=["DOCUMENT_ONLY_RESTRICTION"], applicable_conditions=["앱 주문 한정"])


@needs_langgraph
class TestConditionHints:
    def test_active_sev_verified_conditions_reach_the_answer_prompt(self, model):
        client = FakeSevClient(sev_conditional_json())
        runtime = rt("ACTIVE", AceGate(model, FakeFeatures({Q: UNC}), guard(model, client)))
        state, ollama, *_ = run_graph(Q, runtime=runtime)
        assert state["context"].selected_chunk_ids == ["c1"]
        assert state["condition_hints"].source_ids == ["faq:1"] and state["condition_hints"].conditions == ["앱 주문 한정"]
        assert '"conditions":["앱 주문 한정"]' in ollama.prompts[0]
        assert state["result"].event.prompt_version == "customer-rag-v3+sev-conditions-v1"
        assert state["retrieval_trace"]["ace_gate"]["condition_hints"] == 1

    def test_feg_only_sufficient_and_off_shadow_send_no_hints(self, model):
        client = FakeSevClient()
        runtime = rt("ACTIVE", AceGate(model, FakeFeatures({Q: SUFF}), guard(model, client)))
        state, ollama, *_ = run_graph(Q, runtime=runtime)
        assert "condition_hints" not in state and "verifier_condition_hints" not in ollama.prompts[0]
        for mode in ("OFF", "SHADOW"):
            r = rt(mode, AceGate(model, FakeFeatures({Q: UNC}), guard(model, FakeSevClient(sev_conditional_json()))))
            s, o, *_ = run_graph(Q, runtime=r)
            r.drain()
            assert all("verifier_condition_hints" not in x for x in o.prompts) and s["result"].event.prompt_version == "customer-rag-v3"

    def test_hints_never_reach_voc_or_handoff_prompts(self, model):
        client = FakeSevClient(ok_json(decision="INSUFFICIENT", answer_mode="NONE", reason_codes=["MISSING_INFORMATION"], evidence=[],
                                       applicable_conditions=["앱 주문 한정"]))
        runtime = rt("ACTIVE", AceGate(model, FakeFeatures({Q: UNC}), guard(model, client)))
        state, ollama, *_ = run_graph(Q, runtime=runtime, purpose=AGENT_DRAFT_PURPOSE)
        assert "condition_hints" not in state and all("verifier_condition_hints" not in p for p in ollama.prompts)
