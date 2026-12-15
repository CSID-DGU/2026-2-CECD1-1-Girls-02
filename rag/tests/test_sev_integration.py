"""Phase 3-C evaluation helpers (synthetic data, injected fake LLM; no server, no Dev files)."""
from __future__ import annotations

import json
import random

from rag.evaluation.ace import sev_benchmark as sb
from rag.evaluation.ace import sev_integration as si


def test_estimate_and_two_hour_flag():
    e = si.estimate(12.0, {"a": 100, "b": 50})
    assert e["total_minutes"] == 30.0 and e["within_2h"]
    assert not si.estimate(60.0, {"a": 200})["within_2h"]


def _row(status="OK", decision="SUFFICIENT", quotes=True):
    return {"result": {"latency_ms": 1000.0, "prompt_tokens": 100, "completion_tokens": 10, "prompt_eval_ms": 200.0,
                       "eval_ms": 700.0, "total_ms": 950.0, "load_ms": 5.0, "status": status, "decision": decision,
                       "model_decision": decision, "done_reason": "stop",
                       "validation": {"json_parsed": True, "required_fields_present": True, "enums_valid": True, "quotes_verified": quotes}}}


def test_timing_summary_counts_validity():
    t = si.timing_summary([_row(), _row(decision="INSUFFICIENT", quotes=None), _row(status="DOWNGRADED", quotes=False)])
    assert t["n"] == 3 and t["json_valid"] == 3
    assert t["model_sufficient"] == 2 and t["grounding_valid"] == 1
    assert t["wall_latency_ms"]["mean"] == 1000.0 and t["prompt_eval_ms"]["sum"] == 600.0


def test_budget_priority_ignores_uncertain_and_uses_runtime_signals_only():
    f = {"margin_high": 0.02, "top": 0.8}
    rng = random.Random(0)
    assert si._priority("P2", "SUFFICIENT", f, 0.1, 0.9, rng) == -0.02
    assert si._priority("P2", "INSUFFICIENT", f, 0.1, 0.9, rng) is None
    assert si._priority("P3", "SUFFICIENT", f, 0.3, 0.9, rng) == 0.3
    assert si._priority("P4", "INSUFFICIENT", f, 0.3, 0.9, rng) == 0.9


class Scripted:
    model = "fake"

    def options(self):
        return {"endpoint": "/api/generate"}

    def generate(self, prompt):
        from app.ai.evidence_gate.sev import LlmCall

        body = {"decision": "SUFFICIENT", "answer_mode": "DIRECT", "reason_codes": [], "missing_information": [],
                "applicable_conditions": [], "evidence": [{"evidence_id": "E1", "quote": "환불 가능합니다"}], "reason": "r"}
        return LlmCall(json.dumps(body, ensure_ascii=False), 5.0, 10, 5)


def test_run_with_injected_requests_and_mode_specific_cache(tmp_path):
    sev, _ = sb._backend()
    ev = (sev.EvidenceCandidate("c1", "주문 후 30분 이내 환불 가능합니다.", "faq:1"),)
    reqs = [sev.SevRequest("q1", "환불 되나요?", ev, evidence_mode="E1")]
    cache = tmp_path / "cache.jsonl"
    r1 = sb.run(None, tmp_path, "dev", "sev-v2", cache_data=None, labels=None, types=None, limit=None, sev_cache=cache,
                max_consecutive_failures=2, client=Scripted(), tag="-E1-paired", requests=reqs)
    assert r1["called"] == 1
    reqs2 = [sev.SevRequest("q1", "환불 되나요?", ev, evidence_mode="E2")]
    r2 = sb.run(None, tmp_path, "dev", "sev-v2", cache_data=None, labels=None, types=None, limit=None, sev_cache=cache,
                max_consecutive_failures=2, client=Scripted(), tag="-E2-paired", requests=reqs2)
    assert r2["called"] == 1 and r2["cached"] == 0  # different composition -> no cache sharing
    out = [json.loads(x) for x in (tmp_path / "results-dev-sev-v2-E1-paired.jsonl").read_text().splitlines()]
    assert out[0]["result"]["decision"] == "SUFFICIENT"


def test_bootstrap_identical_arms_zero_and_groups():
    items = [{"id": f"q{k}", "relevant": ["d1"] if k % 2 else [], "hits": [{"document_id": "d1", "chunk_id": "c"}]} for k in range(10)]
    runs = [{f"q{k}": ("clean" if k % 2 else "correct_rejection") for k in range(10)}]
    groups = {f"q{k}": [f"q{k}"] for k in range(10)}
    b = si.bootstrap(items, groups, runs, runs, B=50)
    assert all(v["diff"] == 0 and v["ci95"] == [0, 0] for v in b.values())
    better = [{**runs[0], "q1": "false_rejection"}]
    b2 = si.bootstrap(items, groups, better, runs, B=50)
    assert b2["adoption"]["diff"] > 0 and b2["frr"]["diff"] < 0
