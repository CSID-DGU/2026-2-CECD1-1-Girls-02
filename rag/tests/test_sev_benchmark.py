"""SEV benchmark plumbing with fictional data and a scripted client (no network, no real KB)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag.evaluation.ace import sev_benchmark as sb
from rag.evaluation.ace import sev_metrics as sm

sev, _ = sb._backend()

META = {"knowledge_scope": "official", "is_active": True, "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY",
        "source_id": "faq:1", "title": "FAQ"}


def _hit(cid: str, doc: str, text: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"chunk_id": cid, "document_id": doc, "text": text, "score": 0.1,
            "metadata": {**META, "source_id": doc} if meta is None else meta}


def _cache(tmp: Path) -> Path:
    items = [
        {"id": "q-ans", "query": "가상 쿠폰 쓸 수 있나요?", "relevant": ["faq:1"],
         "hits": [_hit("c1", "faq:1", "가상 쿠폰은 앱에서 사용 가능합니다."), _hit("c2", "faq:2", "가상 배달 안내."),
                  _hit("c3", "voc:1", "고객 VOC 원문", {"knowledge_scope": "voc"})]},
        {"id": "q-una", "query": "가상 매장 주차 되나요?", "relevant": [], "hits": [_hit("c4", "faq:3", "가상 포장 할인 안내.")]},
    ]
    p = tmp / "dev-cache.jsonl"
    p.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items), encoding="utf-8")
    return p


class Scripted:
    model = "fake"

    def __init__(self, by_query: dict[str, Any]) -> None:
        self.by_query = by_query
        self.calls = 0

    def options(self) -> dict[str, Any]:
        return {"temperature": 0}

    def generate(self, prompt: str) -> Any:
        self.calls += 1
        question = prompt.rsplit("<question>", 1)[1].split("</question>", 1)[0]
        for q, resp in self.by_query.items():
            if q in question:
                if isinstance(resp, Exception):
                    raise resp
                return sev.LlmCall(resp, 1000.0, 300, 40)
        raise AssertionError("unexpected prompt")


def _ok(quote: str) -> str:
    return json.dumps({"decision": "SUFFICIENT", "answer_mode": "DIRECT", "reason_codes": ["ANSWER_PRESENT"], "missing_information": [],
                       "applicable_conditions": [], "evidence": [{"evidence_id": "E1", "quote": quote}], "reason": "r"}, ensure_ascii=False)


NO = json.dumps({"decision": "INSUFFICIENT", "answer_mode": "NONE", "reason_codes": ["MISSING_INFORMATION"], "missing_information": ["주차"],
                 "applicable_conditions": [], "evidence": [], "reason": "r"}, ensure_ascii=False)


def test_a3_prompt_is_the_experiment_r3_prompt() -> None:
    from app.ai.evidence_gate.sev.prompt import A3_PROMPT

    from rag.evaluation.experiment_r3 import LLM_PROMPT
    assert A3_PROMPT == LLM_PROMPT


def test_dev_requests_apply_official_policy(tmp_path: Path) -> None:
    reqs, doc_of = sb.dev_requests(_cache(tmp_path))
    assert [e.evidence_id for e in reqs[0].evidence] == ["c1", "c2"]  # VOC chunk never reaches SEV
    assert doc_of["q-ans"]["c1"] == "faq:1"


def test_run_caches_and_evaluates(tmp_path: Path) -> None:
    cache_data = _cache(tmp_path)
    client = Scripted({"쿠폰": _ok("가상 쿠폰은 앱에서 사용 가능합니다"), "주차": NO})
    kw = dict(cache_data=cache_data, labels=None, types=None, limit=None, sev_cache=tmp_path / "sev.jsonl", max_consecutive_failures=3)
    rep = sb.run(None, tmp_path / "run", "dev", "sev-v1", client=client, **kw)
    assert (rep["called"], rep["cached"]) == (2, 0)
    rep2 = sb.run(None, tmp_path / "run2", "dev", "sev-v1", client=client, **kw)
    assert (rep2["called"], rep2["cached"], client.calls) == (0, 2, 2)
    res = {r["query_id"]: r["result"] for r in sb._read_jsonl(tmp_path / "run" / "results-dev-sev-v1.jsonl")}
    items = sb._read_jsonl(cache_data)
    m = sm.dev_metrics(items, res, sb.dev_requests(cache_data)[1])
    assert m["adoption"]["numerator"] == 1 and m["far"]["numerator"] == 0
    assert m["response_quality"]["json_valid_rate"]["value"] == 1.0
    assert m["response_quality"]["quote_verified_rate (responses with quotes)"]["value"] == 1.0


def test_run_stops_on_consecutive_transport_failures(tmp_path: Path) -> None:
    client = Scripted({"쿠폰": sev.LlmFailure("timeout"), "주차": sev.LlmFailure("timeout")})
    rep = sb.run(None, tmp_path / "run", "dev", "sev-v1", cache_data=_cache(tmp_path), labels=None, types=None, limit=None,
                 sev_cache=tmp_path / "sev.jsonl", max_consecutive_failures=2, client=client)
    assert rep["stopped"] and rep["transport_errors"] == 2
    assert not (tmp_path / "run" / "results-dev-sev-v1.jsonl").read_text(encoding="utf-8").strip()


def test_counterfactual_metrics_groups() -> None:
    rows = [{"cf_id": "a", "query_id": "q1", "variant_type": "condition_change", "expected_sufficient": False},
            {"cf_id": "b", "query_id": "q2", "variant_type": "condition_change", "expected_sufficient": False}]
    res = {"a": {"decision": "SUFFICIENT", "answer_mode": "CONDITIONAL", "reason_codes": ["DOCUMENT_ONLY_RESTRICTION"], "status": "OK",
                 "applicable_conditions": ["x"], "validation": None},
           "b": {"decision": "INSUFFICIENT", "answer_mode": "NONE", "reason_codes": [], "status": "OK", "validation": None}}
    m = sm.counterfactual_metrics(rows, res, {"group": {"q1": "C", "q2": "A"}, "kind": {"q1": "add", "q2": "replace"}})
    assert m["by_type"]["condition_change"]["expected_insufficient_rejected"]["numerator"] == 1
    d = m["document_only_restriction (add cases)"]
    assert (d["n"], d["flagged_DOCUMENT_ONLY_RESTRICTION"], d["not_SUFFICIENT_DIRECT"]) == (1, 1, 1)


def test_holdout_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        sb._refuse_holdout(tmp_path / "gt_v2_test.jsonl")
    with pytest.raises(SystemExit):
        sb._refuse_holdout(tmp_path / "blind-set.jsonl")
