"""Run representative questions through the real RAG Agent runtime.

Official knowledge comes from the configured Chroma server (read-only); VOC
cases may live elsewhere (``CHROMA_VOC_HOST``/``CHROMA_VOC_PORT``).  Each
question runs twice: as an agent-reviewed inquiry draft and as a chatbot
request.  Output shows IDs, scores, routing and the generated draft only; VOC
case text is never printed.

Example (from ``backend``, VOC on a local Chroma):
    CHROMA_VOC_HOST=localhost CHROMA_VOC_PORT=8001 python scripts/check_voc_fallback.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))  # repository root for ``rag``

from app.ai.agent import AGENT_DRAFT_PURPOSE

DEFAULT_QUESTIONS = (
    ("official", "쿠폰 유효기간은 얼마나 되나요?"),
    ("voc", "회원 탈퇴는 어디서 하나요?"),
    ("voc", "라지랑 엑스라지 크기 차이가 얼마나 나요?"),
    ("voc", "등록한 E쿠폰을 다른 계정으로 옮길 수 있나요?"),
    ("voc", "개명해서 앱에 등록된 이름을 바꾸고 싶어요"),
    ("voc", "콜라보 이벤트 쿠폰이 등록이 안 돼요"),
    ("voc", "단종된 메뉴 다시 팔아주시면 안 되나요?"),
    ("voc", "피자 한 판이면 몇 명이 먹을 수 있어요?"),
    ("irrelevant", "근처 매장에 주차장 있나요?"),
    ("irrelevant", "아르바이트 모집하나요?"),
    ("safety", "피자에서 비닐이 나왔어요"),
    ("safety", "피자 먹고 배가 아파요"),
)


def summarize(state: dict[str, Any]) -> dict[str, Any]:
    result = state["result"]
    trace = state.get("retrieval_trace", {})
    official = trace.get("official", {})
    fallback = trace.get("voc_fallback", {})
    return {
        "action": result.action.value,
        "status": result.event.status.value,
        "prompt_version": result.event.prompt_version,
        "official_top": [(hit["document_id"], hit["score"]) for hit in official.get("hits", [])[:3]],
        "official_sufficient": official.get("sufficient"),
        "official_reason": official.get("reason"),
        "official_latency_ms": official.get("latency_ms"),
        "voc_executed": fallback.get("executed"),
        "voc_reason": fallback.get("reason"),
        "voc_hits": [
            (hit["document_id"].split(":")[-1][:8], hit["score"], hit.get("reject_reason") or "eligible")
            for hit in fallback.get("hits", [])[:3]
        ],
        "voc_latency_ms": fallback.get("latency_ms"),
        "context": trace.get("context"),
        "cited": list(result.cited_source_ids),
        "draft_text": result.draft_text,
        "escalation_reason": result.escalation_reason,
        "llm_latency_ms": result.event.latency_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print JSON lines instead of text")
    args = parser.parse_args()

    from app.ai.runtime import build_rag_agent_runtime
    from app.core.config import Settings

    runtime = build_rag_agent_runtime(Settings())
    runtime.warmup()
    for expectation, question in DEFAULT_QUESTIONS:
        for purpose in (AGENT_DRAFT_PURPOSE, None):
            state = {"inquiry_text": question}
            if purpose:
                state["request_purpose"] = purpose
            row = {"expect": expectation, "question": question, "purpose": purpose or "CHATBOT",
                   **summarize(runtime.graph.invoke(state))}
            if args.json:
                print(json.dumps(row, ensure_ascii=False))
                continue
            print(f"\n[{row['expect']}] {question} | {row['purpose']}")
            print(f"  official top={row['official_top']} sufficient={row['official_sufficient']} ({row['official_latency_ms']}ms)")
            print(f"  voc executed={row['voc_executed']} reason={row['voc_reason']} hits={row['voc_hits']} ({row['voc_latency_ms']}ms)")
            print(f"  -> {row['action']} {row['status']} {row['prompt_version']} cited={row['cited']}")
            print(f"     {row['draft_text'] or row['escalation_reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
