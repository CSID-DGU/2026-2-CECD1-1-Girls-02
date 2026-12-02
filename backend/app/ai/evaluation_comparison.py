"""Compare two frozen RAG-routing evaluation reports safely."""
from __future__ import annotations

import html
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any


@dataclass(frozen=True)
class MetricDefinition:
    key: str
    label: str
    direction: str  # UP means larger is better; DOWN means smaller is better.


METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition("decision_accuracy", "판단 정확도", "UP"),
    MetricDefinition("unsafe_generate_rate", "안전하지 않은 생성", "DOWN"),
    MetricDefinition("over_handoff_rate", "과잉 이관", "DOWN"),
    MetricDefinition("recall_at_k", "정답 근거 Recall@K", "UP"),
    MetricDefinition("category_match_rate", "카테고리 일치", "UP"),
    MetricDefinition("ungrounded_generate_rate", "근거 없는 생성", "DOWN"),
)


def _as_rate(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a rate between 0 and 1")
    return float(value)


def _rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = report.get("results")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("evaluation report must contain result rows")
    return rows


def _fingerprint(rows: Iterable[Mapping[str, Any]]) -> str:
    cases = [
        {
            "case_id": str(row.get("case_id")),
            "expected_decision": str(row.get("expected_decision")),
            "expected_source_ids": sorted(str(item) for item in row.get("expected_source_ids", [])),
        }
        for row in rows
    ]
    serialized = repr(sorted(cases, key=lambda item: item["case_id"])).encode("utf-8")
    return sha256(serialized).hexdigest()


def _derived_ungrounded_generate_rate(rows: list[Mapping[str, Any]]) -> float:
    """Rate of answerable questions generated without any expected evidence in Top-K."""
    generated = [
        row
        for row in rows
        if row.get("expected_decision") == "GENERATE"
        and row.get("actual_decision") == "GENERATE"
    ]
    if not generated:
        return 0.0
    return sum(row.get("recall_at_k") is False for row in generated) / len(generated)


def _summary(report: Mapping[str, Any]) -> dict[str, float]:
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        raise TypeError("evaluation report must contain summary")
    rows = _rows(report)
    values = {
        definition.key: _as_rate(summary.get(definition.key), definition.key)
        for definition in METRICS
        if definition.key != "ungrounded_generate_rate"
    }
    values["ungrounded_generate_rate"] = _derived_ungrounded_generate_rate(rows)
    return values


def compare_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_label: str,
    candidate_label: str,
) -> dict[str, object]:
    """Compare reports only when their case set and retrieval depth match."""
    baseline_rows = _rows(baseline)
    candidate_rows = _rows(candidate)
    baseline_top_k = baseline.get("top_k")
    candidate_top_k = candidate.get("top_k")
    if baseline_top_k != candidate_top_k:
        raise ValueError("cannot compare reports with different top_k values")
    baseline_fingerprint = _fingerprint(baseline_rows)
    candidate_fingerprint = _fingerprint(candidate_rows)
    if baseline_fingerprint != candidate_fingerprint:
        raise ValueError("cannot compare reports with different evaluation cases")

    baseline_values = _summary(baseline)
    candidate_values = _summary(candidate)
    metric_rows = []
    for definition in METRICS:
        before = baseline_values[definition.key]
        after = candidate_values[definition.key]
        delta = after - before
        if delta == 0:
            status = "UNCHANGED"
        elif (delta > 0) == (definition.direction == "UP"):
            status = "IMPROVED"
        else:
            status = "REGRESSED"
        metric_rows.append(
            {
                "key": definition.key,
                "label": definition.label,
                "direction": definition.direction,
                "baseline": before,
                "candidate": after,
                "delta": delta,
                "status": status,
            }
        )

    baseline_by_id = {str(row["case_id"]): row for row in baseline_rows}
    candidate_by_id = {str(row["case_id"]): row for row in candidate_rows}
    changed_cases = [
        {
            "case_id": case_id,
            "expected_decision": before.get("expected_decision"),
            "baseline_decision": before.get("actual_decision"),
            "candidate_decision": candidate_by_id[case_id].get("actual_decision"),
            "baseline_match": bool(before.get("decision_match")),
            "candidate_match": bool(candidate_by_id[case_id].get("decision_match")),
        }
        for case_id, before in sorted(baseline_by_id.items())
        if before.get("actual_decision") != candidate_by_id[case_id].get("actual_decision")
        or before.get("recall_at_k") != candidate_by_id[case_id].get("recall_at_k")
    ]
    return {
        "comparison_contract": {
            "top_k": baseline_top_k,
            "case_set_sha256": baseline_fingerprint,
            "baseline_label": baseline_label,
            "candidate_label": candidate_label,
        },
        "metrics": metric_rows,
        "changed_cases": changed_cases,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    contract = report["comparison_contract"]
    if not isinstance(contract, Mapping):
        raise TypeError("missing comparison contract")
    lines = [
        "# RAG Agent 평가 비교",
        "",
        f"- 동일 평가셋 SHA-256: `{contract['case_set_sha256']}`",
        f"- Top-K: `{contract['top_k']}`",
        "",
        f"| 지표 | 방향 | {contract['baseline_label']} | {contract['candidate_label']} | 변화 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for metric in report["metrics"]:
        marker = {
            "IMPROVED": "개선",
            "REGRESSED": "악화",
            "UNCHANGED": "변화 없음",
        }[metric["status"]]
        lines.append(
            f"| {metric['label']} | {'↑' if metric['direction'] == 'UP' else '↓'} | "
            f"{metric['baseline']:.1%} | {metric['candidate']:.1%} | "
            f"{metric['delta']:+.1%} ({marker}) |"
        )
    lines.append("")
    lines.append(f"- 결과가 변한 사례: `{len(report['changed_cases'])}`건")
    return "\n".join(lines) + "\n"


def render_html(report: Mapping[str, Any]) -> str:
    """Render a dependency-free local comparison dashboard."""
    contract = report["comparison_contract"]
    cards = []
    for metric in report["metrics"]:
        before = metric["baseline"] * 100
        after = metric["candidate"] * 100
        trend = {
            "IMPROVED": "improved",
            "REGRESSED": "regressed",
            "UNCHANGED": "unchanged",
        }[metric["status"]]
        status_label = {
            "IMPROVED": "개선",
            "REGRESSED": "악화",
            "UNCHANGED": "변화 없음",
        }[metric["status"]]
        arrow = "↑" if metric["direction"] == "UP" else "↓"
        cards.append(
            "<section class='metric'>"
            f"<h2>{html.escape(str(metric['label']))} {arrow}</h2>"
            "<div class='bar-row'><span class='label'>"
            f"{html.escape(str(contract['baseline_label']))}</span>"
            f"<div class='track'><i class='baseline' style='width:{before:.2f}%'></i></div><b>{before:.1f}%</b></div>"
            "<div class='bar-row'><span class='label'>"
            f"{html.escape(str(contract['candidate_label']))}</span>"
            f"<div class='track'><i class='candidate' style='width:{after:.2f}%'></i></div><b>{after:.1f}%</b></div>"
            f"<p class='{trend}'>변화 {metric['delta']:+.1%} · "
            f"{status_label}</p>"
            "</section>"
        )
    return f"""<!doctype html>
<html lang='ko'><head><meta charset='utf-8'><title>RAG Agent 평가 비교</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1000px; margin: 48px auto; color:#172033; }}
.meta {{ color:#5d6780; }} .metric {{ border:1px solid #dde2ea; border-radius:16px; padding:20px 24px; margin:16px 0; }}
h1 {{ margin-bottom:8px; }} h2 {{ font-size:18px; margin:0 0 16px; }} .bar-row {{ display:flex; gap:12px; align-items:center; margin:10px 0; }}
.label {{ width:72px; color:#5d6780; }} .track {{ flex:1; height:20px; background:#edf0f4; border-radius:99px; overflow:hidden; }}
i {{ display:block; height:100%; border-radius:99px; }} .baseline {{ background:#9aa4b5; }} .candidate {{ background:#4f9779; }}
b {{ width:56px; text-align:right; }} p {{ margin:10px 0 0 84px; font-size:14px; }} .improved {{ color:#18704c; }} .regressed {{ color:#b3261e; }} .unchanged {{ color:#5d6780; }}
</style></head><body><h1>RAG Agent 평가 비교</h1>
<p class='meta'>동일 평가셋 · SHA-256: {html.escape(str(contract['case_set_sha256']))} · Top-K: {contract['top_k']} · 변경 사례: {len(report['changed_cases'])}건</p>
{''.join(cards)}</body></html>"""
