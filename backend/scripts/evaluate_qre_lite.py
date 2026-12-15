"""Measure QRE-Lite cost and literal extraction on a Dev GT file (read only).

Usage (from the repository root):

    PYTHONPATH=backend:. .venv-rag/bin/python backend/scripts/evaluate_qre_lite.py \
        --gt <evoc-gt>/data/evaluation/gt_v2_dev.jsonl \
        --requirements data/evaluation/ace-gate/labels/requirements_dev.jsonl \
        --out data/evaluation/runs/<UTC>-qre-lite

The output directory must be under a Git-excluded path: per-query results keep
the question text.  Files whose name contains "test" are refused (Test split
stays closed).  Phase 2 Requirement labels are unreviewed drafts, so the label
comparison is provisional, and only constraint kinds QRE-Lite claims to support
(digit-written values and literal negation cues) count as misses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_t0 = time.perf_counter()
from app.ai.evidence_gate import ConstraintType, analyze_query  # noqa: E402

IMPORT_SECONDS = time.perf_counter() - _t0

HEAVY_MODULES = ("torch", "transformers", "sentence_transformers", "kiwipiepy", "konlpy",
                 "chromadb", "onnxruntime", "FlagEmbedding", "numpy")
TYPE_MAP = {
    "NUMERIC": {ConstraintType.AMOUNT, ConstraintType.QUANTITY, ConstraintType.RATIO,
                ConstraintType.DURATION, ConstraintType.COMPARISON},
    "TEMPORAL": {ConstraintType.DATE, ConstraintType.DURATION},
    "NEGATION": {ConstraintType.NEGATION},
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _overlaps(c, start: int, end: int) -> bool:
    return c.original_start_offset < end and start < c.original_end_offset


def compare_labels(queries: dict[str, str], requirements: list[dict], analyses: dict) -> dict:
    rows = []
    for req in requirements:
        rtype = req["requirement_type"]
        qid = req["query_id"]
        if qid not in analyses:
            continue
        span = req.get("query_span")
        if rtype in ("NUMERIC", "TEMPORAL"):
            if not span:
                continue
            in_scope = any(ch.isdigit() for ch in span["text"])
            matched = any(
                c.constraint_type in TYPE_MAP[rtype] and _overlaps(c, span["start"], span["end"])
                for c in analyses[qid].explicit_constraints
            )
        elif rtype == "NEGATION" or req.get("polarity") == "negative":
            # Phase 2 NEGATION labels mark exclusions ("빼고"); polarity=negative marks
            # negative questions.  QRE-Lite only emits literal negation cues.
            in_scope = None  # decided below from the cue itself
            matched = any(c.constraint_type is ConstraintType.NEGATION
                          for c in analyses[qid].explicit_constraints)
        else:
            continue
        rows.append({
            "query_id": qid, "requirement_id": req["requirement_id"], "requirement_type": rtype,
            "polarity": req.get("polarity"), "canonical_value": req["canonical_value"],
            "query_span_text": (span or {}).get("text"), "in_digit_scope": in_scope, "matched": matched,
        })
    digit = [r for r in rows if r["in_digit_scope"] is True]
    out_of_scope = [r for r in rows if r["in_digit_scope"] is False]
    negative = [r for r in rows if r["in_digit_scope"] is None]
    return {
        "label_status": "phase2_requirements_pending_review (provisional)",
        "digit_written_numeric_temporal": {
            "total": len(digit), "matched": sum(r["matched"] for r in digit),
            "missed": [r for r in digit if not r["matched"]],
        },
        "out_of_scope_numeric_temporal": {
            "total": len(out_of_scope),
            "incidentally_matched": sum(r["matched"] for r in out_of_scope),
            "note": "word numerals / relative time; intentionally unsupported, not counted as misses",
        },
        "negation_or_negative_polarity": {
            "total": len(negative), "with_any_negation_cue": sum(r["matched"] for r in negative),
            "rows": negative,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args(argv)
    if "test" in args.gt.name.lower():
        parser.error("refusing a Test split file")

    items = _read_jsonl(args.gt)
    queries = {item["id"]: item["query"] for item in items}

    cold_start = time.perf_counter()
    analyze_query(items[0]["query"])
    cold_first_call_ms = (time.perf_counter() - cold_start) * 1000

    analyses = {qid: analyze_query(q) for qid, q in queries.items()}
    per_call_ms: list[float] = []
    per_query_mean_ms: dict[str, float] = {}
    for qid, query in queries.items():
        samples = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            analyze_query(query)
            samples.append((time.perf_counter() - t) * 1000)
        per_call_ms.extend(samples)
        per_query_mean_ms[qid] = statistics.fmean(samples)

    preserved = sum(a.original_query == queries[qid] for qid, a in analyses.items())
    changed = sum(a.normalized_query != a.original_query for a in analyses.values())
    type_counts: dict[str, int] = {}
    warning_counts: dict[str, int] = {}
    for a in analyses.values():
        for c in a.explicit_constraints:
            type_counts[c.constraint_type.value] = type_counts.get(c.constraint_type.value, 0) + 1
        for w in a.warnings:
            warning_counts[w] = warning_counts.get(w, 0) + 1
    offsets_ok = all(
        a.original_query[c.original_start_offset:c.original_end_offset] == c.raw_text
        and a.normalized_query[c.start_offset:c.end_offset] == c.source_span
        for a in analyses.values() for c in a.explicit_constraints
    )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "gt": str(args.gt), "gt_sha256": hashlib.sha256(args.gt.read_bytes()).hexdigest(),
        "queries": len(items),
        "latency_ms": {
            "repeats_per_query": args.repeats, "calls": len(per_call_ms),
            "mean": statistics.fmean(per_call_ms), "p50": _pct(per_call_ms, 0.5),
            "p95": _pct(per_call_ms, 0.95), "max_query_mean": max(per_query_mean_ms.values()),
            "cold_first_call_ms": cold_first_call_ms,
            "package_import_seconds_incl_parent_app_ai": IMPORT_SECONDS,
            "note": "analyze_query only; parent package app.ai imports A2/agent modules on first import",
        },
        "dependencies": {"third_party_imported_by_qre_lite": [],
                         "heavy_modules_loaded": [m for m in HEAVY_MODULES if m in sys.modules],
                         "models_loaded": False},
        "preservation": {"original_equal_input": preserved, "normalized_differs": changed,
                         "offsets_roundtrip_ok": offsets_ok},
        "queries_with_constraints": sum(bool(a.explicit_constraints) for a in analyses.values()),
        "constraint_type_counts": type_counts,
        "warning_counts": warning_counts,
    }
    if args.requirements:
        summary["requirement_label_comparison"] = compare_labels(
            queries, _read_jsonl(args.requirements), analyses)
        summary["requirements_sha256"] = hashlib.sha256(args.requirements.read_bytes()).hexdigest()

    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "analyses.jsonl").open("w", encoding="utf-8") as fh:
        for qid, a in analyses.items():
            fh.write(json.dumps({"query_id": qid, "mean_ms": per_query_mean_ms[qid], **a.to_dict()},
                                ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("queries", "latency_ms", "dependencies", "preservation",
                                               "queries_with_constraints", "constraint_type_counts",
                                               "warning_counts")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
