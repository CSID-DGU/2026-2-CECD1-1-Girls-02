"""Validate GT JSONL against the FAQ export and print a human review sheet.

    .venv-rag/bin/python -m rag.scripts.validate_gt --gt data/evaluation/gt_cases.jsonl --source data/faq.json --show
    .venv-rag/bin/python -m rag.scripts.validate_gt --gt data/evaluation/gt_reviewed.jsonl --require-reviewed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.app.evaluation.gt_dataset import load_faq_source, read_jsonl, render_review, summarize_cases, validate_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GT JSONL 구조·정답 매핑·라벨 일관성을 검증한다.")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("data/faq.json"))
    parser.add_argument("--require-reviewed", action="store_true", help="모든 레코드가 reviewed여야 한다 (gt_reviewed.jsonl용)")
    parser.add_argument("--extra-document-ids", type=Path,
                        help="FAQ 외 공식 문서 ID 목록(줄 단위). 정책 문서를 정답으로 쓸 때 명시적으로 허용한다")
    parser.add_argument("--show", action="store_true", help="질문·정답 FAQ·필수 사실 검토 시트를 출력한다")
    args = parser.parse_args(argv)

    documents = load_faq_source(args.source)
    rows, issues = read_jsonl(args.gt)
    extra = []
    if args.extra_document_ids:
        extra = [line.strip() for line in args.extra_document_ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = validate_cases(rows, documents, require_reviewed=args.require_reviewed, extra_document_ids=extra)
    report.issues[:0] = issues

    if args.show:
        print(render_review([row for _, row in rows], documents))
    if rows and not any(issue.code == "missing_field" for issue in report.issues):
        print(json.dumps(summarize_cases([row for _, row in rows], documents), ensure_ascii=False, indent=2))
    print(f"{args.gt}: {len(rows)} records, {len(report.errors)} errors, {len(report.warnings)} warnings")
    for issue in report.issues:
        location = f"line {issue.line}" if issue.line else "-"
        print(f"  {issue.severity} {issue.code} [{issue.case_id or location}] {issue.message}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
