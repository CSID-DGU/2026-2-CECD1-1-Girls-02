"""Create private, sanitized VOC operational artifacts from a daily claim XLSX."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.rag.pipeline.claim_voc import (
    prepare_claim_row,
    read_daily_claim_workbook,
    summarize_claims,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare daily claim VOC for admin operations.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--year-month", required=True, help="YYYY-MM for the daily sheet names")
    parser.add_argument("--source-name", default="daily-claim")
    parser.add_argument("--cases-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    parser.add_argument(
        "--reference-output",
        type=Path,
        help="Optional review queue for the isolated agent-only VOC collection.",
    )
    args = parser.parse_args()

    cases = []
    skipped = 0
    for sheet_name, row_number, row in read_daily_claim_workbook(
        args.input, year_month=args.year_month
    ):
        received_on = f"{args.year_month}-{int(sheet_name):02d}"
        case = prepare_claim_row(
            row,
            source_name=args.source_name,
            received_on=received_on,
            sheet_name=sheet_name,
            row_number=row_number,
        )
        if case is None:
            skipped += 1
            continue
        cases.append(case)

    _write_json(args.cases_output, [case.as_dict() for case in cases])
    _write_json(args.summary_output, {**summarize_claims(cases), "skipped_rows": skipped})
    references = [row for case in cases if (row := case.as_reference_row()) is not None]
    if args.reference_output:
        _write_jsonl(args.reference_output, references)
    print(f"cases={len(cases)} references={len(references)} skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
