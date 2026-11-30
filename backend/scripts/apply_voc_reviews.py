"""Create approved-only VOC ingestion input from explicit human review decisions.

Example:
  python scripts/apply_voc_reviews.py --cases /private/voc.quarantine.jsonl \
    --decisions /private/voc.decisions.jsonl \
    --approved-output /private/voc.approved.jsonl --audit-output /private/voc.review-audit.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.pipeline.normalization import NormalizationError, write_jsonl
from app.rag.pipeline.review import parse_review_decisions
from app.rag.pipeline.voc_review import apply_voc_review_decisions

REPOSITORY = Path(__file__).resolve().parents[2]
PRIVATE_DIRECTORIES = (REPOSITORY / "data" / "private", REPOSITORY / "backend" / "data" / "private")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise NormalizationError(f"invalid JSONL at line {line_number} in {path.name}") from error
            if not isinstance(row, dict):
                raise NormalizationError(f"JSON object expected at line {line_number} in {path.name}")
            rows.append(row)
    return rows


def private_output(path: Path) -> Path:
    """Review results must stay outside Git: a private directory or outside the checkout."""
    resolved = path.resolve()
    inside_repository = resolved.is_relative_to(REPOSITORY)
    if inside_repository and not any(resolved.is_relative_to(base) for base in PRIVATE_DIRECTORIES):
        raise SystemExit(f"refusing to write review output inside the repository: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply human VOC review decisions before VOC indexing.")
    parser.add_argument("--cases", required=True, type=Path, help="Prepared VOC quarantine JSONL")
    parser.add_argument("--decisions", required=True, type=Path, help="Human review decision JSONL")
    parser.add_argument("--approved-output", required=True, type=Path)
    parser.add_argument("--audit-output", required=True, type=Path)
    args = parser.parse_args()

    approved_output = private_output(args.approved_output)
    audit_output = private_output(args.audit_output)
    approved, audit = apply_voc_review_decisions(
        _read_jsonl(args.cases), parse_review_decisions(_read_jsonl(args.decisions))
    )
    write_jsonl(approved_output, approved)
    write_jsonl(audit_output, audit)
    decided = sum(1 for row in audit if row.get("reviewed_by"))
    print(f"approved={len(approved)} decided={decided} cases={len(audit)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
