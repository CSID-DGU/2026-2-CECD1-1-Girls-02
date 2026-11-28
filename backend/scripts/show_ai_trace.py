"""Print one persisted AI execution trace by request ID.

Run from ``backend`` after a customer chat request:
    python scripts/show_ai_trace.py req_xxx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import AiGenerationLog
from app.db.session import get_session_factory


def main() -> int:
    parser = argparse.ArgumentParser(description="Show a persisted AI latency trace")
    parser.add_argument("request_id", help="chat API response data.requestId")
    args = parser.parse_args()

    with get_session_factory()() as session:
        row = session.scalar(
            select(AiGenerationLog).where(AiGenerationLog.request_id == args.request_id)
        )

    if row is None:
        print(f"AI generation log not found: {args.request_id}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "request_id": row.request_id,
                "retrieval_latency_ms": row.retrieval_latency_ms,
                "context_latency_ms": row.context_latency_ms,
                "llm_latency_ms": row.latency_ms,
                "orchestration_latency_ms": row.orchestration_latency_ms,
                "status": row.status.value,
                "action": row.action.value,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
