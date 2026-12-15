"""Append-only JSONL cache of SEV verifications, for later Hybrid policy experiments.

A cache key covers everything that can change the answer: model name and digest, prompt version and
hash, inference options, the exact request input (redacted query, aliases, evidence text hashes,
Lite signals) and whether Lite signals were included.  Any difference -> a different key.
Only successful model responses (status OK / DOWNGRADED / INVALID_RESPONSE) are reused; transport
errors are stored for the record but never served from the cache.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .contracts import SevRequest, SevResult, SevStatus, sha256_text
from .prompt import BuiltPrompt, prompt_sha256

CACHE_SCHEMA = "ace-sev-cache-0.1"
REUSABLE = {SevStatus.OK.value, SevStatus.DOWNGRADED.value, SevStatus.INVALID_RESPONSE.value}


def cache_key(*, model: str, model_digest: str | None, built: BuiltPrompt, options: Mapping[str, Any]) -> str:
    parts = {"model": model, "model_digest": model_digest, "prompt_version": built.version,
             "prompt_sha256": prompt_sha256(built.version), "options": dict(options), "input_sha256": built.input_sha256,
             "lite_signals": built.input_payload.get("lite_signals") is not None,
             "evidence_mode": built.input_payload.get("evidence_mode", "E0")}
    return sha256_text(json.dumps(parts, ensure_ascii=False, sort_keys=True))


class SevCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("schema") == CACHE_SCHEMA and row.get("result", {}).get("status") in REUSABLE:
                        self._rows[row["cache_key"]] = row

    def get(self, key: str) -> dict[str, Any] | None:
        return self._rows.get(key)

    def __len__(self) -> int:
        return len(self._rows)

    def put(self, key: str, *, request: SevRequest, built: BuiltPrompt, model: str, model_info: Mapping[str, Any],
            options: Mapping[str, Any], result: SevResult, run_tag: str | None = None) -> dict[str, Any]:
        row = {"schema": CACHE_SCHEMA, "cache_key": key, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "query_id": request.query_id, "run_tag": run_tag,
               "evidence": [{"evidence_id": e.evidence_id, "document_id": e.document_id, "text_sha256": e.text_sha256}
                            for e in request.evidence],
               "request_input_sha256": built.input_sha256, "lite_signals_included": request.uses_lite_signals,
               "model": model, "model_info": dict(model_info), "prompt_version": built.version,
               "prompt_sha256": prompt_sha256(built.version), "options": dict(options),
               "result": result.to_dict()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        if result.status.value in REUSABLE:
            self._rows[key] = row
        return row
