"""Feature-flagged ACE-Gate for the RAG agent: OFF / SHADOW / ACTIVE.

* OFF     nothing is loaded or computed; the A2 path is unchanged.
* SHADOW  A2 decides.  The gate runs on a bounded background worker with the same hits (no second
          search) and only logs a comparison; queue full -> dropped and counted; failures are logged.
* ACTIVE  the gate decides.  If the gate itself cannot run (package / IDF / encoder / feature failure),
          ``on_error`` applies: ``a2`` (default) uses the existing A2 path and records ``A2_FALLBACK``,
          ``hold`` treats the request as not answerable from official evidence.  SEV failures are not gate
          failures: they end in UNCERTAIN inside the gate.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.ai.context import RetrievedChunk

from .features import FeatureError
from .frozen import FrozenModelError
from .gate import AceGate, AceGateOutcome

logger = logging.getLogger(__name__)


class GateMode(StrEnum):
    OFF = "OFF"
    SHADOW = "SHADOW"
    ACTIVE = "ACTIVE"


class OnError(StrEnum):
    A2 = "a2"
    HOLD = "hold"


@dataclass
class ActiveResult:
    outcome: AceGateOutcome | None          # None: gate could not run
    effective: str                           # ACE_GATE | A2_FALLBACK | HOLD_ON_ERROR
    error: str | None
    trace: dict[str, Any]


def log_trace(trace: dict[str, Any]) -> None:
    logger.info("ace_gate_trace %s", json.dumps(trace, ensure_ascii=False, sort_keys=True, default=str))


class AceGateRuntime:
    def __init__(self, mode: GateMode | str, factory: Callable[[], AceGate] | None, *, on_error: OnError | str = OnError.A2,
                 shadow_max_pending: int = 4, shadow_sev: bool = True) -> None:
        self.mode = GateMode(str(mode).upper())
        self.on_error = OnError(str(on_error).lower())
        self._factory = factory
        self._gate: AceGate | None = None
        self._init_error: str | None = None
        self._lock = threading.Lock()
        self._shadow_pool: ThreadPoolExecutor | None = None
        self._pending = 0
        self.shadow_max_pending, self.shadow_sev = max(0, shadow_max_pending), shadow_sev
        self.stats = {"shadow_submitted": 0, "shadow_dropped": 0, "shadow_failed": 0, "active_errors": 0}

    # ------------------------------------------------------------------ lifecycle
    def gate(self) -> AceGate:
        """Load once; an initialisation failure is remembered (no reload per request)."""
        with self._lock:
            if self._gate is None and self._init_error is None:
                try:
                    if self._factory is None:
                        raise FrozenModelError("not_configured")
                    self._gate = self._factory()
                except (FrozenModelError, FeatureError) as exc:
                    self._init_error = getattr(exc, "reason", None) or str(exc)
                    logger.error("ace_gate_unavailable reason=%s", self._init_error)
                except Exception as exc:
                    self._init_error = f"init_failed:{type(exc).__name__}"
                    logger.exception("ace_gate_unavailable")
            if self._gate is None:
                raise FrozenModelError(self._init_error or "unavailable")
            return self._gate

    def warmup(self) -> None:
        if self.mode is GateMode.OFF:
            return
        try:
            self.gate().features.warmup()
        except (FrozenModelError, FeatureError) as exc:
            logger.error("ace_gate_warmup_failed reason=%s", getattr(exc, "reason", exc))

    # ------------------------------------------------------------------ ACTIVE
    def assess_active(self, query: str, hits: Sequence[RetrievedChunk]) -> ActiveResult:
        trace_id = uuid.uuid4().hex
        try:
            out = self.gate().assess(query, hits, mode=GateMode.ACTIVE.value, trace_id=trace_id)
        except (FrozenModelError, FeatureError) as exc:
            self.stats["active_errors"] += 1
            reason = getattr(exc, "reason", None) or str(exc)
            effective = "A2_FALLBACK" if self.on_error is OnError.A2 else "HOLD_ON_ERROR"
            trace = {"schema": "ace-gate-trace-0.1", "trace_id": trace_id, "mode": "ACTIVE", "effective": effective, "error": reason}
            log_trace(trace)
            return ActiveResult(None, effective, reason, trace)
        out.trace["effective"] = "ACE_GATE"
        log_trace(out.trace)
        return ActiveResult(out, "ACE_GATE", None, out.trace)

    # ------------------------------------------------------------------ SHADOW
    def submit_shadow(self, query: str, hits: Sequence[RetrievedChunk], a2: dict[str, Any]) -> dict[str, Any]:
        """Never raises; returns a small status for the request trace."""
        trace_id = uuid.uuid4().hex
        with self._lock:
            if self._pending >= self.shadow_max_pending:
                self.stats["shadow_dropped"] += 1
                return {"mode": "SHADOW", "trace_id": trace_id, "scheduled": False, "reason": "queue_full"}
            if self._shadow_pool is None:
                self._shadow_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ace-gate-shadow")
            self._pending += 1
            self.stats["shadow_submitted"] += 1
        hits = tuple(hits)
        try:
            self._shadow_pool.submit(self._run_shadow, query, hits, dict(a2), trace_id)
        except RuntimeError:
            with self._lock:
                self._pending -= 1
            return {"mode": "SHADOW", "trace_id": trace_id, "scheduled": False, "reason": "executor_unavailable"}
        return {"mode": "SHADOW", "trace_id": trace_id, "scheduled": True}

    def _run_shadow(self, query: str, hits: tuple[RetrievedChunk, ...], a2: dict[str, Any], trace_id: str) -> None:
        try:
            out = self.gate().assess(query, hits, mode=GateMode.SHADOW.value, trace_id=trace_id, allow_sev=self.shadow_sev)
            trace = out.trace
            trace["a2"] = a2
            trace["agree_sufficient"] = (out.decision == "SUFFICIENT") == bool(a2.get("sufficient"))
        except Exception as exc:  # noqa: BLE001 - shadow must never affect the request
            self.stats["shadow_failed"] += 1
            trace = {"schema": "ace-gate-trace-0.1", "trace_id": trace_id, "mode": "SHADOW", "error": getattr(exc, "reason", None) or type(exc).__name__, "a2": a2}
        finally:
            with self._lock:
                self._pending -= 1
        log_trace(trace)

    def drain(self, timeout: float = 120.0) -> None:
        """Test / shutdown helper: wait for queued shadow work."""
        pool = self._shadow_pool
        if pool is not None:
            pool.shutdown(wait=True)
            self._shadow_pool = None


def build_ace_gate_runtime(settings: Any, embedder: Any) -> AceGateRuntime:
    """Composition from ``Settings``; nothing is loaded while the mode is OFF."""
    mode = GateMode(str(settings.ace_gate_mode).upper())
    if mode is GateMode.OFF:
        return AceGateRuntime(mode, None)

    def factory() -> AceGate:
        from app.ai.evidence_gate.sev.client import OllamaSevAdapter
        from app.ai.evidence_gate.sev.config import SevConfig
        from app.ai.evidence_gate.sev.prompt import PROMPTS
        from app.ai.evidence_gate.sev.verifier import SelectiveEvidenceVerifier

        from .features import FeatureBuilder
        from .frozen import PROMPT_VERSION, load
        from .gate import SevGuard

        model = load(Path(settings.ace_gate_frozen_dir), Path(settings.ace_gate_idf_path) if settings.ace_gate_idf_path else None,
                     prompt_text=PROMPTS[PROMPT_VERSION])

        def encoder():
            from rag.app.semantic.multivector import MultiVectorEncoder

            enc = MultiVectorEncoder.from_embedder(embedder)
            if enc.revision is None:
                enc.revision = resolve_revision(getattr(embedder, "model_name", "BAAI/bge-m3"))
            return enc

        fb = FeatureBuilder(encoder, model.idf, expected_revision=model.encoder_revision,
                            doc_cache_path=Path(settings.ace_gate_doc_cache_path) if settings.ace_gate_doc_cache_path else None)
        base = (settings.ace_gate_sev_base_url or settings.ollama_base_url).rstrip("/")
        adapter = OllamaSevAdapter(SevConfig(base, model.sev_model, timeout_seconds=settings.ace_gate_sev_timeout_seconds, max_attempts=1))
        guard = SevGuard(SelectiveEvidenceVerifier(adapter, prompt_version=model.prompt_version, max_attempts=1), adapter=adapter,
                         expected_digest=model.sev_digest, max_concurrency=settings.ace_gate_sev_max_concurrency,
                         queue_timeout_seconds=settings.ace_gate_sev_queue_timeout_seconds)
        return AceGate(model, fb, guard)

    return AceGateRuntime(mode, factory, on_error=settings.ace_gate_on_error, shadow_max_pending=settings.ace_gate_shadow_max_pending,
                          shadow_sev=settings.ace_gate_shadow_sev_enabled)



def resolve_revision(model_name: str) -> str | None:
    """Snapshot revision of a hub model id from the local cache only (no network); None if unknown."""
    p = Path(model_name)
    if p.exists():
        return p.name if p.parent.name == "snapshots" else None
    try:
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(model_name, local_files_only=True))
    except Exception:  # noqa: BLE001 - unknown revision is reported as a mismatch by the caller
        return None
    return local.name if local.parent.name == "snapshots" else None
