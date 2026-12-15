"""LLM access for SEV: an adapter around the existing ``app.ai.ollama.OllamaClient`` (unchanged).

The project client already speaks Ollama ``/api/generate`` with ``format=json``, ``think=False`` and
``temperature=0`` and returns latency and token counts, so SEV reuses it instead of a second client.
What SEV needs on top, without editing that file:

* failure classes (timeout / connection / HTTP / empty response) from the exception chain of
  ``OllamaError``, so a failure is recorded and never mistaken for a rejection;
* the served model's digest (``GET /api/tags``) for cache keys.  Read-only.
"""
from __future__ import annotations

from collections.abc import Mapping, Callable
from dataclasses import dataclass
import time
from typing import Any, Protocol

import httpx

from app.ai.ollama import OllamaClient, OllamaError

from .config import SevConfig


@dataclass(frozen=True)
class LlmCall:
    text: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Ollama server-side timings (timed path only), milliseconds
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    total_ms: float | None = None
    done_reason: str | None = None


class LlmFailure(RuntimeError):
    """``kind``: timeout | connection | http_status | empty_response | invalid_body | unknown."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind
        self.detail = detail


class SevLlmClient(Protocol):
    model: str

    def generate(self, prompt: str) -> LlmCall: ...  # structured versions also pass ``schema=``

    def options(self) -> dict[str, Any]: ...


def classify(exc: BaseException) -> LlmFailure:
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, httpx.TimeoutException):
            return LlmFailure("timeout", type(cause).__name__)
        if isinstance(cause, httpx.ConnectError):
            return LlmFailure("connection", type(cause).__name__)
        if isinstance(cause, httpx.HTTPStatusError):
            return LlmFailure("http_status", str(cause.response.status_code))
        if isinstance(cause, httpx.HTTPError):
            return LlmFailure("connection", type(cause).__name__)
        if isinstance(cause, ValueError):
            return LlmFailure("invalid_body", type(cause).__name__)
        cause = cause.__cause__
    if isinstance(exc, OllamaError) and "non-empty response" in str(exc):
        return LlmFailure("empty_response")
    return LlmFailure("unknown", type(exc).__name__)


def ollama_payload(model: str, prompt: str, schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Without ``schema``: exactly what ``OllamaClient.generate_json`` sends (a test pins the two together).
    With ``schema``: the same request with ``format`` set to the JSON Schema (Ollama structured outputs)."""
    return {"model": model, "prompt": prompt, "stream": False, "format": dict(schema) if schema is not None else "json",
            "think": False, "options": {"temperature": 0}}


def _ns_to_ms(v: Any) -> float | None:
    return round(v / 1e6, 1) if isinstance(v, (int, float)) else None


class OllamaSevAdapter:
    """``SevLlmClient`` over the project's ``OllamaClient``.

    ``timed=True`` (evaluation only) posts the identical payload itself so that Ollama's server-side
    durations (load / prompt eval / generation / total) and ``done_reason`` can be recorded; the
    project client returns only the text, wall latency and token counts.  Same endpoint, same request.
    """

    def __init__(self, config: SevConfig, *, client_factory: Callable[..., OllamaClient] = OllamaClient,
                 timed: bool = False, structured: bool = False) -> None:
        self.config = config
        self.model = config.model
        self.timed = timed
        self.structured = structured  # requests carry a per-request JSON Schema as ``format`` (sev-v3)
        self._client = client_factory(config.base_url, config.model, timeout_seconds=config.timeout_seconds)

    def options(self) -> dict[str, Any]:
        # what OllamaClient.generate_json sends (fixed in that client)
        return {"endpoint": "/api/generate", "format": "json_schema(per request)" if self.structured else "json", "think": False,
                "temperature": 0, "stream": False, "timeout_seconds": self.config.timeout_seconds}

    def generate(self, prompt: str, schema: Mapping[str, Any] | None = None) -> LlmCall:
        if self.timed or schema is not None:  # the project client fixes format="json"; schemas go direct
            return self._generate_timed(prompt, schema)
        try:
            g = self._client.generate_json(prompt)
        except OllamaError as exc:
            raise classify(exc) from exc
        return LlmCall(g.text, float(g.latency_ms), g.prompt_tokens, g.completion_tokens)

    def _generate_timed(self, prompt: str, schema: Mapping[str, Any] | None = None) -> LlmCall:
        started = time.perf_counter()
        try:
            r = httpx.post(f"{self.config.base_url}/api/generate", json=ollama_payload(self.model, prompt, schema),
                           timeout=self.config.timeout_seconds)
            r.raise_for_status()
            body = r.json()
        except Exception as exc:  # noqa: BLE001
            raise classify(exc) from exc
        text = body.get("response")
        if not isinstance(text, str) or not text.strip():
            raise LlmFailure("empty_response")
        return LlmCall(text, round((time.perf_counter() - started) * 1000, 1), body.get("prompt_eval_count"), body.get("eval_count"),
                       _ns_to_ms(body.get("load_duration")), _ns_to_ms(body.get("prompt_eval_duration")),
                       _ns_to_ms(body.get("eval_duration")), _ns_to_ms(body.get("total_duration")), body.get("done_reason"))

    def model_info(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
        """Digest / size / modified time of the configured model from ``GET /api/tags`` (read-only)."""
        try:
            r = httpx.get(f"{self.config.base_url}/api/tags", timeout=timeout_seconds)
            r.raise_for_status()
            models = r.json().get("models", [])
        except Exception as exc:  # noqa: BLE001 - reported, never raised into a verification
            return {"model": self.model, "available": None, "error": classify(exc).kind}
        for m in models:
            if m.get("name") == self.model or m.get("model") == self.model:
                return {"model": self.model, "available": True, "digest": m.get("digest"), "size": m.get("size"),
                        "modified_at": m.get("modified_at"), "details": m.get("details")}
        return {"model": self.model, "available": False, "served_models": sorted(m.get("name", "") for m in models)}
