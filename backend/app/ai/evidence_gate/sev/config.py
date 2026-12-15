"""SEV LLM settings from the environment (no address in code).

The Cloudflare / GPU-server address changes, so SEV reads it at run time:

* ``SEV_LLM_BASE_URL``  falls back to ``OLLAMA_BASE_URL`` (the project setting)
* ``SEV_LLM_MODEL``     falls back to ``OLLAMA_MODEL``
* ``SEV_LLM_TIMEOUT_SECONDS`` (default 90), ``SEV_LLM_MAX_ATTEMPTS`` (default 1, at most 3)

``app.core.config`` is not changed: SEV has its own optional overrides so the answer-generation
model of the Local LLM owner is never switched by an SEV experiment.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

MAX_ATTEMPTS_CAP = 3


@dataclass(frozen=True)
class SevConfig:
    base_url: str
    model: str
    timeout_seconds: float = 90.0
    max_attempts: int = 1

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("SEV LLM base URL must start with http:// or https://")
        if not self.model.strip():
            raise ValueError("SEV LLM model must be set")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout must be positive")
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS_CAP:
            raise ValueError(f"max_attempts must be 1..{MAX_ATTEMPTS_CAP}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SevConfig:
        env = os.environ if env is None else env

        def pick(*keys: str) -> str | None:
            for k in keys:
                v = env.get(k)
                if v and v.strip():
                    return v.strip()
            return None

        base = pick("SEV_LLM_BASE_URL", "OLLAMA_BASE_URL")
        model = pick("SEV_LLM_MODEL", "OLLAMA_MODEL")
        if not base or not model:
            raise ValueError("set SEV_LLM_BASE_URL/SEV_LLM_MODEL (or OLLAMA_BASE_URL/OLLAMA_MODEL)")
        return cls(base_url=base.rstrip("/"), model=model,
                   timeout_seconds=float(pick("SEV_LLM_TIMEOUT_SECONDS") or 90.0),
                   max_attempts=int(pick("SEV_LLM_MAX_ATTEMPTS") or 1))


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a dotenv file (same rule as ``experiment_r3``); the process environment wins."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                values[k.strip()] = v.strip()
    return {**values, **{k: v for k, v in os.environ.items() if k.startswith(("SEV_LLM_", "OLLAMA_"))}}
