"""Load and validate the frozen ACE-Gate package (Phase 4, 2026-12-15) once at start-up.

The package (``ace-gate-config.json`` + ``manifest.json``) is versioned under
``app/ai/evidence_gate/frozen/``.  The SV-1 IDF table is KB-derived and installed separately; its
identity is checked against the manifest (``corpus_sha256`` and a canonical hash of the df table).
Every mismatch raises :class:`FrozenModelError`; the caller decides the fallback (see ``gate``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.ai.evidence_gate.scope import IdfTable

CONFIG_SCHEMA = "ace-gate-frozen-config-0.1"
MANIFEST_SCHEMA = "ace-gate-deploy-manifest-0.1"
ALGORITHM = "ACE-Gate Lite + sev-v2 + P3@0.2 + E0"
FEG_FEATURES = ("mv", "sv1")
RISK_FEATURES = ("top", "margin_high", "margin_low", "gap12", "n_accepted", "n_docs_accepted", "mv_top", "sv1_top",
                 "mv_sv1_diff", "value_missing_top", "faq_gap_top", "n_constraints", "dense_top")
PROMPT_VERSION = "sev-v2"
POLICY = "P3@0.2"


class FrozenModelError(RuntimeError):
    """The frozen package is missing, altered or does not match this code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def df_canonical_sha256(idf: IdfTable) -> str:
    return hashlib.sha256(json.dumps(sorted((int(k), int(v)) for k, v in idf.df.items())).encode()).hexdigest()


@dataclass(frozen=True)
class Logistic:
    """Standardised logistic model, evaluated exactly as in the research code (numpy, same operation order)."""

    names: tuple[str, ...]
    weights: np.ndarray
    bias: float
    means: np.ndarray
    scales: np.ndarray

    def __call__(self, x: list[float]) -> float:
        z = self.bias + ((np.asarray(x, dtype=float) - self.means) / self.scales) @ self.weights
        return float(1 / (1 + np.exp(-z)))


@dataclass(frozen=True)
class FrozenAceGate:
    version: str                    # package folder name, e.g. ace-gate-20261215-v1
    config_sha256: str
    feg: Logistic
    t_low: float
    t_high: float
    near_duplicate: float
    risk: Logistic
    t_call: float
    prompt_version: str
    prompt_sha256: str
    sev_model: str
    sev_digest: str
    encoder_revision: str | None
    idf: IdfTable

    def trace_info(self) -> dict[str, Any]:
        return {"algorithm": ALGORITHM, "frozen_version": self.version, "config_sha256": self.config_sha256[:16],
                "prompt_version": self.prompt_version, "t_low": self.t_low, "t_high": self.t_high, "t_call": self.t_call}


def _logistic(names, weights, bias, means, scales, expected: tuple[str, ...], what: str) -> Logistic:
    if tuple(names) != expected:
        raise FrozenModelError(f"{what}_feature_schema_mismatch")
    if not (len(weights) == len(means) == len(scales) == len(expected)):
        raise FrozenModelError(f"{what}_parameter_length_mismatch")
    if any(float(s) <= 0 for s in scales):
        raise FrozenModelError(f"{what}_invalid_scale")
    return Logistic(tuple(names), np.array(weights, dtype=float), float(bias), np.array(means, dtype=float), np.array(scales, dtype=float))


def load(package: Path, idf_path: Path | None, *, prompt_text: str | None = None) -> FrozenAceGate:
    """``prompt_text``: the sev-v2 prompt of this code base (hash-checked against the manifest)."""
    cfg_path, man_path = package / "ace-gate-config.json", package / "manifest.json"
    for p in (cfg_path, man_path):
        if not p.is_file():
            raise FrozenModelError(f"missing_file:{p.name}")
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        raw = cfg_path.read_bytes()
        cfg = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise FrozenModelError("unreadable_package") from exc
    if man.get("schema") != MANIFEST_SCHEMA or cfg.get("schema") != CONFIG_SCHEMA:
        raise FrozenModelError("schema_version_mismatch")
    if cfg.get("status") != "FROZEN":
        raise FrozenModelError("config_not_frozen")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != man.get("config", {}).get("sha256"):
        raise FrozenModelError("config_hash_mismatch")
    try:
        f, s = cfg["feg"], cfg["sev"]
        feg = _logistic(f["features"], f["weights"], f["bias"], f["means"], f["scales"], FEG_FEATURES, "feg")
        risk = _logistic(s["risk_features"], s["risk_weights"], s["risk_bias"], s["risk_means"], s["risk_scales"], RISK_FEATURES, "risk")
        t_low, t_high, t_call = float(f["t_low"]), float(f["t_high"]), float(s["t_call"])
        near_dup = float(cfg["cdc"]["near_duplicate"])
        if not cfg["cdc"]["dedupe"]:
            raise FrozenModelError("cdc_setting_mismatch")
        if s["prompt_version"] != PROMPT_VERSION or s["policy"] != POLICY or not str(s["evidence_mode"]).startswith("E0"):
            raise FrozenModelError("sev_setting_mismatch")
        prompt_sha = man["sev"]["prompt_sha256"]
        model, model_digest = s["model"]["name"], s["model"]["digest"]
        if model_digest != man["sev"]["digest"]:
            raise FrozenModelError("sev_digest_mismatch")
        idf_m = man["sv1"]["idf"]
        encoder = str(man["multivector"]["encoder"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FrozenModelError("config_field_missing") from exc
    if not t_low <= t_high:
        raise FrozenModelError("threshold_order_invalid")
    if prompt_text is not None and hashlib.sha256(prompt_text.encode()).hexdigest() != prompt_sha:
        raise FrozenModelError("prompt_hash_mismatch")
    if idf_path is None or not idf_path.is_file():
        raise FrozenModelError("missing_file:idf")
    try:
        idf = IdfTable.load(idf_path)
    except (OSError, ValueError, KeyError) as exc:
        raise FrozenModelError("unreadable_idf") from exc
    if idf.corpus_sha256 != idf_m["corpus_sha256"] or df_canonical_sha256(idf) != idf_m["df_canonical_sha256"]:
        raise FrozenModelError("idf_hash_mismatch")
    if idf.tokenizer_id != idf_m["tokenizer_id"] or idf.tokenizer_revision != idf_m["tokenizer_revision"]:
        raise FrozenModelError("idf_tokenizer_mismatch")
    revision = encoder.split("@", 1)[1] if "@" in encoder else None
    return FrozenAceGate(package.name, digest, feg, t_low, t_high, near_dup, risk, t_call, PROMPT_VERSION, prompt_sha,
                         model, model_digest, revision, idf)
