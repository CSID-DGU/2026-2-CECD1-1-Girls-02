"""The versioned frozen ACE-Gate package loads and matches its manifest (no data, no model calls)."""

import hashlib
import json
from pathlib import Path

from rag.evaluation.ace import frozen_gate as fg
from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import sev_integration as si

PKG = Path(__file__).resolve().parents[2] / "backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1"
CONFIG_SHA = "3897a8fa7979754db58bebb5f0e27d669a0d22f53c7819006c3279116f8ab252"


def test_package_loads_and_hashes_match():
    man = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    assert fg.sha256_file(PKG / "ace-gate-config.json") == CONFIG_SHA == man["config"]["sha256"]
    cfg = fg.load(PKG)
    assert tuple(cfg["feg"]["features"]) == tuple(lb.LR_FINAL)
    assert tuple(cfg["sev"]["risk_features"]) == tuple(si.FEATURES)
    assert (round(cfg["feg"]["t_low"], 3), round(cfg["feg"]["t_high"], 3), round(cfg["sev"]["t_call"], 3)) == (0.138, 0.206, 0.8)
    assert cfg["sev"]["prompt_version"] == "sev-v2" and cfg["sev"]["model"]["digest"] == man["sev"]["digest"]


def test_prompt_hash_matches_frozen_prompt():
    from rag.evaluation.ace import sev_benchmark as sb

    sb._backend()
    from app.ai.evidence_gate.sev.prompt import PROMPTS

    man = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(PROMPTS["sev-v2"].encode()).hexdigest() == man["sev"]["prompt_sha256"]
