"""Synthetic checks for the frozen ACE-Gate configuration helpers (no GT, no KB text)."""

import json
import math

import pytest

from rag.evaluation.ace import frozen_gate as fg


def _cfg(status="FROZEN"):
    return {"status": status, "sev": {"risk_features": ["a", "b"], "risk_means": [1.0, 0.0], "risk_scales": [2.0, 1.0],
                                      "risk_weights": [1.0, -2.0], "risk_bias": 0.5, "t_call": 0.8}}


def test_risk_score_is_standardised_logistic():
    z = ((3.0 - 1.0) / 2.0) * 1.0 + (0.25 / 1.0) * -2.0 + 0.5
    assert fg.risk_score(_cfg(), {"a": 3.0, "b": 0.25}) == pytest.approx(1 / (1 + math.exp(-z)))


def test_load_refuses_unfrozen(tmp_path):
    (tmp_path / "ace-gate-config.json").write_text(json.dumps(_cfg("draft")), encoding="utf-8")
    with pytest.raises(SystemExit):
        fg.load(tmp_path)
    (tmp_path / "ace-gate-config.json").write_text(json.dumps(_cfg()), encoding="utf-8")
    assert fg.load(tmp_path)["sev"]["t_call"] == 0.8
