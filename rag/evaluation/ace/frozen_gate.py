"""ACE-Gate frozen configuration: apply it (FEG-LR + CDC + P3 call rule) and verify a reload.

The frozen ``ace-gate-config.json`` is the only source of weights and thresholds here; nothing is fitted.
``verify`` recomputes the Dev decisions from the stored file and compares them with the decisions recorded at
freeze time (``dev-decisions.jsonl``) -> identical decisions / calls are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import sev_integration as si


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder: Path) -> dict[str, Any]:
    cfg = json.loads((folder / "ace-gate-config.json").read_text(encoding="utf-8"))
    if cfg.get("status") != "FROZEN":
        raise SystemExit("config is not frozen")
    return cfg


def feg_model(cfg: dict[str, Any]):
    _, feg, *_ = lb._backend()
    f = cfg["feg"]
    return feg.LogisticModel(tuple(f["features"]), tuple(f["weights"]), float(f["bias"]), tuple(f["means"]), tuple(f["scales"]), float(f["C"]))


def risk_score(cfg: dict[str, Any], feats: dict[str, float]) -> float:
    s = cfg["sev"]
    x = (np.array([feats[n] for n in s["risk_features"]]) - np.array(s["risk_means"])) / np.array(s["risk_scales"])
    return float(1 / (1 + np.exp(-(float(x @ np.array(s["risk_weights"])) + float(s["risk_bias"])))))


def decide(cfg: dict[str, Any], units, M, ctx) -> dict[str, dict[str, Any]]:
    """Frozen FEG/CDC decision, S-risk and P3 call flag per unit (runtime signals only, no labels)."""
    arm = si.LITE_ARM
    if tuple(cfg["feg"]["features"]) != tuple(arm.lr_features):
        raise SystemExit("frozen FEG features differ from the Lite arm")
    s, risk, _ = lb.score_risk(M, arm, np.zeros_like(M.elig), np.zeros(len(units), bool), {"model": feg_model(cfg)})
    th = {"t_low": cfg["feg"]["t_low"], "t_high": cfg["feg"]["t_high"]}
    out = {}
    for a, u in enumerate(units):
        res, sel = lb.decide_unit(u, s[a], risk[a], th, arm, ctx, ctx.texts)
        f = si.runtime_features(u, res, th)
        rs = risk_score(cfg, f)
        off = any(r.official_eligible for r in u.rows)
        d = str(res.decision)
        call = off and (d == "UNCERTAIN" or (d == "SUFFICIENT" and rs >= cfg["sev"]["t_call"]))
        out[u.id] = {"decision": d, "selected": list(sel.selected), "accepted": list(res.accepted), "s_risk": rs, "official": off,
                     "p3_call": call, "p1_call": off and d == "UNCERTAIN", "features": f, "res": res, "sel": sel}
    return out


def record(dec: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"id": q, "decision": v["decision"], "selected": v["selected"], "s_risk": round(v["s_risk"], 12), "p3_call": v["p3_call"]}
            for q, v in sorted(dec.items())]


def verify(folder: Path, cache: Path, gt: Path, phase3b: Path) -> dict[str, Any]:
    cfg = load(folder)
    lite = si.Lite(cache, gt, phase3b)
    got = {r["id"]: r for r in record(decide(cfg, lite.units, lite.M, lite.ctx))}
    want = {json.loads(line)["id"]: json.loads(line) for line in (folder / "dev-decisions.jsonl").read_text(encoding="utf-8").splitlines()}
    diff = {k: [q for q in want if got[q][k] != want[q][k]] for k in ("decision", "selected", "p3_call")}
    rdiff = max(abs(got[q]["s_risk"] - want[q]["s_risk"]) for q in want)
    return {"questions": len(want), "mismatch": {k: len(v) for k, v in diff.items()}, "max_abs_risk_diff": rdiff,
            "identical": not any(diff.values()) and rdiff < 1e-9, "config_sha256": sha256_file(folder / "ace-gate-config.json")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--cache-data", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--phase3b", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(verify(a.frozen, a.cache_data, a.gt, a.phase3b), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
