"""ACE-Gate Phase 4: fit the candidate configuration on the whole Dev set and describe it (freeze preparation).

Default is a dry run: everything is fitted and summarised on stdout, nothing is written.  ``--write DIR`` stores
``ace-gate-config.json`` (weights, thresholds, rules); it refuses an existing non-empty directory.  Writing is the
freeze step and is done only after the user approves it.  Test / Blind data are never read.

Fitting rules (identical to the Phase 4 group-CV evaluation, applied to all Dev questions):
* FEG-LR(MV+SV1): logistic regression on Top-5 official rows (y = document in the reviewed GT relevant set),
  thresholds by ``lite_benchmark.fit_thresholds`` (t_low = adoption-max MV rule, t_high = FAR_AUTO bound).
* risk model inputs: FEG decisions of every Dev question from a 5-fold *group* CV (out-of-fold), never from the
  model fitted on the question itself; S-risk LR (class-balanced, C=1) on the out-of-fold SUFFICIENT questions.
* call threshold: UNCERTAIN always; remaining budget (``budget`` x questions - UNCERTAIN) = top S-risk SUFFICIENT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import group_cv as gc
from rag.evaluation.ace import lite_benchmark as lb
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace import sev_integration as si
from rag.evaluation.ace.scope_benchmark import FOLDS

SCHEMA = "ace-gate-frozen-config-0.1"
FREEZE_SEED = 20261215
MODEL = {"name": "gemma3:12b", "digest": "b92b218582c521ba287f38f1d6057dcd3c6cbff036f13cac97b5d861f5e58ec3",
         "options": {"endpoint": "/api/generate", "format": "json", "think": False, "temperature": 0, "stream": False,
                     "timeout_seconds": 90.0, "max_attempts": 1, "concurrency": 1}}


def fit(cache: Path, gt: Path, phase3b: Path, budget: float) -> dict[str, Any]:
    if any(x in gt.name.lower() for x in ("test", "blind")) or any(x in cache.name.lower() for x in ("test", "blind")):
        raise SystemExit("Dev only")
    from sklearn.linear_model import LogisticRegression

    items = r3.load_cache(cache)
    gmap = gc.group_of(gt, [i["id"] for i in items])
    folds_fn = gc.make_group_folds(gmap)
    arm = si.LITE_ARM
    mm.folds = folds_fn
    try:
        lite = si.Lite(cache, gt, phase3b)  # builds ECM matrix (its CV run is not used here)
    finally:
        mm.folds = gc.ORIGINAL_FOLDS
    allm = np.ones(len(items), bool)
    s, risk, fitted = lb.score_risk(lite.M, arm, lite.rel, allm)
    th = lb.fit_thresholds(lite.gate, s, risk, allm, arm.far_auto)
    # out-of-fold FEG decisions for the risk model
    inner = folds_fn(items, FOLDS, FREEZE_SEED)
    rows = {}
    for j in range(FOLDS):
        tr = np.array([inner[i["id"]] != j for i in items])
        s2, r2, _ = lb.score_risk(lite.M, arm, lite.rel, tr)
        th2 = lb.fit_thresholds(lite.gate, s2, r2, tr, arm.far_auto)
        for a, (i, u) in enumerate(zip(items, lite.units, strict=True)):
            if inner[i["id"]] == j:
                res, sel = lb.decide_unit(u, s2[a], r2[a], th2, arm, lite.ctx, lite.ctx.texts)
                rows[i["id"]] = (si.runtime_features(u, res, th2), res, sel, a)
    sq = [q for q, v in rows.items() if str(v[1].decision) == "SUFFICIENT"]
    X = np.array([[rows[q][0][n] for n in si.FEATURES] for q in sq])
    y = np.array([si._auto_outcome(items[rows[q][3]], lite.gate, lite.units[rows[q][3]], rows[q][2].selected)
                  not in ("clean", "accepted_with_unlabeled") for q in sq])
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    rs = clf.predict_proba((X - mu) / sd)[:, 1]
    n_unc = sum(str(v[1].decision) == "UNCERTAIN" for v in rows.values())
    off = {q for q, v in rows.items() if any(r.official_eligible for r in lite.units[v[3]].rows)}
    ranked = sorted((float(r), q) for r, q in zip(rs, sq, strict=True) if q in off)[::-1]
    extra = max(0, int(round(budget * len(items))) - n_unc)
    t_call = ranked[extra - 1][0] if 0 < extra <= len(ranked) else (math.inf if extra == 0 else -math.inf)
    m = fitted["model"]
    mem = []  # decisions of the in-memory fitted objects (sklearn predict_proba), compared after reload
    for a, (i, u) in enumerate(zip(items, lite.units, strict=True)):
        res, sel = lb.decide_unit(u, s[a], risk[a], th, arm, lite.ctx, lite.ctx.texts)
        f = si.runtime_features(u, res, th)
        r_mem = float(clf.predict_proba(((np.array([[f[n] for n in si.FEATURES]]) - mu) / sd))[0, 1])
        d = str(res.decision)
        o = any(r.official_eligible for r in u.rows)
        mem.append({"id": i["id"], "decision": d, "selected": list(sel.selected), "s_risk": round(r_mem, 12),
                    "p3_call": o and (d == "UNCERTAIN" or (d == "SUFFICIENT" and r_mem >= t_call))})
    groups_sha = hashlib.sha256(json.dumps(sorted(gmap.items())).encode()).hexdigest()
    return {"_dev_decisions": sorted(mem, key=lambda r: r["id"]), "_groups_sha256": groups_sha, 
        "schema": SCHEMA, "status": "NOT FROZEN unless written with --write after approval",
        "data": {"split": "dev", "questions": len(items), "groups": len(set(gmap.values())), "gt": gt.name, "dense_cache": cache.name},
        "retrieval": {"kb": "official FAQ / policy documents (Phase 3 dense cache)", "top_k": lb.TOP_K, "embedding": "BAAI/bge-m3 (dense + multi-vector)"},
        "feg": {"model": "FEG-LR", "features": list(m.names), "weights": list(m.weights), "bias": m.bias, "means": list(m.means),
                "scales": list(m.scales), "C": m.l2, "version": m.version, "t_low": th["t_low"], "t_high": th["t_high"], "far_auto": arm.far_auto,
                "threshold_rule": "t_low: MV adoption-max rule on Dev; t_high: lowest candidate with Dev auto FAR <= far_auto",
                "train_auto_adoption_frr_far": th["train_auto"]},
        "cdc": {"dedupe": True, "near_duplicate": lb.NEAR_DUP},
        "sev": {"prompt_version": "sev-v2", "evidence_mode": "E0 (official Top-5)", "model": MODEL,
                "policy": f"P3@{budget}", "risk_features": list(si.FEATURES), "risk_weights": list(map(float, clf.coef_[0])),
                "risk_bias": float(clf.intercept_[0]), "risk_means": list(map(float, mu)), "risk_scales": list(map(float, sd)),
                "risk_target": "FEG SUFFICIENT whose auto answer does not adopt a relevant document",
                "call_rule": "UNCERTAIN (with official evidence) always; SUFFICIENT if S-risk >= t_call; INSUFFICIENT never",
                "t_call": t_call, "dev_oof_counts": {"uncertain": n_unc, "sufficient": len(sq), "sufficient_called_at_t_call": extra}},
        "fusion": {"no_call": "FEG decision and CDC evidence", "sev_SUFFICIENT": "SUFFICIENT only with quote-verified evidence inside the sent set, else UNCERTAIN",
                   "sev_INSUFFICIENT": "INSUFFICIENT", "sev_UNCERTAIN_or_INVALID": "UNCERTAIN (hold)",
                   "transport_error_or_timeout": "UNCERTAIN (hold); no retry", "server_unavailable": "UNCERTAIN for calls that were required (fail-safe)"},
    }


ROOT = Path(__file__).resolve().parents[3]
SCOPE_RUN = ROOT / "data/evaluation/runs/20261214T132535Z-ace-phase3-scope"
CODE = ("backend/app/ai/evidence_gate/feg.py", "backend/app/ai/evidence_gate/cdc.py", "backend/app/ai/evidence_gate/ecm.py",
        "backend/app/ai/evidence_gate/scope/validator.py", "backend/app/ai/evidence_gate/scope/idf.py",
        "backend/app/ai/evidence_gate/sev/prompt.py", "backend/app/ai/evidence_gate/sev/response_validation.py",
        "backend/app/ai/evidence_gate/sev/verifier.py", "backend/app/ai/evidence_gate/sev/client.py",
        "backend/app/ai/evidence_gate/sev/integration.py", "backend/app/ai/context.py", "rag/app/semantic/multivector.py",
        "rag/evaluation/ace/lite_features.py", "rag/evaluation/ace/lite_benchmark.py", "rag/evaluation/ace/sev_integration.py",
        "rag/evaluation/ace/group_cv.py", "rag/evaluation/ace/freeze_prep.py", "rag/evaluation/ace/frozen_gate.py",
        "rag/evaluation/experiment_r3.py")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def manifest(a, cfg, groups_sha: str) -> dict[str, Any]:
    from dataclasses import asdict

    from app.ai.evidence_gate.scope import ScopeConfig
    from app.ai.evidence_gate.sev.prompt import PROMPTS

    from rag.evaluation.compare_live_bm25 import read_settings

    ecm_first = json.loads((a.phase3b / "ecm-dev.jsonl").open(encoding="utf-8").readline())
    settings = read_settings(ROOT / ".env")
    kb = ROOT.parent / "evoc-gt/data/evaluation"
    return {
        "schema": "ace-gate-freeze-manifest-0.1", "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "ACE-Gate Lite (FEG-LR(MV+SV1) + CDC) + sev-v2 + P3@0.2 + E0", "random_seed": FREEZE_SEED,
        "approval": "user approval 2026-12-15 (Phase 4 Part 2)", "test_or_blind_read_before_freeze": False,
        "files": {p.name: _sha(p) for p in sorted(a.write.iterdir()) if p.name != "freeze-manifest.json"},
        "training_data": {"gt_dev": _sha(a.gt), "dense_cache": _sha(a.cache_data), "ecm_dev": _sha(a.phase3b / "ecm-dev.jsonl"),
                          "chunks_json": _sha(a.phase3b / "chunks.json"), "chunk_dense_npy": _sha(a.phase3b / "chunk-dense.npy"),
                          "question_groups": groups_sha, "questions": cfg["data"]["questions"], "groups": cfg["data"]["groups"]},
        "kb": {"official_texts_jsonl": _sha(kb / "official_texts.jsonl"), "official_document_ids_txt": _sha(kb / "official_document_ids.txt"),
               "chroma_collection": getattr(settings, "collection_name", None) or getattr(settings, "collection", None),
               "note": "retrieval reads the shared Chroma collection read-only; hosts are not recorded"},
        "retrieval": {"embedding_model": settings.embedding_model, "official_filter": "experiment_r3.FILTER (official access filter)",
                      "candidates": "experiment_r3.CANDIDATES", "top_k": lb.TOP_K},
        "multivector": {"encoder": ecm_first["rows"][0]["versions"]["encoder"], "ecm_versions": ecm_first["rows"][0]["versions"]},
        "sv1": {"scope_config": asdict(ScopeConfig()), "idf_json_sha256": _sha(SCOPE_RUN / "idf.json")},
        "sev": {"prompt_version": "sev-v2", "prompt_sha256": hashlib.sha256(PROMPTS["sev-v2"].encode()).hexdigest(),
                "model": MODEL["name"], "digest": MODEL["digest"], "options": MODEL["options"], "evidence_composer": "E0: official Top-5 kept by build_official_context"},
        "code": {"git_head": _git("rev-parse", "HEAD"), "git_status_porcelain": _git("status", "--porcelain").splitlines(),
                 "sha256": {p: _sha(ROOT / p) for p in CODE if (ROOT / p).exists()}},
        "runtime": {"python": platform.python_version(), "machine": platform.machine()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-data", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--phase3b", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=0.2)
    ap.add_argument("--write", type=Path, help="freeze: write ace-gate-config.json here (only after approval)")
    a = ap.parse_args(argv)
    cfg = fit(a.cache_data, a.gt, a.phase3b, a.budget)
    if a.write:
        if a.write.exists() and any(a.write.iterdir()):
            raise SystemExit(f"{a.write} is not empty")
        a.write.mkdir(parents=True, exist_ok=True)
        dev_dec, groups_sha = cfg.pop("_dev_decisions"), cfg.pop("_groups_sha256")
        cfg["status"] = "FROZEN"
        (a.write / "ace-gate-config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        (a.write / "dev-decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev_dec), encoding="utf-8")
        from app.ai.evidence_gate.sev.prompt import PROMPTS

        (a.write / "sev-v2-prompt.txt").write_text(PROMPTS["sev-v2"], encoding="utf-8")
        man = manifest(a, cfg, groups_sha)
        (a.write / "freeze-manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"manifest_sha256": _sha(a.write / "freeze-manifest.json"), "config_sha256": _sha(a.write / "ace-gate-config.json")}))
    else:
        cfg.pop("_dev_decisions"), cfg.pop("_groups_sha256")
    print(json.dumps({"dry_run": not a.write, "feg": {k: cfg["feg"][k] for k in ("features", "t_low", "t_high", "train_auto_adoption_frr_far")},
                      "sev": {k: cfg["sev"][k] for k in ("policy", "t_call", "dev_oof_counts")}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
