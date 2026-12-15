"""Phase 5: the production ACE-Gate path (``app.ai.evidence_gate.runtime``) against the frozen Dev decisions.

* ``logic``    stored Phase 3-B ECM rows + chunk facts -> production ``decide_lite`` (FEG / CDC / P3 only)
* ``pipeline`` Dev dense-cache Top-5 hits -> production ``FeatureBuilder`` (shared BGE-M3, CPU) -> ``decide_lite``

Both compare decision, CDC-selected evidence, P3 call and S-risk with ``dev-decisions.jsonl`` written at freeze
time.  Dev only; nothing is fitted.  Output: one JSON summary (IDs and counts, no text).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace_labels import read_jsonl


def _backend():
    r3._backend()
    from app.ai.context import RetrievedChunk
    from app.ai.evidence_gate import ecm
    from app.ai.evidence_gate.runtime import frozen, gate
    from app.ai.evidence_gate.sev.prompt import PROMPTS

    return RetrievedChunk, ecm, frozen, gate, PROMPTS


def _compare(got: dict, want: dict) -> dict:
    keys = ("decision", "selected", "p3_call")
    mism = {k: sorted(q for q in want if got[q][k] != want[q][k]) for k in keys}
    rdiff = max(abs(got[q]["s_risk"] - want[q]["s_risk"]) for q in want)
    return {"questions": len(want), "mismatch": {k: len(v) for k, v in mism.items()}, "mismatch_ids": mism,
            "max_abs_risk_diff": rdiff, "identical": not any(mism.values()) and rdiff < 1e-9}


def _rec(lite) -> dict:
    return {"decision": str(lite.feg.decision), "selected": list(lite.cdc.selected), "p3_call": lite.p3_call, "s_risk": lite.s_risk}


def run(package: Path, idf: Path, frozen_dir: Path, phase3b: Path, cache: Path, doc_cache: Path | None, mode: str) -> dict:
    RetrievedChunk, ecm, frozen, gate, PROMPTS = _backend()
    model = frozen.load(package, idf, prompt_text=PROMPTS[frozen.PROMPT_VERSION])
    want = {r["id"]: r for r in read_jsonl(frozen_dir / "dev-decisions.jsonl")}
    items = {i["id"]: i for i in r3.load_cache(cache)}
    out = {"package": package.name, "config_sha256": model.config_sha256}
    if mode in ("logic", "both"):
        facts = json.loads((phase3b / "chunks.json").read_text(encoding="utf-8"))
        dense = np.load(phase3b / "chunk-dense.npy")
        dense /= np.linalg.norm(dense, axis=1, keepdims=True)
        got = {}
        for u in read_jsonl(phase3b / "ecm-dev.jsonl"):
            rows = sorted((ecm.EvidenceRow.from_dict(r) for r in u["rows"]), key=lambda r: r.rank)
            keys = {r.evidence_id: r.trace.get("cache_key", r.evidence_id) for r in rows}
            texts = {h["chunk_id"]: h["text"] for h in items[u["id"]]["hits"][:5]}
            sigs = {e: frozenset(tuple(x) if not isinstance(x, str) else x for x in facts[k]["signature"]) for e, k in keys.items()}
            sim = {(a, b): float(dense[facts[keys[a]]["dense_index"]] @ dense[facts[keys[b]]["dense_index"]]) for a in keys for b in keys if a != b}
            got[u["id"]] = _rec(gate.decide_lite(model, rows, texts, sigs, sim, len(u.get("query_constraints") or [])))
        out["logic"] = _compare(got, want)
    if mode in ("pipeline", "both"):
        from app.ai.evidence_gate.runtime.features import FeatureBuilder

        from rag.app.retrieval.dense import BgeM3Embedder
        from rag.app.semantic.multivector import MultiVectorEncoder

        emb = BgeM3Embedder()
        t0 = perf_counter()
        from app.ai.evidence_gate.runtime.service import resolve_revision

        def encoder():
            enc = MultiVectorEncoder.from_embedder(emb)
            enc.revision = enc.revision or resolve_revision(emb.model_name)
            return enc

        fb = FeatureBuilder(encoder, model.idf, doc_cache_path=doc_cache,
                            expected_revision=model.encoder_revision)
        fb.warmup()
        load_s = perf_counter() - t0
        old = {u["id"]: {r["evidence_id"]: r for r in u["rows"]} for u in read_jsonl(phase3b / "ecm-dev.jsonl")}
        got, diffs, lat, stats = {}, {"mv": 0.0, "sv1": 0.0, "dense": 0.0}, [], {}
        for q in want:
            i = items[q]
            hits = [RetrievedChunk(h["chunk_id"], h["text"], float(h["score"]), {**h["metadata"], "document_id": h["document_id"]}) for h in i["hits"][:5]]
            t0 = perf_counter()
            rf = fb.build(i["query"], hits, query_id=q)
            lite = gate.decide_lite(model, rf.rows, rf.texts, rf.signatures, rf.similarity(list(rf.texts)), rf.n_query_constraints)
            lat.append((perf_counter() - t0) * 1000)
            got[q] = _rec(lite)
            for k, v in rf.cache_stats.items():
                stats[k] = stats.get(k, 0) + v
            for r in rf.rows:
                o = old[q][r.evidence_id]["features"]
                for name, key in (("mv", ecm.MV), ("sv1", ecm.SV1), ("dense", ecm.DENSE)):
                    a, b = r.value(key), o.get(key, {}).get("value")
                    if a is not None and b is not None:
                        diffs[name] = max(diffs[name], abs(a - b))
        enc = fb._encoder
        model_obj = getattr(enc.model, "model", None)
        device = str(next(model_obj.parameters()).device) if model_obj is not None and hasattr(model_obj, "parameters") else None
        out["pipeline"] = {**_compare(got, want), "feature_max_abs_diff": diffs, "doc_cache_stats": stats,
                           "doc_cache_load_notes": fb.load_notes, "encoder_revision": enc.revision, "device": device,
                           "model_load_s": round(load_s, 2), "encode_calls": enc.encode_calls,
                           "gate_ms_per_question": {"mean": round(float(np.mean(lat)), 1), "p50": round(float(np.percentile(lat, 50)), 1),
                                                    "p95": round(float(np.percentile(lat, 95)), 1)}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--idf", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, required=True)
    ap.add_argument("--phase3b", type=Path, required=True)
    ap.add_argument("--cache-data", type=Path, required=True)
    ap.add_argument("--doc-cache", type=Path)
    ap.add_argument("--mode", choices=("logic", "pipeline", "both"), default="both")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rep = run(a.package, a.idf, a.frozen_dir, a.phase3b, a.cache_data, a.doc_cache, a.mode)
    text = json.dumps(rep, ensure_ascii=False, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            raise SystemExit("refusing to overwrite")
        a.out.write_text(text, encoding="utf-8")
    print(text[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
