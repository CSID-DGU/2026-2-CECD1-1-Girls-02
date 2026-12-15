"""ACE-Gate Phase 3-B: build ECM (evidence feature matrix) rows for Dev, counterfactual and xdoc units.

One pass on CPU: encode each question once (dense + multi-vector), align it against cached chunk
vectors, run Scope (SV-1), Constraint-Lite and Answerability-Lite, check official eligibility with the
unchanged ``build_official_context``.  Output (git-ignored run dir):

* ``ecm-{dev,cf,xdoc}.jsonl``   ECM rows per unit (feature values with status / kind)
* ``chunks.json``               per-chunk facts: tokens, eligibility, constraint signature, dense vector index
* ``chunk-dense.npy``           dense vectors (for CDC near-duplicate checks)
* ``feature-info.json``         timings, equivalence with Phase 3.2a, missing-state counts

No evaluation label is read here except to build the counterfactual units (their text and query only).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from rag.evaluation import experiment_ace as ea
from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace.matcher_benchmark import _labels
from rag.evaluation.ace.scope_benchmark import _backend_scope, _peak_mb, _stats, _w
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-lite-features-0.1"
TOP_K = ea.TOP_K


def _backend_lite():
    r3._backend()
    from app.ai.evidence_gate import answerability_lite as al
    from app.ai.evidence_gate import constraint_lite as cl
    from app.ai.evidence_gate import ecm

    return ecm, cl, al


def _eligible(ctx, hit: Mapping[str, Any]) -> bool | None:
    if hit.get("metadata") is None:
        return None
    return bool(ctx.build_official_context(ea._chunks([{"score": 0.0, **hit}]), max_chunks=TOP_K).selected_chunk_ids)  # score unused by eligibility


def _part_score(sims: np.ndarray, offsets, span: tuple[int, int]) -> float | None:
    cols = [j for j, o in enumerate(offsets) if o is not None and o[0] >= span[0] and o[1] <= span[1]]
    if not cols:
        return None
    return float(sims[:, cols].max(axis=1).mean())


def units_of(items, cf_rows, xdoc_rows) -> list[dict[str, Any]]:
    by_chunk = {h["chunk_id"]: h for i in items for h in i["hits"][:TOP_K]}
    rank_of = {(i["id"], h["chunk_id"]): k + 1 for i in items for k, h in enumerate(i["hits"][:TOP_K])}
    units = [{"kind": "dev", "id": i["id"], "query": i["query"],
              "chunks": [{**h, "key": h["chunk_id"], "rank": k + 1} for k, h in enumerate(i["hits"][:TOP_K])]} for i in items]
    for r in cf_rows:
        base = by_chunk[r["base_chunk_id"]]
        units.append({"kind": "cf", "id": r["cf_id"], "query_id": r["query_id"], "query": r["query"], "chunks": [{
            "chunk_id": r["cf_id"], "key": f"{r['base_chunk_id']}#cf:{r['variant_type']}:{r['query_id']}",
            "document_id": base["document_id"], "text": r["text"], "metadata": base["metadata"],
            "rank": rank_of[(r["query_id"], r["base_chunk_id"])]}]})
    for x in xdoc_rows:
        chunks = []
        for k, d in enumerate(x["evidence_documents"]):
            known = by_chunk.get(d["chunk_id"])
            cid = d["chunk_id"] or d["document_id"]  # synthetic xdoc documents have no chunk id
            chunks.append({"chunk_id": cid, "key": cid, "document_id": d["document_id"], "text": d["text"],
                           "metadata": known["metadata"] if known and known["text"] == d["text"] else None,
                           "origin": d["origin"], "rank": k + 1})
        units.append({"kind": "xdoc", "id": x["case_id"], "query": x["query"], "chunks": chunks})
    return units


def build(cache_path: Path, gt_path: Path, labels: Path | None, scope_run: Path, xdoc_path: Path | None, out: Path, device: str = "cpu",
          frozen_test: bool = False) -> dict[str, Any]:
    """``frozen_test`` (Phase 4 Part 2 only, after the freeze): same feature code on a held-out cache, no CF / xdoc units."""
    if not frozen_test and ("test" in gt_path.name.lower() or "test" in cache_path.name.lower()):
        raise SystemExit("Phase 3-B is Dev only")
    from rag.app.semantic.multivector import (
        DocumentVectorCache,
        MultiVectorEncoder,
        align,
    )

    ecm, cl, al = _backend_lite()
    IdfTable, ScopeConfig, assess, *_ = _backend_scope()
    _, ctx = r3._backend()
    items = r3.load_cache(cache_path)
    gt_ids = {r["id"] for r in read_jsonl(gt_path)}
    if {i["id"] for i in items} - gt_ids:
        raise SystemExit("cache contains ids outside the given GT split")
    cf_rows = _labels(labels, "counterfactual_dev.jsonl") if labels else []
    xdoc_rows = read_jsonl(xdoc_path) if xdoc_path else []
    units = units_of(items, cf_rows, xdoc_rows)

    enc = MultiVectorEncoder(device=device)
    info = enc.load()
    idf = IdfTable.load(scope_run / "idf.json")
    if idf.check(tokenizer_id="BAAI/bge-m3", tokenizer_revision=enc.revision):
        raise SystemExit("IDF table does not match the encoder")
    cache = DocumentVectorCache(enc, on_miss="encode")
    problems = cache.load(scope_run / "mv-doc-cache-dev.npz")
    if problems:
        raise SystemExit(f"doc cache not usable: {problems}")
    loaded = len(cache.entries)
    xdoc_chunks = [{"chunk_id": c["key"], "text": c["text"]} for u in units if u["kind"] == "xdoc" for c in u["chunks"]]
    pre = cache.precompute(xdoc_chunks)  # only chunks not already cached (xdoc pool); encoded once, offline
    tok = enc.model.tokenizer

    # per-chunk facts (index-time work: computed once per chunk text)
    chunk_facts: dict[str, dict[str, Any]] = {}
    t_doc = []
    for u in units:
        for c in u["chunks"]:
            if c["key"] in chunk_facts:
                continue
            t0 = perf_counter()
            cons = cl.extract(c["text"])
            is_faq = str(c["document_id"]).startswith("faq:")
            seg, seg_status, seg_note = al.faq_segments(c["text"], is_faq=is_faq)
            t_doc.append((perf_counter() - t0) * 1000)
            chunk_facts[c["key"]] = {"constraints": cons, "signature": cl.constraint_signature(cons), "segments": seg,
                                     "seg_status": seg_status, "seg_note": seg_note, "eligible": _eligible(ctx, c),
                                     "tokens": len(tok(c["text"], truncation=False)["input_ids"]), "chars": len(c["text"])}

    sv_cfg = ScopeConfig()
    rows_out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    timing: dict[str, list[float]] = defaultdict(list)
    equiv = []
    status_counts: Counter = Counter()
    old = {}
    for r in read_jsonl(scope_run / "alignments-dev.jsonl"):
        for d in r["alignments"]:
            old[(r["id"], d["chunk_id"] if r["kind"] == "dev" else r["id"])] = d["relevance_score"]
    enc.encode(["warmup"])
    versions = {"encoder": f"bge-m3@{enc.revision}", "idf": "ace-idf-0.1", "ecm": ecm.ECM_VERSION, "features": SCHEMA}
    for u in units:
        t0 = perf_counter()
        qa = cl.analyze_query(u["query"])
        t_qre = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        q = enc.encode([u["query"]])[0]
        t_enc = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        rows = []
        for c in u["chunks"]:
            d, warn = cache.get(c["key"], c["text"])
            f = chunk_facts[c["key"]]
            sims = q.vectors @ d.vectors.T
            a = align(q, d, chunk_id=c["chunk_id"], model_revision=enc.revision, warnings=warn)
            sv = assess(a, idf, sv_cfg)
            qn = float(np.linalg.norm(q.dense)) * float(np.linalg.norm(d.dense))
            feats = {
                ecm.DENSE: ecm.measured(float(q.dense @ d.dense) / qn, ecm.FeatureKind.SCORE),
                ecm.MV: ecm.measured(a.relevance_score, ecm.FeatureKind.SCORE),
                ecm.SV1: ecm.measured(sv.weighted_relevance_score, ecm.FeatureKind.SCORE) if sv.weighted_relevance_score is not None
                else ecm.missing(ecm.FeatureStatus.UNKNOWN, ecm.FeatureKind.SCORE, "no content token"),
                ecm.OFFICIAL: ecm.measured(f["eligible"], ecm.FeatureKind.FACT) if f["eligible"] is not None
                else ecm.missing(ecm.FeatureStatus.UNSUPPORTED, ecm.FeatureKind.FACT, "no KB metadata for this chunk"),
            }
            seg = f["segments"]
            qs = _part_score(sims, d.offsets, seg.question) if seg else None
            as_ = _part_score(sims, d.offsets, seg.answer) if seg else None
            feats.update(al.answerability_features(seg, f["seg_status"], f["seg_note"], qs, as_))
            feats.update(cl.constraint_features(qa.explicit_constraints, f["constraints"]))
            for k, v in feats.items():
                status_counts[(u["kind"], k, str(v.status))] += 1
            row = ecm.EvidenceRow(query_id=u["id"], evidence_id=c["chunk_id"], document_id=c["document_id"], rank=c["rank"],
                                  score_type="dense_cosine|colbert_mean_max_dot|idf_weighted_max_dot", features=feats,
                                  truncated=bool(d.truncated or q.truncated), failures=list(warn),
                                  trace={"cache_key": c["key"], "faq_question_span": seg.question if seg else None,
                                         "faq_answer_span": seg.answer if seg else None,
                                         "weak_alignment_tokens": [w.query_token for w in sv.weak_alignment_tokens],
                                         "origin": c.get("origin", "official_kb")},
                                  versions=versions)
            rows.append(row.to_dict())
            if (u["id"], c["chunk_id"]) in old:
                equiv.append(abs(old[(u["id"], c["chunk_id"])] - a.relevance_score))
        t_rows = (perf_counter() - t0) * 1000
        if u["kind"] == "dev":
            timing["qre_query_ms"].append(t_qre)
            timing["query_encode_ms"].append(t_enc)
            timing["features_top5_ms"].append(t_rows)
        rows_out[u["kind"]].append({"kind": u["kind"], "id": u["id"], "query_id": u.get("query_id", u["id"]),
                                    "query_constraints": [x.to_dict() for x in qa.explicit_constraints], "rows": rows})
    for kind, rs in rows_out.items():
        _w(out / f"ecm-{kind}.jsonl", rs)
    keys = sorted(cache.entries)
    np.save(out / "chunk-dense.npy", np.stack([cache.entries[k].dense for k in keys]))
    facts = {k: {"dense_index": keys.index(k), "tokens": f["tokens"], "chars": f["chars"], "eligible": f["eligible"],
                 "signature": sorted(map(list, f["signature"])), "faq_split": str(f["seg_status"]),
                 "constraint_types": dict(Counter(str(c.constraint_type) for c in f["constraints"]))}
             for k, f in chunk_facts.items()}
    (out / "chunks.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    rep = {"schema": SCHEMA, "model": info, "units": dict(Counter(u["kind"] for u in units)),
           "doc_cache": {"loaded": loaded, "xdoc_precompute": pre, "lookup_stats": cache.stats},
           "phase3_2a_equivalence": {"pairs": len(equiv), "max_abs_diff": max(equiv) if equiv else None},
           "timing_ms_per_dev_question": {k: _stats(v) for k, v in timing.items()},
           "doc_facts_ms_per_chunk": _stats(t_doc), "peak_rss_mb": round(_peak_mb(), 1),
           "feature_status": {f"{k}|{f}|{s}": n for (k, f, s), n in sorted(status_counts.items())}}
    (out / "feature-info.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--scope-run", type=Path, required=True)
    p.add_argument("--xdoc", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rep = build(a.cache, a.gt, a.labels, a.scope_run, a.xdoc, a.out)
    print(json.dumps({k: rep[k] for k in ("units", "doc_cache", "phase3_2a_equivalence", "timing_ms_per_dev_question")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
