"""Per-request ECM rows for the official Top-k hits (same computation as the frozen Phase 3-B features).

Multi-vector scores come from the BGE-M3 model the dense retriever already loaded (shared, CPU, no
second copy).  Document vectors are cached by chunk id + text sha256; the encoder fingerprint (model
revision, max length, precision) is checked when a precomputed cache file is loaded, and a changed text is
re-encoded instead of reusing a stale vector.  No GT, label or evaluation file is read here.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from app.ai.context import RetrievedChunk, build_official_context
from app.ai.evidence_gate import answerability_lite as al
from app.ai.evidence_gate import constraint_lite as cl
from app.ai.evidence_gate import ecm
from app.ai.evidence_gate.scope import IdfTable, ScopeConfig, assess

SCORE_TYPE = "dense_cosine|colbert_mean_max_dot|idf_weighted_max_dot"
FEATURE_SCHEMA = "ace-lite-features-0.1"
MAX_FACTS = 4096  # per-chunk fact memo bound (the official KB is far smaller)


class FeatureError(RuntimeError):
    """Feature computation failed (encoder, cache, IDF); the request must not be treated as answerable."""


@dataclass(frozen=True)
class ChunkFacts:
    eligible: bool | None
    signature: frozenset
    segments: Any
    seg_status: Any
    seg_note: str | None
    constraints: tuple


@dataclass
class RequestFeatures:
    rows: list[ecm.EvidenceRow]
    texts: dict[str, str]
    signatures: dict[str, frozenset]
    dense: dict[str, np.ndarray]          # unit document dense vectors (CDC near-duplicate check)
    n_query_constraints: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_stats: dict[str, int] = field(default_factory=dict)
    query_analysis: Any = None            # QRE-Lite QueryAnalysis of this request (inspection only)

    def similarity(self, ids: Sequence[str]) -> dict[tuple[str, str], float]:
        return {(a, b): float(self.dense[a] @ self.dense[b]) for a in ids for b in ids if a != b and a in self.dense and b in self.dense}


def document_id_of(hit: RetrievedChunk) -> str:
    return str(hit.metadata.get("document_id") or hit.metadata.get("source_id") or "")


def _part_score(sims: np.ndarray, offsets, span: tuple[int, int]) -> float | None:
    cols = [j for j, o in enumerate(offsets) if o is not None and o[0] >= span[0] and o[1] <= span[1]]
    if not cols:
        return None
    return float(sims[:, cols].max(axis=1).mean())


class FeatureBuilder:
    """Thread-safe (one lock): the shared BGE-M3 model and the vector cache are used by one request at a time."""

    def __init__(self, encoder_factory: Callable[[], Any], idf: IdfTable, *, doc_cache_path: Path | None = None,
                 expected_revision: str | None = None) -> None:
        self._factory = encoder_factory
        self._idf = idf
        self._doc_cache_path = doc_cache_path
        self._expected_revision = expected_revision
        self._encoder = None
        self._cache = None
        self._facts: dict[tuple[str, str], ChunkFacts] = {}
        self._lock = threading.Lock()
        self.load_notes: list[str] = []
        self._scope = ScopeConfig()

    def _ready(self):
        if self._encoder is None:
            from rag.app.semantic.multivector import DocumentVectorCache

            enc = self._factory()
            if self._expected_revision and enc.revision != self._expected_revision:
                raise FeatureError("encoder_revision_mismatch")
            problems = self._idf.check(tokenizer_id="BAAI/bge-m3", tokenizer_revision=enc.revision)
            if problems:
                raise FeatureError("idf_encoder_mismatch")
            cache = DocumentVectorCache(enc, on_miss="encode")
            if self._doc_cache_path is not None:
                if self._doc_cache_path.is_file():
                    problems = cache.load(self._doc_cache_path)
                    self.load_notes = [f"doc_cache_rejected:{p}" for p in problems]
                else:
                    self.load_notes = ["doc_cache_missing"]
            self._encoder, self._cache = enc, cache
        return self._encoder, self._cache

    def warmup(self) -> None:
        with self._lock:
            self._ready()

    def _facts_of(self, hit: RetrievedChunk, digest: str) -> ChunkFacts:
        key = (hit.chunk_id, digest)
        f = self._facts.get(key)
        if f is None:
            cons = cl.extract(hit.text)
            seg, status, note = al.faq_segments(hit.text, is_faq=document_id_of(hit).startswith("faq:"))
            eligible = bool(build_official_context([hit]).selected_chunk_ids) if hit.metadata is not None else None
            f = ChunkFacts(eligible, cl.constraint_signature(cons), seg, status, note, cons)
            if len(self._facts) >= MAX_FACTS:
                self._facts.clear()
            self._facts[key] = f
        return f

    def build(self, query: str, hits: Sequence[RetrievedChunk], *, query_id: str = "request") -> RequestFeatures:
        from rag.app.semantic.multivector import align, text_sha256

        with self._lock:
            try:
                enc, cache = self._ready()
                before = dict(cache.stats)
                t0 = perf_counter()
                qa = cl.analyze_query(query)
                t_qre = perf_counter() - t0
                t0 = perf_counter()
                q = enc.encode([query])[0]
                t_enc = perf_counter() - t0
                t0 = perf_counter()
                rows, texts, sigs, dense = [], {}, {}, {}
                versions = {"encoder": f"bge-m3@{enc.revision}", "idf": "ace-idf-0.1", "ecm": ecm.ECM_VERSION, "features": FEATURE_SCHEMA}
                for rank, hit in enumerate(hits, start=1):
                    d, warn = cache.get(hit.chunk_id, hit.text)
                    f = self._facts_of(hit, text_sha256(hit.text))
                    sims = q.vectors @ d.vectors.T
                    a = align(q, d, chunk_id=hit.chunk_id, model_revision=enc.revision, warnings=warn)
                    sv = assess(a, self._idf, self._scope)
                    qn = float(np.linalg.norm(q.dense)) * float(np.linalg.norm(d.dense))
                    feats = {
                        ecm.DENSE: ecm.measured(float(q.dense @ d.dense) / qn, ecm.FeatureKind.SCORE),
                        ecm.MV: ecm.measured(a.relevance_score, ecm.FeatureKind.SCORE),
                        ecm.SV1: ecm.measured(sv.weighted_relevance_score, ecm.FeatureKind.SCORE) if sv.weighted_relevance_score is not None
                        else ecm.missing(ecm.FeatureStatus.UNKNOWN, ecm.FeatureKind.SCORE, "no content token"),
                        ecm.OFFICIAL: ecm.measured(f.eligible, ecm.FeatureKind.FACT) if f.eligible is not None
                        else ecm.missing(ecm.FeatureStatus.UNSUPPORTED, ecm.FeatureKind.FACT, "no KB metadata for this chunk"),
                    }
                    seg = f.segments
                    qs = _part_score(sims, d.offsets, seg.question) if seg else None
                    as_ = _part_score(sims, d.offsets, seg.answer) if seg else None
                    feats.update(al.answerability_features(seg, f.seg_status, f.seg_note, qs, as_))
                    feats.update(cl.constraint_features(qa.explicit_constraints, f.constraints))
                    rows.append(ecm.EvidenceRow(query_id=query_id, evidence_id=hit.chunk_id, document_id=document_id_of(hit), rank=rank,
                                                score_type=SCORE_TYPE, features=feats, truncated=bool(d.truncated or q.truncated),
                                                failures=list(warn), trace={}, versions=versions))
                    texts[hit.chunk_id] = hit.text
                    sigs[hit.chunk_id] = f.signature
                    dense[hit.chunk_id] = d.dense / np.linalg.norm(d.dense)
                t_rows = perf_counter() - t0
            except FeatureError:
                raise
            except Exception as exc:
                raise FeatureError(f"feature_computation_failed:{type(exc).__name__}") from exc
            stats = {k: cache.stats[k] - before.get(k, 0) for k in cache.stats}
        return RequestFeatures(rows, texts, sigs, dense, len(qa.explicit_constraints),
                               {"qre_ms": round(t_qre * 1000, 2), "query_encode_ms": round(t_enc * 1000, 2), "features_ms": round(t_rows * 1000, 2)},
                               stats, qa)
