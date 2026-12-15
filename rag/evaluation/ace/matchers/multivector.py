"""Candidate 2: BGE-M3 multi-vector (ColBERT-style late interaction) matching.

Reuses the local BGE-M3 weights (``colbert_linear.pt`` ships with the checkpoint) through the
official ``FlagEmbedding.BGEM3FlagModel``; the score is ``BGEM3FlagModel.colbert_score``.
Chunk vectors are precomputed once into an experiment-only cache keyed by ``(chunk_id, sha256(text))``,
so edited text (counterfactuals) never reuses a stale vector.  Chroma and the dense index are untouched.

A late-interaction score is a token-level semantic correspondence score.  It is not an
answerability or entailment judgement.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from rag.app.semantic.multivector import MODEL_ID, MultiVectorEncoder, align, max_sim
from rag.evaluation.ace.matchers.base import MatcherOutput, text_sha256

# Phase 3.0b name for the shared formula (kept so earlier results and tests read the same)
late_interaction = max_sim


class BgeM3Encoder:
    """Experiment wrapper: one BGE-M3 instance shared by the dense baseline and the multi-vector matcher.

    Encoding, token bookkeeping and scoring live in ``rag.app.semantic.multivector``; this class only
    keeps the Phase 3.0b experiment cache keyed by ``(chunk_id, sha256(text))``.
    """

    def __init__(self, model_path: str = MODEL_ID, *, use_fp16: bool = False, max_length: int = 512, device: str = "cpu") -> None:
        self.model_path, self.use_fp16, self.max_length, self.device = model_path, use_fp16, max_length, device
        self.mv = MultiVectorEncoder(model_path=model_path, use_fp16=use_fp16, max_length=max_length, device=device)
        self.doc_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self.precompute_s = 0.0

    @property
    def model(self) -> Any:
        return self.mv.model

    def load(self) -> dict[str, Any]:
        info = self.mv.load()
        return {"model_id": MODEL_ID, "revision": info["revision"], "use_fp16": self.use_fp16, "device": self.device,
                "parameters": sum(p.numel() for p in self.mv.model.model.parameters()), "cold_load_s": info["cold_load_s"]}

    def _encode(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        return [{"dense": tv.dense, "colbert": tv.vectors, "tokens": list(tv.tokens), "truncated": tv.truncated, "tv": tv}
                for tv in self.mv.encode(texts)]

    def doc(self, chunk: Mapping[str, Any]) -> dict[str, Any]:
        key = (chunk["chunk_id"], text_sha256(chunk["text"]))
        if key not in self.doc_cache:
            t0 = perf_counter()
            self.doc_cache[key] = self._encode([chunk["text"]])[0]
            self.precompute_s += perf_counter() - t0
        return self.doc_cache[key]

    def precompute(self, chunks: Sequence[Mapping[str, Any]], batch: int = 8) -> dict[str, Any]:
        todo = {(c["chunk_id"], text_sha256(c["text"])): c for c in chunks}
        todo = {k: c for k, c in todo.items() if k not in self.doc_cache}
        items = list(todo.items())
        t0 = perf_counter()
        for i in range(0, len(items), batch):
            part = items[i:i + batch]
            for (key, _), row in zip(part, self._encode([c["text"] for _, c in part])):
                self.doc_cache[key] = row
        spent = perf_counter() - t0
        self.precompute_s += spent
        return {"chunks": len(items), "seconds": round(spent, 3), "batch": batch}

    def query(self, text: str) -> dict[str, Any]:
        return self._encode([text])[0]

    def save_cache(self, path: Path) -> dict[str, Any]:
        """fp16 experiment cache (Git-ignored run folder) + manifest; never written to Chroma."""
        keys = sorted(self.doc_cache)
        arrays = {f"colbert_{i}": self.doc_cache[k]["colbert"].astype(np.float16) for i, k in enumerate(keys)}
        arrays.update({f"dense_{i}": self.doc_cache[k]["dense"].astype(np.float16) for i, k in enumerate(keys)})
        np.savez_compressed(path, **arrays)
        meta = {"model_id": MODEL_ID, "model_path": self.model_path, "dtype": "float16",
                "entries": [{"index": i, "chunk_id": k[0], "content_sha256": k[1], "tokens": len(self.doc_cache[k]["tokens"]),
                             "truncated": self.doc_cache[k]["truncated"]} for i, k in enumerate(keys)]}
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"entries": len(keys), "bytes": path.stat().st_size}


class MultiVectorMatcher:
    name = "bge-m3-multivector"

    def __init__(self, encoder: BgeM3Encoder, *, top_alignments: int = 3) -> None:
        self.encoder, self.top_alignments = encoder, top_alignments

    def load(self) -> dict[str, Any]:
        return self.encoder.load()

    def match_batch(self, query: str, chunks: Sequence[Mapping[str, Any]]) -> list[MatcherOutput]:
        from FlagEmbedding import BGEM3FlagModel

        t0 = perf_counter()
        q = self.encoder.query(query)
        outs = []
        for chunk in chunks:
            d = self.encoder.doc(chunk)
            a = align(q["tv"], d["tv"], chunk_id=chunk["chunk_id"], model_revision=self.encoder.mv.revision)
            official = float(BGEM3FlagModel.colbert_score(None, q["colbert"], d["colbert"]))
            best = np.asarray(a.token_max_similarity)
            weakest = np.argsort(best)[: self.top_alignments]
            warnings = ["passage truncated at 512 tokens"] if d["truncated"] else []
            if abs(a.relevance_score - official) > 1e-4:
                warnings.append(f"late-interaction mismatch vs official ({a.relevance_score:.6f} vs {official:.6f})")
            outs.append(MatcherOutput(
                chunk["chunk_id"], self.name, relevance_score=official, warnings=warnings,
                extra={"min_token_sim": float(best.min()), "mean_token_sim": float(best.mean()),
                       "weakest_alignments": [{"query_token": a.query_tokens[i], "doc_token": a.matched_document_token[i],
                                               "sim": round(float(best[i]), 4)} for i in weakest]}))
        per = (perf_counter() - t0) * 1000 / max(len(chunks), 1)
        for o in outs:
            o.latency_ms = per
        return outs
