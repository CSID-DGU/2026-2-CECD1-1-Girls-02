"""BGE-M3 multi-vector (ColBERT-style late interaction) matching with token alignments.

One similarity matrix per query-chunk pair yields both the relevance score (the formula of
``FlagEmbedding.BGEM3FlagModel.colbert_score``: mean over query tokens of the max dot product) and
the per-query-token alignment that the score averages away.  Scope checks read the alignment, so
no second multi-vector pass is needed.

Token bookkeeping follows FlagEmbedding exactly: the tokenizer runs with ``truncation=True`` and the
same ``max_length``; colbert vectors exist for ``input_ids[1:]`` (CLS dropped, the closing ``</s>``
kept, padding removed).  ``encode`` checks that the vector count equals that token count and raises
if not, so a token label can never be paired with the wrong vector.

An alignment is a semantic correspondence position, not a verified ``EvidenceSpan``: a matched
document token only says where the most similar token is, not that it answers the question.

The module loads nothing at import time and never touches Chroma or the dense retrieval path.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

MODEL_ID = "BAAI/bge-m3"
MODEL_NAME = "bge-m3-multivector"
SCORE_TYPE = "colbert_mean_max_dot"
DEFAULT_MAX_LENGTH = 512
CACHE_SCHEMA = "mv-doc-cache-0.1"

Offset = tuple[int, int] | None
SENTENCEPIECE_MARK = "\u2581"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenVectors:
    """Multi-vector encoding of one text, token metadata aligned row by row with ``vectors``."""

    text_sha256: str
    token_ids: tuple[int, ...]
    tokens: tuple[str, ...]
    offsets: tuple[Offset, ...]
    is_special: tuple[bool, ...]
    vectors: np.ndarray = field(repr=False, compare=False)
    dense: np.ndarray | None = field(default=None, repr=False, compare=False)
    truncated: bool = False


@dataclass(frozen=True)
class MultiVectorAlignment:
    """Per query-chunk pair: the unchanged relevance score plus the alignment behind it."""

    chunk_id: str
    model_name: str
    model_revision: str | None
    score_type: str
    relevance_score: float
    query_token_ids: tuple[int, ...]
    query_tokens: tuple[str, ...]
    query_token_offsets: tuple[Offset, ...]
    query_token_is_special: tuple[bool, ...]
    document_token_ids: tuple[int, ...]
    token_max_similarity: tuple[float, ...]
    matched_document_token_index: tuple[int, ...]
    matched_document_token: tuple[str, ...]
    matched_document_token_offset: tuple[Offset, ...]
    query_truncated: bool = False
    document_truncated: bool = False
    latency_ms: float | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self, *, include_document_token_ids: bool = False) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "document_token_ids"}
        out["query_token_offsets"] = [list(o) if o else None for o in self.query_token_offsets]
        out["matched_document_token_offset"] = [list(o) if o else None for o in self.matched_document_token_offset]
        for k in ("query_token_ids", "query_tokens", "query_token_is_special", "token_max_similarity",
                  "matched_document_token_index", "matched_document_token", "warnings"):
            out[k] = list(out[k])
        out["document_token_count"] = len(self.document_token_ids)
        if include_document_token_ids:
            out["document_token_ids"] = list(self.document_token_ids)
        return out


def max_sim(q: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Score, per-query-token max similarity and argmax, all from one similarity matrix."""
    sims = q.astype(np.float32, copy=False) @ d.astype(np.float32, copy=False).T
    best = sims.max(axis=1)
    return float(best.sum() / q.shape[0]), best, sims.argmax(axis=1)


def align(query: TokenVectors, doc: TokenVectors, *, chunk_id: str, model_revision: str | None = None,
          warnings: Sequence[str] = ()) -> MultiVectorAlignment:
    t0 = perf_counter()
    score, best, arg = max_sim(query.vectors, doc.vectors)
    idx = tuple(int(i) for i in arg)
    warn = list(warnings)
    if doc.truncated:
        warn.append("document_truncated")
    if query.truncated:
        warn.append("query_truncated")
    return MultiVectorAlignment(
        chunk_id=chunk_id, model_name=MODEL_NAME, model_revision=model_revision, score_type=SCORE_TYPE,
        relevance_score=score, query_token_ids=query.token_ids, query_tokens=query.tokens,
        query_token_offsets=query.offsets, query_token_is_special=query.is_special,
        document_token_ids=doc.token_ids, token_max_similarity=tuple(float(x) for x in best),
        matched_document_token_index=idx, matched_document_token=tuple(doc.tokens[i] for i in idx),
        matched_document_token_offset=tuple(doc.offsets[i] for i in idx),
        query_truncated=query.truncated, document_truncated=doc.truncated,
        latency_ms=(perf_counter() - t0) * 1000, warnings=tuple(warn))


def token_offsets(text: str, raw: Sequence[tuple[int, int]], special: Sequence[bool],
                  tokens: Sequence[str] | None = None) -> tuple[Offset, ...]:
    """Character offsets into ``text`` with sentencepiece's leading whitespace stripped.

    ``None`` (no position is invented) for special tokens, for a bare word-boundary token ``▁``
    (it has no characters; the fast tokenizer sometimes maps it onto the next character) and for
    spans that are empty after stripping.
    """
    out: list[Offset] = []
    bare = [False] * len(raw) if tokens is None else [t.replace(SENTENCEPIECE_MARK, "") == "" for t in tokens]
    for (a, b), sp, empty in zip(raw, special, bare, strict=True):
        if sp or empty or b <= a:
            out.append(None)
            continue
        while a < b and text[a].isspace():
            a += 1
        out.append((a, b) if a < b else None)
    return tuple(out)


class MultiVectorEncoder:
    """Encodes texts into ``TokenVectors`` with one BGE-M3 forward pass per batch.

    Pass ``model`` to reuse an already loaded ``BGEM3FlagModel`` (see :meth:`from_embedder`);
    otherwise :meth:`load` resolves the local snapshot only (no network).
    """

    def __init__(self, model: Any = None, *, model_path: str = MODEL_ID, revision: str | None = None,
                 use_fp16: bool = False, max_length: int = DEFAULT_MAX_LENGTH, device: str = "cpu") -> None:
        self.model = model
        self.model_path, self.use_fp16, self.max_length, self.device = model_path, use_fp16, max_length, device
        self.revision = revision
        self.encode_calls = 0
        self.load_s: float | None = None

    @classmethod
    def from_embedder(cls, embedder: Any, *, max_length: int = DEFAULT_MAX_LENGTH) -> MultiVectorEncoder:
        """Share the ``BGEM3FlagModel`` of ``rag.app.retrieval.dense.BgeM3Embedder``.

        The embedder exposes no public accessor, so this reads its private ``_model`` after warming it
        up.  It shares weights and memory only: the dense query call does not return colbert vectors,
        so the query still needs one extra forward pass here.
        """
        if getattr(embedder, "_model", None) is None:
            embedder.warmup()
        model = embedder._model
        enc = cls(model, model_path=getattr(embedder, "model_name", MODEL_ID), max_length=max_length,
                  use_fp16=bool(getattr(embedder, "use_fp16", False)))
        enc.revision = _revision_of(getattr(model, "model_name_or_path", None) or enc.model_path)
        return enc

    def load(self) -> dict[str, Any]:
        if self.model is None:
            from FlagEmbedding import BGEM3FlagModel
            from huggingface_hub import snapshot_download

            t0 = perf_counter()
            local = self.model_path if Path(self.model_path).exists() else snapshot_download(self.model_path, local_files_only=True)
            self.model = BGEM3FlagModel(local, use_fp16=self.use_fp16, devices=self.device)
            self.revision = self.revision or _revision_of(local)
            self.model.encode(["warmup"], max_length=self.max_length, return_dense=True, return_colbert_vecs=True)
            self.load_s = perf_counter() - t0
        return self.info()

    def info(self) -> dict[str, Any]:
        return {"model_id": MODEL_ID, "model_path": self.model_path, "revision": self.revision,
                "use_fp16": self.use_fp16, "device": self.device, "max_length": self.max_length,
                "cold_load_s": None if self.load_s is None else round(self.load_s, 3)}

    def fingerprint(self) -> dict[str, Any]:
        """What a cached document vector depends on; any difference invalidates the cache."""
        return {"model_id": MODEL_ID, "revision": self.revision, "max_length": self.max_length,
                "use_fp16": self.use_fp16, "score_type": SCORE_TYPE}

    def encode(self, texts: Sequence[str], *, batch_size: int = 8) -> list[TokenVectors]:
        if self.model is None:
            self.load()
        texts = list(texts)
        self.encode_calls += 1
        out = self.model.encode(texts, batch_size=batch_size, max_length=self.max_length,
                                return_dense=True, return_colbert_vecs=True)
        tok = self.model.tokenizer(texts, truncation=True, max_length=self.max_length, return_offsets_mapping=True)
        full_len = [len(x) for x in self.model.tokenizer(texts, truncation=False)["input_ids"]]
        special_ids = set(self.model.tokenizer.all_special_ids)
        rows = []
        for i, text in enumerate(texts):
            ids = tok["input_ids"][i][1:]
            raw = tok["offset_mapping"][i][1:]
            vecs = np.asarray(out["colbert_vecs"][i], dtype=np.float32)
            if vecs.shape[0] != len(ids):
                raise ValueError(f"colbert vectors ({vecs.shape[0]}) do not match tokens ({len(ids)}); refusing to label tokens")
            special = tuple(t in special_ids for t in ids)
            tokens = tuple(self.model.tokenizer.convert_ids_to_tokens(ids))
            rows.append(TokenVectors(
                text_sha256=text_sha256(text), token_ids=tuple(ids), tokens=tokens,
                offsets=token_offsets(text, raw, special, tokens), is_special=special, vectors=vecs,
                dense=np.asarray(out["dense_vecs"][i], dtype=np.float32), truncated=full_len[i] > self.max_length))
        return rows


class DocumentVectorCache:
    """Chunk vectors keyed by ``chunk_id`` and validated by text hash and encoder fingerprint.

    Policy on a lookup:
    * hit: same chunk_id, same text sha256 (fingerprint was checked when the cache was loaded);
    * ``missing`` or ``content_changed`` (text hash differs): ``on_miss="encode"`` encodes the text
      now, stores it and adds a warning; ``on_miss="error"`` raises ``KeyError``.
    A cache file whose fingerprint differs from the encoder is not loaded at all.
    """

    def __init__(self, encoder: MultiVectorEncoder, *, on_miss: str = "encode") -> None:
        if on_miss not in ("encode", "error"):
            raise ValueError("on_miss must be 'encode' or 'error'")
        self.encoder, self.on_miss = encoder, on_miss
        self.entries: dict[str, TokenVectors] = {}
        self.stats = {"hit": 0, "missing": 0, "content_changed": 0, "encoded_at_request": 0}

    def get(self, chunk_id: str, text: str) -> tuple[TokenVectors, list[str]]:
        cur = self.entries.get(chunk_id)
        digest = text_sha256(text)
        if cur is not None and cur.text_sha256 == digest:
            self.stats["hit"] += 1
            return cur, []
        reason = "missing" if cur is None else "content_changed"
        self.stats[reason] += 1
        if self.on_miss == "error":
            raise KeyError(f"{chunk_id}: document vectors {reason}")
        self.entries[chunk_id] = self.encoder.encode([text])[0]
        self.stats["encoded_at_request"] += 1
        return self.entries[chunk_id], [f"document_vectors_{reason}_encoded_at_request"]

    def precompute(self, chunks: Sequence[Mapping[str, Any]], *, batch_size: int = 8) -> dict[str, Any]:
        todo = [c for c in {c["chunk_id"]: c for c in chunks}.values()
                if c["chunk_id"] not in self.entries or self.entries[c["chunk_id"]].text_sha256 != text_sha256(c["text"])]
        t0 = perf_counter()
        for i in range(0, len(todo), batch_size):
            part = todo[i:i + batch_size]
            for c, tv in zip(part, self.encoder.encode([c["text"] for c in part], batch_size=batch_size)):
                self.entries[c["chunk_id"]] = tv
        return {"encoded": len(todo), "seconds": round(perf_counter() - t0, 3)}

    def save(self, path: Path, *, dtype: str = "float32") -> dict[str, Any]:
        keys = sorted(self.entries)
        arrays = {f"v{i}": self.entries[k].vectors.astype(dtype) for i, k in enumerate(keys)}
        arrays.update({f"d{i}": self.entries[k].dense.astype(dtype) for i, k in enumerate(keys) if self.entries[k].dense is not None})
        np.savez_compressed(path, **arrays)
        manifest = {"schema": CACHE_SCHEMA, "fingerprint": self.encoder.fingerprint(), "dtype": dtype, "entries": [
            {"index": i, "chunk_id": k, "text_sha256": e.text_sha256, "token_ids": list(e.token_ids), "tokens": list(e.tokens),
             "offsets": [list(o) if o else None for o in e.offsets], "is_special": list(e.is_special), "truncated": e.truncated}
            for i, k in enumerate(keys) for e in [self.entries[k]]]}
        path.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return {"entries": len(keys), "npz_bytes": path.stat().st_size, "manifest_bytes": path.with_suffix(".json").stat().st_size}

    def load(self, path: Path) -> list[str]:
        """Load a saved cache; returns problems (non-empty means nothing was loaded)."""
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest.get("schema") != CACHE_SCHEMA:
            return ["cache_schema_mismatch"]
        if manifest.get("fingerprint") != self.encoder.fingerprint():
            return ["cache_fingerprint_mismatch"]
        arr = np.load(path)
        for e in manifest["entries"]:
            i = e["index"]
            self.entries[e["chunk_id"]] = TokenVectors(
                text_sha256=e["text_sha256"], token_ids=tuple(e["token_ids"]), tokens=tuple(e["tokens"]),
                offsets=tuple(tuple(o) if o else None for o in e["offsets"]), is_special=tuple(e["is_special"]),
                vectors=arr[f"v{i}"].astype(np.float32), dense=arr[f"d{i}"].astype(np.float32) if f"d{i}" in arr else None,
                truncated=e["truncated"])
        return []


class MultiVectorMatcher:
    """Query once, align against cached chunk vectors; returns one alignment per chunk."""

    name = MODEL_NAME

    def __init__(self, encoder: MultiVectorEncoder, cache: DocumentVectorCache | None = None) -> None:
        self.encoder = encoder
        self.cache = cache or DocumentVectorCache(encoder)
        self.last_timing: dict[str, float] = {}

    def align_batch(self, query: str | TokenVectors, chunks: Sequence[Mapping[str, Any]]) -> list[MultiVectorAlignment]:
        t0 = perf_counter()
        q = query if isinstance(query, TokenVectors) else self.encoder.encode([query])[0]
        t1 = perf_counter()
        outs = []
        for c in chunks:
            d, warn = self.cache.get(c["chunk_id"], c["text"])
            outs.append(align(q, d, chunk_id=c["chunk_id"], model_revision=self.encoder.revision, warnings=warn))
        t2 = perf_counter()
        self.last_timing = {"query_encode_ms": (t1 - t0) * 1000 if not isinstance(query, TokenVectors) else 0.0,
                            "align_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000}
        return outs


def _revision_of(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    return p.name if p.parent.name == "snapshots" else None
