"""Phase 3.2a: multi-vector alignment module (synthetic data; the real tokenizer test skips without a local snapshot)."""
from __future__ import annotations

import numpy as np
import pytest

from rag.app.semantic.multivector import (
    DocumentVectorCache,
    MultiVectorEncoder,
    MultiVectorMatcher,
    TokenVectors,
    align,
    max_sim,
    text_sha256,
    token_offsets,
)


def _tv(text: str, vecs: np.ndarray, tokens=None, special=None) -> TokenVectors:
    n = vecs.shape[0]
    tokens = tokens or [f"t{i}" for i in range(n)]
    special = special or [False] * n
    return TokenVectors(text_sha256(text), tuple(range(n)), tuple(tokens), tuple((i, i + 1) for i in range(n)),
                        tuple(special), vecs.astype(np.float32))


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_max_sim_equals_official_colbert_score():
    torch = pytest.importorskip("torch")
    from FlagEmbedding import BGEM3FlagModel

    rng = np.random.default_rng(0)
    q, d = _unit(rng, 7), _unit(rng, 31)
    ours, best, arg = max_sim(q, d)
    official = float(BGEM3FlagModel.colbert_score(None, q, d))
    assert ours == pytest.approx(official, abs=1e-6)
    assert torch is not None and best.shape == (7,) and arg.shape == (7,)


def test_align_score_and_tokens_come_from_one_matrix():
    rng = np.random.default_rng(1)
    q, d = _unit(rng, 5), _unit(rng, 9)
    a = align(_tv("q", q), _tv("d", d, tokens=[f"d{i}" for i in range(9)]), chunk_id="c1", model_revision="rev")
    sims = q @ d.T
    assert a.relevance_score == pytest.approx(float(sims.max(1).mean()), abs=1e-6)
    assert a.relevance_score == pytest.approx(sum(a.token_max_similarity) / 5, abs=1e-6)
    assert list(a.matched_document_token_index) == list(sims.argmax(1))
    assert a.matched_document_token == tuple(f"d{i}" for i in sims.argmax(1))
    assert a.matched_document_token_offset == tuple((int(i), int(i) + 1) for i in sims.argmax(1))
    assert a.model_revision == "rev" and a.score_type == "colbert_mean_max_dot"
    d_ = a.to_dict()
    assert d_["document_token_count"] == 9 and "document_token_ids" not in d_


def test_truncation_is_warned_on_alignment():
    rng = np.random.default_rng(2)
    doc = TokenVectors("h", (1,), ("x",), ((0, 1),), (False,), _unit(rng, 1), truncated=True)
    a = align(_tv("q", _unit(rng, 2)), doc, chunk_id="c")
    assert a.document_truncated and "document_truncated" in a.warnings


def test_token_offsets_never_invent_positions():
    text = "결제하면  스탬프 ?"
    raw = [(0, 2), (2, 4), (5, 7), (7, 8), (8, 9), (9, 11), (0, 0)]
    tokens = ["▁결제", "하면", "▁스", "탬", "프", "▁", "</s>"]
    special = [False, False, False, False, False, False, True]
    off = token_offsets(text, raw, special, tokens)
    assert off[0] == (0, 2) and off[1] == (2, 4)
    assert off[2] == (6, 7)          # leading whitespace stripped
    assert off[5] is None            # bare word-boundary token
    assert off[6] is None            # special token
    assert token_offsets(" ", [(0, 1)], [False]) == (None,)  # whitespace-only span


class _FakeTokenizer:
    all_special_ids = [0, 2, 1]

    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, texts, truncation=False, max_length=None, return_offsets_mapping=False):
        ids, offs = [], []
        for t in texts:
            words = t.split()
            pos, i_, o_ = 0, [0], [(0, 0)]
            for w in words:
                s = t.index(w, pos)
                i_.append(self.vocab.setdefault(w, len(self.vocab) + 10))
                o_.append((s, s + len(w)))
                pos = s + len(w)
            i_.append(2)
            o_.append((0, 0))
            if truncation and max_length and len(i_) > max_length:
                i_, o_ = i_[: max_length - 1] + [2], o_[: max_length - 1] + [(0, 0)]
            ids.append(i_)
            offs.append(o_)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()} | {2: "</s>", 0: "<s>"}
        return [inv[i] for i in ids]


class _FakeModel:
    """Mimics BGEM3FlagModel.encode: colbert vectors for input_ids[1:] after truncation."""

    def __init__(self, extra_rows=0):
        self.tokenizer = _FakeTokenizer({})
        self.extra_rows = extra_rows
        self.calls = 0

    def encode(self, texts, batch_size=8, max_length=512, return_dense=True, return_colbert_vecs=True):
        self.calls += 1
        enc = self.tokenizer(texts, truncation=True, max_length=max_length)
        rng = np.random.default_rng(len(texts))
        return {"dense_vecs": [rng.normal(size=4) for _ in texts],
                "colbert_vecs": [rng.normal(size=(len(i) - 1 + self.extra_rows, 4)) for i in enc["input_ids"]]}


def test_encode_drops_cls_keeps_eos_and_flags_truncation():
    enc = MultiVectorEncoder(_FakeModel(), max_length=4)
    tv = enc.encode(["가 나", "가 나 다 라"])
    short, long_ = tv
    assert short.tokens == ("가", "나", "</s>") and short.is_special == (False, False, True)
    assert short.offsets == ((0, 1), (2, 3), None)
    assert short.vectors.shape[0] == len(short.token_ids)
    assert not short.truncated and long_.truncated
    assert long_.tokens[-1] == "</s>" and long_.vectors.shape[0] == 3


def test_encode_refuses_misaligned_vectors():
    enc = MultiVectorEncoder(_FakeModel(extra_rows=1))
    with pytest.raises(ValueError, match="do not match"):
        enc.encode(["가 나"])


def test_document_cache_policy(tmp_path):
    model = _FakeModel()
    enc = MultiVectorEncoder(model, revision="r1")
    cache = DocumentVectorCache(enc)
    first, w = cache.get("c1", "가 나")
    assert w == ["document_vectors_missing_encoded_at_request"]
    again, w = cache.get("c1", "가 나")
    assert again is first and w == []
    _, w = cache.get("c1", "가 다")
    assert w == ["document_vectors_content_changed_encoded_at_request"]
    assert cache.stats == {"hit": 1, "missing": 1, "content_changed": 1, "encoded_at_request": 2}
    strict = DocumentVectorCache(enc, on_miss="error")
    with pytest.raises(KeyError):
        strict.get("c2", "x")
    cache.save(tmp_path / "c.npz")
    loaded = DocumentVectorCache(enc)
    assert loaded.load(tmp_path / "c.npz") == []
    assert loaded.get("c1", "가 다")[1] == []
    other = DocumentVectorCache(MultiVectorEncoder(model, revision="r2"))
    assert other.load(tmp_path / "c.npz") == ["cache_fingerprint_mismatch"] and not other.entries


def test_matcher_encodes_query_once_and_reuses_documents():
    model = _FakeModel()
    enc = MultiVectorEncoder(model)
    cache = DocumentVectorCache(enc)
    chunks = [{"chunk_id": "a", "text": "가 나"}, {"chunk_id": "b", "text": "다 라"}]
    cache.precompute(chunks)
    before = model.calls
    out = MultiVectorMatcher(enc, cache).align_batch("가 다", chunks)
    assert model.calls == before + 1
    assert [o.chunk_id for o in out] == ["a", "b"] and cache.stats["hit"] == 2


def test_real_tokenizer_offsets_match_surface():
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    try:
        local = hub.snapshot_download("BAAI/bge-m3", local_files_only=True)
    except Exception:
        pytest.skip("BGE-M3 snapshot not available locally")
    tok = transformers.AutoTokenizer.from_pretrained(local)
    text = "소스추가하면얼마예요  적립 쿠폰 25,000원?"
    enc = tok([text], truncation=True, max_length=512, return_offsets_mapping=True)
    ids, raw = enc["input_ids"][0][1:], enc["offset_mapping"][0][1:]
    tokens = tok.convert_ids_to_tokens(ids)
    special = [i in set(tok.all_special_ids) for i in ids]
    off = token_offsets(text, raw, special, tokens)
    assert tokens[-1] == "</s>" and off[-1] is None
    for t, o in zip(tokens, off, strict=True):
        if o is not None:
            assert text[o[0]:o[1]] == t.replace("▁", "")
