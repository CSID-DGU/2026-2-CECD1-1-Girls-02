"""Phase 3.2a — Scope Validator benchmark (multi-vector alignment + KB IDF).

Subcommands (run in order; every output goes to a Git-ignored run folder)::

    python -m rag.evaluation.ace.scope_benchmark idf --kb <evoc-gt>/data/evaluation/official_texts.jsonl --out RUN
    python -m rag.evaluation.ace.scope_benchmark groups --labels data/evaluation/ace-gate/labels --out RUN
    python -m rag.evaluation.ace.scope_benchmark score --cache CACHE --gt GT_DEV --labels LABELS --out RUN \
        [--phase3b PHASE3B_RUN]
    python -m rag.evaluation.ace.scope_benchmark share-check --out RUN
    python -m rag.evaluation.ace.scope_benchmark evaluate --cache CACHE --gt GT_DEV --labels LABELS \
        --phase1 PHASE1_RUN --phase3b PHASE3B_RUN --out RUN

``groups`` fixes the clear-case rules for the target-change counterfactuals from the labels alone,
before any Scope Validator score exists.  ``score`` computes each multi-vector alignment once and
stores it; ``evaluate`` derives every SV signal from those stored alignments (no model).

Gate variants (chunk eligible -> kept in retrieval order -> unchanged ``build_official_context``):

* SV-0   MV score >= t_mv                              (Phase 3.0b rule, exact midpoint thresholds)
* SV-x   MV score >= t_mv  AND  signal x >= t_sv        x in SV-1, SV-2a(tau), SV-2b(tau), SV-2c

Two threshold rules, both chosen on the training folds only (question-grouped 5-fold CV x 10):

* ``joint``     the Phase 3.0b objective over the (t_mv, t_sv) grid (t_sv = off included).
* ``preserve``  t_mv as in SV-0; t_sv the strictest value that keeps the training Adoption and FRR
                of SV-0 (the stated goal: keep MV adoption, add mismatch rejection).

Counterfactual rows are never used to choose thresholds; each one is judged with the thresholds of
the fold that held out its source question.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import sys
from time import perf_counter
import tracemalloc
from typing import Any, Mapping, Sequence

import numpy as np

from rag.evaluation import experiment_ace as ea
from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace import matcher_metrics as mm
from rag.evaluation.ace.matcher_benchmark import _context_select, _labels, _phase1_tags, _strip, _top, _transitions
from rag.evaluation.ace_failure_analysis import outcome
from rag.evaluation.ace_labels import read_jsonl

SCHEMA = "ace-scope-0.1"
TOP_K = ea.TOP_K
TAUS = (0.45, 0.50, 0.55, 0.60)
TOP_IMPORTANT = 3
SV_GRID = 21  # quantile candidates for t_sv in the joint rule (plus "off")
REPEATS, FOLDS = 10, 5

# the user-listed label issues (Phase 3.2a spec 5.2), by query id
USER_LISTED = {"gt-c4c0988607": "#20 target (pickle price) still in the text",
               "gt-0830617d30": "#14 completeness of the payment list unknown",
               "gt-e9589b0959": "#9 only the FAQ title edited", "gt-6c45400578": "#10 only the FAQ title edited",
               "gt-6537db93c4": "#4 shares one edited chunk with #18", "gt-0bef34dcad": "#18 shares one edited chunk with #4"}
EXCLUDE_LISTED = {"gt-c4c0988607", "gt-0830617d30", "gt-e9589b0959", "gt-6c45400578"}


def _backend_scope():
    r3._backend()
    from app.ai.evidence_gate.scope import IdfTable, ScopeConfig, assess, build_idf, corpus_sha256, token_importance, top_important

    return IdfTable, ScopeConfig, assess, build_idf, corpus_sha256, token_importance, top_important


def _w(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**20


def _peak_mb() -> float:
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 2**20 if sys.platform == "darwin" else v / 1024


def _stats(xs: Sequence[float]) -> dict[str, Any]:
    xs = list(xs)
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 4) if xs else None, "p50": ea._pct(xs, 0.5), "p95": ea._pct(xs, 0.95)}


# ---------------------------------------------------------------- IDF


def build_idf_cmd(kb: Path, out: Path) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    IdfTable, _, _, build_idf, corpus_sha256, *_ = _backend_scope()
    local = snapshot_download("BAAI/bge-m3", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(local)
    docs = {r["document_id"]: r["text"] for r in read_jsonl(kb)}
    t0 = perf_counter()
    ids = {d: tok(t, add_special_tokens=False, truncation=False)["input_ids"] for d, t in docs.items()}
    table = build_idf(ids.items(), tokenizer_id="BAAI/bge-m3", tokenizer_revision=Path(local).name,
                      excluded_token_ids=tok.all_special_ids, corpus=corpus_sha256(docs))
    build_s = perf_counter() - t0
    size = table.save(out / "idf.json")
    tracemalloc.start()
    t1 = perf_counter()
    IdfTable.load(out / "idf.json")
    load_s = perf_counter() - t1
    mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    df = Counter(table.df.values())
    info = {"documents": table.document_count, "vocabulary": len(table.df), "corpus_sha256": table.corpus_sha256,
            "tokenizer_revision": table.tokenizer_revision, "kb_path": str(kb), "kb_sha256": ea.file_sha(kb),
            "document_kinds": dict(Counter(d.split(":")[0] for d in docs)),
            "tokens_per_document": _stats([len(v) for v in ids.values()]),
            "df_histogram": {str(k): df[k] for k in sorted(df)[:10]}, "df1_tokens": df[1],
            "idf_range": [round(min(table._idf.values()), 4), round(max(table._idf.values()), 4)], "out_of_kb_idf": round(table.out_of_kb_idf, 4),
            "build_s": round(build_s, 3), "file_bytes": size, "load_s": round(load_s, 4), "load_peak_bytes": mem}
    (out / "idf-info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


# ---------------------------------------------------------------- pre-registered case groups


def case_groups(cf_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Clear-case rules for target-change counterfactuals, computed from labels only."""
    orig = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "original"}
    tc = [r for r in cf_rows if r["variant_type"] == "target_change"]
    shared = Counter((r["base_chunk_id"], r["text_sha256"]) for r in tc)
    rows = []
    for r in tc:
        terms = re.findall(r"'([^']+)'", r["change_description"])
        term = terms[0] if terms else None
        base = orig[r["query_id"]]["text"]
        answer_at = base.find("답변:")
        title_only = answer_at > 0 and all(0 <= base.find(e["find"]) < answer_at for e in r["edits"])
        flags = {"target_remains": bool(term) and term in r["text"],
                 "title_only_edit": title_only,
                 "completeness_unknown": "불명" in r["change_description"],
                 "user_listed": r["query_id"] in USER_LISTED,
                 "shared_variant": shared[(r["base_chunk_id"], r["text_sha256"])] > 1}
        excluded = [k for k in ("target_remains", "title_only_edit", "completeness_unknown") if flags[k]]
        if r["query_id"] in EXCLUDE_LISTED and not excluded:
            excluded.append("user_listed")
        rows.append({"query_id": r["query_id"], "cf_id": r["cf_id"], "target_term": term,
                     "target_term_in_query": bool(term) and term in r["query"], "flags": flags,
                     "user_note": USER_LISTED.get(r["query_id"]), "clear": not excluded, "exclusion_reasons": excluded,
                     "group": f"{r['base_chunk_id']}:{r['text_sha256'][:12]}"})
    return {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rules": {"target_remains": "the original target term (first quoted term of change_description) still occurs in the edited text",
                      "title_only_edit": "every edit lies before '답변:' of the source FAQ (title changed, answer body unchanged)",
                      "completeness_unknown": "change_description marks the list as possibly non-exhaustive ('불명')",
                      "user_listed": "cases the user listed as label issues (#20, #14, #9, #10); #4/#18 are kept and grouped",
                      "grouping": "rows sharing (base chunk, edited text) form one group; rows also inherit their source question's fold"},
            "decided_before_scores": True, "rows": rows,
            "clear_ids": [x["cf_id"] for x in rows if x["clear"]],
            "user_listed_only_ids": [x["cf_id"] for x in rows if x["query_id"] not in EXCLUDE_LISTED]}


# ---------------------------------------------------------------- scoring (model)


def score(cache_path: Path, gt_path: Path, labels: Path, out: Path, phase3b: Path | None, *, device: str = "cpu") -> dict[str, Any]:
    if "test" in gt_path.name.lower():
        raise SystemExit("Phase 3.2a is Dev only")
    from rag.app.semantic.multivector import DocumentVectorCache, MultiVectorEncoder, MultiVectorMatcher

    _, ScopeConfig, assess, *_ = _backend_scope()
    IdfTable = _backend_scope()[0]
    idf = IdfTable.load(out / "idf.json")
    items = r3.load_cache(cache_path)
    gt_ids = {r["id"] for r in read_jsonl(gt_path)}
    if {i["id"] for i in items} - gt_ids:
        raise SystemExit("cache contains ids outside the given GT split")
    cf_rows = _labels(labels, "counterfactual_dev.jsonl")
    rss0 = _rss_mb()
    enc = MultiVectorEncoder(device=device)
    info = enc.load()
    problems = idf.check(tokenizer_id="BAAI/bge-m3", tokenizer_revision=enc.revision)
    if problems:
        raise SystemExit(f"IDF table does not match the encoder: {problems}")
    rss_loaded = _rss_mb()
    cache = DocumentVectorCache(enc, on_miss="error")
    dev_chunks = list({h["chunk_id"]: h for i in items for h in i["hits"][:TOP_K]}.values())
    cf_chunks = [{"chunk_id": f"{r['base_chunk_id']}#cf:{r['variant_type']}:{r['query_id']}", "text": r["text"]} for r in cf_rows]
    pre = cache.precompute(dev_chunks + cf_chunks)
    rss_cache = _rss_mb()
    calls_after_precompute = enc.encode_calls
    matcher = MultiVectorMatcher(enc, cache)
    matcher.align_batch(items[0]["query"], items[0]["hits"][:TOP_K])  # warm-up outside the timed loop
    units = [("dev", i["id"], i["query"], i["hits"][:TOP_K]) for i in items]
    units += [("cf", r["cf_id"], r["query"], [c]) for r, c in zip(cf_rows, cf_chunks)]
    rows, timing = [], defaultdict(list)
    calls0 = enc.encode_calls
    for kind, uid, query, hits in units:
        aligns = matcher.align_batch(query, hits)
        t = matcher.last_timing
        t0 = perf_counter()
        for a in aligns:
            assess(a, idf, ScopeConfig())
        sv_ms = (perf_counter() - t0) * 1000
        if kind == "dev":
            timing["query_encode_ms"].append(t["query_encode_ms"])
            timing["align_top5_ms"].append(t["align_ms"])
            timing["scope_top5_ms"].append(sv_ms)
            timing["align_per_chunk_ms"].extend(a.latency_ms for a in aligns)
        rows.append({"kind": kind, "id": uid, "query": query,
                     "alignments": [a.to_dict() for a in aligns]})
    per_question_calls = (enc.encode_calls - calls0) / len(units)
    _w(out / "alignments-dev.jsonl", rows)
    cache_info = cache.save(out / "mv-doc-cache-dev.npz")
    rep: dict[str, Any] = {
        "model": info, "fingerprint": enc.fingerprint(), "device": device,
        "memory_mb": {"before_load": round(rss0, 1), "after_load": round(rss_loaded, 1), "after_doc_cache": round(rss_cache, 1),
                      "peak": round(_peak_mb(), 1)},
        "doc_cache": {**pre, "chunks": len(cache.entries), **cache_info, "lookup_stats": cache.stats,
                      "encode_calls_for_precompute": calls_after_precompute - 1,
                      "truncated_chunks": sum(e.truncated for e in cache.entries.values()),
                      "tokens_per_chunk": _stats([len(e.token_ids) for e in cache.entries.values()])},
        "per_question": {k: _stats(v) for k, v in timing.items()},
        "model_calls_per_question": per_question_calls,
        "units": {"dev": len(items), "cf": len(cf_rows)},
    }
    # offsets sanity: every non-special query token offset slice must be non-empty and match the token surface (NFKC aware)
    rep["offset_check"] = _offset_check(rows)
    if phase3b:
        rep["phase3b_equivalence"] = _equivalence(rows, phase3b)
    (out / "score-info.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def _offset_check(rows) -> dict[str, Any]:
    import unicodedata

    total = none = exact = nfkc = other = 0
    for r in rows:
        a = r["alignments"][0]
        for tok, off, sp in zip(a["query_tokens"], a["query_token_offsets"], a["query_token_is_special"]):
            if sp:
                continue
            total += 1
            if off is None:
                none += 1
                continue
            surface = r["query"][off[0]:off[1]]
            want = tok.replace("▁", "")
            if surface == want:
                exact += 1
            elif unicodedata.normalize("NFKC", surface).replace(" ", "") == want:
                nfkc += 1
            else:
                other += 1
    return {"query_tokens": total, "exact_surface": exact, "nfkc_equal": nfkc, "no_offset": none, "different": other}


def _equivalence(rows, phase3b: Path) -> dict[str, Any]:
    ref = {}
    for r in read_jsonl(phase3b / "scores-bge-m3-dev.jsonl"):
        for o in r["matchers"]["bge-m3-multivector"]["outputs"]:
            ref[(r["id"], o["chunk_id"])] = o["relevance_score"]
    diffs = []
    for r in rows:
        for a in r["alignments"]:
            key = (r["id"], a["chunk_id"] if r["kind"] == "dev" else a["chunk_id"].split("#cf:")[0] + "#cf:" + a["chunk_id"].split("#cf:")[1].split(":")[0])
            if key in ref:
                diffs.append(abs(a["relevance_score"] - ref[key]))
    return {"pairs_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "reference": "Phase 3.0b scores-bge-m3-dev.jsonl (official BGEM3FlagModel.colbert_score)"}


# ---------------------------------------------------------------- sharing check (model)


def share_check(out: Path) -> dict[str, Any]:
    """Can the dense retrieval embedder and the multi-vector encoder share one BGE-M3 instance?"""
    from huggingface_hub import snapshot_download

    from rag.app.retrieval.dense import BgeM3Embedder
    from rag.app.semantic.multivector import MultiVectorEncoder

    local = snapshot_download("BAAI/bge-m3", local_files_only=True)
    q = ["배달 주문 시 배달료가 추가되나요?"]
    rss0 = _rss_mb()
    emb = BgeM3Embedder(model_name=local, use_fp16=False)
    emb.warmup()
    rss_emb = _rss_mb()
    enc = MultiVectorEncoder.from_embedder(emb)
    rss_shared = _rss_mb()
    same = enc.model is emb._model
    dense_emb = np.asarray(emb.encode(q)[0], dtype=np.float32)
    tv = enc.encode(q)[0]
    t = defaultdict(list)
    for _ in range(30):
        t0 = perf_counter(); emb.encode(q); t["dense_only_query_ms"].append((perf_counter() - t0) * 1000)
        t0 = perf_counter(); enc.encode(q); t["multivector_query_ms"].append((perf_counter() - t0) * 1000)
    rep = {"same_model_instance": same, "rss_mb": {"before": round(rss0, 1), "after_dense_embedder": round(rss_emb, 1),
                                                    "after_multivector_from_embedder": round(rss_shared, 1)},
           "dense_vector_max_abs_diff": float(np.abs(dense_emb - tv.dense).max()),
           "query_forward_passes_per_question": {"dense_retrieval": 1, "multivector": 1,
                                                 "note": "BgeM3Embedder.encode asks for dense vectors only, so the multi-vector query encode is a second pass"},
           "latency": {k: _stats(v) for k, v in t.items()},
           "access": "MultiVectorEncoder.from_embedder reads BgeM3Embedder._model (private): a public accessor needs a dense.py change"}
    (out / "share-check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


# ---------------------------------------------------------------- signals (no model)


class _Align:
    """Stored alignment dict -> attribute access for ``assess``."""

    def __init__(self, d: Mapping[str, Any]) -> None:
        self.__dict__.update(d)
        self.query_token_offsets = [tuple(o) if o else None for o in d["query_token_offsets"]]
        self.matched_document_token_offset = [tuple(o) if o else None for o in d["matched_document_token_offset"]]


OOV_POLICIES = {"": "formula", "~oovx": "exclude"}  # key suffix -> importance.oov_policy


def signals(rows, idf, assess, ScopeConfig) -> dict[tuple[str, str], dict[str, Any]]:
    from app.ai.evidence_gate.scope import token_category

    """{(unit id, chunk id): {sv0, sv1, sv2a@tau, sv2b@tau, sv2c (x OOV policy), assessment}} from stored alignments."""
    out = {}
    for r in rows:
        for d in r["alignments"]:
            a = _Align(d)
            s: dict[str, Any] = {"sv0": d["relevance_score"]}
            # ablation: plain mean over content tokens (special / punctuation dropped, no IDF)
            content = [x for x, tok, sp in zip(d["token_max_similarity"], d["query_tokens"], d["query_token_is_special"], strict=True)
                       if token_category(tok, sp) == "content"]
            s["sv1u"] = sum(content) / len(content) if content else None
            for suf, pol in OOV_POLICIES.items():
                for tau in TAUS:
                    x = assess(a, idf, ScopeConfig(token_threshold=tau, top_k=TOP_IMPORTANT, oov_policy=pol))
                    s[f"sv2a@{tau}{suf}"] = x.important_token_coverage
                    s[f"sv2b@{tau}{suf}"] = x.top_important_coverage
                    if tau == TAUS[0]:
                        s[f"sv1{suf}"] = x.weighted_relevance_score
                        s[f"sv2c{suf}"] = x.weakest_important_similarity
                    if tau == 0.5 and not suf:
                        s["assessment"] = x
            cid = d["chunk_id"] if r["kind"] == "dev" else r["id"]
            out[(r["id"], cid)] = s
    return out


SIGNALS = ("sv1", "sv2a", "sv2b", "sv2c")
ABLATIONS = ("sv1u",)


def signal_keys(name: str) -> list[str]:
    if name in ABLATIONS:
        return [name]
    base = [f"{name}@{t}" for t in TAUS] if name in ("sv2a", "sv2b") else [name]
    return [b + suf for suf in OOV_POLICIES for b in base]


# ---------------------------------------------------------------- gate simulation (vectorised)


class Gate:
    """Per-question lookup of (adopted, non-empty) for each of the 32 eligible subsets of the Top-5."""

    def __init__(self, items: Sequence[Mapping[str, Any]]) -> None:
        self.items = list(items)
        self.ids = [i["id"] for i in items]
        n = len(items)
        self.adopt = np.zeros((n, 32), dtype=bool)
        self.nonempty = np.zeros((n, 32), dtype=bool)
        self.docs: list[list[list[str]]] = []
        for k, i in enumerate(items):
            hits = i["hits"][:TOP_K]
            per = []
            for m in range(32):
                chosen = [h for j, h in enumerate(hits) if m >> j & 1]
                docs = mm.docs_of(i, _context_select(chosen)) if chosen else []
                per.append(docs)
                self.adopt[k, m] = bool(set(docs) & set(i["relevant"]))
                self.nonempty[k, m] = bool(docs)
            self.docs.append(per)
        self.answerable = np.array([bool(i["relevant"]) for i in items])
        self.retrieved = np.array([bool(set(i["relevant"]) & set(_top(i))) for i in items])
        self.unanswerable = ~self.answerable

    def masks(self, scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        """scores (n, 5) with nan = never eligible; thresholds (T,) -> masks (T, n)."""
        elig = scores[None, :, :] >= thresholds[:, None, None]
        return (elig * (1 << np.arange(TOP_K))).sum(axis=2)

    def counts(self, mask: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """mask (..., n) -> adoption, frr, far over the questions selected by boolean ``rows``."""
        idx = np.arange(len(self.ids))
        ad = self.adopt[idx, mask]
        ne = self.nonempty[idx, mask]
        a = (ad & self.answerable & rows).sum(-1) / max((self.answerable & rows).sum(), 1)
        frr = ((~ad) & self.retrieved & rows).sum(-1) / max((self.retrieved & rows).sum(), 1)
        far = (ne & self.unanswerable & rows).sum(-1) / max((self.unanswerable & rows).sum(), 1)
        return a, frr, far

    def selected(self, mask: np.ndarray) -> dict[str, list[str]]:
        return {q: self.docs[k][int(mask[k])] for k, q in enumerate(self.ids)}


def _pick(a, frr, far, order_keys) -> tuple[int, str]:
    """Phase 3.0b rule on flattened candidates; ``order_keys`` sorts ties (middle one is taken)."""
    feas = (far <= 0.2963) & (frr <= 0.3908)
    if feas.any():
        best = a[feas].max()
        cand = np.where(feas & (a == best))[0]
        bf = far[cand].min()
        cand = cand[far[cand] == bf]
        rule = "feasible_max_adoption"
    else:
        v = a - far
        cand = np.where(v == v.max())[0]
        rule = "infeasible_max_adoption_minus_far"
    cand = sorted(cand, key=lambda c: order_keys[c])
    return int(cand[len(cand) // 2]), rule


def _mid_candidates(values: np.ndarray) -> np.ndarray:
    v = values[~np.isnan(values)]
    return np.array(mm.candidate_thresholds(v.tolist()))


def _quantile_candidates(values: np.ndarray, n: int) -> np.ndarray:
    v = np.sort(values[~np.isnan(values)])
    qs = np.unique(v[np.linspace(0, len(v) - 1, n).round().astype(int)])
    return np.concatenate([[-np.inf], qs])


def choose_mv(gate: Gate, mv: np.ndarray, rows: np.ndarray) -> dict[str, Any]:
    tm = _mid_candidates(mv[rows].ravel())
    masks = gate.masks(mv, tm)
    a, frr, far = gate.counts(masks, rows)
    k, rule = _pick(a, frr, far, list(range(len(tm))))
    return {"t_mv": float(tm[k]), "t_sv": -math.inf, "rule": rule, "train": [float(a[k]), float(frr[k]), float(far[k])]}


def choose_joint(gate: Gate, mv: np.ndarray, sv: np.ndarray, rows: np.ndarray) -> dict[str, Any]:
    tm = _mid_candidates(mv[rows].ravel())
    ts = _quantile_candidates(sv[rows].ravel(), SV_GRID)
    mmask = gate.masks(mv, tm)
    smask = gate.masks(np.where(np.isnan(sv), np.inf, sv), ts)  # missing signal never filters
    comb = mmask[:, None, :] & smask[None, :, :]
    a, frr, far = gate.counts(comb.reshape(-1, comb.shape[-1]), rows)
    keys = [(i, j) for i in range(len(tm)) for j in range(len(ts))]
    k, rule = _pick(a, frr, far, keys)
    i, j = keys[k]
    return {"t_mv": float(tm[i]), "t_sv": float(ts[j]), "rule": rule, "train": [float(a[k]), float(frr[k]), float(far[k])]}


def choose_preserve(gate: Gate, mv: np.ndarray, sv: np.ndarray, rows: np.ndarray) -> dict[str, Any]:
    base = choose_mv(gate, mv, rows)
    ts = np.concatenate([[-np.inf], _mid_candidates(sv[rows].ravel())])
    mmask = gate.masks(mv, np.array([base["t_mv"]]))[0]
    smask = gate.masks(np.where(np.isnan(sv), np.inf, sv), ts)
    a, frr, far = gate.counts(mmask[None, :] & smask, rows)
    ok = np.where((a >= base["train"][0] - 1e-12) & (frr <= base["train"][1] + 1e-12))[0]
    k = int(ok.max())  # strictest t_sv that keeps training adoption and FRR (t_sv = -inf always qualifies)
    return {"t_mv": base["t_mv"], "t_sv": float(ts[k]), "rule": "preserve_mv_adoption",
            "train": [float(a[k]), float(frr[k]), float(far[k])]}


def cross_validate(gate: Gate, mv: np.ndarray, sv: np.ndarray | None, rule: str) -> dict[str, Any]:
    runs = []
    n = len(gate.ids)
    for seed in range(REPEATS):
        fold_of = mm.folds(gate.items, FOLDS, seed)
        f = np.array([fold_of[q] for q in gate.ids])
        mask = np.zeros(n, dtype=int)
        th = []
        for k in range(FOLDS):
            train, test = f != k, f == k
            ch = choose_mv(gate, mv, train) if sv is None else (choose_joint if rule == "joint" else choose_preserve)(gate, mv, sv, train)
            th.append({"fold": k, **ch})
            m = gate.masks(mv, np.array([ch["t_mv"]]))[0]
            if sv is not None:
                m = m & gate.masks(np.where(np.isnan(sv), np.inf, sv), np.array([ch["t_sv"]]))[0]
            mask[test] = m[test]
        sel = gate.selected(mask)
        summ = mm.selection_summary(gate.items, sel)
        runs.append({"seed": seed, "fold_of": fold_of, "thresholds": th, "mask": mask, "selected": sel, "summary": summ})
    agg = {}
    for key in ("adoption", "frr", "far"):
        vals = [r["summary"][key]["value"] for r in runs]
        agg[key] = {"mean": round(sum(vals) / len(vals), 4), "min": min(vals), "max": max(vals)}
    f1 = [r["summary"]["evidence"]["f1"] for r in runs if r["summary"]["evidence"]["f1"] is not None]
    agg["evidence_f1"] = {"mean": round(sum(f1) / len(f1), 4) if f1 else None}
    sv_off = [t["t_sv"] == -math.inf for r in runs for t in r["thresholds"]]
    agg["folds_with_sv_off"] = mm.rate(sum(sv_off), len(sv_off))
    return {"aggregate": agg, "runs": runs}


# ---------------------------------------------------------------- evaluation


def evaluate(cache_path: Path, gt_path: Path, labels: Path, phase1: Path, phase3b: Path, out: Path) -> dict[str, Any]:
    if "test" in gt_path.name.lower():
        raise SystemExit("Phase 3.2a is Dev only")
    IdfTable, ScopeConfig, assess, *_ = _backend_scope()
    idf = IdfTable.load(out / "idf.json")
    items = r3.load_cache(cache_path)
    rows = read_jsonl(out / "alignments-dev.jsonl")
    cf_rows = _labels(labels, "counterfactual_dev.jsonl")
    groups = json.loads((out / "cf-case-groups.json").read_text(encoding="utf-8"))
    failure = {r["id"]: r for r in read_jsonl(phase1 / "failure-cases.jsonl")}
    reqs = defaultdict(list)
    for r in _labels(labels, "requirements_dev.jsonl"):
        reqs[r["query_id"]].append(r)
    classes = mm.chunk_classes(_labels(labels, "coverage_cells_dev.jsonl"), reqs)
    sig = signals(rows, idf, assess, ScopeConfig)

    # A2 (reproduction on all Dev) and the Dense threshold baseline from Phase 3.0b scores
    a2_dec, _, _ = ea.run_gate(ea.registry()["PROD_A2"], {i["id"]: ea.gate_request(i) for i in items})
    a2_sel = {q: d.selected_document_ids for q, d in a2_dec.items()}
    gate = Gate(items)
    ids = gate.ids
    hit = {q: [h["chunk_id"] for h in i["hits"][:TOP_K]] for q, i in zip(ids, items)}
    mat = lambda key: np.array([[np.nan if sig[(q, c)][key] is None else sig[(q, c)][key] for c in hit[q]] for q in ids], dtype=float)  # noqa: E731
    dense = _dense_scores(phase3b, items)
    mv = mat("sv0")

    report: dict[str, Any] = {"schema": SCHEMA, "questions": len(items), "a2_reproduction": ea.reproduce_a2(items, a2_dec, phase1),
                              "label_bases": {"dev_selection": "human-reviewed GT", "counterfactual / chunk classes / phase1 tags": "provisional, unreviewed"},
                              "variants": {}}
    cv_all: dict[str, dict[str, Any]] = {}
    cv_all["A2"] = {"seed0_selected": a2_sel}
    report["variants"]["A2"] = {"dev": _strip(mm.selection_summary(items, a2_sel))}
    cv_all["Dense"] = cross_validate(gate, dense, None, "mv")
    cv_all["SV-0"] = cross_validate(gate, mv, None, "mv")
    for name in SIGNALS + ABLATIONS:
        for key in signal_keys(name):
            for rule in ("joint", "preserve"):
                cv_all[f"{key}|{rule}"] = cross_validate(gate, mv, mat(key), rule)

    cf = _cf_eval(cf_rows, groups, sig, cv_all)
    for vname, cv in cv_all.items():
        if vname == "A2":
            continue
        r0 = cv["runs"][0]
        report["variants"][vname] = {
            "cv": cv["aggregate"],
            "seed0": {**_strip(r0["summary"]), "thresholds": [{**t, "t_sv": None if t["t_sv"] == -math.inf else t["t_sv"]} for t in r0["thresholds"]]},
            "seed0_vs_A2": _transitions(items, a2_sel, r0["selected"]),
            "seed0_vs_SV0": _transitions(items, cv_all["SV-0"]["runs"][0]["selected"], r0["selected"]) if vname != "SV-0" else None,
            "controls": _controls(items, a2_sel, cv_all["SV-0"], cv, failure, classes, hit),
            "counterfactual": cf.get(vname)}
    report["signal_diagnostics"] = _diagnostics(items, sig, hit, classes, cf_rows, groups)
    report["comparisons"] = _comparisons(items, sig, hit, cf_rows, groups, cv_all)
    aligned = {(r["id"], d["chunk_id"] if r["kind"] == "dev" else r["id"]): d for r in rows for d in r["alignments"]}
    tinfo = target_info(cf_rows, groups, aligned, idf)
    report["target_identification"] = _target_summary(tinfo, set(groups["clear_ids"]))
    _w(out / "cf-target-cases.jsonl", _cf_cases(cf_rows, groups, sig, cv_all, tinfo))
    _w(out / "dev-changes.jsonl", _dev_changes(items, cv_all, sig, hit))
    (out / "metrics-dev.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    return report


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(type(o))


def _dense_scores(phase3b: Path, items) -> np.ndarray:
    ref = {}
    for r in read_jsonl(phase3b / "scores-bge-m3-dev.jsonl"):
        if r["kind"] == "dev":
            for o in r["matchers"]["bge-m3-dense"]["outputs"]:
                ref[(r["id"], o["chunk_id"])] = o["relevance_score"]
    return np.array([[ref[(i["id"], h["chunk_id"])] for h in i["hits"][:TOP_K]] for i in items], dtype=float)


def _variant_signal(vname: str) -> str | None:
    return None if vname in ("SV-0", "Dense", "A2") else vname.split("|")[0]


def _accept(sigs: Mapping[str, Any], vname: str, th: Mapping[str, Any]) -> bool:
    if sigs["sv0"] < th["t_mv"]:
        return False
    key = _variant_signal(vname)
    if key is None or th["t_sv"] == -math.inf:
        return True
    v = sigs[key]
    return v is None or v >= th["t_sv"]


def _cf_eval(cf_rows, groups, sig, cv_all) -> dict[str, Any]:
    clear = set(groups["clear_ids"])
    listed = set(groups["user_listed_only_ids"])
    orig_ok = [r for r in cf_rows if r["variant_type"] == "original" and r["expected_sufficient"]]
    tc = [r for r in cf_rows if r["variant_type"] == "target_change"]
    out = {}
    for vname, cv in cv_all.items():
        if vname in ("A2", "Dense"):
            continue
        per_seed = []
        for run in cv["runs"]:
            th = {t["fold"]: t for t in run["thresholds"]}
            pred = {r["cf_id"]: _accept(sig[(r["cf_id"], r["cf_id"])], vname, th[run["fold_of"][r["query_id"]]]) for r in cf_rows}
            per_seed.append(pred)
        p0 = per_seed[0]
        sv0 = None
        if vname != "SV-0":
            r0 = cv_all["SV-0"]["runs"][0]
            th0 = {t["fold"]: t for t in r0["thresholds"]}
            sv0 = {r["cf_id"]: _accept(sig[(r["cf_id"], r["cf_id"])], "SV-0", th0[r0["fold_of"][r["query_id"]]]) for r in cf_rows}

        def rej(rows_, pred):
            return mm.rate(sum(not pred[r["cf_id"]] for r in rows_), len(rows_))

        def mean_rej(rows_, per_seed=per_seed):
            return round(sum(sum(not p[r["cf_id"]] for r in rows_) / len(rows_) for p in per_seed) / len(per_seed), 4) if rows_ else None

        res = {"label_basis": "provisional (Phase 2 drafts)",
               "seed0": {"target_change_rejection_all20": rej(tc, p0),
                         "target_change_rejection_clear": rej([r for r in tc if r["cf_id"] in clear], p0),
                         "target_change_rejection_user_listed_excluded": rej([r for r in tc if r["cf_id"] in listed], p0),
                         "original_acceptance": mm.rate(sum(p0[r["cf_id"]] for r in orig_ok), len(orig_ok)),
                         "all_types": ea.counterfactual_metrics(cf_rows, p0)["accuracy_by_type"]},
               "mean_over_seeds": {"target_change_rejection_all20": mean_rej(tc),
                                   "target_change_rejection_clear": mean_rej([r for r in tc if r["cf_id"] in clear]),
                                   "original_acceptance": round(sum(sum(p[r["cf_id"]] for r in orig_ok) / len(orig_ok) for p in per_seed) / len(per_seed), 4)}}
        if sv0 is not None:
            missed = [r for r in tc if sv0[r["cf_id"]]]
            res["seed0"]["recovered_of_sv0_missed"] = mm.rate(sum(not p0[r["cf_id"]] for r in missed), len(missed))
            res["seed0"]["new_rejections_of_sv0_accepted_originals"] = mm.rate(
                sum(sv0[r["cf_id"]] and not p0[r["cf_id"]] for r in orig_ok), sum(sv0[r["cf_id"]] for r in orig_ok))
        out[vname] = res
    return out


def _controls(items, a2_sel, sv0_cv, cv, failure, classes, hit) -> dict[str, Any]:
    """Normal expression-mismatch controls: real Dev questions with reviewed GT."""
    lex = [i for i in items if outcome(set(i["relevant"]), _top(i), a2_sel[i["id"]]) == "false_rejection"
           and {"lexical_mismatch", "function_term_threshold"} & set(_phase1_tags(failure.get(i["id"])))]
    res = {"basis": "A2 false rejections tagged lexical_mismatch / function_term_threshold in Phase 1 (tag unreviewed, GT reviewed)"}
    adopted = lambda sel, i: bool(set(sel[i["id"]]) & set(i["relevant"]))  # noqa: E731
    per_seed_lex, per_seed_lost = [], []
    for run, base in zip(cv["runs"], sv0_cv["runs"]):
        sel, bsel = run["selected"], base["selected"]
        per_seed_lex.append(sum(adopted(sel, i) for i in lex))
        ok = [i for i in items if adopted(bsel, i)]
        per_seed_lost.append((sum(not adopted(sel, i) for i in ok), len(ok)))
    r0, b0 = cv["runs"][0], sv0_cv["runs"][0]
    res["expression_mismatch_adopted_seed0"] = mm.rate(sum(adopted(r0["selected"], i) for i in lex), len(lex))
    res["expression_mismatch_adopted_sv0_seed0"] = mm.rate(sum(adopted(b0["selected"], i) for i in lex), len(lex))
    res["expression_mismatch_adopted_mean"] = round(sum(per_seed_lex) / len(per_seed_lex) / max(len(lex), 1), 4)
    ok0 = [i for i in items if adopted(b0["selected"], i)]
    res["sv0_adopted_questions_newly_lost_seed0"] = mm.rate(sum(not adopted(r0["selected"], i) for i in ok0), len(ok0))
    res["sv0_adopted_questions_newly_lost_mean"] = round(sum(a / b for a, b in per_seed_lost) / len(per_seed_lost), 4)
    # provisional chunk classes: accepted at the seed-0 fold thresholds of each question
    acc, n = Counter(), Counter()
    for k, i in enumerate(items):
        for j, c in enumerate(hit[i["id"]]):
            cls = classes.get((i["id"], c))
            if not cls:
                continue
            ok = int(r0["mask"][k]) >> j & 1
            for flag, on in (("sufficient", cls["class"] == "sufficient"), ("partial", cls["class"] == "partial"),
                             ("topic_only", cls["class"] == "topic_only"), ("entity_mismatch", cls["entity_mismatch"]),
                             ("condition_mismatch", cls["condition_mismatch"])):
                if on:
                    n[flag] += 1
                    acc[flag] += ok
    res["provisional_chunk_acceptance_seed0"] = {f: mm.rate(acc[f], n[f]) for f in n}
    return res


def _diagnostics(items, sig, hit, classes, cf_rows, groups) -> dict[str, Any]:
    """Threshold-free separation of each signal (GT chunks, provisional classes, CF pairs)."""
    keys = ["sv0"] + [k for name in SIGNALS + ABLATIONS for k in signal_keys(name)]
    pairs = [(i, c) for i in items for c in hit[i["id"]]]
    out = {}
    tc = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "target_change"}
    og = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "original"}
    clear = set(groups["clear_ids"])
    for k in keys:
        val = lambda i, c, k=k: sig[(i["id"], c)][k]  # noqa: E731
        pos = [val(i, c) for i, c in pairs if {h["chunk_id"]: h["document_id"] for h in i["hits"]}[c] in i["relevant"]]
        neg = [val(i, c) for i, c in pairs if {h["chunk_id"]: h["document_id"] for h in i["hits"]}[c] not in i["relevant"]]
        cl = {(i["id"], c): classes.get((i["id"], c)) for i, c in pairs}
        suff = [val(i, c) for i, c in pairs if cl[(i["id"], c)] and cl[(i["id"], c)]["class"] == "sufficient"]
        ent = [val(i, c) for i, c in pairs if cl[(i["id"], c)] and cl[(i["id"], c)]["entity_mismatch"]]
        allv = [v for v in (val(i, c) for i, c in pairs) if v is not None]
        sd = float(np.std(allv)) if allv else None
        drops = []
        for q, r in tc.items():
            a, b = sig[(og[q]["cf_id"], og[q]["cf_id"])][k], sig[(r["cf_id"], r["cf_id"])][k]
            if a is not None and b is not None:
                drops.append((a - b, r["cf_id"] in clear, a, b))
        out[k] = {"gt_chunk_separation": mm.separation([x for x in pos if x is not None], [x for x in neg if x is not None]),
                  "provisional_sufficient_vs_entity_mismatch": mm.separation([x for x in suff if x is not None], [x for x in ent if x is not None]),
                  "dev_top5_sd": round(sd, 4) if sd else None,
                  "cf_pairs": {"n": len(drops), "lower_than_original": sum(d > 0 for d, *_ in drops),
                               "mean_drop": round(float(np.mean([d for d, *_ in drops])), 4),
                               "standardised_mean_drop": round(float(np.mean([d for d, *_ in drops])) / sd, 3) if sd else None,
                               "auroc_original_vs_target": mm.auroc([a for _, _, a, _ in drops], [b for *_, b in drops]),
                               "auroc_clear_only": mm.auroc([a for _, c, a, _ in drops if c], [b for _, c, _, b in drops if c])}}
    return out


COMPARE = ("sv1u", "sv1", "sv1~oovx", "sv2c~oovx", "sv2a@0.5~oovx", "sv2a@0.55~oovx")


def _comparisons(items, sig, hit, cf_rows, groups, cv_all) -> dict[str, Any]:
    """Is a signal really better than SV-0?  Question-resampled GT AUROC bootstrap, pair-resampled CF
    AUROC bootstrap, and per-seed CV differences of the gate variants against SV-0."""
    import random

    as_map = lambda k: {i["id"]: {c: sig[(i["id"], c)][k] for c in hit[i["id"]]} for i in items}  # noqa: E731
    base = as_map("sv0")
    og = {r["query_id"]: r["cf_id"] for r in cf_rows if r["variant_type"] == "original"}
    tc = [(og[r["query_id"]], r["cf_id"], r["cf_id"] in set(groups["clear_ids"])) for r in cf_rows if r["variant_type"] == "target_change"]
    out: dict[str, Any] = {"gt_auroc_vs_sv0": {}, "cf_auroc_vs_sv0": {}, "cv_vs_sv0": {}}
    for k in COMPARE:
        out["gt_auroc_vs_sv0"][k] = mm.paired_bootstrap(items, base, as_map(k))
        rng, diffs = random.Random(0), []

        def cf_auc(pairs, key):
            return mm.auroc([sig[(o, o)][key] for o, _, _ in pairs], [sig[(t, t)][key] for _, t, _ in pairs])

        for _ in range(2000):
            smp = [tc[rng.randrange(len(tc))] for _ in tc]
            a, b2 = cf_auc(smp, "sv0"), cf_auc(smp, k)
            if a is not None and b2 is not None:
                diffs.append(b2 - a)
        diffs.sort()
        out["cf_auroc_vs_sv0"][k] = {"difference": round(cf_auc(tc, k) - cf_auc(tc, "sv0"), 4),
                                     "ci95": [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs)) - 1], 4)],
                                     "pairs": len(tc), "label_basis": "provisional"}
    sv0 = cv_all["SV-0"]["runs"]
    for vname, cv in cv_all.items():
        if vname in ("A2", "Dense", "SV-0"):
            continue
        d = {m: [r["summary"][m]["value"] - b["summary"][m]["value"] for r, b in zip(cv["runs"], sv0, strict=True)] for m in ("adoption", "frr", "far")}
        out["cv_vs_sv0"][vname] = {m: {"mean": round(sum(v) / len(v), 4), "min": round(min(v), 4), "max": round(max(v), 4),
                                       "seeds_better": sum((x > 0) if m == "adoption" else (x < 0) for x in v),
                                       "seeds_worse": sum((x < 0) if m == "adoption" else (x > 0) for x in v)} for m, v in d.items()}
    return out


def _query_tokens_for(term: str | None, query: str, offsets) -> list[int]:
    if not term or term not in query:
        return []
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(term), query)]
    return [k for k, o in enumerate(offsets) if o and any(o[0] < e and s < o[1] for s, e in spans)]


def target_info(cf_rows, groups, aligned, idf) -> dict[str, dict[str, Any]]:
    """Per target-change case: is the replaced target (when written literally in the query) among the
    top-k important query tokens, and how well is it aligned before and after the edit."""
    _, _, _, _, _, token_importance, top_important = _backend_scope()
    g = {x["cf_id"]: x for x in groups["rows"]}
    og = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "original"}
    out = {}
    for r in cf_rows:
        if r["variant_type"] != "target_change":
            continue
        at, ao = aligned[(r["cf_id"], r["cf_id"])], aligned[(og[r["query_id"]]["cf_id"], og[r["query_id"]]["cf_id"])]
        offsets = [tuple(o) if o else None for o in at["query_token_offsets"]]
        idx = _query_tokens_for(g[r["cf_id"]]["target_term"], r["query"], offsets)
        imp = token_importance(at["query_token_ids"], at["query_tokens"], at["query_token_is_special"], idf)
        top = top_important(imp, TOP_IMPORTANT)
        content = sorted((t for t in imp if t.weight > 0), key=lambda t: (-t.weight, t.index))
        rank = {t.index: n + 1 for n, t in enumerate(content)}
        imp_x = token_importance(at["query_token_ids"], at["query_tokens"], at["query_token_is_special"], idf, oov_policy="exclude")
        top_x = top_important(imp_x, TOP_IMPORTANT)
        out[r["cf_id"]] = {
            "query_tokens_out_of_kb": [t.token for t in imp if t.in_kb is False],
            "in_top_important_oov_excluded": any(k in top_x for k in idx),
            "top_important_tokens_oov_excluded": [at["query_tokens"][k] for k in top_x],
            "target_term": g[r["cf_id"]]["target_term"], "literal_in_query": bool(idx),
            "target_tokens": [at["query_tokens"][k] for k in idx],
            "target_idf": [round(imp[k].idf, 3) if imp[k].idf else None for k in idx],
            "target_best_importance_rank": min((rank[k] for k in idx if k in rank), default=None),
            "content_tokens": len(content),
            "in_top_important": any(k in top for k in idx),
            "top_important_tokens": [at["query_tokens"][k] for k in top],
            "target_min_sim_original": round(min(ao["token_max_similarity"][k] for k in idx), 4) if idx else None,
            "target_min_sim_target_change": round(min(at["token_max_similarity"][k] for k in idx), 4) if idx else None,
            "target_matched_doc_tokens": [at["matched_document_token"][k] for k in idx]}
    return out


def _target_summary(info: Mapping[str, Mapping[str, Any]], clear: set[str]) -> dict[str, Any]:
    lit = [v for v in info.values() if v["literal_in_query"]]
    res = {"target_term_literally_in_query": mm.rate(len(lit), len(info)),
           "in_top_important_of_literal": mm.rate(sum(v["in_top_important"] for v in lit), len(lit)),
           "in_top_important_of_literal_clear": mm.rate(sum(v["in_top_important"] for k, v in info.items() if v["literal_in_query"] and k in clear),
                                                         sum(1 for k, v in info.items() if v["literal_in_query"] and k in clear)),
           "in_top_important_of_literal_oov_excluded": mm.rate(sum(v["in_top_important_oov_excluded"] for v in lit), len(lit)),
           "top_important_tokens_out_of_kb": mm.rate(sum(t in v["query_tokens_out_of_kb"] for v in info.values() for t in v["top_important_tokens"]),
                                                     sum(len(v["top_important_tokens"]) for v in info.values()))}
    for tau in TAUS:
        res[f"target_weak_after_edit@{tau}"] = mm.rate(sum(v["target_min_sim_target_change"] < tau for v in lit), len(lit))
        res[f"target_weak_before_edit@{tau}"] = mm.rate(sum(v["target_min_sim_original"] < tau for v in lit), len(lit))
    return res


def _cf_cases(cf_rows, groups, sig, cv_all, tinfo) -> list[dict[str, Any]]:
    g = {x["cf_id"]: x for x in groups["rows"]}
    og = {r["query_id"]: r for r in cf_rows if r["variant_type"] == "original"}
    out = []
    for r in cf_rows:
        if r["variant_type"] != "target_change":
            continue
        o = og[r["query_id"]]
        so, st = sig[(o["cf_id"], o["cf_id"])], sig[(r["cf_id"], r["cf_id"])]
        decisions = {}
        for vname, cv in cv_all.items():
            if vname in ("A2", "Dense"):
                continue
            run = cv["runs"][0]
            th = {t["fold"]: t for t in run["thresholds"]}[run["fold_of"][r["query_id"]]]
            decisions[vname] = {"original_accepted": _accept(so, vname, th), "target_change_accepted": _accept(st, vname, th)}
        out.append({"cf_id": r["cf_id"], "query_id": r["query_id"], "query": r["query"], "change": r["change_description"],
                    "case_group": g[r["cf_id"]], "target": tinfo[r["cf_id"]],
                    "signals": {k: {"original": so[k], "target_change": st[k]} for k in so if k != "assessment"},
                    "weak_tokens_target_change": [w.to_dict() for w in st["assessment"].weak_alignment_tokens[:6]],
                    "weak_tokens_original": [w.to_dict() for w in so["assessment"].weak_alignment_tokens[:6]],
                    "decisions_seed0": decisions})
    return out


def _dev_changes(items, cv_all, sig, hit) -> list[dict[str, Any]]:
    base = cv_all["SV-0"]["runs"][0]["selected"]
    rows = []
    for vname, cv in cv_all.items():
        if vname in ("A2", "Dense", "SV-0"):
            continue
        sel = cv["runs"][0]["selected"]
        for i in items:
            a = outcome(set(i["relevant"]), _top(i), base[i["id"]])
            b = outcome(set(i["relevant"]), _top(i), sel[i["id"]])
            if a != b:
                rows.append({"variant": vname, "id": i["id"], "query": i["query"], "sv0_outcome": a, "variant_outcome": b,
                             "chunks": [{"chunk_id": c, "document_id": h["document_id"], "relevant": h["document_id"] in i["relevant"],
                                         **{k: sig[(i["id"], c)][k] for k in ("sv0", "sv1", "sv2c", "sv2a@0.5", "sv2b@0.5")},
                                         "weak_tokens": [w.query_token for w in sig[(i["id"], c)]["assessment"].weak_alignment_tokens[:5]]}
                                        for c, h in zip(hit[i["id"]], i["hits"][:TOP_K])]})
    return rows


# ---------------------------------------------------------------- manifest / CLI


def write_manifest(out: Path, args: argparse.Namespace, argv: Sequence[str]) -> None:
    path = out / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema_version": SCHEMA, "commands": []}
    m["commands"].append({"at": datetime.now(timezone.utc).isoformat(), "argv": shlex.join(["python", "-m", "rag.evaluation.ace.scope_benchmark", *argv])})
    m["git"] = {"commit": ea._git("rev-parse", "HEAD"), "branch": ea._git("branch", "--show-current"),
                "dirty": (ea._git("status", "--porcelain") or "").splitlines()}
    m["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(), "hf_offline": os.environ.get("HF_HUB_OFFLINE")}
    inputs = m.setdefault("inputs", {})
    for key in ("cache", "gt", "kb"):
        p = getattr(args, key, None)
        if p:
            inputs[key] = {"path": str(p), "sha256": ea.file_sha(Path(p))}
    if getattr(args, "labels", None):
        inputs["labels"] = {p.name: ea.file_sha(p) for p in sorted(Path(args.labels).glob("*.jsonl"))}
    m["conditions"] = {"top_k": TOP_K, "retrieval": "fixed cached BGE-M3 Top-5 (no live Chroma)", "context_builder": "unchanged build_official_context",
                       "taus": TAUS, "top_important": TOP_IMPORTANT, "sv_grid": SV_GRID, "cv": f"{FOLDS}-fold x {REPEATS}, question grouped",
                       "excluded": ["constraint validator", "answerability", "ECM", "FEG", "CDC", "SEV / LLM", "sidecar scope", "localized matching"],
                       "split": "dev only; Test 95 not opened"}
    path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("idf"); p.add_argument("--kb", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("groups"); p.add_argument("--labels", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("share-check"); p.add_argument("--out", type=Path, required=True)
    for name in ("score", "evaluate"):
        p = sub.add_parser(name)
        for a in ("--cache", "--gt", "--labels", "--out"):
            p.add_argument(a, type=Path, required=True)
        p.add_argument("--phase3b", type=Path, required=name == "evaluate")
        if name == "evaluate":
            p.add_argument("--phase1", type=Path, required=True)
        else:
            p.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "idf":
        res = build_idf_cmd(args.kb, args.out)
    elif args.cmd == "groups":
        if (args.out / "cf-case-groups.json").exists():
            raise SystemExit("case groups already fixed; refusing to overwrite")
        res = case_groups(_labels(args.labels, "counterfactual_dev.jsonl"))
        (args.out / "cf-case-groups.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        res = {"clear": len(res["clear_ids"]), "user_listed_excluded": len(res["user_listed_only_ids"])}
    elif args.cmd == "share-check":
        res = share_check(args.out)
    elif args.cmd == "score":
        res = score(args.cache, args.gt, args.labels, args.out, args.phase3b, device=args.device)
    else:
        rep = evaluate(args.cache, args.gt, args.labels, args.phase1, args.phase3b, args.out)
        res = rep["a2_reproduction"].get("matches_reference")
        if not all(res.values()):
            write_manifest(args.out, args, argv)
            print(json.dumps(res))
            return 1
    print(json.dumps(res, ensure_ascii=False, indent=1, default=_json_default)[:4000])
    write_manifest(args.out, args, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
