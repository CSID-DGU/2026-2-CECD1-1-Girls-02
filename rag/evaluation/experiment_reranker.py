"""R2: cross-encoder reranking on top of official dense retrieval (experiment only).

Production retrieval is untouched.  Per question, dense retrieval runs once
(top-``MAX_CANDIDATES`` chunks with the mandatory access filter) and the
reranker scores every (question, chunk text) pair once; every variant is a
slice of those two rankings:

    R0    dense top-5                 (current)
    R2-A  dense top-10                (candidate-pool control)
    R2-B  dense top-20                (candidate-pool control)
    R2-C  dense top-10 -> rerank -> 5
    R2-D  dense top-20 -> rerank -> 5
    R2-E  dense top-20 -> rerank -> 3
    R2-F  dense top-20 -> rerank -> 10
    R2-G  dense top-30 -> rerank -> 5

Reranker input is the original question and the chunk text exactly as stored
(FAQ chunks already carry "카테고리/질문/답변", policy chunks "문서/섹션/내용");
GT labels never reach the model.  Dense and reranker scores are kept apart and
never mixed.  The current ``assess_answerability`` + ``build_official_context``
run on each variant's returned chunks (no guardrail, no LLM).

    .venv-rag/bin/python -m rag.evaluation.experiment_reranker \
      --dev PATH/gt_v2_dev.jsonl --reference-test PATH/gt_v2_test.jsonl \
      --exclude-ids data/evaluation/gt_reviewed.jsonl --include-pending
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import log2
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from rag.app.retrieval.contracts import SearchRequest
from rag.evaluation.evaluate_retrieval_pure import FILTER, ROOT, _dist, _output_dir, _rate
from rag.evaluation.experiment_dynamic_topk import _sha, load_cases, selection

MODEL = "BAAI/bge-reranker-v2-m3"
MAX_CANDIDATES = 30
MAX_LENGTH = 512  # longest official chunk is 448 reranker tokens; nothing is truncated


@dataclass(frozen=True)
class Variant:
    name: str
    candidates: int
    returned: int
    rerank: bool


VARIANTS = (
    Variant("R0", 5, 5, False), Variant("R2-A", 10, 10, False), Variant("R2-B", 20, 20, False),
    Variant("R2-C", 10, 5, True), Variant("R2-D", 20, 5, True), Variant("R2-E", 20, 3, True),
    Variant("R2-F", 20, 10, True), Variant("R2-G", 30, 5, True),
)


class CrossEncoderReranker:
    """Thin experimental wrapper; scores are raw logits (higher = more relevant)."""

    def __init__(self, model: str = MODEL, *, device: str = "mps", use_fp16: bool = False, batch_size: int = 32) -> None:
        from FlagEmbedding import FlagReranker

        started = perf_counter()
        self.model = FlagReranker(model, use_fp16=use_fp16, devices=[device], batch_size=batch_size, max_length=MAX_LENGTH)
        self.load_seconds = perf_counter() - started
        self.device, self.use_fp16, self.batch_size = device, use_fp16, batch_size

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.compute_score([[query, text] for text in texts], batch_size=self.batch_size, max_length=MAX_LENGTH)
        return [float(scores)] if isinstance(scores, (int, float)) else [float(s) for s in scores]


def returned_chunks(item: Mapping[str, Any], variant: Variant) -> list[dict[str, Any]]:
    pool = item["candidates"][: variant.candidates]
    if variant.rerank:
        pool = sorted(pool, key=lambda c: (-c["rerank_score"], c["dense_rank"]))
    return pool[: variant.returned]


def _docs(chunks: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(dict.fromkeys(c["document_id"] for c in chunks))


def _ndcg(docs: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / log2(r + 1) for r, d in enumerate(docs[:k], 1) if d in relevant)
    ideal = sum(1 / log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_metrics(items: Sequence[Mapping[str, Any]], variant: Variant) -> dict[str, Any]:
    """Document-level Hit/Recall/MRR/NDCG (chunk duplicates collapsed); chunk-level precision."""
    ans = [i for i in items if i["relevant"]]
    out: dict[str, Any] = {}
    for k in (1, 3, 5, 10):
        if k > variant.returned:
            continue
        hit, recall, ndcg, rr, prec = [], [], [], [], []
        for item in ans:
            chunks = returned_chunks(item, variant)[:k]
            docs = _docs(chunks)
            found = item["relevant"] & set(docs)
            hit.append(bool(found)); recall.append(len(found) / len(item["relevant"]))
            ndcg.append(_ndcg(docs, item["relevant"], k))
            rr.append(next((1 / r for r, d in enumerate(docs, 1) if d in item["relevant"]), 0.0))
            prec.append(sum(c["document_id"] in item["relevant"] for c in chunks) / k)
        out[f"@{k}"] = {"hit": round(mean(hit), 4), "recall": round(mean(recall), 4), "ndcg": round(mean(ndcg), 4),
                        "mrr": round(mean(rr), 4), "precision_lower_bound": round(mean(prec), 4)}
    multi = [i for i in ans if len(i["relevant"]) >= 2]
    ranks = []
    for item in ans:
        docs = _docs(returned_chunks(item, variant))
        ranks.extend(r for r, d in enumerate(docs, 1) if d in item["relevant"])
    full = returned_chunks
    return {
        "by_k": out,
        "recall_returned": round(mean(len(i["relevant"] & set(_docs(full(i, variant)))) / len(i["relevant"]) for i in ans), 4),
        "multi_evidence_full_coverage": _rate([i["relevant"] <= set(_docs(full(i, variant))) for i in multi]),
        "mean_relevant_doc_rank_when_returned": round(mean(ranks), 3) if ranks else None,
        "candidate_recall": round(mean(len(i["relevant"] & {c["document_id"] for c in i["candidates"][: variant.candidates]}) / len(i["relevant"]) for i in ans), 4),
        "candidate_missing_queries": sum(not (i["relevant"] & {c["document_id"] for c in i["candidates"][: variant.candidates]}) for i in ans),
        "in_candidates_but_not_returned_queries": sum(
            bool(i["relevant"] & {c["document_id"] for c in i["candidates"][: variant.candidates]})
            and not (i["relevant"] & set(_docs(full(i, variant)))) for i in ans),
        "mean_tokens": round(mean(sum(c["tokens"] for c in full(i, variant)) for i in items), 1),
    }


def selection_metrics(items: Sequence[Mapping[str, Any]], variant: Variant, selected: Mapping[str, list[str]]) -> dict[str, Any]:
    ans = [i for i in items if i["relevant"]]
    una = [i for i in items if not i["relevant"]]
    multi = [i for i in ans if len(i["relevant"]) >= 2]
    kept_rel = [i for i in ans if i["relevant"] & {c["document_id"] for c in returned_chunks(i, variant)}]
    sel_rel = sum(len(set(selected[i["id"]]) & i["relevant"]) for i in ans)
    sel_all = sum(len(selected[i["id"]]) for i in ans)
    return {
        "relevant_evidence_adoption": _rate([bool(set(selected[i["id"]]) & i["relevant"]) for i in ans]),
        "false_rejection_given_returned_relevant": _rate([not set(selected[i["id"]]) & i["relevant"] for i in kept_rel]),
        "false_acceptance_unanswerable": _rate([bool(selected[i["id"]]) for i in una]),
        "multi_evidence_full_adoption": _rate([i["relevant"] <= set(selected[i["id"]]) for i in multi]),
        "unlabeled_evidence_adoption": _rate([bool(set(selected[i["id"]]) - i["relevant"]) for i in ans]),
        "context_relevant_share": round(sel_rel / sel_all, 4) if sel_all else None,
    }


def score_analysis(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ans = [i for i in items if i["relevant"]]
    una = [i for i in items if not i["relevant"]]
    out = {}
    for key in ("dense_score", "rerank_score"):
        top = lambda i, key=key: sorted((c[key] for c in i["candidates"][:20]), reverse=True)
        out[key] = {
            "relevant_chunks_top20": _dist([c[key] for i in ans for c in i["candidates"][:20] if c["document_id"] in i["relevant"]]),
            "unlabeled_chunks_top20_answerable": _dist([c[key] for i in ans for c in i["candidates"][:20] if c["document_id"] not in i["relevant"]]),
            "top1_answerable": _dist([top(i)[0] for i in ans]),
            "top1_unanswerable": _dist([top(i)[0] for i in una]),
            "top1_top2_gap_answerable": _dist([top(i)[0] - top(i)[1] for i in ans]),
            "top1_top2_gap_unanswerable": _dist([top(i)[0] - top(i)[1] for i in una]),
            # Same-category neighbours: best relevant vs best unlabeled chunk sharing its category.
            "relevant_minus_best_same_category_unlabeled": _dist([
                max(c[key] for c in i["candidates"][:20] if c["document_id"] in i["relevant"])
                - max(c[key] for c in i["candidates"][:20] if c["document_id"] not in i["relevant"] and c["category"] in
                      {x["category"] for x in i["candidates"][:20] if x["document_id"] in i["relevant"]})
                for i in ans
                if any(c["document_id"] in i["relevant"] for c in i["candidates"][:20])
                and any(c["document_id"] not in i["relevant"] and c["category"] in
                        {x["category"] for x in i["candidates"][:20] if x["document_id"] in i["relevant"]} for c in i["candidates"][:20])
            ]),
        }
    return out


def segments(item: Mapping[str, Any]) -> list[str]:
    tags = []
    style = item.get("query_style") or ""
    if not item["relevant"]:
        return ["no_official_answer"]
    tags.append("policy_relevant" if any(d.startswith("policy:") for d in item["relevant"]) else "faq_only")
    if len(item["relevant"]) >= 2:
        tags.append("multi_evidence")
    tags.extend({"compound": ["compound"], "colloquial": ["colloquial"], "typo_spacing": ["typo_spacing"],
                 "synonym": ["synonym_or_paraphrase"], "paraphrase": ["synonym_or_paraphrase"],
                 "distractor": ["distractor"]}.get(style, []))
    return tags


def by_segment(items: Sequence[Mapping[str, Any]], variant: Variant, selected: Mapping[str, list[str]]) -> dict[str, Any]:
    groups: dict[str, list] = defaultdict(list)
    for item in items:
        for tag in segments(item):
            groups[tag].append(item)
    out = {}
    for tag, rows in sorted(groups.items()):
        if tag == "no_official_answer":
            out[tag] = {"n": len(rows), "false_acceptance": _rate([bool(selected[i["id"]]) for i in rows])}
            continue
        out[tag] = {"n": len(rows),
                    "hit@1": _rate([bool(_docs(returned_chunks(i, variant))) and _docs(returned_chunks(i, variant))[0] in i["relevant"] for i in rows]),
                    "recall_returned": round(mean(len(i["relevant"] & set(_docs(returned_chunks(i, variant)))) / len(i["relevant"]) for i in rows), 4),
                    "adoption": _rate([bool(set(selected[i["id"]]) & i["relevant"]) for i in rows])}
    return out


def collect(cases, dense, reranker: CrossEncoderReranker, tokens_of: Callable[[str], int]) -> list[dict[str, Any]]:
    items = []
    for case in cases:
        response = dense.search(SearchRequest(case["query"], FILTER, top_k=MAX_CANDIDATES, caller="evaluator"))
        started = perf_counter()
        scores = reranker.score(case["query"], [h.text for h in response.hits])
        rerank_ms = (perf_counter() - started) * 1000
        hits = list(response.hits)
        order = sorted(range(len(hits)), key=lambda n: (-scores[n], n))
        rerank_rank = {n: r for r, n in enumerate(order, 1)}
        items.append({
            "id": case["id"], "query": case["query"], "relevant": set(case["relevant_document_ids"]),
            "query_style": case.get("query_style") or case.get("augmentation_type"), "route": case.get("expected_route"),
            "review_status": case.get("review_status"), "dense_ms": round(response.elapsed_ms, 2), "rerank_ms_top30": round(rerank_ms, 2),
            "hits": hits,
            "candidates": [{"chunk_id": h.chunk_id, "document_id": h.document_id, "category": h.metadata.get("category"),
                            "dense_rank": n + 1, "dense_score": round(float(h.score), 4),
                            "rerank_rank_in_top30": rerank_rank[n], "rerank_score": round(scores[n], 4),
                            "tokens": tokens_of(h.text), "_hit": h} for n, h in enumerate(hits)],
        })
    return items


def run_selection(items, variant: Variant) -> dict[str, list[str]]:
    return {item["id"]: selection(item["query"], [c["_hit"] for c in returned_chunks(item, variant)]) for item in items}


def evaluate(items) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[str]]]]:
    results, selections = [], {}
    for variant in VARIANTS:
        selected = run_selection(items, variant)
        selections[variant.name] = selected
        results.append({"variant": variant.name, "candidates": variant.candidates, "returned": variant.returned, "rerank": variant.rerank,
                        "retrieval": retrieval_metrics(items, variant), "selection": selection_metrics(items, variant, selected),
                        "segments": by_segment(items, variant, selected)})
    return results, selections


def changes(items, a: Variant, b: Variant, selections) -> dict[str, Any]:
    """Per-question improvements/regressions of b over a (top-1 document and returned recall, adoption)."""
    better, worse = [], []
    for item in items:
        if not item["relevant"]:
            continue
        da, db = _docs(returned_chunks(item, a)), _docs(returned_chunks(item, b))
        score = lambda docs, sel: (bool(docs[:1] and docs[0] in item["relevant"]), len(item["relevant"] & set(docs)), bool(set(sel) & item["relevant"]))
        sa, sb = score(da, selections[a.name][item["id"]]), score(db, selections[b.name][item["id"]])
        row = {"id": item["id"], "query": item["query"], "relevant": sorted(item["relevant"]), "a_top1": da[:1], "b_top1": db[:1],
               "a": sa, "b": sb}
        (better if sb > sa else worse if sb < sa else []).append(row)
    return {"improved": len(better), "regressed": len(worse), "improved_examples": better[:15], "regressed_examples": worse[:15]}


def benchmark(texts: Sequence[str], query: str) -> dict[str, Any]:
    import psutil
    import torch

    proc = psutil.Process()
    out = {}
    for device, fp16 in (("cpu", False), ("mps", False), ("mps", True)):
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        rss0 = proc.memory_info().rss
        reranker = CrossEncoderReranker(device=device, use_fp16=fp16)
        reranker.score(query, texts[:4])  # warm-up
        timings = {}
        for n in (10, 20, 30):
            runs = []
            for _ in range(5):
                started = perf_counter(); reranker.score(query, texts[:n]); runs.append((perf_counter() - started) * 1000)
            timings[str(n)] = {"median_ms": round(median(runs), 1), "max_ms": round(max(runs), 1)}
        batches = {}
        for bs in (8, 16, 32):
            reranker.batch_size = bs
            runs = []
            for _ in range(3):
                started = perf_counter(); reranker.score(query, texts[:20]); runs.append((perf_counter() - started) * 1000)
            batches[str(bs)] = round(median(runs), 1)
        out[f"{device}{'-fp16' if fp16 else ''}"] = {
            "load_seconds": round(reranker.load_seconds, 2), "candidates_ms": timings, "batch_size_ms_for_20": batches,
            "rss_increase_mb": round((proc.memory_info().rss - rss0) / 2**20, 1),
            "mps_allocated_mb": round(torch.mps.current_allocated_memory() / 2**20, 1) if device == "mps" else None,
        }
        del reranker
        if device == "mps":
            torch.mps.empty_cache()
    return out


def per_query_rows(items, selections) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        rows.append({
            "id": item["id"], "query": item["query"], "relevant_document_ids": sorted(item["relevant"]),
            "query_style": item["query_style"], "route": item["route"], "review_status": item["review_status"],
            "segments": segments(item), "dense_ms": item["dense_ms"], "rerank_ms_top30": item["rerank_ms_top30"],
            "candidates": [{k: v for k, v in c.items() if k != "_hit"} | {"relevant": c["document_id"] in item["relevant"]} for c in item["candidates"]],
            "variants": {v.name: {"returned_chunk_ids": [c["chunk_id"] for c in returned_chunks(item, v)],
                                  "selected_document_ids": selections[v.name][item["id"]]} for v in VARIANTS},
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R2 reranker experiment on official dense retrieval (read-only).")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--reference-test", type=Path, help="already-seen test split; reported for reference only")
    parser.add_argument("--exclude-ids", type=Path)
    parser.add_argument("--include-pending", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    from rag.app.retrieval.bm25_chroma import OfficialChromaChunkLoader
    from rag.app.retrieval.dense import BgeM3Embedder, ChromaDenseRetriever
    from rag.app.retrieval.official import OfficialKnowledgeSearchService
    from rag.evaluation.compare_live_bm25 import ReadOnlyCollection, read_settings
    from transformers import AutoTokenizer
    import FlagEmbedding

    used = {json.loads(line)["id"] for line in args.exclude_ids.open(encoding="utf-8")} if args.exclude_ids else set()
    dev_cases = load_cases(args.dev, include_pending=args.include_pending, exclude=set())
    test_cases = load_cases(args.reference_test, include_pending=args.include_pending, exclude=used) if args.reference_test else []

    settings = read_settings(args.env)
    collection = ReadOnlyCollection(settings)
    loader = OfficialChromaChunkLoader(collection, collection_name=settings.collection)
    snapshot = loader.load()
    dense = OfficialKnowledgeSearchService(ChromaDenseRetriever(collection, BgeM3Embedder(settings.embedding_model)))
    dense.search(SearchRequest(dev_cases[0]["query"], FILTER, top_k=1, caller="evaluator"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    cache: dict[str, int] = {}

    def tokens_of(text: str) -> int:
        if text not in cache:
            cache[text] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return cache[text]

    sample = dense.search(SearchRequest(dev_cases[0]["query"], FILTER, top_k=MAX_CANDIDATES, caller="evaluator"))
    bench = benchmark([h.text for h in sample.hits], dev_cases[0]["query"])
    reranker = CrossEncoderReranker(device=args.device, use_fp16=False)
    reranker.score(dev_cases[0]["query"], [sample.hits[0].text])

    dev_items = collect(dev_cases, dense, reranker, tokens_of)
    dev_results, dev_sel = evaluate(dev_items)
    by_name = {v.name: v for v in VARIANTS}
    dev_changes = {f"R0->{n}": changes(dev_items, by_name["R0"], by_name[n], dev_sel) for n in ("R2-C", "R2-D", "R2-E", "R2-G")}
    test_items, test_results, test_sel = [], [], {}
    if test_cases:
        test_items = collect(test_cases, dense, reranker, tokens_of)
        test_results, test_sel = evaluate(test_items)

    final = loader.load()
    if final.snapshot_id != snapshot.snapshot_id:
        raise RuntimeError("official collection changed during the experiment")
    output = _output_dir(args.output or ROOT / "data" / "evaluation" / "runs" /
                         (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-reranker"))
    model_dir = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/refs/main"

    def latency(items):
        dense_ms = [i["dense_ms"] for i in items]
        rr = [i["rerank_ms_top30"] for i in items]
        pct = lambda v, q: round(quantiles(v, n=20, method="inclusive")[q], 1)
        return {"dense_ms_p50": round(median(dense_ms), 1), "dense_ms_p95": pct(dense_ms, 18),
                "rerank_top30_ms_p50": round(median(rr), 1), "rerank_top30_ms_p95": pct(rr, 18)}

    summary = {
        "environment": {
            "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "worktree_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
            "collection": settings.collection, "snapshot_id": snapshot.snapshot_id, "chunks": len(snapshot.chunks),
            "embedding_model": settings.embedding_model, "reranker_model": MODEL,
            "reranker_revision": model_dir.read_text().strip() if model_dir.exists() else None,
            "flagembedding": FlagEmbedding.__version__ if hasattr(FlagEmbedding, "__version__") else None,
            "reranker_device": args.device, "reranker_fp16": False, "reranker_max_length": MAX_LENGTH,
            "reranker_input": "[question, chunk text as stored]; no labels, no metadata added",
            "score_semantics": "dense = 1/(1+squared L2); rerank = raw cross-encoder logit; never mixed",
            "gt": {"dev": {"path": str(args.dev), "sha1": _sha(args.dev)},
                   **({"reference_test": {"path": str(args.reference_test), "sha1": _sha(args.reference_test)}} if args.reference_test else {})},
            "include_pending": args.include_pending,
            "label_caveat": "document-level labels; unlabeled ≠ irrelevant; pending labels are provisional",
            "test_policy": "parameters and model chosen on dev only; reference test already informed earlier decisions",
        },
        "benchmark": bench,
        "dev": {"questions": len(dev_items), "answerable": sum(bool(i["relevant"]) for i in dev_items),
                "multi_evidence": sum(len(i["relevant"]) >= 2 for i in dev_items), "latency": latency(dev_items),
                "variants": dev_results, "changes": dev_changes, "scores": score_analysis(dev_items)},
        "reference_test": {"questions": len(test_items), "answerable": sum(bool(i["relevant"]) for i in test_items),
                           "latency": latency(test_items) if test_items else None, "variants": test_results},
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")
    for split, items, sel in (("dev", dev_items, dev_sel), ("reference-test", test_items, test_sel)):
        if items:
            with (output / f"per-query-{split}.jsonl").open("w", encoding="utf-8") as handle:
                for row in per_query_rows(items, sel):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "comparison-dev.tsv").open("w", encoding="utf-8") as handle:
        handle.write("variant\tcand\tret\trerank\thit@1\thit@3\thit@5\tmrr@5\tndcg@5\trecall_ret\tmulti_full\tcand_recall\tcand_miss\tin_cand_not_ret\ttokens\tadopt\tFR\tFA\tmulti_adopt\tctx_rel\n")
        for v in dev_results:
            r, s, k = v["retrieval"], v["selection"], v["retrieval"]["by_k"]
            g = lambda kk, m: k.get(kk, {}).get(m, "")
            handle.write("\t".join(str(x) for x in (v["variant"], v["candidates"], v["returned"], v["rerank"], g("@1", "hit"), g("@3", "hit"), g("@5", "hit"),
                                                     g("@5", "mrr"), g("@5", "ndcg"), r["recall_returned"], r["multi_evidence_full_coverage"], r["candidate_recall"],
                                                     r["candidate_missing_queries"], r["in_candidates_but_not_returned_queries"], r["mean_tokens"],
                                                     s["relevant_evidence_adoption"], s["false_rejection_given_returned_relevant"], s["false_acceptance_unanswerable"],
                                                     s["multi_evidence_full_adoption"], s["context_relevant_share"])) + "\n")
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
