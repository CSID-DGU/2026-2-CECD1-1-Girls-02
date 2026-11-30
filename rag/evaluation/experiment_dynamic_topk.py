"""Dynamic Top-K / score-filter experiment on official dense retrieval (read-only).

Retrieval runs once per question (top-10 BGE-M3 chunks, mandatory access
filter kept).  Every post-processing variant re-uses the same hits:

    R0    fixed top-5 (current production)
    R1-A  fixed top-3
    R1-B  absolute score  score >= t            (candidates: top-5 or top-10)
    R1-C  relative margin score >= top1 - m     (candidates: top-5 or top-10)
    R1-D  both conditions

For each variant: pure-retrieval quality on the kept chunks, then the current
``assess_answerability`` + ``build_official_context`` on the same kept chunks
(guardrails, Agent classification, rule handoff and the LLM are never run;
``answerability.py`` is not modified).

Labels are document-level and may be incomplete, so unlabeled chunks are
reported as "unlabeled", never as proven wrong.  Precision is pooled over all
kept chunks (relevant kept / kept); a question keeping zero chunks contributes
nothing to the pool and is counted in ``zero_chunk_queries``.

    .venv-rag/bin/python -m rag.evaluation.experiment_dynamic_topk \
      --dev PATH/gt_v2_dev.jsonl --test PATH/gt_v2_test.jsonl \
      --exclude-ids data/evaluation/gt_reviewed.jsonl --include-pending
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from rag.app.evaluation.gt_dataset import read_jsonl
from rag.app.retrieval.contracts import SearchRequest
from rag.evaluation.evaluate_retrieval_pure import FILTER, ROOT, RETRIEVAL_K, _output_dir, _rate

CANDIDATE_KS = (5, 10)
THRESHOLDS = (0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60)
MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
COMBINED = tuple((t, m) for t in (0.48, 0.50, 0.52) for m in (0.06, 0.08, 0.10, 0.12))


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    keep: Callable[[Sequence[Any]], list[Any]]


def variants() -> list[Variant]:
    out = [Variant("R0:top5", "R0", lambda hits: list(hits[:5])),
           Variant("R1-A:top3", "R1-A", lambda hits: list(hits[:3]))]
    for k in CANDIDATE_KS:
        for t in THRESHOLDS:
            out.append(Variant(f"R1-B:k{k}:t{t}", "R1-B", lambda hits, k=k, t=t: [h for h in hits[:k] if h.score >= t]))
        for m in MARGINS:
            out.append(Variant(f"R1-C:k{k}:m{m}", "R1-C", lambda hits, k=k, m=m: [h for h in hits[:k] if hits and h.score >= hits[0].score - m]))
        for t, m in COMBINED:
            out.append(Variant(f"R1-D:k{k}:t{t}:m{m}", "R1-D",
                               lambda hits, k=k, t=t, m=m: [h for h in hits[:k] if h.score >= t and h.score >= hits[0].score - m]))
    return out


def load_cases(path: Path, *, include_pending: bool, exclude: set[str]) -> list[dict[str, Any]]:
    rows, issues = read_jsonl(path)
    if issues:
        raise SystemExit(f"{path}: GT parse errors {[issue.message for issue in issues]}")
    cases = []
    for _, case in rows:
        if case["id"] in exclude or case.get("hold_reason") or case.get("review_status") == "rejected":
            continue
        if case.get("review_status") != "reviewed" and not include_pending:
            continue
        cases.append(case)
    return cases


def selection(query: str, kept: Sequence[Any]) -> list[str]:
    """Current answerability + context builder on the kept chunks; returns selected document IDs."""
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.ai.answerability import assess_answerability
    from app.ai.context import RetrievedChunk, build_official_context

    chunks = [RetrievedChunk(h.chunk_id, h.text, h.score, {**h.metadata, "document_id": h.document_id}) for h in kept]
    assessment = assess_answerability(query, chunks)
    context = build_official_context(assessment.eligible_hits, max_chunks=max(1, len(chunks)))
    doc_of = {c.chunk_id: str(c.metadata["document_id"]) for c in chunks}
    return [doc_of[chunk_id] for chunk_id in context.selected_chunk_ids]


def evaluate_variant(variant: Variant, items: Sequence[Mapping[str, Any]], tokens_of: Callable[[str], int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ans = [item for item in items if item["relevant"]]
    una = [item for item in items if not item["relevant"]]
    rows, filter_seconds = [], 0.0
    pool_rel = pool_kept = rel_in_top10 = rel_kept_total = 0
    unl_kept_total = 0
    for item in items:
        started = perf_counter()
        kept = variant.keep(item["hits"])
        filter_seconds += perf_counter() - started
        relevant = item["relevant"]
        kept_docs = [h.document_id for h in kept]
        rel_kept = sum(doc in relevant for doc in kept_docs)
        selected = selection(item["query"], kept) if kept else []
        rows.append({
            "id": item["id"], "kept_chunk_ids": [h.chunk_id for h in kept], "kept_scores": [round(h.score, 4) for h in kept],
            "kept_relevant": rel_kept, "kept_unlabeled": len(kept) - rel_kept,
            "kept_relevant_docs": sorted(relevant & set(kept_docs)),
            "tokens": sum(tokens_of(h.text) for h in kept), "characters": sum(len(h.text) for h in kept),
            "selected_document_ids": selected,
        })
        if relevant:
            pool_rel += rel_kept; pool_kept += len(kept)
            rel_in_top10 += sum(h.document_id in relevant for h in item["hits"])
            rel_kept_total += rel_kept; unl_kept_total += len(kept) - rel_kept
    by_id = {row["id"]: row for row in rows}
    multi = [item for item in ans if len(item["relevant"]) >= 2]
    with_rel_top10 = [item for item in ans if any(h.document_id in item["relevant"] for h in item["hits"])]

    def outcome(item):
        row = by_id[item["id"]]
        selected = set(row["selected_document_ids"])
        if not item["relevant"]:
            return "false_acceptance" if selected else "correct_rejection"
        if not row["kept_relevant"]:
            return "relevant_not_kept"
        if not selected & item["relevant"]:
            return "false_rejection"
        return "accepted_with_unlabeled" if selected - item["relevant"] else "clean"

    outcomes_ans = Counter(outcome(item) for item in ans)
    outcomes_una = Counter(outcome(item) for item in una)
    sel_rel = sum(len(set(by_id[i["id"]]["selected_document_ids"]) & i["relevant"]) for i in ans)
    sel_all = sum(len(by_id[i["id"]]["selected_document_ids"]) for i in ans)
    summary = {
        "variant": variant.name, "family": variant.family,
        "retrieval": {
            "query_hit": _rate([by_id[i["id"]]["kept_relevant"] > 0 for i in ans]),
            "relevant_chunk_retention_vs_top10": round(rel_kept_total / rel_in_top10, 4) if rel_in_top10 else None,
            "document_recall": round(sum(len(by_id[i["id"]]["kept_relevant_docs"]) / len(i["relevant"]) for i in ans) / len(ans), 4) if ans else None,
            "all_evidence_lost_rate": _rate([by_id[i["id"]]["kept_relevant"] == 0 for i in with_rel_top10]),
            "multi_evidence_full_coverage": _rate([set(by_id[i["id"]]["kept_relevant_docs"]) == i["relevant"] for i in multi]),
            "precision_pooled_lower_bound": round(pool_rel / pool_kept, 4) if pool_kept else None,
            "unlabeled_kept_per_answerable": round(unl_kept_total / len(ans), 3) if ans else None,
            "mean_chunks": round(sum(len(r["kept_chunk_ids"]) for r in rows) / len(rows), 3),
            "mean_tokens": round(sum(r["tokens"] for r in rows) / len(rows), 1),
            "zero_chunk_queries": sum(not r["kept_chunk_ids"] for r in rows),
            "zero_chunk_answerable": sum(not by_id[i["id"]]["kept_chunk_ids"] for i in ans),
            "unanswerable_block_rate": _rate([not by_id[i["id"]]["kept_chunk_ids"] for i in una]),
            "filter_latency_us_per_query": round(filter_seconds / len(rows) * 1e6, 2),
        },
        "selection": {
            "relevant_evidence_adoption": _rate([bool(set(by_id[i["id"]]["selected_document_ids"]) & i["relevant"]) for i in ans]),
            "false_rejection_given_kept_relevant": _rate([outcome(i) == "false_rejection" for i in ans if by_id[i["id"]]["kept_relevant"]]),
            "false_acceptance_unanswerable": _rate([outcome(i) == "false_acceptance" for i in una]),
            "unlabeled_evidence_adoption": _rate([bool(set(by_id[i["id"]]["selected_document_ids"]) - i["relevant"]) for i in ans]),
            "context_relevant_share": round(sel_rel / sel_all, 4) if sel_all else None,
            "outcomes_answerable": dict(outcomes_ans), "outcomes_unanswerable": dict(outcomes_una),
        },
    }
    for row in rows:
        item = next(i for i in items if i["id"] == row["id"])
        row["outcome"] = outcome(item)
    return summary, rows


def choose(dev: Sequence[Mapping[str, Any]], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the agreed priority order on dev results (never on test)."""
    ref_r, ref_s = reference["retrieval"], reference["selection"]
    eligible = [
        v for v in dev
        if v["retrieval"]["query_hit"] >= ref_r["query_hit"]                                         # 1. hit kept
        and v["retrieval"]["document_recall"] >= ref_r["document_recall"] - 0.01                    # 2. documents
        and (v["retrieval"]["multi_evidence_full_coverage"] or 0) >= (ref_r["multi_evidence_full_coverage"] or 0) - 0.02
        and v["selection"]["false_acceptance_unanswerable"] <= ref_s["false_acceptance_unanswerable"]  # 3. FA
        and v["selection"]["relevant_evidence_adoption"] >= ref_s["relevant_evidence_adoption"]        # 4. adoption
    ]
    ranked = sorted(eligible, key=lambda v: (v["retrieval"]["mean_tokens"], -v["selection"]["relevant_evidence_adoption"]))  # 5. size
    return {"eligible_count": len(eligible), "selected": ranked[0]["variant"] if ranked else reference["variant"],
            "ranking_top5": [v["variant"] for v in ranked[:5]]}


def _sha(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def collect(cases: Sequence[Mapping[str, Any]], dense) -> list[dict[str, Any]]:
    items = []
    for case in cases:
        response = dense.search(SearchRequest(case["query"], FILTER, top_k=RETRIEVAL_K, caller="evaluator"))
        items.append({"id": case["id"], "query": case["query"], "relevant": set(case["relevant_document_ids"]),
                      "query_style": case.get("query_style") or case.get("augmentation_type"), "route": case.get("expected_route"),
                      "origin": case.get("origin", "v1_reviewed"), "review_status": case.get("review_status"),
                      "hits": tuple(response.hits), "latency_ms": round(response.elapsed_ms, 2)})
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dynamic Top-K / score filtering experiment (read-only).")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--exclude-ids", type=Path, help="JSONL whose IDs were already used for design (dropped from test)")
    parser.add_argument("--include-pending", action="store_true", help="include unreviewed (pending) GT labels, marked provisional")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    from rag.app.retrieval.bm25_chroma import OfficialChromaChunkLoader
    from rag.app.retrieval.dense import BgeM3Embedder, ChromaDenseRetriever
    from rag.app.retrieval.official import OfficialKnowledgeSearchService
    from rag.evaluation.compare_live_bm25 import ReadOnlyCollection, read_settings
    from transformers import AutoTokenizer

    used = {json.loads(line)["id"] for line in args.exclude_ids.open(encoding="utf-8")} if args.exclude_ids else set()
    dev_cases = load_cases(args.dev, include_pending=args.include_pending, exclude=set())
    test_cases = load_cases(args.test, include_pending=args.include_pending, exclude=used)

    settings = read_settings(args.env)
    collection = ReadOnlyCollection(settings)
    loader = OfficialChromaChunkLoader(collection, collection_name=settings.collection)
    snapshot = loader.load()
    known = {chunk.metadata["document_id"] for chunk in snapshot.chunks}
    missing = sorted({d for c in (*dev_cases, *test_cases) for d in c["relevant_document_ids"]} - known)
    if missing:
        raise SystemExit(f"relevant document IDs absent from the official collection: {missing}")
    dense = OfficialKnowledgeSearchService(ChromaDenseRetriever(collection, BgeM3Embedder(settings.embedding_model)))
    dense.search(SearchRequest(dev_cases[0]["query"], FILTER, top_k=1, caller="evaluator"))
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
    token_cache: dict[str, int] = {}

    def tokens_of(text: str) -> int:
        if text not in token_cache:
            token_cache[text] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return token_cache[text]

    dev_items = collect(dev_cases, dense)
    dev_results, dev_rows = [], {}
    for variant in variants():
        summary, rows = evaluate_variant(variant, dev_items, tokens_of)
        dev_results.append(summary); dev_rows[variant.name] = rows
    reference = next(r for r in dev_results if r["variant"] == "R0:top5")
    choice = choose(dev_results, reference)

    test_items = collect(test_cases, dense)  # final evaluation only: R0 and the dev-selected variant
    final_variants = [v for v in variants() if v.name in {"R0:top5", choice["selected"]}]
    test_results, test_rows = [], {}
    for variant in final_variants:
        summary, rows = evaluate_variant(variant, test_items, tokens_of)
        test_results.append(summary); test_rows[variant.name] = rows

    final = loader.load()
    if final.snapshot_id != snapshot.snapshot_id:
        raise RuntimeError("official collection changed during the experiment")
    output = _output_dir(args.output or ROOT / "data" / "evaluation" / "runs" /
                         (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-dynamic-topk"))
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())

    def composition(cases, items):
        return {"questions": len(cases), "answerable": sum(bool(i["relevant"]) for i in items),
                "unanswerable_official": sum(not i["relevant"] for i in items),
                "multi_evidence": sum(len(i["relevant"]) >= 2 for i in items),
                "pending_labels": sum(c.get("review_status") != "reviewed" for c in cases),
                "routes": dict(Counter(c.get("expected_route") for c in cases)),
                "latency_ms_p50": sorted(i["latency_ms"] for i in items)[len(items) // 2]}

    summary = {
        "environment": {"git_head": git, "worktree_dirty": dirty, "collection": settings.collection,
                        "snapshot_id": snapshot.snapshot_id, "chunks": len(snapshot.chunks), "documents": len(known),
                        "embedding_model": settings.embedding_model, "retrieval_k": RETRIEVAL_K,
                        "filter": "official scope, active, APPROVED, DRAFT_ONLY",
                        "gt": {"dev": {"path": str(args.dev), "sha1": _sha(args.dev)}, "test": {"path": str(args.test), "sha1": _sha(args.test)}},
                        "include_pending": args.include_pending, "test_excluded_design_ids": len(used & {c["id"] for c in load_cases(args.test, include_pending=True, exclude=set())}),
                        "precision_definition": "pooled relevant kept / kept over answerable questions; zero-chunk questions reported separately",
                        "label_caveat": "document-level labels; unlabeled ≠ irrelevant; pending labels are provisional"},
        "dev": {"composition": composition(dev_cases, dev_items), "variants": dev_results, "selection_rule": choice},
        "test": {"composition": composition(test_cases, test_items), "variants": test_results},
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, items, rows_by_variant in (("dev", dev_items, dev_rows), ("test", test_items, test_rows)):
        with (output / f"per-query-{split}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps({
                    "id": item["id"], "query": item["query"], "relevant_document_ids": sorted(item["relevant"]),
                    "query_style": item["query_style"], "route": item["route"], "origin": item["origin"], "review_status": item["review_status"],
                    "latency_ms": item["latency_ms"],
                    "top10": [{"rank": r, "chunk_id": h.chunk_id, "document_id": h.document_id, "score": round(h.score, 4),
                               "relevant": h.document_id in item["relevant"]} for r, h in enumerate(item["hits"], 1)],
                    "variants": {name: next(row for row in rows if row["id"] == item["id"]) for name, rows in rows_by_variant.items()},
                }, ensure_ascii=False) + "\n")
    with (output / "comparison-dev.tsv").open("w", encoding="utf-8") as handle:
        handle.write("variant\tquery_hit\tdoc_recall\tall_lost\tmulti_full\tprecision\tmean_chunks\tmean_tokens\tblock_unans\tadoption\tFR\tFA\tctx_rel_share\n")
        for v in dev_results:
            r, s = v["retrieval"], v["selection"]
            handle.write("\t".join(str(x) for x in (v["variant"], r["query_hit"], r["document_recall"], r["all_evidence_lost_rate"], r["multi_evidence_full_coverage"],
                                                     r["precision_pooled_lower_bound"], r["mean_chunks"], r["mean_tokens"], r["unanswerable_block_rate"],
                                                     s["relevant_evidence_adoption"], s["false_rejection_given_kept_relevant"], s["false_acceptance_unanswerable"], s["context_relevant_share"])) + "\n")
    print(json.dumps({"dev_choice": choice, "test": [{k: v[k] for k in ("variant", "retrieval", "selection")} for v in test_results]}, ensure_ascii=False, indent=1))
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
