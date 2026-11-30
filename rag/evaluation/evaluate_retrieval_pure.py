"""Pure retrieval and evidence-selection evaluation on reviewed GT (read-only).

Unlike ``evaluate_gt_live``, this never runs the Agent flow: no input
guardrail, rule handoff, LLM generation or output validation.  GT questions go
straight to the official BGE-M3 ``ChromaDenseRetriever`` with the mandatory
data-access filter kept (official scope, active, APPROVED, DRAFT_ONLY, one
brand collection).

Stage A  retrieval quality at K = 1, 3, 5, 10 (chunk and document level)
Stage B  the current ``assess_answerability`` + ``build_official_context`` on
         the same top-5 chunks, so selection errors are separated from
         retrieval errors
Stage C  score-threshold / relative-margin / top-K what-if on stored results

Relevance labels are document-level and only cover documents a reviewer
listed.  Unlabeled chunks are "unlabeled", not proven irrelevant: Precision@K
and the irrelevant-chunk ratio are lower/upper bounds respectively.

    .venv-rag/bin/python -m rag.evaluation.evaluate_retrieval_pure --gt data/evaluation/gt_reviewed.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from math import log2
from pathlib import Path
from statistics import mean, median, quantiles
import sys
from typing import Any, Mapping, Sequence

from rag.app.evaluation.gt_dataset import evaluation_ready, read_jsonl
from rag.app.retrieval.contracts import KnowledgeScope, SearchFilter, SearchRequest

ROOT = Path(__file__).resolve().parents[2]
FILTER = SearchFilter(scope=KnowledgeScope.OFFICIAL, active_only=True)
KS = (1, 3, 5, 10)
RETRIEVAL_K = 10
AGENT_TOP_K = 5
THRESHOLDS = tuple(round(0.40 + 0.02 * step, 2) for step in range(16))  # 0.40 .. 0.70
MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10)


def _rate(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _mean(values: Sequence[float]) -> float | None:
    return round(mean(values), 4) if values else None


def _dist(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    q = quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else [ordered[0]] * 3
    return {"n": len(ordered), "min": round(ordered[0], 4), "p25": round(q[0], 4), "median": round(median(ordered), 4),
            "p75": round(q[2], 4), "max": round(ordered[-1], 4), "mean": round(mean(ordered), 4)}


def _documents(chunks: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(dict.fromkeys(chunk["document_id"] for chunk in chunks))


def _ndcg(documents: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / log2(rank + 1) for rank, doc in enumerate(documents[:k], 1) if doc in relevant)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_record(case: Mapping[str, Any], response) -> dict[str, Any]:
    relevant = set(case["relevant_document_ids"])
    chunks = [{"rank": rank, "chunk_id": hit.chunk_id, "document_id": hit.document_id,
               "category": hit.metadata.get("category"), "doc_type": hit.metadata.get("document_type"),
               "score": round(float(hit.score), 4), "relevant": hit.document_id in relevant}
              for rank, hit in enumerate(response.hits, 1)]
    relevant_chunks = [chunk for chunk in chunks if chunk["relevant"]]
    first = relevant_chunks[0] if relevant_chunks else None
    return {
        "id": case["id"], "query": case["query"], "query_type": case["query_type"],
        "augmentation_type": case["augmentation_type"], "expected_action": case["expected_action"],
        "answerable": bool(relevant), "relevant_document_ids": sorted(relevant),
        "latency_ms": round(response.elapsed_ms, 2), "chunks": chunks,
        "first_relevant_chunk_rank": first["rank"] if first else None,
        "first_relevant_score": first["score"] if first else None,
        "best_unlabeled_score": max((chunk["score"] for chunk in chunks if not chunk["relevant"]), default=None),
        "unlabeled_above_first_relevant": sum(1 for chunk in chunks if first and not chunk["relevant"] and chunk["rank"] < first["rank"]),
        "top1_top2_gap": round(chunks[0]["score"] - chunks[1]["score"], 4) if len(chunks) > 1 else None,
    }


def retrieval_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answerable = [record for record in records if record["answerable"]]
    by_k = {}
    for k in KS:
        hit, recall, precision, ndcg, rr, irrelevant = [], [], [], [], [], []
        for record in answerable:
            relevant = set(record["relevant_document_ids"])
            top_chunks = record["chunks"][:k]
            top_docs = _documents(top_chunks)
            hit.append(bool(relevant & set(top_docs)))
            recall.append(len(relevant & set(top_docs)) / len(relevant))
            precision.append(sum(chunk["relevant"] for chunk in top_chunks) / k)
            irrelevant.append(sum(not chunk["relevant"] for chunk in top_chunks) / k)
            ndcg.append(_ndcg(top_docs, relevant, k))
            rr.append(next((1 / chunk["rank"] for chunk in top_chunks if chunk["relevant"]), 0.0))
        by_k[f"@{k}"] = {"hit": _mean(hit), "recall": _mean(recall), "precision_lower_bound": _mean(precision),
                         "unlabeled_chunk_ratio_upper_bound": _mean(irrelevant), "ndcg": _mean(ndcg), "mrr": _mean(rr)}
    # The existing evaluate_gt_live definition: document dedupe over 10 chunks, then top-5 documents.
    legacy_hit, legacy_rr = [], []
    for record in answerable:
        docs = _documents(record["chunks"])[:5]
        relevant = set(record["relevant_document_ids"])
        legacy_hit.append(bool(relevant & set(docs)))
        legacy_rr.append(next((1 / rank for rank, doc in enumerate(docs, 1) if doc in relevant), 0.0))
    latencies = [record["latency_ms"] for record in records]
    return {
        "answerable_queries": len(answerable), "unanswerable_queries": len(records) - len(answerable),
        "chunk_level_by_k": by_k,
        "legacy_definition": {"hit_at_5_docs_from_10_chunks": _mean(legacy_hit), "mrr_docs_from_10_chunks": _mean(legacy_rr)},
        "latency_ms": {"p50": round(median(latencies), 2), "p95": round(quantiles(latencies, n=20, method="inclusive")[18], 2), "max": round(max(latencies), 2)},
    }


def score_analysis(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answerable = [record for record in records if record["answerable"]]
    unanswerable = [record for record in records if not record["answerable"]]
    top5 = [chunk for record in answerable for chunk in record["chunks"][:AGENT_TOP_K]]
    return {
        "relevant_chunk_scores_top10": _dist([c["score"] for r in answerable for c in r["chunks"] if c["relevant"]]),
        "unlabeled_chunk_scores_top10_answerable": _dist([c["score"] for r in answerable for c in r["chunks"] if not c["relevant"]]),
        "first_relevant_score": _dist([r["first_relevant_score"] for r in answerable if r["first_relevant_score"] is not None]),
        "best_unlabeled_score_answerable": _dist([r["best_unlabeled_score"] for r in answerable if r["best_unlabeled_score"] is not None]),
        "top1_score_answerable": _dist([r["chunks"][0]["score"] for r in answerable]),
        "top1_score_unanswerable": _dist([r["chunks"][0]["score"] for r in unanswerable]),
        "top1_top2_gap_relevant_first": _dist([r["top1_top2_gap"] for r in answerable if r["first_relevant_chunk_rank"] == 1]),
        "top1_top2_gap_unanswerable": _dist([r["top1_top2_gap"] for r in unanswerable]),
        "top5_chunks_relevant_share": _rate([c["relevant"] for c in top5]),
        "patterns": {
            "relevant_top1_but_rest_unlabeled_top5": sum(1 for r in answerable if r["first_relevant_chunk_rank"] == 1 and sum(c["relevant"] for c in r["chunks"][:5]) == 1),
            "unlabeled_ranked_above_relevant": sum(1 for r in answerable if (r["first_relevant_chunk_rank"] or 99) > 1),
            "relevant_missing_from_top5": sum(1 for r in answerable if (r["first_relevant_chunk_rank"] or 99) > 5),
            "relevant_missing_from_top10": sum(1 for r in answerable if r["first_relevant_chunk_rank"] is None),
        },
    }


def selection_record(case: Mapping[str, Any], record: Mapping[str, Any], hits) -> dict[str, Any]:
    """Stage B: current answerability + context builder on the same top-5 chunks, no guardrail."""
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.ai.answerability import assess_answerability
    from app.ai.context import RetrievedChunk, build_official_context

    relevant = set(case["relevant_document_ids"])
    chunks = [RetrievedChunk(hit.chunk_id, hit.text, hit.score, {**hit.metadata, "document_id": hit.document_id})
              for hit in hits[:AGENT_TOP_K]]
    assessment = assess_answerability(case["query"], chunks)
    context = build_official_context(assessment.eligible_hits, max_chunks=AGENT_TOP_K)
    doc_of = {chunk.chunk_id: str(chunk.metadata["document_id"]) for chunk in chunks}
    selected = [doc_of[chunk_id] for chunk_id in context.selected_chunk_ids]
    retrieved_relevant = [chunk.chunk_id for chunk in chunks if doc_of[chunk.chunk_id] in relevant]
    if not relevant:
        outcome = "false_acceptance" if selected else "correct_rejection"
    elif not retrieved_relevant:
        outcome = "retrieval_failure"
    elif not set(selected) & relevant:
        outcome = "false_rejection"
    elif any(doc not in relevant for doc in selected):
        outcome = "accepted_with_unlabeled"
    else:
        outcome = "clean"
    return {
        "id": case["id"], "inferred_categories": list(assessment.inferred_categories), "reason": assessment.reason,
        "selected_chunk_ids": list(context.selected_chunk_ids), "selected_document_ids": selected,
        "selected_relevant": sum(doc in relevant for doc in selected), "selected_unlabeled": sum(doc not in relevant for doc in selected),
        "retrieved_relevant_top5": len(retrieved_relevant), "outcome": outcome,
    }


def selection_metrics(selections: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answerable = {record["id"] for record in records if record["answerable"]}
    ans = [s for s in selections if s["id"] in answerable]
    una = [s for s in selections if s["id"] not in answerable]
    with_relevant = [s for s in ans if s["retrieved_relevant_top5"]]
    selected_total = sum(s["selected_relevant"] + s["selected_unlabeled"] for s in selections)
    return {
        "outcomes_answerable": dict(Counter(s["outcome"] for s in ans)),
        "outcomes_unanswerable": dict(Counter(s["outcome"] for s in una)),
        "relevant_evidence_adoption_rate": _rate([s["selected_relevant"] > 0 for s in ans]),
        "false_rejection_rate_given_relevant_retrieved": _rate([s["selected_relevant"] == 0 for s in with_relevant]),
        "false_acceptance_rate_unanswerable": _rate([bool(s["selected_document_ids"]) for s in una]),
        "unlabeled_evidence_adoption_rate_answerable": _rate([s["selected_unlabeled"] > 0 for s in ans]),
        "context_relevant_chunk_share": round(sum(s["selected_relevant"] for s in ans) / max(1, sum(s["selected_relevant"] + s["selected_unlabeled"] for s in ans)), 4),
        "context_chunks_total": selected_total,
        "rejection_reasons": dict(Counter(s["reason"] or "-" for s in selections if not s["selected_document_ids"])),
    }


def filter_simulation(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def evaluate(keep) -> dict[str, Any]:
        rel_total = rel_kept = unl_total = unl_kept = 0
        lost_queries = kept_any_relevant = 0
        for record in answerable:
            kept = [chunk for chunk in record["chunks"][:AGENT_TOP_K] if keep(record, chunk)]
            rel = [chunk for chunk in record["chunks"][:AGENT_TOP_K] if chunk["relevant"]]
            rel_total += len(rel); rel_kept += sum(chunk["relevant"] for chunk in kept)
            unl_total += AGENT_TOP_K - len(rel); unl_kept += sum(not chunk["relevant"] for chunk in kept)
            if rel and not any(chunk["relevant"] for chunk in kept):
                lost_queries += 1
            kept_any_relevant += any(chunk["relevant"] for chunk in kept)
        blocked = sum(1 for record in unanswerable if not any(keep(record, chunk) for chunk in record["chunks"][:AGENT_TOP_K]))
        kept_total = rel_kept + unl_kept
        with_rel = sum(1 for r in answerable if any(c["relevant"] for c in r["chunks"][:AGENT_TOP_K]))
        return {
            "relevant_chunk_retention": round(rel_kept / rel_total, 4) if rel_total else None,
            "unlabeled_chunk_removal": round(1 - unl_kept / unl_total, 4) if unl_total else None,
            "precision_lower_bound": round(rel_kept / kept_total, 4) if kept_total else None,
            "query_hit_after_filter": round(kept_any_relevant / len(answerable), 4),
            "relevant_evidence_loss_rate": round(lost_queries / with_rel, 4) if with_rel else None,
            "unanswerable_block_rate": round(blocked / len(unanswerable), 4) if unanswerable else None,
            "mean_kept_chunks_answerable": round(kept_total / len(answerable), 2),
        }

    return {
        "scope": f"top-{AGENT_TOP_K} chunks (what the Agent receives)",
        "absolute_threshold": {str(t): evaluate(lambda r, c, t=t: c["score"] >= t) for t in THRESHOLDS},
        "relative_margin_to_top1": {str(m): evaluate(lambda r, c, m=m: c["score"] >= r["chunks"][0]["score"] - m) for m in MARGINS},
        "top_k_only": {str(k): evaluate(lambda r, c, k=k: c["rank"] <= k) for k in (1, 2, 3, 5)},
        "threshold_and_margin": {f"{t}|{m}": evaluate(lambda r, c, t=t, m=m: c["score"] >= t and c["score"] >= r["chunks"][0]["score"] - m)
                                 for t in (0.50, 0.52, 0.55) for m in (0.04, 0.06, 0.08)},
    }


def _output_dir(path: Path | None) -> Path:
    path = path or ROOT / "data" / "evaluation" / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-pure-retrieval")
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT) and not resolved.is_relative_to((ROOT / "data" / "evaluation").resolve()):
        raise SystemExit("results contain GT questions; write them under data/evaluation/ or outside the checkout")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure dense retrieval + evidence selection evaluation (read-only).")
    parser.add_argument("--gt", type=Path, default=ROOT / "data" / "evaluation" / "gt_reviewed.jsonl")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-pending", action="store_true",
                        help="also evaluate unreviewed (pending) GT labels; results are provisional")
    parser.add_argument("--exclude-ids", type=Path, help="JSONL whose IDs must be skipped (e.g. design data)")
    args = parser.parse_args(argv)

    from rag.app.retrieval.dense import BgeM3Embedder, ChromaDenseRetriever
    from rag.app.retrieval.official import OfficialKnowledgeSearchService
    from rag.evaluation.compare_live_bm25 import ReadOnlyCollection, read_settings

    rows, issues = read_jsonl(args.gt)
    if issues:
        raise SystemExit(f"GT parse errors: {[issue.message for issue in issues]}")
    excluded = {json.loads(line)["id"] for line in args.exclude_ids.open(encoding="utf-8")} if args.exclude_ids else set()
    cases = [
        case for _, case in rows
        if case["id"] not in excluded and (
            evaluation_ready(case)
            or (args.include_pending and case.get("review_status") == "pending" and not case.get("hold_reason"))
        )
    ]
    settings = read_settings(args.env)
    collection = ReadOnlyCollection(settings)
    dense = OfficialKnowledgeSearchService(ChromaDenseRetriever(collection, BgeM3Embedder(settings.embedding_model)))
    dense.search(SearchRequest(cases[0]["query"], FILTER, top_k=1, caller="evaluator"))  # warm-up

    records, selections = [], []
    for case in cases:
        response = dense.search(SearchRequest(case["query"], FILTER, top_k=RETRIEVAL_K, caller="evaluator"))
        record = retrieval_record(case, response)
        records.append(record)
        selections.append(selection_record(case, record, response.hits))

    output = _output_dir(args.output)
    summary = {
        "gt": str(args.gt), "cases": len(cases), "strategy": "dense (BGE-M3, ChromaDenseRetriever)",
        "include_pending": args.include_pending, "pending_cases": sum(case.get("review_status") != "reviewed" for case in cases),
        "excluded_ids": len(excluded),
        "filter": "official scope, active, APPROVED, DRAFT_ONLY; collection " + settings.collection,
        "excluded_from_stage_a": "input guardrail, rule handoff, category gate, answerability, LLM, output validation",
        "label_caveat": "document-level labels; unlabeled chunks are not proven irrelevant",
        "stage_a_retrieval": retrieval_metrics(records),
        "stage_a_scores": score_analysis(records),
        "stage_b_selection": selection_metrics(selections, records),
        "stage_c_filter_simulation": filter_simulation(records),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    selection_by_id = {selection["id"]: selection for selection in selections}
    with (output / "per-query.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps({**record, "selection": selection_by_id[record["id"]]}, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("stage_a_retrieval", "stage_b_selection")}, ensure_ascii=False, indent=1))
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
