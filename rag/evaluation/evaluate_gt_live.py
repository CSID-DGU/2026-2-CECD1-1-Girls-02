"""Evaluate reviewed GT against the live official collection (read-only).

    .venv-rag/bin/python -m rag.evaluation.evaluate_gt_live \
      --gt data/evaluation/gt_reviewed.jsonl

Only `evaluation_ready` cases (reviewed, no open hold) are used. Three
strategies are measured on one frozen snapshot: production Dense, Basic BM25,
and the Dense + Basic BM25 RRF candidate used by the demo. For each strategy it
reports retrieval metrics (existing `compute_metrics`, unchanged), the Agent's
pre-generation decision (Backend `rag_evaluation.evaluate_case`, unchanged),
and which evidence the context builder would hand to the LLM.

Results contain query text, so they are written under the git-ignored
`data/evaluation/runs/` (or a directory outside the checkout).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from rag.app.evaluation.gt_dataset import evaluation_ready, read_jsonl
from rag.app.evaluation.metrics import compute_metrics
from rag.app.retrieval.contracts import KnowledgeScope, Retriever, SearchFilter, SearchRequest

ROOT = Path(__file__).resolve().parents[2]


def _backend():
    """Import Backend Agent functions lazily so importing this module never shadows `app`."""
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.ai import answerability, context, guardrails, rag_evaluation, retrieval_adapter

    return answerability, context, guardrails, rag_evaluation, retrieval_adapter


FILTER = SearchFilter(scope=KnowledgeScope.OFFICIAL)
RETRIEVAL_K = 10
AGENT_TOP_K = 5  # backend `rag_top_k` default
DECISION_BY_ACTION = {"answer": "GENERATE", "handoff": "HANDOFF"}


class _FixedSearch:
    """Replays already-retrieved Agent hits so Backend scoring sees the same results."""

    def __init__(self, hits) -> None:
        self.hits = tuple(hits)

    def search_official(self, query: str, *, top_k: int):
        return self.hits[:top_k]


def ranked_documents(hits) -> list[str]:
    return list(dict.fromkeys(hit.document_id for hit in hits))


def agent_path(case: Mapping[str, Any], retriever: Retriever) -> dict[str, Any]:
    """Mirror the Agent's guardrail → retrieve → answerability → context steps."""
    answerability, context_module, guardrails, rag_evaluation, retrieval_adapter = _backend()
    guardrail = guardrails.evaluate_input_guardrail(case["query"])
    if guardrail.should_handoff:
        hits, selected = (), ()
    else:
        hits = retrieval_adapter.OfficialRetrievalAdapter(retriever).search_official(case["query"], top_k=AGENT_TOP_K)
        assessment = answerability.assess_answerability(case["query"], hits)
        context = context_module.build_official_context(assessment.eligible_hits, max_chunks=AGENT_TOP_K)
        chosen = set(context.selected_chunk_ids)
        selected = tuple(hit for hit in assessment.eligible_hits if hit.chunk_id in chosen)
    selected_ids = list(dict.fromkeys(str(hit.metadata.get("document_id")) for hit in selected))
    actual = "GENERATE" if selected else "HANDOFF"
    backend = None
    if case["expected_action"] in DECISION_BY_ACTION:
        backend = rag_evaluation.evaluate_case(rag_evaluation.parse_case({
            "id": case["id"], "query": case["query"],
            "expected_source_ids": case["relevant_document_ids"],
            "expected_decision": DECISION_BY_ACTION[case["expected_action"]],
        }), _FixedSearch(hits), top_k=AGENT_TOP_K)
        if backend["actual_decision"] != actual:
            raise RuntimeError(f"Agent path diverged from Backend evaluate_case in {case['id']}")
    relevant = set(case["relevant_document_ids"])
    return {
        "guardrail_reason": guardrail.reason_code,
        "actual_decision": actual,
        "selected_document_ids": selected_ids,
        "selected_relevant": bool(relevant & set(selected_ids)),
        "selected_irrelevant_ids": [doc for doc in selected_ids if doc not in relevant],
        "backend": backend,
    }


def evaluate_strategy(cases: Sequence[Mapping[str, Any]], retriever: Retriever) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        response = retriever.search(SearchRequest(case["query"], FILTER, top_k=RETRIEVAL_K, caller="evaluator"))
        ranked = ranked_documents(response.hits)
        relevant = set(case["relevant_document_ids"])
        rows.append({
            "id": case["id"],
            "query_type": case["query_type"],
            "augmentation_type": case["augmentation_type"],
            "expected_action": case["expected_action"],
            "relevant_document_ids": sorted(relevant),
            "ranked_document_ids": ranked,
            "top_score": response.hits[0].score if response.hits else None,
            "first_relevant_rank": next((rank for rank, doc in enumerate(ranked, 1) if doc in relevant), None),
            "latency_ms": response.elapsed_ms,
            "agent": agent_path(case, retriever),
        })
    return rows


def _rate(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_strategy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    faq = [row for row in rows if row["query_type"] == "faq"]
    retrieval = None
    if faq:
        metrics = compute_metrics(
            (row["ranked_document_ids"][:5], set(row["relevant_document_ids"]), row["latency_ms"], None) for row in faq
        )
        by_augmentation: dict[str, list[bool]] = defaultdict(list)
        for row in faq:
            by_augmentation[row["augmentation_type"]].append(bool(row["first_relevant_rank"] and row["first_relevant_rank"] <= 5))
        retrieval = {
            "cases": len(faq),
            "existing_metrics": asdict(metrics),
            # Supplementary, reported alongside (not replacing) the existing HitRate-style recall_at_5.
            "hit_at_1": _rate([row["first_relevant_rank"] == 1 for row in faq]),
            "hit_at_10": _rate([row["first_relevant_rank"] is not None for row in faq]),
            "true_recall_at_5": sum(
                len(set(row["ranked_document_ids"][:5]) & set(row["relevant_document_ids"])) / len(row["relevant_document_ids"])
                for row in faq
            ) / len(faq),
            "hit_at_5_by_augmentation": {key: _rate(value) for key, value in sorted(by_augmentation.items())},
        }

    decided = [row["agent"]["backend"] for row in rows if row["agent"]["backend"] is not None]
    no_evidence = [row for row in rows if row["expected_action"] != "answer" and not row["relevant_document_ids"]]
    answered = [row for row in faq if row["agent"]["actual_decision"] == "GENERATE"]
    review = [row for row in rows if row["expected_action"] == "review_required"]
    return {
        "retrieval_faq": retrieval,
        "agent_backend_summary": _backend()[3].summarize(decided) if decided else None,
        "irrelevant_evidence": {
            "no_evidence_cases": len(no_evidence),
            "adopted_any_evidence_rate": _rate([row["agent"]["actual_decision"] == "GENERATE" for row in no_evidence]),
            "faq_generate_cases": len(answered),
            "faq_generate_without_relevant_evidence_rate": _rate([not row["agent"]["selected_relevant"] for row in answered]),
            "faq_generate_with_any_irrelevant_evidence_rate": _rate([bool(row["agent"]["selected_irrelevant_ids"]) for row in answered]),
        },
        "decision_by_query_type": {
            query_type: dict(Counter(row["agent"]["actual_decision"] for row in rows if row["query_type"] == query_type))
            for query_type in sorted({row["query_type"] for row in rows})
        },
        "review_required_actual": {row["id"]: row["agent"]["actual_decision"] for row in review},
        "guardrail_reasons": dict(Counter(str(row["agent"]["guardrail_reason"]) for row in rows)),
    }


def _output_dir(path: Path | None) -> Path:
    if path is None:
        path = ROOT / "data" / "evaluation" / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved = path.resolve()
    private = (ROOT / "data" / "evaluation").resolve()
    if resolved.is_relative_to(ROOT) and not resolved.is_relative_to(private):
        raise SystemExit("--output must be under data/evaluation/ (git-ignored) or outside the checkout")
    resolved.mkdir(parents=True, mode=0o700)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reviewed GT live retrieval/Agent evaluation (read-only).")
    parser.add_argument("--gt", type=Path, default=ROOT / "data" / "evaluation" / "gt_reviewed.jsonl")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    from rag.app.retrieval.bm25 import basic_tokenize
    from rag.app.retrieval.bm25_chroma import BM25IndexManager, OfficialChromaChunkLoader
    from rag.app.retrieval.dense import BgeM3Embedder, ChromaDenseRetriever
    from rag.app.retrieval.hybrid import HybridRetriever
    from rag.app.retrieval.official import OfficialKnowledgeSearchService
    from rag.evaluation.compare_live_bm25 import FrozenLoader, ReadOnlyCollection, read_settings

    rows, issues = read_jsonl(args.gt)
    if issues:
        raise SystemExit(f"GT parse errors: {[issue.message for issue in issues]}")
    all_cases = [case for _, case in rows]
    cases = [case for case in all_cases if evaluation_ready(case)]
    if not cases:
        raise SystemExit("no evaluation-ready (reviewed, not held) cases")

    settings = read_settings(args.env)
    collection = ReadOnlyCollection(settings)
    loader = OfficialChromaChunkLoader(collection, collection_name=settings.collection)
    snapshot = loader.load()
    snapshot_docs = {chunk.metadata["document_id"] for chunk in snapshot.chunks}
    missing = sorted({doc for case in cases for doc in case["relevant_document_ids"]} - snapshot_docs)
    if missing:
        raise SystemExit(f"relevant document IDs absent from the approved snapshot: {missing}")

    bm25 = BM25IndexManager(FrozenLoader(snapshot), tokenizer=basic_tokenize)
    status = bm25.rebuild()
    if (status.state, status.ids_verified, status.index_chunk_count) != ("ready", True, len(snapshot.chunks)):
        raise RuntimeError("BM25 index failed snapshot verification")
    dense = OfficialKnowledgeSearchService(ChromaDenseRetriever(collection, BgeM3Embedder(settings.embedding_model)))
    strategies: dict[str, Retriever] = {
        "dense": dense,
        "bm25_basic": bm25,
        "hybrid_dense_basic": HybridRetriever(dense, bm25, rrf_k=60, dense_candidate_k=10, bm25_candidate_k=10),
    }
    dense.search(SearchRequest(cases[0]["query"], FILTER, top_k=1, caller="evaluator"))  # model warm-up
    print(f"snapshot {snapshot.snapshot_id}: {len(snapshot.chunks)} approved chunks, {len(snapshot_docs)} documents", flush=True)
    print(f"cases: {len(cases)} evaluation-ready of {len(all_cases)}", flush=True)

    results = {}
    for name, retriever in strategies.items():
        results[name] = evaluate_strategy(cases, retriever)
        print(f"{name}: done", flush=True)

    final = loader.load()
    if final.snapshot_id != snapshot.snapshot_id or final.collection_count != snapshot.collection_count:
        raise RuntimeError("official collection changed during evaluation")

    output = _output_dir(args.output)
    summary = {
        "gt": str(args.gt), "cases": len(cases), "excluded_not_ready": len(all_cases) - len(cases),
        "query_types": dict(Counter(case["query_type"] for case in cases)),
        "snapshot_id": snapshot.snapshot_id, "approved_chunks": len(snapshot.chunks), "documents": len(snapshot_docs),
        "retrieval_k": RETRIEVAL_K, "agent_top_k": AGENT_TOP_K,
        "strategies": {name: summarize_strategy(rows) for name, rows in results.items()},
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "case-results.jsonl").open("w", encoding="utf-8") as handle:
        for name, strategy_rows in results.items():
            for row in strategy_rows:
                handle.write(json.dumps({"strategy": name, **row}, ensure_ascii=False) + "\n")
    print(json.dumps(summary["strategies"], ensure_ascii=False, indent=2))
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
