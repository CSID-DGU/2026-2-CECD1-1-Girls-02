"""R3: compact, cache-based experiments for reranking and evidence sufficiency.

Production code is untouched.  Three subcommands share one dense-retrieval cache:

    cache   dense top-10 per GT question (BGE-M3 + official access filter), stored once
    rerank  R0 dense top-5 vs R2 dense top-10 -> bge-reranker-v2-m3 -> top-5
            (separate process from BGE-M3; reranker on one device, default MPS)
    answer  evidence-sufficiency variants on the cached top-5 chunks, no guardrail:
            A0 production answerability (A2 since the A2 rollout; the pre-rollout copy is kept
            in the a2-rollout run folder), A1 spacing-insensitive matching,
            A2 A1 + Korean particle/ending normalisation, A3 Ollama judge (sample only)

A1/A2 replace only ``answerability._has_topic_overlap`` inside this process;
the category gate and ``build_official_context`` stay as they are.

    python -m rag.evaluation.experiment_r3 cache  --gt DEV.jsonl --include-pending --out RUN/dense-cache.jsonl
    python -m rag.evaluation.experiment_r3 rerank --cache RUN/dense-cache.jsonl --sample 25 --out RUN/rerank-sample
    python -m rag.evaluation.experiment_r3 answer --cache RUN/dense-cache.jsonl --out RUN/answerability [--llm-sample 30]
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from math import log2
from pathlib import Path
import random
import re
from statistics import mean, median, quantiles
import sys
from time import perf_counter
from typing import Any, Iterator, Mapping, Sequence
import unicodedata

from rag.evaluation.evaluate_retrieval_pure import FILTER, ROOT

RERANKER = "BAAI/bge-reranker-v2-m3"
TOP_K = 5
CANDIDATES = 10
# Korean predicate endings and particles that make a query term fail exact matching.
_ENDING = re.compile(
    r"(?:되나요|돼요|되죠|되는|됩니까|거죠|건가요|나요|까요|가요|하나요|해요|합니까|있나요|있어요|없나요|인가요|"
    r"줘요|주나요|내요|받아요|써도|시켜도|시키면|하면|으면|면|는데|은데|어요|아요|에요|예요|이요|요)$"
)
_PARTICLE = re.compile(r"(?:에서는|에서도|으로는|에서|에게|으로|에는|에도|까지|부터|처럼|보다|마다|만|은|는|이|가|을|를|에|도|와|과|로|의)$")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("​", "").casefold()


def _backend():
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.ai import answerability, context

    return answerability, context


# ---------------------------------------------------------------- cache


def build_cache(gt: Path, out: Path, *, include_pending: bool, env: Path) -> int:
    from rag.app.retrieval.contracts import SearchRequest
    from rag.app.retrieval.dense import BgeM3Embedder, ChromaDenseRetriever
    from rag.app.retrieval.official import OfficialKnowledgeSearchService
    from rag.evaluation.compare_live_bm25 import ReadOnlyCollection, read_settings
    from rag.evaluation.experiment_dynamic_topk import load_cases

    cases = load_cases(gt, include_pending=include_pending, exclude=set())
    settings = read_settings(env)
    dense = OfficialKnowledgeSearchService(ChromaDenseRetriever(ReadOnlyCollection(settings), BgeM3Embedder(settings.embedding_model)))
    dense.search(SearchRequest(cases[0]["query"], FILTER, top_k=1, caller="evaluator"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for case in cases:
            response = dense.search(SearchRequest(case["query"], FILTER, top_k=CANDIDATES, caller="evaluator"))
            handle.write(json.dumps({
                "id": case["id"], "query": case["query"], "relevant": case["relevant_document_ids"],
                "query_style": case.get("query_style") or case.get("augmentation_type"), "route": case.get("expected_route"),
                "review_status": case.get("review_status"), "dense_ms": round(response.elapsed_ms, 2),
                "hits": [{"chunk_id": h.chunk_id, "document_id": h.document_id, "score": round(float(h.score), 4),
                          "text": h.text, "metadata": dict(h.metadata)} for h in response.hits],
            }, ensure_ascii=False) + "\n")
    return len(cases)


def load_cache(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


# ---------------------------------------------------------------- retrieval metrics


def _docs(hits: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(dict.fromkeys(h["document_id"] for h in hits))


def retrieval_metrics(items: Sequence[Mapping[str, Any]], ranked: Mapping[str, list[Mapping[str, Any]]]) -> dict[str, Any]:
    ans = [i for i in items if i["relevant"]]
    multi = [i for i in ans if len(i["relevant"]) >= 2]
    rows = []
    for item in ans:
        docs = _docs(ranked[item["id"]][:TOP_K])
        rel = set(item["relevant"])
        rows.append({"hit1": bool(docs) and docs[0] in rel, "hit5": bool(rel & set(docs)), "recall5": len(rel & set(docs)) / len(rel),
                     "rr": next((1 / r for r, d in enumerate(docs, 1) if d in rel), 0.0), "full": rel <= set(docs)})
    return {"answerable": len(ans), "hit@1": round(mean(r["hit1"] for r in rows), 4), "hit@5": round(mean(r["hit5"] for r in rows), 4),
            "recall@5": round(mean(r["recall5"] for r in rows), 4), "mrr@5": round(mean(r["rr"] for r in rows), 4),
            "multi_evidence": len(multi),
            "multi_evidence_full@5": round(mean(set(i["relevant"]) <= set(_docs(ranked[i["id"]][:TOP_K])) for i in multi), 4) if multi else None}


def pick_sample(items: Sequence[Mapping[str, Any]], size: int, seed: int = 13) -> list[Mapping[str, Any]]:
    """Stratified: FAQ-only, policy, multi-evidence, no official answer (deterministic)."""
    rng = random.Random(seed)
    buckets: dict[str, list] = {"multi": [], "policy": [], "faq": [], "none": []}
    for item in items:
        rel = item["relevant"]
        key = "none" if not rel else "multi" if len(rel) >= 2 else "policy" if any(d.startswith("policy:") for d in rel) else "faq"
        buckets[key].append(item)
    quota = {"multi": round(size * 0.28), "policy": round(size * 0.2), "none": round(size * 0.2)}
    quota["faq"] = size - sum(quota.values())
    chosen = []
    for key, n in quota.items():
        pool = sorted(buckets[key], key=lambda i: i["id"])
        chosen.extend(rng.sample(pool, min(n, len(pool))))
    return chosen


def run_rerank(cache: Path, out: Path, *, sample: int | None, device: str) -> dict[str, Any]:
    import psutil
    import torch
    from FlagEmbedding import FlagReranker

    items = load_cache(cache)
    subset = pick_sample(items, sample) if sample else items
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    started = perf_counter()
    model = FlagReranker(RERANKER, use_fp16=False, devices=[device], max_length=512, batch_size=4)
    load_s = perf_counter() - started
    model.compute_score([["워밍업", "워밍업 문장"]])
    r0, r2, latency, per_query = {}, {}, [], []
    for item in subset:
        hits = item["hits"][:CANDIDATES]
        t = perf_counter()
        scores = model.compute_score([[item["query"], h["text"]] for h in hits], batch_size=4)
        latency.append((perf_counter() - t) * 1000)
        scores = [float(s) for s in (scores if isinstance(scores, list) else [scores])]
        order = sorted(range(len(hits)), key=lambda n: (-scores[n], n))
        r0[item["id"]] = hits[:TOP_K]
        r2[item["id"]] = [hits[n] | {"rerank_score": round(scores[n], 4), "dense_rank": n + 1} for n in order]
        rel = set(item["relevant"])
        per_query.append({"id": item["id"], "query": item["query"], "relevant": item["relevant"], "query_style": item["query_style"],
                          "dense": [{"rank": n + 1, "document_id": h["document_id"], "dense_score": h["score"], "rerank_score": round(scores[n], 4),
                                     "relevant": h["document_id"] in rel} for n, h in enumerate(hits)],
                          "rerank_order_dense_ranks": [n + 1 for n in order], "rerank_ms": round(latency[-1], 1)})
    pct = lambda v, q: round(quantiles(v, n=20, method="inclusive")[q], 1) if len(v) > 1 else round(v[0], 1)
    summary = {
        "model": RERANKER, "device": device, "fp16": False, "max_length": 512, "candidates": CANDIDATES, "returned": TOP_K,
        "questions": len(subset), "sample": bool(sample),
        "R0_dense_top5": retrieval_metrics(subset, r0), "R2_dense10_rerank5": retrieval_metrics(subset, r2),
        "cost": {"model_load_s": round(load_s, 2), "rerank_ms_p50": round(median(latency), 1), "rerank_ms_p95": pct(latency, 18),
                 "dense_ms_p50": round(median(i["dense_ms"] for i in subset), 1),
                 "rss_increase_mb": round((proc.memory_info().rss - rss0) / 2**20, 1),
                 "mps_allocated_mb": round(torch.mps.current_allocated_memory() / 2**20, 1) if device == "mps" else None},
    }
    better = worse = 0
    for item in subset:
        if not item["relevant"]:
            continue
        rel = set(item["relevant"])
        key = lambda hits: (bool(_docs(hits[:1])) and _docs(hits[:1])[0] in rel, len(rel & set(_docs(hits[:TOP_K]))))
        a, b = key(r0[item["id"]]), key(r2[item["id"]])
        better += b > a; worse += b < a
    summary["changes"] = {"improved": better, "regressed": worse}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "per-query.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_query:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------- evidence sufficiency


def _stem(term: str) -> str:
    for pattern in (_ENDING, _PARTICLE):
        stripped = pattern.sub("", term)
        if len(stripped) >= 2:
            term = stripped
    return term


def make_overlap(*, spacing: bool, normalise: bool):
    """Variant of ``_has_topic_overlap`` keeping its rule: min(2, #terms) query terms must appear."""
    answerability, _ = _backend()

    def overlap(inquiry_text: str, hit) -> bool:
        terms = set()
        for term in answerability._meaningful_terms(inquiry_text):
            term = _stem(term) if normalise else term
            if len(term) >= 2 and term not in answerability._GENERIC_TERMS:
                terms.add(term)
        if not terms:
            return False
        title = hit.metadata.get("title")
        evidence = _norm(f"{title if isinstance(title, str) else ''} {hit.text}")
        squeezed = re.sub(r"\s+", "", evidence)
        words = {w for w in re.findall(r"[가-힣a-z0-9]{2,}", evidence)} if spacing else set()
        matched = 0
        for term in terms:
            if term in evidence or (spacing and term in squeezed):
                matched += 1
            elif spacing and len(term) >= 6:
                # A run written without spaces ("포장주문에도멤버십쿠폰...") holds several words.
                inner = {w for w in words if len(w) >= 2 and w in term and w not in answerability._GENERIC_TERMS}
                matched += min(len(inner), 2)
        return matched >= min(2, len(terms))

    return overlap


@contextmanager
def patched_overlap(overlap) -> Iterator[None]:
    answerability, _ = _backend()
    original = answerability._has_topic_overlap
    answerability._has_topic_overlap = overlap
    try:
        yield
    finally:
        answerability._has_topic_overlap = original


def _chunks(item: Mapping[str, Any]):
    _, context = _backend()
    return [context.RetrievedChunk(h["chunk_id"], h["text"], h["score"], {**h["metadata"], "document_id": h["document_id"]})
            for h in item["hits"][:TOP_K]]


def rule_selection(item: Mapping[str, Any]) -> list[str]:
    answerability, context = _backend()
    chunks = _chunks(item)
    assessment = answerability.assess_answerability(item["query"], chunks)
    built = context.build_official_context(assessment.eligible_hits, max_chunks=TOP_K)
    doc_of = {c.chunk_id: str(c.metadata["document_id"]) for c in chunks}
    return [doc_of[c] for c in built.selected_chunk_ids]


LLM_PROMPT = """너는 고객센터 답변 전에 공식 근거가 충분한지 검사하는 검토자다. 아래 공식 문서 청크만 근거로 판단한다.
규칙:
- 청크 내용만으로 질문에 직접 답할 수 있을 때만 sufficient=true. 주제가 비슷하거나 단어가 겹치는 것만으로는 충분하지 않다.
- 청크에 없는 정책·숫자·조건을 사전 지식으로 보충하지 않는다.
- 개인 주문·계정 확인이 필요하거나 질문의 핵심 조건을 청크가 다루지 않으면 sufficient=false.
- evidence_chunk_ids에는 실제로 답에 필요한 청크 ID만 넣는다. 충분하지 않으면 [].
JSON 하나만 출력: {{"sufficient": true|false, "evidence_chunk_ids": [string], "missing_information": string, "reason": string}}

질문: {query}

공식 문서 청크:
{chunks}"""


def llm_selection(item: Mapping[str, Any], client) -> tuple[list[str], dict[str, Any], int]:
    hits = item["hits"][:TOP_K]
    chunks = "\n\n".join(f"[{h['chunk_id']}]\n{h['text']}" for h in hits)
    try:
        generation = client.generate_json(LLM_PROMPT.format(query=item["query"], chunks=chunks))
        value = json.loads(generation.text)
        latency = generation.latency_ms
    except Exception as error:  # an LLM failure must be visible, not silently "rejected"
        return [], {"error": type(error).__name__}, 0
    ids = value.get("evidence_chunk_ids") if isinstance(value, dict) else None
    known = {h["chunk_id"]: h["document_id"] for h in hits}
    selected = [known[c] for c in ids if c in known] if value.get("sufficient") is True and isinstance(ids, list) else []
    return list(dict.fromkeys(selected)), {k: value.get(k) for k in ("sufficient", "evidence_chunk_ids", "missing_information", "reason")}, latency


def selection_metrics(items: Sequence[Mapping[str, Any]], selected: Mapping[str, list[str]]) -> dict[str, Any]:
    ans = [i for i in items if i["relevant"]]
    una = [i for i in items if not i["relevant"]]
    multi = [i for i in ans if len(i["relevant"]) >= 2]
    retrieved = [i for i in ans if set(i["relevant"]) & {h["document_id"] for h in i["hits"][:TOP_K]}]
    rate = lambda values: round(sum(values) / len(values), 4) if values else None
    sel_rel = sum(len(set(selected[i["id"]]) & set(i["relevant"])) for i in ans)
    sel_all = sum(len(set(selected[i["id"]])) for i in ans)
    return {
        "answerable": len(ans), "unanswerable": len(una),
        "relevant_evidence_adoption": rate([bool(set(selected[i["id"]]) & set(i["relevant"])) for i in ans]),
        "false_rejection_given_retrieved": rate([not set(selected[i["id"]]) & set(i["relevant"]) for i in retrieved]),
        "false_acceptance_unanswerable": rate([bool(selected[i["id"]]) for i in una]),
        "multi_evidence_full_adoption": rate([set(i["relevant"]) <= set(selected[i["id"]]) for i in multi]),
        "unlabeled_evidence_adoption": rate([bool(set(selected[i["id"]]) - set(i["relevant"])) for i in ans]),
        "context_relevant_share": round(sel_rel / sel_all, 4) if sel_all else None,
    }


def _outcome(item, selected) -> int:
    """Ordinal quality for change counting: 2 relevant adopted / correct rejection, 0 otherwise."""
    if not item["relevant"]:
        return 2 if not selected else 0
    return 2 if set(selected) & set(item["relevant"]) else 0


def run_answer(cache: Path, out: Path, *, llm_sample: int, env: Path) -> dict[str, Any]:
    items = load_cache(cache)
    variants: dict[str, dict[str, list[str]]] = {}
    timings = {}
    for name, spacing, normalise in (("A0", False, False), ("A1", True, False), ("A2", True, True)):
        started = perf_counter()
        if name == "A0":
            variants[name] = {i["id"]: rule_selection(i) for i in items}
        else:
            with patched_overlap(make_overlap(spacing=spacing, normalise=normalise)):
                variants[name] = {i["id"]: rule_selection(i) for i in items}
        timings[name] = round((perf_counter() - started) / len(items) * 1000, 3)
    summary: dict[str, Any] = {"questions": len(items), "top_k": TOP_K, "variants": {}}
    for name, selected in variants.items():
        changes = Counter((_outcome(i, selected[i["id"]]) > _outcome(i, variants["A0"][i["id"]])) - (_outcome(i, selected[i["id"]]) < _outcome(i, variants["A0"][i["id"]])) for i in items)
        summary["variants"][name] = {**selection_metrics(items, selected), "ms_per_query": timings[name],
                                     "improved_vs_A0": changes[1], "regressed_vs_A0": changes[-1]}
    rows = {i["id"]: {"id": i["id"], "query": i["query"], "relevant": i["relevant"], "query_style": i["query_style"],
                      "top5": [h["document_id"] for h in i["hits"][:TOP_K]], **{k: variants[k][i["id"]] for k in variants}} for i in items}

    if llm_sample:
        sys.path.insert(0, str(ROOT / "backend"))
        from app.ai.ollama import OllamaClient
        from rag.evaluation.compare_live_bm25 import read_settings  # noqa: F401  (env file check only)

        values = {}
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip()
        client = OllamaClient(values["OLLAMA_BASE_URL"], values["OLLAMA_MODEL"], timeout_seconds=90)
        # Sample: A0 false rejections, A0 correct acceptances, unanswerable questions (incl. A0 false acceptances).
        rng = random.Random(7)
        ans = [i for i in items if i["relevant"] and set(i["relevant"]) & {h["document_id"] for h in i["hits"][:TOP_K]}]
        fr = sorted([i for i in ans if not set(variants["A0"][i["id"]]) & set(i["relevant"])], key=lambda i: i["id"])
        ok = sorted([i for i in ans if set(variants["A0"][i["id"]]) & set(i["relevant"])], key=lambda i: i["id"])
        una = sorted([i for i in items if not i["relevant"]], key=lambda i: i["id"])
        fa = [i for i in una if variants["A0"][i["id"]]]
        n_fr, n_ok = round(llm_sample * 0.4), round(llm_sample * 0.3)
        sample = rng.sample(fr, min(n_fr, len(fr))) + rng.sample(ok, min(n_ok, len(ok)))
        rest = llm_sample - len(sample)
        sample += fa[: rest // 2] + rng.sample([i for i in una if i not in fa], rest - min(len(fa), rest // 2))
        a3, latencies, errors = {}, [], 0
        for item in sample:
            selected, raw, latency = llm_selection(item, client)
            a3[item["id"]] = selected
            rows[item["id"]]["A3"] = selected
            rows[item["id"]]["A3_raw"] = raw
            errors += "error" in raw
            if latency:
                latencies.append(latency)
        summary["A3_sample"] = {
            "model": client.model, "questions": len(sample), "llm_errors": errors,
            "latency_ms_p50": round(median(latencies), 1) if latencies else None,
            "latency_ms_max": max(latencies) if latencies else None,
            **{name: selection_metrics(sample, {i["id"]: (a3 if name == "A3" else variants[name])[i["id"]] for i in sample})
               for name in ("A0", "A2", "A3")},
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "per-query.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cache"); c.add_argument("--gt", type=Path, required=True); c.add_argument("--out", type=Path, required=True)
    c.add_argument("--include-pending", action="store_true"); c.add_argument("--env", type=Path, default=ROOT / ".env")
    r = sub.add_parser("rerank"); r.add_argument("--cache", type=Path, required=True); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--sample", type=int); r.add_argument("--device", default="mps")
    a = sub.add_parser("answer"); a.add_argument("--cache", type=Path, required=True); a.add_argument("--out", type=Path, required=True)
    a.add_argument("--llm-sample", type=int, default=0); a.add_argument("--env", type=Path, default=ROOT / ".env")
    args = parser.parse_args(argv)
    for path in (getattr(args, "out", None),):
        if path and path.resolve().is_relative_to(ROOT) and not path.resolve().is_relative_to((ROOT / "data" / "evaluation").resolve()):
            raise SystemExit("outputs contain GT questions; keep them under data/evaluation/")
    if args.command == "cache":
        print(f"cached {build_cache(args.gt, args.out, include_pending=args.include_pending, env=args.env)} questions -> {args.out}")
    elif args.command == "rerank":
        print(json.dumps(run_rerank(args.cache, args.out, sample=args.sample, device=args.device), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(run_answer(args.cache, args.out, llm_sample=args.llm_sample, env=args.env), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
