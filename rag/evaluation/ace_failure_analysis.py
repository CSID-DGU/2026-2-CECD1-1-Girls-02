"""ACE-Gate Phase 1: failure intelligence for the production A2 answerability gate.

Offline and read-only.  It reuses the dense Top-10 cache of the R3 experiment
(``experiment_r3 cache``), keeps the agent's Top-5, and never touches Chroma,
Ollama, the production code or the GT files.

    trace     per-question A2 trace (categories, query terms, per-chunk gate results,
              matched / unmatched terms, adopted evidence, outcome) + a check that the
              trace reproduces ``assess_answerability`` + ``build_official_context``
    ablation  A2 vs category-only vs keyword-only vs no-gate on the same Top-5
              (the metadata gate inside ``build_official_context`` is kept for every variant)
    dump      Markdown case sheet (question vs retrieved text) for manual failure review
    taxonomy  merge manual annotations (JSONL) with the trace and count failure reasons

    python -m rag.evaluation.ace_failure_analysis all \
        --cache data/evaluation/runs/<r3>/dense-cache.jsonl --gt <evoc-gt>/data/evaluation/gt_v2_dev.jsonl \
        --out data/evaluation/runs/<UTC>-ace-phase1 [--annotations FILE]

Outputs contain GT questions and official document text: keep them under the
Git-ignored ``data/evaluation/`` folder.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from rag.evaluation.experiment_r3 import TOP_K, _backend, load_cache

ROOT = Path(__file__).resolve().parents[2]
OUTCOMES = ("clean", "accepted_with_unlabeled", "false_rejection", "retrieval_failure", "correct_rejection", "false_acceptance")
# All 238 GT questions were reviewed by the project owner (2026-12-14 statement); the file's
# ``review_status`` may still say "pending", so it is kept only as ``review_status_file``.
HUMAN_REVIEWED_NOTE = "project owner reviewed all 238 GT questions; file review_status kept as-is"
GT_FIELDS = ("query_type", "query_style", "difficulty", "origin", "expected_action", "expected_route",
             "required_facts", "forbidden_claims", "expected_answer", "no_answer_reason", "handoff_reason",
             "relevant_voc_document_ids", "voc_expectation", "notes")


# ---------------------------------------------------------------- loading


def load_gt(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return {row["id"]: row for row in rows}


def chunks_of(item: Mapping[str, Any]):
    _, context = _backend()
    return [context.RetrievedChunk(h["chunk_id"], h["text"], h["score"], {**h["metadata"], "document_id": h["document_id"]})
            for h in item["hits"][:TOP_K]]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- A2 instrumentation


def query_terms(query: str) -> dict[str, Any]:
    """Mirror ``_has_topic_overlap``'s query side: raw terms, A2-stemmed terms."""
    answerability, _ = _backend()
    raw = sorted(answerability._meaningful_terms(query))
    stemmed = set()
    for term in raw:
        term = answerability._stem_term(term)
        if len(term) >= 2 and term not in answerability._GENERIC_TERMS:
            stemmed.add(term)
    return {"raw_terms": raw, "terms": sorted(stemmed)}


def term_matches(terms: Sequence[str], chunk) -> dict[str, Any]:
    """Mirror ``_has_topic_overlap``'s evidence side and keep which term matched how."""
    answerability, _ = _backend()
    import unicodedata

    title = chunk.metadata.get("title")
    evidence = f"{title if isinstance(title, str) else ''} {chunk.text}"
    normalized = unicodedata.normalize("NFC", evidence).replace("​", "").casefold()
    squeezed = answerability._WHITESPACE.sub("", normalized)
    words = set(answerability._EVIDENCE_WORD.findall(normalized))
    matched, unmatched, inner_words, score = [], [], {}, 0
    for term in terms:
        if term in normalized or term in squeezed:
            matched.append(term)
            score += 1
        elif len(term) >= 6:
            inner = sorted(w for w in words if w in term and w not in answerability._GENERIC_TERMS)
            if inner:
                inner_words[term] = inner[:2] if len(inner) <= 2 else inner
                score += min(len(inner), 2)
            else:
                unmatched.append(term)
        else:
            unmatched.append(term)
    required = min(2, len(terms)) if terms else None
    return {"matched_terms": matched, "unmatched_terms": unmatched, "inner_word_matches": inner_words,
            "match_score": score, "required": required, "passed": bool(terms) and score >= (required or 0)}


def outcome(relevant: set[str], top5_docs: Iterable[str], selected: Iterable[str]) -> str:
    selected, top5 = set(selected), set(top5_docs)
    if not relevant:
        return "false_acceptance" if selected else "correct_rejection"
    if not relevant & top5:
        return "retrieval_failure"
    if not relevant & selected:
        return "false_rejection"
    return "accepted_with_unlabeled" if selected - relevant else "clean"


def a2_failure_stage(record: Mapping[str, Any]) -> str | None:
    """Where the production gate dropped the labelled evidence (Phase 0 rule, mechanical)."""
    if record["outcome"] != "false_rejection":
        return None
    relevant = [c for c in record["top5"] if c["relevant"]]
    if record["inferred_categories"] and not any(c["category_pass"] for c in relevant):
        return "category_filter"
    if not any(c["keyword_pass"] for c in relevant if c["category_pass"]):
        return "keyword_filter"
    return "context_builder"


def service_routing(query: str, selected_docs: Sequence[str]) -> dict[str, Any]:
    """Estimate of the agent route (guardrail + rule handoff), kept apart from the evidence gate.

    Mirrors ``route_after_classify`` (input guardrail, franchise rule) plus the inquiry
    path's ``requires_individual_order_handoff``.  Backend-supplied flags (sensitive,
    urgent, ...) are unknown offline and treated as False.
    """
    from app.ai.guardrails import evaluate_input_guardrail
    from app.ai.handoff import requires_franchise_handoff, requires_individual_order_handoff

    guardrail = evaluate_input_guardrail(query)
    franchise = requires_franchise_handoff(query)
    individual = requires_individual_order_handoff(query)
    pre_handoff = guardrail.should_handoff or franchise
    if pre_handoff:
        chat_route = "handoff_before_retrieval"
    else:
        chat_route = "generate" if selected_docs else "handoff_insufficient_evidence"
    inquiry_route = "handoff_before_retrieval" if (pre_handoff or individual) else chat_route
    return {"input_guardrail_handoff": guardrail.should_handoff, "input_guardrail_reason": guardrail.reason_code,
            "franchise_rule_handoff": franchise, "individual_order_rule_handoff": individual,
            "chatbot_route_estimate": chat_route, "inquiry_route_estimate": inquiry_route}


def trace_item(item: Mapping[str, Any], gt: Mapping[str, Any] | None) -> dict[str, Any]:
    answerability, context = _backend()
    chunks = chunks_of(item)
    relevant = set(item["relevant"])
    inferred = answerability.infer_query_categories(item["query"])
    allowed = set(inferred) | {"GENERAL"}
    terms = query_terms(item["query"])
    rows = []
    for rank, chunk in enumerate(chunks, 1):
        category = chunk.metadata.get("category")
        category_pass = not inferred or (isinstance(category, str) and category.strip().upper() in allowed)
        match = term_matches(terms["terms"], chunk)
        rows.append({
            "rank": rank, "chunk_id": chunk.chunk_id, "document_id": chunk.metadata["document_id"],
            "title": chunk.metadata.get("title"), "category": category, "document_type": chunk.metadata.get("document_type"),
            "authority_level": chunk.metadata.get("authority_level"), "score": chunk.score,
            "relevant": chunk.metadata["document_id"] in relevant, "metadata_authoritative": context._is_authoritative(chunk.metadata),
            "category_pass": category_pass, "keyword_pass": match["passed"],
            "keyword_pass_production": bool(answerability._has_topic_overlap(item["query"], chunk)),
            **{k: match[k] for k in ("matched_terms", "unmatched_terms", "inner_word_matches", "match_score", "required")},
        })
    assessment = answerability.assess_answerability(item["query"], chunks)
    built = context.build_official_context(assessment.eligible_hits, max_chunks=TOP_K)
    doc_of = {c.chunk_id: c.metadata["document_id"] for c in chunks}
    selected_docs = list(dict.fromkeys(doc_of[c] for c in built.selected_chunk_ids))
    # The trace's own decision, rebuilt from per-chunk gate results only.
    rebuilt = [r["chunk_id"] for r in rows if r["category_pass"] and r["keyword_pass"]]
    record = {
        "id": item["id"], "query": item["query"], "relevant_document_ids": item["relevant"],
        **{k: (gt or {}).get(k) for k in GT_FIELDS},
        "review_status_file": (gt or {}).get("review_status"), "human_reviewed": gt is not None,
        "inferred_categories": list(inferred), **terms,
        "top5": rows, "top5_document_ids": [r["document_id"] for r in rows],
        "a2_decision": assessment.decision.value, "a2_reason": assessment.reason,
        "a2_eligible_chunk_ids": [c.chunk_id for c in assessment.eligible_hits],
        "selected_chunk_ids": list(built.selected_chunk_ids), "selected_document_ids": selected_docs,
        "trace_eligible_chunk_ids": rebuilt,
    }
    record["outcome"] = outcome(relevant, record["top5_document_ids"], selected_docs)
    record["a2_failure_stage"] = a2_failure_stage(record)
    record["selected_unlabeled_document_ids"] = [d for d in selected_docs if d not in relevant]
    record["service_routing"] = service_routing(item["query"], selected_docs)
    return record


def verify(records: Sequence[Mapping[str, Any]], reference: Mapping[str, list[str]] | None) -> dict[str, Any]:
    """Trace == production gate, chunk by chunk and question by question."""
    chunk_mismatch = [(r["id"], c["chunk_id"]) for r in records for c in r["top5"] if c["keyword_pass"] != c["keyword_pass_production"]]
    eligible_mismatch = [r["id"] for r in records if r["trace_eligible_chunk_ids"] != r["a2_eligible_chunk_ids"]]
    result = {"questions": len(records), "chunks": sum(len(r["top5"]) for r in records),
              "keyword_gate_chunk_mismatches": chunk_mismatch, "eligible_set_mismatches": eligible_mismatch}
    if reference is not None:
        # experiment_r3 stores one document id per selected chunk (a document with two
        # selected chunks appears twice); compare ordered, de-duplicated document lists.
        diff = [r["id"] for r in records if r["selected_document_ids"] != list(dict.fromkeys(reference.get(r["id"]) or []))]
        chunk_level = [r["id"] for r in records if len(r["selected_chunk_ids"]) != len(reference.get(r["id"]) or [])]
        result.update({"reference_compared": len(reference), "reference_selection_mismatches": diff,
                       "reference_selected_chunk_count_mismatches": chunk_level})
    result["reproduced"] = not chunk_mismatch and not eligible_mismatch and not result.get("reference_selection_mismatches")
    return result


# ---------------------------------------------------------------- filter ablation


def _variant_selection(item, *, use_category: bool, use_keyword: bool) -> list[str]:
    answerability, context = _backend()
    chunks = chunks_of(item)
    if use_category and use_keyword:
        eligible = answerability.assess_answerability(item["query"], chunks).eligible_hits
    else:
        inferred = answerability.infer_query_categories(item["query"])
        allowed = set(inferred) | {"GENERAL"}
        eligible = []
        for chunk in chunks:
            category = chunk.metadata.get("category")
            if use_category and inferred and not (isinstance(category, str) and category.strip().upper() in allowed):
                continue
            if use_keyword and not answerability._has_topic_overlap(item["query"], chunk):
                continue
            eligible.append(chunk)
    built = context.build_official_context(eligible, max_chunks=TOP_K)  # metadata gate kept for all variants
    doc_of = {c.chunk_id: c.metadata["document_id"] for c in chunks}
    return list(dict.fromkeys(doc_of[c] for c in built.selected_chunk_ids))


VARIANTS: dict[str, dict[str, bool]] = {
    "A2": {"use_category": True, "use_keyword": True},
    "category_only": {"use_category": True, "use_keyword": False},
    "keyword_only": {"use_category": False, "use_keyword": True},
    "no_gate": {"use_category": False, "use_keyword": False},
}


def variant_metrics(items: Sequence[Mapping[str, Any]], selected: Mapping[str, list[str]]) -> dict[str, Any]:
    ans = [i for i in items if i["relevant"]]
    una = [i for i in items if not i["relevant"]]
    retrieved = [i for i in ans if set(i["relevant"]) & {h["document_id"] for h in i["hits"][:TOP_K]}]
    rate = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    sel_rel = sum(len(set(selected[i["id"]]) & set(i["relevant"])) for i in ans)
    sel_all = sum(len(selected[i["id"]]) for i in ans)
    outcomes = Counter(outcome(set(i["relevant"]), [h["document_id"] for h in i["hits"][:TOP_K]], selected[i["id"]]) for i in items)
    return {
        "relevant_evidence_adoption": rate([bool(set(selected[i["id"]]) & set(i["relevant"])) for i in ans]),
        "false_rejection_rate": rate([not set(selected[i["id"]]) & set(i["relevant"]) for i in retrieved]),
        "false_acceptance_rate": rate([bool(selected[i["id"]]) for i in una]),
        "unlabeled_evidence_adoption": rate([bool(set(selected[i["id"]]) - set(i["relevant"])) for i in ans]),
        "mean_selected_docs_answerable": round(sel_all / len(ans), 3) if ans else None,
        "mean_selected_docs_unanswerable": round(sum(len(selected[i["id"]]) for i in una) / len(una), 3) if una else None,
        "precision_label_micro": round(sel_rel / sel_all, 4) if sel_all else None,
        "recall_label_macro": rate([len(set(selected[i["id"]]) & set(i["relevant"])) / len(i["relevant"]) for i in ans]),
        "recall_given_retrieved_macro": rate([
            len(set(selected[i["id"]]) & set(i["relevant"])) / len(set(i["relevant"]) & {h["document_id"] for h in i["hits"][:TOP_K]})
            for i in retrieved]),
        "multi_evidence_full_adoption": rate([set(i["relevant"]) <= set(selected[i["id"]]) for i in ans if len(i["relevant"]) >= 2]),
        "outcomes": {k: outcomes.get(k, 0) for k in OUTCOMES},
        "denominators": {"answerable": len(ans), "retrieved": len(retrieved), "unanswerable": len(una),
                         "multi_evidence": sum(len(i["relevant"]) >= 2 for i in ans)},
    }


def run_ablation(items: Sequence[Mapping[str, Any]], gt: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selections = {name: {i["id"]: _variant_selection(i, **flags) for i in items} for name, flags in VARIANTS.items()}
    summary: dict[str, Any] = {"questions": len(items), "top_k": TOP_K,
                               "note": "Evidence gate only: no input guardrail, rule handoff, VOC or LLM. Metadata gate kept.",
                               "variants": {}}
    per_query = []
    for item in items:
        top5 = [h["document_id"] for h in item["hits"][:TOP_K]]
        rel = set(item["relevant"])
        row = {"id": item["id"], "query": item["query"], "relevant": item["relevant"],
               "query_type": gt.get(item["id"], {}).get("query_type")}
        for name in VARIANTS:
            sel = selections[name][item["id"]]
            row[name] = {"selected": sel, "outcome": outcome(rel, top5, sel)}
        per_query.append(row)
    rank = {"clean": 2, "accepted_with_unlabeled": 2, "correct_rejection": 2,
            "false_rejection": 0, "retrieval_failure": 0, "false_acceptance": 0}
    for name in VARIANTS:
        metrics = variant_metrics(items, selections[name])
        changes = Counter()
        transitions = Counter()
        added_unlabeled = 0
        for row in per_query:
            a2, var = row["A2"], row[name]
            transitions[f"{a2['outcome']}->{var['outcome']}"] += a2["outcome"] != var["outcome"]
            delta = rank[var["outcome"]] - rank[a2["outcome"]]
            changes["improved" if delta > 0 else "regressed" if delta < 0 else "same"] += 1
            if row["relevant"]:
                added_unlabeled += len(set(var["selected"]) - set(a2["selected"]) - set(row["relevant"]))
        metrics["vs_A2"] = {**dict(changes), "transitions": {k: v for k, v in transitions.items() if v},
                            "newly_selected_unlabeled_docs_answerable": added_unlabeled}
        summary["variants"][name] = metrics
    return summary, per_query


# ---------------------------------------------------------------- manual review support


def _excerpt(text: str, limit: int) -> str:
    text = " ".join(text.split())
    for marker in ("답변:", "내용:"):
        at = text.find(marker)
        if at > 0:
            head = text[:at].strip()
            body = text[at:]
            return (head[-120:] + " … " + body)[:limit]
    return text[:limit]


def write_dump(records: Sequence[Mapping[str, Any]], items: Mapping[str, Mapping[str, Any]], path: Path, *, limit: int = 420) -> None:
    """Question-vs-evidence sheet for the analyst (contains official text: Git-ignored folder only)."""
    groups = [("false_rejection", "False Rejection"), ("false_acceptance", "False Acceptance"),
              ("accepted_with_unlabeled", "정답 + 라벨 없는 근거 동시 채택"), ("retrieval_failure", "검색 실패")]
    lines = ["# Phase 1 failure review sheet (local only, contains official text)", ""]
    for key, label in groups:
        group = [r for r in records if r["outcome"] == key]
        lines += [f"## {label} ({len(group)})", ""]
        for r in group:
            hits = {h["chunk_id"]: h for h in items[r["id"]]["hits"]}
            lines.append(f"### {r['id']} | {r['query']}")
            lines.append(f"- type={r['query_type']} style={r['query_style']} difficulty={r['difficulty']} review_file={r['review_status_file']} route={r['expected_route']}")
            lines.append(f"- relevant={r['relevant_document_ids']} inferred={r['inferred_categories']} terms={r['terms']} stage={r['a2_failure_stage']}")
            lines.append(f"- selected={r['selected_document_ids']}")
            if r.get("required_facts"):
                lines.append(f"- required_facts={r['required_facts']}")
            if r.get("no_answer_reason") or r.get("handoff_reason"):
                lines.append(f"- no_answer_reason={r.get('no_answer_reason')} handoff_reason={r.get('handoff_reason')}")
            for c in r["top5"]:
                show = c["relevant"] or c["document_id"] in r["selected_document_ids"] or key == "retrieval_failure"
                flag = ("REL " if c["relevant"] else "") + ("SEL " if c["document_id"] in r["selected_document_ids"] else "")
                lines.append(f"  - #{c['rank']} {c['document_id']} [{c['category']}/{c['document_type']}] {c['score']:.3f} {flag}"
                             f"cat={'Y' if c['category_pass'] else 'N'} kw={'Y' if c['keyword_pass'] else 'N'} "
                             f"m={c['matched_terms']}{c['inner_word_matches'] or ''} um={c['unmatched_terms']} :: {c['title']}")
                if show:
                    lines.append(f"    > {_excerpt(hits[c['chunk_id']]['text'], limit)}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- taxonomy


def load_annotations(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for path in paths for line in path.open(encoding="utf-8") if line.strip() and not line.startswith("//")]
    ids = [row["id"] for row in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate annotations: {duplicates}")
    return {row["id"]: row for row in rows}


def build_taxonomy(records: Sequence[Mapping[str, Any]], annotations: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    focus = [r for r in records if r["outcome"] in ("false_rejection", "false_acceptance", "accepted_with_unlabeled", "retrieval_failure")]
    missing = [r["id"] for r in focus if r["id"] not in annotations]
    cases, summary = [], {"annotated": 0, "missing_annotations": missing, "groups": {}}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in focus:
        note = annotations.get(r["id"])
        if not note:
            continue
        group = r["outcome"] if r["outcome"] != "false_rejection" else f"false_rejection:{r['a2_failure_stage']}"
        case = {"id": r["id"], "query": r["query"], "group": group, "outcome": r["outcome"],
                "a2_failure_stage": r["a2_failure_stage"], "relevant_document_ids": r["relevant_document_ids"],
                "selected_document_ids": r["selected_document_ids"], "review_status_file": r["review_status_file"],
                **{k: note.get(k) for k in ("primary_reason", "secondary_reasons", "unlabeled_judgement", "gt_issue",
                                              "review_required", "ace_components", "requirements", "evidence", "note")}}
        cases.append(case)
        by_group[group].append(case)
    summary["annotated"] = len(cases)

    def tally(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        primary = Counter(r["primary_reason"] for r in rows)
        any_reason = Counter(reason for r in rows for reason in {r["primary_reason"], *(r.get("secondary_reasons") or [])})
        n = len(rows)
        return {
            "cases": n,
            "primary_reason": {k: {"count": v, "share": round(v / n, 3)} for k, v in primary.most_common()},
            "any_reason": {k: {"count": v, "share": round(v / n, 3)} for k, v in any_reason.most_common()},
            "gt_issue": dict(Counter(r.get("gt_issue") or "none" for r in rows)),
            "review_required": sum(bool(r.get("review_required")) for r in rows),
            "ace_components": dict(Counter(c for r in rows for c in (r.get("ace_components") or [])).most_common()),
        }

    summary["groups"] = {g: tally(rows) for g, rows in sorted(by_group.items())}
    summary["all_focus_cases"] = tally(cases) if cases else None
    unlabeled = Counter(j for c in cases for j in (c.get("unlabeled_judgement") or {}).values())
    summary["unlabeled_document_judgements"] = dict(unlabeled)
    return summary, cases


# ---------------------------------------------------------------- CLI


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover - informational only
        return None


def run(cache: Path, gt_path: Path, out: Path, *, reference: Path | None, annotations: Sequence[Path] | None) -> dict[str, Any]:
    items = load_cache(cache)
    gt = load_gt(gt_path)
    out.mkdir(parents=True, exist_ok=True)
    records = [trace_item(item, gt.get(item["id"])) for item in items]
    ref = None
    if reference is not None:
        ref = {row["id"]: row["A0"] for row in map(json.loads, reference.open(encoding="utf-8"))}
    check = verify(records, ref)
    check["inputs"] = {"cache": str(cache), "cache_sha256": sha256(cache), "gt": str(gt_path), "gt_sha256": sha256(gt_path),
                       "reference": str(reference) if reference else None, "git_head": _git_head(),
                       "gt_review": HUMAN_REVIEWED_NOTE}
    _write_jsonl(out / "a2-trace.jsonl", records)
    (out / "verification.json").write_text(json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = Counter(r["outcome"] for r in records)
    stages = Counter(r["a2_failure_stage"] for r in records if r["a2_failure_stage"])
    overview = {"outcomes": {k: counts.get(k, 0) for k in OUTCOMES}, "false_rejection_stage": dict(stages),
                "inferred_categories": dict(Counter("|".join(r["inferred_categories"]) or "-" for r in records))}
    summary, per_query = run_ablation(items, gt)
    (out / "filter-ablation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_jsonl(out / "filter-ablation-per-query.jsonl", per_query)
    write_dump(records, {i["id"]: i for i in items}, out / "review-sheet.md")
    result = {"verification": {k: check[k] for k in ("questions", "reproduced")}, "a2": overview,
              "ablation": {k: {m: v[m] for m in ("relevant_evidence_adoption", "false_rejection_rate", "false_acceptance_rate",
                                                  "precision_label_micro", "recall_label_macro")}
                           for k, v in summary["variants"].items()}}
    routing = Counter((r["outcome"], r["service_routing"]["chatbot_route_estimate"]) for r in records)
    overview["service_routing_by_outcome"] = {f"{o}|{route}": n for (o, route), n in sorted(routing.items())}
    if annotations:
        tax, cases = build_taxonomy(records, load_annotations(annotations))
        (out / "failure-taxonomy.json").write_text(json.dumps(tax, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_jsonl(out / "failure-cases.jsonl", cases)
        result["taxonomy"] = {"annotated": tax["annotated"], "missing": len(tax["missing_annotations"])}
    (out / "overview.json").write_text(json.dumps({**overview, **result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("all",))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="experiment_r3 answerability per-query.jsonl (A0 = production A2)")
    parser.add_argument("--annotations", type=Path, nargs="+", help="manual failure annotation JSONL file(s)")
    args = parser.parse_args(argv)
    result = run(args.cache, args.gt, args.out, reference=args.reference, annotations=args.annotations)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verification"]["reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())
