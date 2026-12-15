"""ACE-Gate Phase 2: extension labels (Requirement GT, Evidence Coverage GT, chunk scope
sidecar, counterfactual evidence) -- schemas, compilers and validators.

The original GT files are never written.  Every label produced here is an *extension*
keyed by ``query_id`` / ``chunk_id`` and stays ``review_status="pending"`` until a person
reviews it.  Labels are evaluation-only: a gate under test must never receive them.

    compile-requirements  compact DSL (one line per question) -> requirements JSONL
    export-packets        per-batch work packets (question, requirements, Top-5 text) for annotators
    compile-coverage      annotator JSONL -> coverage cells + per-question set labels
    compile-sidecar       annotator JSONL -> chunk scope sidecar (document content only)
    compile-counterfactual  edit-based variants -> synthetic evidence set (never loaded into Chroma)
    validate              re-check every label file against the cache and GT

Outputs contain GT questions and KB text: keep them under ``data/evaluation/`` (Git-ignored).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "ace-labels-0.1"
TOP_K = 5
REQUIREMENT_TYPES = ("INTENT", "ENTITY", "CHANNEL", "ELIGIBILITY", "TEMPORAL", "NUMERIC", "CONDITION", "NEGATION")
INTENT_CODES = (
    "availability", "eligibility", "procedure", "cost", "quantity", "duration", "policy_fact", "calculation",
    "comparison", "troubleshoot", "recommendation", "individual_lookup", "individual_request", "safety_incident",
    "safety_check", "complaint", "future_info", "account_support", "out_of_scope",
)
REQ_APPLICABILITY = ("must_cover", "must_not_conflict")
COVERAGE_STATUS = ("SUPPORTED", "MISSING", "CONFLICT", "UNKNOWN")
CELL_APPLICABILITY = ("applies", "general_rule", "scope_mismatch", "unknown")
CROSS_DOC = ("not_applicable", "compatible", "conflict", "unknown")
CF_TYPES = ("original", "target_change", "condition_change", "info_removal", "negation_change")
PENDING = "pending"
_MODS = {"neg", "opt", "nc", "ctx"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip() and not line.startswith("//")]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_cache_index(cache: Path) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in read_jsonl(cache)}


# ---------------------------------------------------------------- Requirement GT


def parse_requirement_line(line: str, query: str) -> tuple[str, list[dict[str, Any]]]:
    """``id|TYPE=canonical@query span[mods];...``; mods: neg, opt, nc (must_not_conflict), ctx (no span)."""
    qid, _, body = line.partition("|")
    qid = qid.strip()
    qid = qid if qid.startswith("gt-") else f"gt-{qid}"
    rows = []
    for n, part in enumerate([p.strip() for p in body.split(";") if p.strip()], start=1):
        mods: set[str] = set()
        m = re.fullmatch(r"(.*?)\[([a-z,]+)\]", part)
        if m:
            part, mods = m.group(1), set(m.group(2).split(","))
            if mods - _MODS:
                raise ValueError(f"{qid}: unknown modifier {mods - _MODS}")
        rtype, _, rest = part.partition("=")
        canonical, _, span = rest.partition("@")
        rtype, canonical, span = rtype.strip(), canonical.strip(), span.strip()
        query_span = None
        if "ctx" not in mods:
            start = query.find(span) if span else -1
            if start < 0:
                raise ValueError(f"{qid}: span {span!r} not in query")
            query_span = {"text": span, "start": start, "end": start + len(span)}
        rows.append({
            "schema_version": SCHEMA_VERSION, "query_id": qid, "requirement_id": f"R{n}",
            "requirement_type": rtype, "canonical_value": canonical, "query_span": query_span,
            "explicitness": "contextual" if "ctx" in mods else "explicit",
            "required": "opt" not in mods, "polarity": "negative" if "neg" in mods else "positive",
            "applicability": "must_not_conflict" if "nc" in mods else "must_cover",
        })
    return qid, rows


def compile_requirements(dsl: Path, cache: Mapping[str, Mapping[str, Any]], gt: Mapping[str, Mapping[str, Any]],
                         *, source: str) -> list[dict[str, Any]]:
    out, seen = [], set()
    for raw in dsl.open(encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        qid = line.split("|", 1)[0].strip()
        qid = qid if qid.startswith("gt-") else f"gt-{qid}"
        if qid not in cache:
            raise ValueError(f"{qid}: not in cache")
        if qid in seen:
            raise ValueError(f"{qid}: duplicate line")
        seen.add(qid)
        _, rows = parse_requirement_line(line, cache[qid]["query"])
        relevant = list(cache[qid]["relevant"])
        for row in rows:
            row["expected_evidence"] = {
                "scope": "question",  # GT has document labels per question, not per requirement
                "source": "gt_relevant_document_ids" if relevant else "gt_unanswerable",
                "document_ids": relevant,
            }
            row["gt_required_facts_ref"] = bool((gt.get(qid) or {}).get("required_facts"))
            row["annotation_source"] = source
            row["review_status"] = PENDING
        out.extend(rows)
    return out


def validate_requirements(rows: Sequence[Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    errors, by_q = [], Counter()
    ids = set()
    for r in rows:
        key = (r["query_id"], r["requirement_id"])
        if key in ids:
            errors.append(f"{key}: duplicate")
        ids.add(key)
        by_q[r["query_id"]] += 1
        if r["requirement_type"] not in REQUIREMENT_TYPES:
            errors.append(f"{key}: type {r['requirement_type']}")
        if r["requirement_type"] == "INTENT" and r["canonical_value"].split(":")[0] not in INTENT_CODES:
            errors.append(f"{key}: intent {r['canonical_value']}")
        if r["applicability"] not in REQ_APPLICABILITY or r["polarity"] not in ("positive", "negative"):
            errors.append(f"{key}: applicability/polarity")
        span = r["query_span"]
        query = cache.get(r["query_id"], {}).get("query")
        if query is None:
            errors.append(f"{key}: query not in cache")
        elif span is not None and query[span["start"]:span["end"]] != span["text"]:
            errors.append(f"{key}: span offset mismatch")
        elif span is None and r["explicitness"] != "contextual":
            errors.append(f"{key}: explicit requirement without span")
        if r.get("review_status") != PENDING and r.get("reviewed_by") is None:
            errors.append(f"{key}: non-pending status without reviewer")
    for qid in {r["query_id"] for r in rows}:
        if not any(r["query_id"] == qid and r["requirement_type"] == "INTENT" for r in rows):
            errors.append(f"{qid}: no INTENT requirement")
    return {"rows": len(rows), "questions": len(by_q), "errors": errors,
            "missing_questions": sorted(set(cache) - set(by_q))}


# ---------------------------------------------------------------- annotator packets


def export_packets(cache: Mapping[str, Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]],
                   query_ids: Sequence[str], out: Path, *, batches: int) -> list[Path]:
    """Work packets for coverage annotators: question, requirements, Top-5 chunk text with short aliases.

    GT document labels are deliberately left out so that coverage is judged from the text.
    """
    reqs: dict[str, list[dict[str, Any]]] = {}
    for r in requirements:
        reqs.setdefault(r["query_id"], []).append({k: r[k] for k in ("requirement_id", "requirement_type", "canonical_value",
                                                                     "query_span", "required", "polarity", "applicability")})
    paths = []
    for b in range(batches):
        rows = []
        for qid in query_ids[b::batches]:
            item = cache[qid]
            rows.append({"query_id": qid, "query": item["query"], "requirements": reqs[qid],
                         "chunks": [{"alias": f"C{n}", "chunk_id": h["chunk_id"], "title": h["metadata"].get("title"),
                                     "text": h["text"]} for n, h in enumerate(item["hits"][:TOP_K], start=1)]})
        path = out / f"coverage-packet-{b + 1}.jsonl"
        write_jsonl(path, rows)
        paths.append(path)
    return paths


# ---------------------------------------------------------------- Coverage GT


def _find_span(text: str, span: str | None) -> list[int] | None:
    if not span:
        return None
    start = text.find(span)
    return [start, start + len(span)] if start >= 0 else None


def compile_coverage(drafts: Sequence[Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]], *, source: str,
                     selection: Mapping[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cells, sets = [], []
    for d in drafts:
        qid = d["query_id"]
        hits = {h["chunk_id"]: (rank, h) for rank, h in enumerate(cache[qid]["hits"][:TOP_K], start=1)}
        alias = {f"C{rank}": cid for cid, (rank, _) in hits.items()}
        for chunk in d["chunks"]:
            cid = alias.get(chunk["chunk_id"], chunk["chunk_id"])
            rank, hit = hits[cid]
            for cell in chunk["cells"]:
                span = cell.get("evidence_span") or None
                cells.append({
                    "schema_version": SCHEMA_VERSION, "query_id": qid, "requirement_id": cell["requirement_id"],
                    "chunk_id": cid, "document_id": hit["document_id"], "rank": rank,
                    "coverage_status": cell["status"], "evidence_span": span,
                    "evidence_span_offset": _find_span(hit["text"], span),
                    "applicability": cell.get("applicability", "unknown"), "annotation_reason": cell.get("reason", ""),
                    "content_sha256": sha256_text(hit["text"]), "annotation_source": source, "review_status": PENDING,
                })
        s = d["set"]
        sets.append({
            "schema_version": SCHEMA_VERSION, "query_id": qid, "selection_reason": selection.get(qid),
            "all_required_supported": bool(s["all_required_supported"]),
            "supporting_chunk_sets": [[alias.get(c, c) for c in group] for group in s.get("supporting_chunk_sets", [])],
            "cross_document": s.get("cross_document", {"needed": False, "compatibility": "not_applicable", "note": ""}),
            "annotation_reason": s.get("reason", ""), "annotation_source": source, "review_status": PENDING,
        })
    return cells, sets


def validate_coverage(cells: Sequence[Mapping[str, Any]], sets: Sequence[Mapping[str, Any]],
                      requirements: Sequence[Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    errors, warnings = [], []
    req = {(r["query_id"], r["requirement_id"]): r for r in requirements}
    seen = set()
    for c in cells:
        key = (c["query_id"], c["requirement_id"], c["chunk_id"])
        if key in seen:
            errors.append(f"{key}: duplicate cell")
        seen.add(key)
        if (c["query_id"], c["requirement_id"]) not in req:
            errors.append(f"{key}: unknown requirement")
        if c["coverage_status"] not in COVERAGE_STATUS:
            errors.append(f"{key}: status {c['coverage_status']}")
        if c["applicability"] not in CELL_APPLICABILITY:
            errors.append(f"{key}: applicability {c['applicability']}")
        hit = next((h for h in cache[c["query_id"]]["hits"][:TOP_K] if h["chunk_id"] == c["chunk_id"]), None)
        if hit is None:
            errors.append(f"{key}: chunk not in Top-5")
            continue
        if c["content_sha256"] != sha256_text(hit["text"]) or c["content_sha256"] != hit["metadata"].get("content_sha256"):
            errors.append(f"{key}: content hash mismatch")
        if c["evidence_span"]:
            off = c["evidence_span_offset"]
            if off is None or hit["text"][off[0]:off[1]] != c["evidence_span"]:
                errors.append(f"{key}: evidence span not found verbatim in chunk")
        elif c["coverage_status"] in ("SUPPORTED", "CONFLICT"):
            warnings.append(f"{key}: {c['coverage_status']} without evidence span")
    annotated = {s["query_id"] for s in sets}
    for qid in annotated:
        for (q, rid), r in req.items():
            if q != qid:
                continue
            for h in cache[qid]["hits"][:TOP_K]:
                if (qid, rid, h["chunk_id"]) not in seen:
                    errors.append(f"{(qid, rid, h['chunk_id'][:8])}: missing cell")
    for s in sets:
        top = {h["chunk_id"] for h in cache[s["query_id"]]["hits"][:TOP_K]}
        if any(c not in top for group in s["supporting_chunk_sets"] for c in group):
            errors.append(f"{s['query_id']}: supporting set outside Top-5")
        if s["cross_document"].get("compatibility") not in CROSS_DOC:
            errors.append(f"{s['query_id']}: cross_document compatibility")
        if s["all_required_supported"] and not s["supporting_chunk_sets"]:
            errors.append(f"{s['query_id']}: supported without supporting set")
        for group in s["supporting_chunk_sets"]:  # each claimed set must SUPPORT every required requirement
            for (q, rid), r in req.items():
                if q == s["query_id"] and r["required"] and r["applicability"] == "must_cover" and not any(
                        (q, rid, c) in seen and next(x for x in cells if (x["query_id"], x["requirement_id"], x["chunk_id"]) == (q, rid, c))["coverage_status"] == "SUPPORTED"
                        for c in group):
                    warnings.append(f"{q}: supporting set does not SUPPORT {rid}")
    return {"cells": len(cells), "questions": len(sets), "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------- chunk scope sidecar

SIDECAR_LIST_FIELDS = ("entities", "supported_intents", "channels", "eligibility_conditions", "temporal_conditions",
                       "numeric_conditions", "exceptions")


def unique_chunks(cache: Mapping[str, Mapping[str, Any]], depth: int = 10) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in cache.values():
        for h in item["hits"][:depth]:
            out.setdefault(h["chunk_id"], h)
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["document_id"], kv[1]["metadata"].get("chunk_index", 0))))


def compile_sidecar(drafts: Sequence[Mapping[str, Any]], chunks: Mapping[str, Mapping[str, Any]], *, source: str) -> list[dict[str, Any]]:
    rows = []
    for d in drafts:
        hit = chunks[d["chunk_id"]]
        md = hit["metadata"]
        row = {"schema_version": SCHEMA_VERSION, "chunk_id": d["chunk_id"], "document_id": hit["document_id"],
               "content_sha256": sha256_text(hit["text"]), "document_type": md.get("document_type"),
               "authority_level": md.get("authority_level"), "category": md.get("category"),
               **{f: list(d.get(f, [])) for f in SIDECAR_LIST_FIELDS},
               "source_spans": [{**s, "offset": _find_span(hit["text"], s.get("text"))} for s in d.get("source_spans", [])],
               "built_from": "dev_cache_text_only", "live_collection_status": "unverified",
               "annotation_source": source, "review_status": PENDING}
        rows.append(row)
    return rows


def validate_sidecar(rows: Sequence[Mapping[str, Any]], chunks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    errors = []
    for r in rows:
        hit = chunks.get(r["chunk_id"])
        if hit is None:
            errors.append(f"{r['chunk_id'][:8]}: not in cache")
            continue
        if r["content_sha256"] != hit["metadata"].get("content_sha256"):
            errors.append(f"{r['chunk_id'][:8]}: hash mismatch")
        bad = [i for i in r["supported_intents"] if i.split(":")[0] not in INTENT_CODES]
        if bad:
            errors.append(f"{r['chunk_id'][:8]}: intents {bad}")
        for s in r["source_spans"]:
            if s["offset"] is None:
                errors.append(f"{r['chunk_id'][:8]}: source span not verbatim: {s.get('text', '')[:30]!r}")
    return {"rows": len(rows), "chunks_in_cache": len(chunks), "errors": errors,
            "missing_chunks": len(set(chunks) - {r["chunk_id"] for r in rows})}


# ---------------------------------------------------------------- counterfactual evidence


def apply_edits(text: str, edits: Sequence[Mapping[str, str]]) -> str:
    for e in edits:
        if text.count(e["find"]) != 1:
            raise ValueError(f"edit target occurs {text.count(e['find'])} times: {e['find'][:40]!r}")
        text = text.replace(e["find"], e["replace"])
    return text


def compile_counterfactual(drafts: Sequence[Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]],
                           chunks: Mapping[str, Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]],
                           *, source: str) -> tuple[list[dict[str, Any]], list[str]]:
    req_ids = {(r["query_id"], r["requirement_id"]) for r in requirements}
    rows, errors = [], []
    for d in drafts:
        base = chunks[d["base_chunk_id"]]
        try:
            text = apply_edits(base["text"], d.get("edits", []))
        except ValueError as exc:
            errors.append(f"{d['cf_id']}: {exc}")
            continue
        if d["variant_type"] not in CF_TYPES:
            errors.append(f"{d['cf_id']}: variant_type {d['variant_type']}")
        if d["variant_type"] == "original" and d.get("edits"):
            errors.append(f"{d['cf_id']}: original must not be edited")
        if d["variant_type"] != "original" and text == base["text"]:
            errors.append(f"{d['cf_id']}: variant identical to original")
        for rid in d.get("expected_coverage", {}):
            if (d["query_id"], rid) not in req_ids:
                errors.append(f"{d['cf_id']}: unknown requirement {rid}")
        if any(v not in COVERAGE_STATUS for v in d.get("expected_coverage", {}).values()):
            errors.append(f"{d['cf_id']}: coverage status")
        rows.append({
            "schema_version": SCHEMA_VERSION, "cf_id": d["cf_id"], "query_id": d["query_id"], "query": cache[d["query_id"]]["query"],
            "synthetic": True, "never_index": True, "variant_type": d["variant_type"],
            "base_chunk_id": d["base_chunk_id"], "base_document_id": base["document_id"],
            "base_content_sha256": sha256_text(base["text"]), "edits": d.get("edits", []),
            "changed_requirement_id": d.get("changed_requirement_id"), "change_description": d.get("change_description", ""),
            "text": text, "text_sha256": sha256_text(text),
            "expected_coverage": d.get("expected_coverage", {}), "expected_sufficient": bool(d["expected_sufficient"]),
            "annotation_source": source, "review_status": PENDING,
        })
    return rows, errors


# ---------------------------------------------------------------- annotator self-check


def check_draft(kind: str, packet: Sequence[Mapping[str, Any]], draft: Sequence[Mapping[str, Any]]) -> list[str]:
    """Structural check of an annotator draft against its packet, without writing anything."""
    errors: list[str] = []
    if kind == "coverage":
        pk = {p["query_id"]: p for p in packet}
        done = set()
        for d in draft:
            p = pk.get(d.get("query_id"))
            if p is None:
                errors.append(f"{d.get('query_id')}: not in packet")
                continue
            done.add(p["query_id"])
            texts = {c["alias"]: c["text"] for c in p["chunks"]}
            rids = {r["requirement_id"] for r in p["requirements"]}
            got = {c["chunk_id"]: c for c in d.get("chunks", [])}
            for alias, text in texts.items():
                cells = {x.get("requirement_id"): x for x in got.get(alias, {}).get("cells", [])}
                for rid in rids - set(cells):
                    errors.append(f"{p['query_id']} {alias} {rid}: missing cell")
                for rid, x in cells.items():
                    if x.get("status") not in COVERAGE_STATUS:
                        errors.append(f"{p['query_id']} {alias} {rid}: status {x.get('status')}")
                    if x.get("applicability", "unknown") not in CELL_APPLICABILITY:
                        errors.append(f"{p['query_id']} {alias} {rid}: applicability {x.get('applicability')}")
                    span = x.get("evidence_span")
                    if span and span not in text:
                        errors.append(f"{p['query_id']} {alias} {rid}: span not verbatim: {span[:40]!r}")
            s = d.get("set", {})
            if s.get("all_required_supported") is None:
                errors.append(f"{p['query_id']}: set.all_required_supported missing")
            if any(c not in texts for g in s.get("supporting_chunk_sets", []) for c in g):
                errors.append(f"{p['query_id']}: supporting set alias")
            if (s.get("cross_document") or {}).get("compatibility", "not_applicable") not in CROSS_DOC:
                errors.append(f"{p['query_id']}: cross_document.compatibility")
        errors += [f"{q}: not annotated" for q in set(pk) - done]
    elif kind == "sidecar":
        pk = {p["chunk_id"]: p for p in packet}
        for d in draft:
            p = pk.get(d.get("chunk_id"))
            if p is None:
                errors.append(f"{str(d.get('chunk_id'))[:8]}: not in packet")
                continue
            for i in d.get("supported_intents", []):
                if str(i).split(":")[0] not in INTENT_CODES:
                    errors.append(f"{p['chunk_id'][:8]}: intent {i}")
            for sp in d.get("source_spans", []):
                if sp.get("text", "") not in p["text"] or not sp.get("text"):
                    errors.append(f"{p['chunk_id'][:8]}: source span not verbatim: {str(sp.get('text'))[:40]!r}")
        errors += [f"{c[:8]}: not annotated" for c in set(pk) - {d.get("chunk_id") for d in draft}]
    elif kind == "counterfactual":
        pk = {p["query_id"]: p for p in packet}
        for d in draft:
            p = pk.get(d.get("query_id"))
            if p is None:
                errors.append(f"{d.get('cf_id')}: query not in packet")
                continue
            try:
                text = apply_edits(p["text"], d.get("edits", []))
            except ValueError as exc:
                errors.append(f"{d.get('cf_id')}: {exc}")
                continue
            if d.get("variant_type") not in CF_TYPES:
                errors.append(f"{d.get('cf_id')}: variant_type")
            if d.get("variant_type") != "original" and text == p["text"]:
                errors.append(f"{d.get('cf_id')}: no change")
            rids = {r["requirement_id"] for r in p["requirements"]}
            if set(d.get("expected_coverage", {})) != rids:
                errors.append(f"{d.get('cf_id')}: expected_coverage must list exactly {sorted(rids)}")
            if any(v not in COVERAGE_STATUS for v in d.get("expected_coverage", {}).values()):
                errors.append(f"{d.get('cf_id')}: coverage status")
            if not isinstance(d.get("expected_sufficient"), bool):
                errors.append(f"{d.get('cf_id')}: expected_sufficient must be bool")
        ids = [d.get("cf_id") for d in draft]
        errors += [f"{i}: duplicate cf_id" for i in set(ids) if ids.count(i) > 1]
    return errors


# ---------------------------------------------------------------- CLI


def _summary_requirements(rows):
    return {"rows": len(rows), "questions": len({r["query_id"] for r in rows}),
            "by_type": dict(Counter(r["requirement_type"] for r in rows)),
            "intents": dict(Counter(r["canonical_value"].split(":")[0] for r in rows if r["requirement_type"] == "INTENT")),
            "contextual": sum(r["explicitness"] == "contextual" for r in rows),
            "optional": sum(not r["required"] for r in rows), "negative_polarity": sum(r["polarity"] == "negative" for r in rows),
            "must_not_conflict": sum(r["applicability"] == "must_not_conflict" for r in rows)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["compile-requirements", "export-packets", "compile-coverage", "compile-sidecar",
                                       "compile-counterfactual", "validate", "check-draft"])
    p.add_argument("--kind", choices=["coverage", "sidecar", "counterfactual"])
    p.add_argument("--packet", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--gt", type=Path)
    p.add_argument("--labels", type=Path, help="label directory (Git-ignored)")
    p.add_argument("--inputs", type=Path, nargs="*", default=[])
    p.add_argument("--ids", type=Path, help="question id list (one per line, '#' comments; optional '\\t<reason>')")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--source", default="claude_draft_phase2")
    a = p.parse_args(argv)
    if a.command == "check-draft":
        errors = check_draft(a.kind, read_jsonl(a.packet), [row for path in a.inputs for row in read_jsonl(path)])
        print(json.dumps({"errors": errors, "error_count": len(errors)}, ensure_ascii=False, indent=2))
        return 1 if errors else 0
    cache = load_cache_index(a.cache)
    lab = a.labels
    req_path, cells_path, sets_path = lab / "requirements_dev.jsonl", lab / "coverage_cells_dev.jsonl", lab / "coverage_sets_dev.jsonl"
    side_path, cf_path = lab / "chunk_scope_sidecar_dev.jsonl", lab / "counterfactual_dev.jsonl"
    ids, reasons = [], {}
    if a.ids:
        for line in a.ids.open(encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                qid, _, why = line.rstrip("\n").partition("\t")
                ids.append(qid.strip())
                reasons[qid.strip()] = why.strip() or None
    result: dict[str, Any]
    if a.command == "compile-requirements":
        gt = {r["id"]: r for r in read_jsonl(a.gt)} if a.gt else {}
        rows = compile_requirements(a.inputs[0], cache, gt, source=a.source)
        write_jsonl(req_path, rows)
        result = {**_summary_requirements(rows), "validation": validate_requirements(rows, cache)}
    elif a.command == "export-packets":
        result = {"packets": [str(x) for x in export_packets(cache, read_jsonl(req_path), ids, a.inputs[0], batches=a.batches)]}
    elif a.command == "compile-coverage":
        drafts = [row for path in a.inputs for row in read_jsonl(path)]
        cells, sets = compile_coverage(drafts, cache, source=a.source, selection=reasons)
        write_jsonl(cells_path, cells)
        write_jsonl(sets_path, sets)
        result = validate_coverage(cells, sets, read_jsonl(req_path), cache)
    elif a.command == "compile-sidecar":
        chunks = unique_chunks(cache)
        rows = compile_sidecar([row for path in a.inputs for row in read_jsonl(path)], chunks, source=a.source)
        write_jsonl(side_path, rows)
        result = validate_sidecar(rows, chunks)
    elif a.command == "compile-counterfactual":
        rows, errors = compile_counterfactual([row for path in a.inputs for row in read_jsonl(path)], cache, unique_chunks(cache),
                                              read_jsonl(req_path), source=a.source)
        write_jsonl(cf_path, rows)
        result = {"rows": len(rows), "errors": errors, "by_type": dict(Counter(r["variant_type"] for r in rows))}
    else:
        reqs = read_jsonl(req_path)
        result = {"requirements": validate_requirements(reqs, cache)}
        if cells_path.exists():
            result["coverage"] = validate_coverage(read_jsonl(cells_path), read_jsonl(sets_path), reqs, cache)
        if side_path.exists():
            result["sidecar"] = validate_sidecar(read_jsonl(side_path), unique_chunks(cache))
        if cf_path.exists():
            rows = read_jsonl(cf_path)
            chunks = unique_chunks(cache)
            bad = [r["cf_id"] for r in rows if apply_edits(chunks[r["base_chunk_id"]]["text"], r["edits"]) != r["text"]]
            result["counterfactual"] = {"rows": len(rows), "errors": bad}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    errs = [v for v in result.values() if isinstance(v, dict) and v.get("errors")]
    return 1 if result.get("errors") or errs or (result.get("validation") or {}).get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
