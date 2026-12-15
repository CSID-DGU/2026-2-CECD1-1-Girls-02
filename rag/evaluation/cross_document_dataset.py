"""Structural validator for the ACE-Gate cross-document evaluation set (xdoc).

Checks structure and referential integrity only: required fields, ids,
document references, verbatim spans, minimal evidence set ids, real/synthetic
separation, per-type counts, review status and Dev derivation.  Passing it does
**not** mean the semantic labels are right; those stay ``pending_review`` until a
person checks them.

    PYTHONPATH=. .venv-rag/bin/python -m rag.evaluation.cross_document_dataset \
        --dataset data/evaluation/ace-gate/cross_document/cross_document_v0.1.jsonl \
        --kb <evoc-gt>/data/evaluation/official_texts.jsonl \
        --dev <evoc-gt>/data/evaluation/gt_v2_dev.jsonl \
        [--cache data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl]

Exit code 1 when any error is found.  The Test split is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "ace-xdoc-0.1"
CASE_TYPES = ("A_compatible_complementary", "B_incompatible", "C_conflicting", "D_single_sufficient")
SUFFICIENCY = ("SUFFICIENT", "UNCERTAIN", "INSUFFICIENT")
COMPATIBILITY = ("compatible", "incompatible", "conflicting", "scope_unknown", "not_applicable")
SPAN_ROLES = ("supports", "partial", "scope_mismatch", "conflicts")
DATA_ORIGINS = ("real", "synthetic")
QUERY_ORIGINS = ("dev", "analyst_written")
DOC_ORIGINS = ("official_kb", "synthetic")
REVIEW_STATUS = "pending_review"
TARGET_PER_TYPE = 10
REQUIRED = (
    "schema_version", "dataset_version", "case_id", "case_type", "data_origin", "query", "query_origin",
    "derived_from_dev_id", "information_needs", "evidence_documents", "expected_sufficiency",
    "expected_minimal_evidence_sets", "expected_compatibility", "expected_conflicts", "supporting_spans",
    "annotation_reason", "annotation_source", "review_status",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _refuse_test(path: Path | None) -> None:
    if path is not None and "test" in path.name.lower():
        raise SystemExit(f"refusing Test split file: {path}")


def validate_case(case: Mapping[str, Any], kb: Mapping[str, str], dev: Mapping[str, str] | None,
                  chunk_ids: Mapping[str, str] | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one case."""
    errors: list[str] = []
    warnings: list[str] = []
    cid = case.get("case_id", "<missing id>")

    def err(msg: str) -> None:
        errors.append(f"{cid}: {msg}")

    def warn(msg: str) -> None:
        warnings.append(f"{cid}: {msg}")

    missing = [f for f in REQUIRED if f not in case]
    if missing:
        err(f"missing fields {missing}")
        return errors, warnings
    if case["schema_version"] != SCHEMA_VERSION:
        err(f"schema_version {case['schema_version']!r}")
    for field, allowed in (("case_type", CASE_TYPES), ("expected_sufficiency", SUFFICIENCY),
                           ("expected_compatibility", COMPATIBILITY), ("data_origin", DATA_ORIGINS),
                           ("query_origin", QUERY_ORIGINS)):
        if case[field] not in allowed:
            err(f"{field}={case[field]!r} not in {allowed}")
    if case["review_status"] != REVIEW_STATUS:
        err(f"review_status must be {REVIEW_STATUS!r} until a person reviews it")
    if not str(case["query"]).strip():
        err("empty query")

    # ---- Dev derivation
    dev_id = case["derived_from_dev_id"]
    if case["query_origin"] == "dev" and not dev_id:
        err("query_origin=dev without derived_from_dev_id")
    if dev_id is not None:
        if dev is None:
            warn("dev file not given; derivation not checked")
        elif dev_id not in dev:
            err(f"derived_from_dev_id {dev_id} not in Dev split")
        elif case["query_origin"] == "dev" and dev[dev_id] != case["query"]:
            err("query differs from the Dev question it claims to copy")

    # ---- evidence documents
    docs: dict[str, Mapping[str, Any]] = {}
    for doc in case["evidence_documents"]:
        doc_id = doc.get("document_id")
        if doc_id in docs:
            err(f"duplicate evidence document {doc_id}")
        docs[doc_id] = doc
        text = doc.get("text", "")
        if doc.get("content_sha256") != sha256_text(text):
            err(f"{doc_id}: content_sha256 does not match text")
        origin = doc.get("origin")
        if origin not in DOC_ORIGINS:
            err(f"{doc_id}: origin {origin!r}")
        elif origin == "official_kb":
            if doc_id not in kb:
                err(f"{doc_id}: not an official KB document")
            elif kb[doc_id] != text:
                err(f"{doc_id}: text differs from the official KB")
            if not doc.get("chunk_id"):
                warn(f"{doc_id}: no chunk_id (not seen in the retrieval cache)")
            elif chunk_ids is not None and doc_id in chunk_ids and chunk_ids[doc_id] != doc["chunk_id"]:
                err(f"{doc_id}: chunk_id differs from the retrieval cache")
        else:
            if not str(doc_id).startswith("synthetic:"):
                err(f"{doc_id}: synthetic documents must use the 'synthetic:' id prefix")
            if doc.get("never_index") is not True:
                err(f"{doc_id}: synthetic document must be never_index=true")
            base = doc.get("base_document_id")
            if base is not None:
                if base not in kb:
                    err(f"{doc_id}: base_document_id {base} not in KB")
                else:
                    rebuilt = kb[base]
                    for edit in doc.get("edits", []):
                        if rebuilt.count(edit["find"]) != 1:
                            err(f"{doc_id}: edit find must occur exactly once: {edit['find']!r}")
                            break
                        rebuilt = rebuilt.replace(edit["find"], edit["replace"])
                    else:
                        if rebuilt != text:
                            err(f"{doc_id}: applying edits to the base does not reproduce text")
    if len(docs) < 2:
        err("evidence pool needs at least two documents")
    has_synthetic = any(d.get("origin") == "synthetic" for d in docs.values())
    if (case["data_origin"] == "synthetic") != has_synthetic:
        err("data_origin does not match document origins")

    # ---- needs and spans
    need_ids = [n.get("need_id") for n in case["information_needs"]]
    if not need_ids or len(set(need_ids)) != len(need_ids):
        err("information_needs missing or duplicated")
    for span in case["supporting_spans"]:
        doc = docs.get(span.get("document_id"))
        if doc is None:
            err(f"span references unknown document {span.get('document_id')}")
            continue
        if span.get("need_id") not in need_ids:
            err(f"span need_id {span.get('need_id')} unknown")
        if span.get("role") not in SPAN_ROLES:
            err(f"span role {span.get('role')!r}")
        start, end, text = span.get("start_offset"), span.get("end_offset"), span.get("text", "")
        if not text:
            err("empty span text")
        elif doc.get("text", "")[start:end] != text:
            err(f"span not found verbatim at offsets in {doc['document_id']}: {text[:30]!r}")

    # ---- minimal sets
    sets = case["expected_minimal_evidence_sets"]
    as_sets = []
    for s in sets:
        if not s:
            err("empty minimal evidence set")
            continue
        unknown = [d for d in s if d not in docs]
        if unknown:
            err(f"minimal set references unknown documents {unknown}")
        as_sets.append(frozenset(s))
    for i, a in enumerate(as_sets):
        for j, b in enumerate(as_sets):
            if i != j and a <= b:
                err(f"minimal set {sorted(b)} contains another minimal set {sorted(a)}")
    if case["expected_sufficiency"] == "SUFFICIENT":
        if not as_sets:
            err("SUFFICIENT case needs at least one minimal evidence set")
        for s in as_sets:
            covered = {sp["need_id"] for sp in case["supporting_spans"]
                       if sp.get("role") == "supports" and sp.get("document_id") in s}
            if set(need_ids) - covered:
                err(f"set {sorted(s)} has no 'supports' span for {sorted(set(need_ids) - covered)}")
    elif as_sets:
        err("only SUFFICIENT cases may list minimal evidence sets")

    # ---- type consistency
    ctype = case["case_type"]
    if ctype == "A_compatible_complementary":
        if case["expected_sufficiency"] != "SUFFICIENT" or case["expected_compatibility"] != "compatible":
            err("type A must be SUFFICIENT and compatible")
        if any(len(s) < 2 for s in as_sets):
            err("type A minimal sets must need two or more documents")
    elif ctype == "D_single_sufficient":
        if case["expected_sufficiency"] != "SUFFICIENT" or not any(len(s) == 1 for s in as_sets):
            err("type D must be SUFFICIENT with a single-document minimal set")
    elif ctype == "B_incompatible":
        if case["expected_sufficiency"] == "SUFFICIENT":
            err("type B must not be SUFFICIENT")
        if case["expected_compatibility"] not in ("incompatible", "scope_unknown"):
            err("type B compatibility must be incompatible or scope_unknown")
        if not any(sp.get("role") == "scope_mismatch" for sp in case["supporting_spans"]):
            err("type B needs at least one scope_mismatch span")
    elif ctype == "C_conflicting":
        if case["expected_compatibility"] != "conflicting" or not case["expected_conflicts"]:
            err("type C must be conflicting with expected_conflicts")
    for conflict in case["expected_conflicts"]:
        ids = conflict.get("document_ids", [])
        if len(ids) < 2 or any(d not in docs for d in ids):
            err(f"conflict must reference two or more pool documents: {ids}")
        for d in ids:
            if not any(sp.get("document_id") == d and sp.get("role") == "conflicts"
                       for sp in case["supporting_spans"]):
                err(f"conflict document {d} has no 'conflicts' span")
    if case["expected_conflicts"] and ctype != "C_conflicting":
        warn("expected_conflicts on a non-C case")
    return errors, warnings


def validate(cases: Sequence[Mapping[str, Any]], kb: Mapping[str, str], dev: Mapping[str, str] | None,
             chunk_ids: Mapping[str, str] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    ids = Counter(c.get("case_id") for c in cases)
    errors += [f"duplicate case_id {k} ({n}x)" for k, n in ids.items() if n > 1]
    for case in cases:
        e, w = validate_case(case, kb, dev, chunk_ids)
        errors += e
        warnings += w
    versions = {c.get("dataset_version") for c in cases}
    if len(versions) > 1:
        errors.append(f"mixed dataset_version values {sorted(map(str, versions))}")
    by_type = Counter(c.get("case_type") for c in cases)
    for t in CASE_TYPES:
        if by_type.get(t, 0) < TARGET_PER_TYPE:
            warnings.append(f"type {t}: {by_type.get(t, 0)} cases, target {TARGET_PER_TYPE}")
    return {
        "cases": len(cases),
        "dataset_versions": sorted(map(str, versions)),
        "error_count": len(errors), "warning_count": len(warnings),
        "errors": errors, "warnings": warnings,
        "by_type": dict(sorted(by_type.items())),
        "by_origin": dict(Counter(c.get("data_origin") for c in cases)),
        "by_type_and_origin": dict(sorted(Counter(f"{c.get('case_type')}|{c.get('data_origin')}" for c in cases).items())),
        "by_query_origin": dict(Counter(c.get("query_origin") for c in cases)),
        "by_expected_sufficiency": dict(Counter(c.get("expected_sufficiency") for c in cases)),
        "derived_from_dev": sorted(c["derived_from_dev_id"] for c in cases if c.get("derived_from_dev_id")),
        "review_status": dict(Counter(c.get("review_status") for c in cases)),
        "cases_with_review_flags": sum(bool(c.get("review_flags")) for c in cases),
        "evidence_documents": {
            "official_kb": sum(d.get("origin") == "official_kb" for c in cases for d in c.get("evidence_documents", [])),
            "synthetic": sum(d.get("origin") == "synthetic" for c in cases for d in c.get("evidence_documents", [])),
        },
        "note": "structural and referential checks only; semantic labels are unreviewed",
    }


def _load_chunk_ids(cache: Path, kb: Mapping[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in read_jsonl(cache):
        for hit in row.get("hits", []):
            if kb.get(hit.get("document_id")) == hit.get("text"):
                out[hit["document_id"]] = hit["chunk_id"]
    return out


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--kb", type=Path, required=True)
    ap.add_argument("--dev", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(list(argv) if argv is not None else None)
    _refuse_test(args.dev)
    kb = {r["document_id"]: r["text"] for r in read_jsonl(args.kb)}
    dev = {r["id"]: r["query"] for r in read_jsonl(args.dev)} if args.dev else None
    chunk_ids = _load_chunk_ids(args.cache, kb) if args.cache else None
    report = validate(read_jsonl(args.dataset), kb, dev, chunk_ids)
    report["inputs"] = {name: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                        for name, p in (("dataset", args.dataset), ("kb", args.kb), ("dev", args.dev),
                                        ("cache", args.cache)) if p is not None}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if report["error_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
