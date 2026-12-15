"""ACE-Gate Phase 2: gate-swappable evaluation runner on the fixed Dev Top-5 cache.

Every gate sees the same input -- the question text and the cached Top-5 chunks
(text + metadata), optionally the document-derived chunk scope sidecar -- and nothing
else.  GT document labels, Requirement GT and Coverage GT are used only for scoring.

Experiment ids (the repository already uses A0 = pre-rollout exact matching and
A3 = Ollama judge in ``experiment_r3``; Phase 2 ids are therefore separate):

    NOGATE      spec "A0: No-gate"            metadata gate only
    CAT_ONLY    spec "Category-only"          category filter + metadata gate
    KW_ONLY     spec "Keyword-only"           keyword overlap + metadata gate
    PROD_A2     spec "A2"                     production assess_answerability + context builder
    ACE_R       spec "A3-R"   Requirement-based fast evidence gate          (interface only)
    ACE_RC      spec "A3-RC"  ACE_R + cross-document coverage               (interface only)
    ACE_RCV     spec "A3-RCV" ACE_RC + selective evidence verification      (interface only)
    VERIFY_ALL  spec "Always-Verify" LLM verification on every question     (interface only)

    python -m rag.evaluation.experiment_ace run \
        --cache data/evaluation/runs/<r3>/dense-cache.jsonl --gt <evoc-gt>/data/evaluation/gt_v2_dev.jsonl \
        --labels data/evaluation/ace-gate/labels --phase1 data/evaluation/runs/<phase1> \
        --out data/evaluation/runs/<UTC>-ace-phase2

Outputs contain questions and KB text: keep them under the Git-ignored ``data/evaluation/``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter
from typing import Any, Callable, Mapping, Protocol, Sequence

from rag.evaluation import experiment_r3 as r3
from rag.evaluation.ace_failure_analysis import OUTCOMES, outcome, variant_metrics
from rag.evaluation.ace_labels import COVERAGE_STATUS, read_jsonl, sha256_text

ROOT = Path(__file__).resolve().parents[2]
TOP_K = r3.TOP_K
PHASE2_SCHEMA = "ace-eval-0.1"
A2_REFERENCE = {"adoption": (53, 89), "frr": (34, 87), "far": (16, 54)}
SUCCESS_MINIMUM = {"relevant_evidence_adoption": (">", 0.5955), "false_acceptance_rate": ("<=", 0.2963),
                   "false_rejection_rate": ("<=", 0.3908)}
SUCCESS_STRETCH = {"relevant_evidence_adoption": (">=", 0.80), "false_rejection_rate": ("<=", 0.20),
                   "false_acceptance_rate": ("<=", 0.20)}


# ---------------------------------------------------------------- gate contract


@dataclass(frozen=True)
class GateRequest:
    """The only input a gate may use.  No GT, Requirement GT or Coverage GT."""

    query: str
    hits: tuple[Mapping[str, Any], ...]
    sidecar: Mapping[str, Mapping[str, Any]] | None = None
    # Diagnostic component evaluation only (never for headline metrics): gold requirements.
    oracle_requirements: tuple[Mapping[str, Any], ...] | None = None


@dataclass
class PredictedRequirement:
    requirement_type: str
    canonical_value: str
    query_span: tuple[int, int] | None = None
    required: bool = True
    polarity: str = "positive"
    ref: str | None = None  # gate-local id, used by coverage predictions


@dataclass
class CoveragePrediction:
    requirement_ref: str  # PredictedRequirement.ref (or gold requirement_id in oracle mode)
    chunk_id: str
    status: str
    evidence_span: str | None = None
    verified: bool = False


@dataclass
class GateDecision:
    selected_chunk_ids: list[str]
    selected_document_ids: list[str]
    sufficient: bool | None = None  # set-level judgement; defaults to "anything selected"
    confidence: float | None = None  # for risk-coverage curves; None = single operating point
    requirements: list[PredictedRequirement] | None = None
    coverage: list[CoveragePrediction] | None = None
    llm_calls: int = 0
    llm_latency_ms: float = 0.0
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def is_sufficient(self) -> bool:
        return bool(self.selected_chunk_ids) if self.sufficient is None else self.sufficient


class EvidenceGate(Protocol):
    name: str

    def config(self) -> dict[str, Any]: ...

    def decide(self, request: GateRequest) -> GateDecision: ...


# Phase 3 component interfaces (not implemented in Phase 2).


class RequirementExtractor(Protocol):
    def extract(self, query: str) -> list[PredictedRequirement]: ...


class CoverageJudge(Protocol):
    def judge(self, requirements: Sequence[PredictedRequirement], hits: Sequence[Mapping[str, Any]],
              sidecar: Mapping[str, Mapping[str, Any]] | None) -> list[CoveragePrediction]: ...


class CrossDocumentAggregator(Protocol):
    def aggregate(self, requirements: Sequence[PredictedRequirement], cells: Sequence[CoveragePrediction],
                  hits: Sequence[Mapping[str, Any]]) -> tuple[bool, list[str], dict[str, Any]]: ...


class LLMClient(Protocol):
    """Every call must be counted and timed by the caller (GateDecision.llm_calls / llm_latency_ms)."""

    def complete(self, prompt: str, *, timeout_s: float) -> str: ...


class SelectiveVerifier(Protocol):
    def verify(self, cells: Sequence[CoveragePrediction], hits: Sequence[Mapping[str, Any]], llm: LLMClient
               ) -> tuple[list[CoveragePrediction], int, float]: ...


# ---------------------------------------------------------------- baseline gates


def _chunks(hits: Sequence[Mapping[str, Any]]):
    _, context = r3._backend()
    return [context.RetrievedChunk(h["chunk_id"], h["text"], h["score"], {**h["metadata"], "document_id": h["document_id"]})
            for h in hits[:TOP_K]]


@dataclass
class FilterGate:
    """Existing filter combinations on the same Top-5; ``build_official_context`` is kept for all."""

    name: str
    use_category: bool
    use_keyword: bool
    production: bool = False

    def config(self) -> dict[str, Any]:
        return {"use_category": self.use_category, "use_keyword": self.use_keyword,
                "production_assess_answerability": self.production, "metadata_gate": True, "top_k": TOP_K}

    def decide(self, request: GateRequest) -> GateDecision:
        answerability, context = r3._backend()
        chunks = _chunks(request.hits)
        if self.production:
            eligible = answerability.assess_answerability(request.query, chunks).eligible_hits
        else:
            inferred = answerability.infer_query_categories(request.query)
            allowed = set(inferred) | {"GENERAL"}
            eligible = []
            for chunk in chunks:
                category = chunk.metadata.get("category")
                if self.use_category and inferred and not (isinstance(category, str) and category.strip().upper() in allowed):
                    continue
                if self.use_keyword and not answerability._has_topic_overlap(request.query, chunk):
                    continue
                eligible.append(chunk)
        built = context.build_official_context(eligible, max_chunks=TOP_K)
        doc_of = {c.chunk_id: str(c.metadata["document_id"]) for c in chunks}
        selected = list(built.selected_chunk_ids)
        return GateDecision(selected, list(dict.fromkeys(doc_of[c] for c in selected)),
                            trace={"eligible_chunk_ids": [c.chunk_id for c in eligible]})


@dataclass
class PendingGate:
    """Phase 3 algorithm placeholder: records the planned configuration, never produces results."""

    name: str
    spec_name: str
    components: tuple[str, ...]
    planned: dict[str, Any] = field(default_factory=dict)

    def config(self) -> dict[str, Any]:
        return {"spec_name": self.spec_name, "components": list(self.components), "planned": self.planned}

    def decide(self, request: GateRequest) -> GateDecision:
        raise NotImplementedError(f"{self.name} is defined in Phase 2 but implemented in Phase 3")


def registry() -> dict[str, EvidenceGate]:
    return {
        "NOGATE": FilterGate("NOGATE", use_category=False, use_keyword=False),
        "CAT_ONLY": FilterGate("CAT_ONLY", use_category=True, use_keyword=False),
        "KW_ONLY": FilterGate("KW_ONLY", use_category=False, use_keyword=True),
        "PROD_A2": FilterGate("PROD_A2", use_category=True, use_keyword=True, production=True),
        "ACE_R": PendingGate("ACE_R", "A3-R", ("RequirementExtractor", "CoverageJudge(fast, lexical+sidecar)"),
                             {"category": "soft prior, never a hard filter", "llm": False}),
        "ACE_RC": PendingGate("ACE_RC", "A3-RC", ("ACE_R", "CrossDocumentAggregator"), {"llm": False}),
        "ACE_RCV": PendingGate("ACE_RCV", "A3-RCV", ("ACE_RC", "SelectiveVerifier"),
                               {"llm": "only for UNKNOWN / low-confidence cells", "budget": "to be fixed on Dev"}),
        "VERIFY_ALL": PendingGate("VERIFY_ALL", "Always-Verify", ("LLMClient on every question",), {"llm": "every question"}),
    }


BASELINES = ("NOGATE", "CAT_ONLY", "KW_ONLY", "PROD_A2")
PHASE1_VARIANT = {"NOGATE": "no_gate", "CAT_ONLY": "category_only", "KW_ONLY": "keyword_only", "PROD_A2": "A2"}


# ---------------------------------------------------------------- inputs


def gate_request(item: Mapping[str, Any], sidecar=None, oracle=None) -> GateRequest:
    hits = tuple({k: h[k] for k in ("chunk_id", "document_id", "score", "text", "metadata")} for h in item["hits"][:TOP_K])
    return GateRequest(item["query"], hits, sidecar, tuple(oracle) if oracle else None)


def apply_label_overlay(items: Sequence[Mapping[str, Any]], overlay: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return items scored against ``original + approved overlay``.  Unapproved rows are ignored."""
    approved = {r["query_id"]: r for r in overlay if r.get("user_review_status") == "approved"}
    out = []
    for item in items:
        new = dict(item)
        row = approved.get(item["id"])
        if row:
            add = list((row.get("proposed_overlay") or {}).get("add_relevant_document_ids", []))
            remove = set((row.get("proposed_overlay") or {}).get("remove_relevant_document_ids", []))
            new["relevant"] = [d for d in list(dict.fromkeys([*item["relevant"], *add])) if d not in remove]
        out.append(new)
    return out, {"approved_rows": len(approved), "label_set": "original+overlay" if approved else "original"}


# ---------------------------------------------------------------- metrics


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "numerator": num, "denominator": den}


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": None if p is None else round(p, 4), "recall": None if r is None else round(r, 4),
            "f1": None if f is None else round(f, 4), "tp": tp, "fp": fp, "fn": fn}


_NORM = re.compile(r"[\s\W_]+")


def _norm(text: str) -> str:
    return _NORM.sub("", text or "").casefold()


def align_requirements(gold: Sequence[Mapping[str, Any]], pred: Sequence[PredictedRequirement]) -> list[tuple[int, int]]:
    """Greedy one-to-one: same type and (overlapping query span or equal normalised canonical value)."""
    pairs, used = [], set()
    for gi, g in enumerate(gold):
        gspan = (g["query_span"]["start"], g["query_span"]["end"]) if g.get("query_span") else None
        for pi, p in enumerate(pred):
            if pi in used or p.requirement_type != g["requirement_type"]:
                continue
            overlap = gspan and p.query_span and p.query_span[0] < gspan[1] and gspan[0] < p.query_span[1]
            if overlap or _norm(p.canonical_value) == _norm(g["canonical_value"]):
                pairs.append((gi, pi))
                used.add(pi)
                break
    return pairs


def requirement_metrics(gold_by_q: Mapping[str, Sequence[Mapping[str, Any]]],
                        pred_by_q: Mapping[str, Sequence[PredictedRequirement] | None]) -> dict[str, Any]:
    scored = {q: p for q, p in pred_by_q.items() if p is not None}
    if not scored:
        return {"status": "not_applicable", "reason": "gate does not predict requirements"}
    tot, by_type, req_only = Counter(), defaultdict(Counter), Counter()
    for q, pred in scored.items():
        gold = list(gold_by_q.get(q, []))
        pairs = align_requirements(gold, pred)
        matched_g, matched_p = {g for g, _ in pairs}, {p for _, p in pairs}
        for gi, g in enumerate(gold):
            key = "tp" if gi in matched_g else "fn"
            tot[key] += 1
            by_type[g["requirement_type"]][key] += 1
            if g["required"]:
                req_only[key] += 1
        for pi, p in enumerate(pred):
            if pi not in matched_p:
                tot["fp"] += 1
                by_type[p.requirement_type]["fp"] += 1
    return {"questions": len(scored), "micro": _prf(tot["tp"], tot["fp"], tot["fn"]),
            "required_recall": _prf(req_only["tp"], 0, req_only["fn"])["recall"],
            "by_type": {t: _prf(c["tp"], c["fp"], c["fn"]) for t, c in sorted(by_type.items())}}


def classification_report(pairs: Sequence[tuple[str, str]], labels: Sequence[str] = COVERAGE_STATUS) -> dict[str, Any]:
    per = {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in pairs)
        fp = sum(g != lab and p == lab for g, p in pairs)
        fn = sum(g == lab and p != lab for g, p in pairs)
        per[lab] = _prf(tp, fp, fn)
    f1s = [per[lab]["f1"] for lab in labels if per[lab]["tp"] + per[lab]["fn"] > 0]
    return {"n": len(pairs), "macro_f1": round(sum(x or 0 for x in f1s) / len(f1s), 4) if f1s else None,
            "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 4) if pairs else None,
            "per_status": per, "confusion": {f"{g}->{p}": n for (g, p), n in sorted(Counter(pairs).items())}}


def coverage_metrics(gold_cells: Sequence[Mapping[str, Any]], gold_reqs: Mapping[str, Sequence[Mapping[str, Any]]],
                     decisions: Mapping[str, GateDecision], *, oracle: bool) -> dict[str, Any]:
    if not any(d.coverage is not None for d in decisions.values()):
        return {"status": "not_applicable", "reason": "gate does not predict coverage"}
    pairs = []
    for q, d in decisions.items():
        if d.coverage is None:
            continue
        gold_q = [c for c in gold_cells if c["query_id"] == q]
        if not gold_q:
            continue
        if oracle:
            ref_of = {g["requirement_id"]: g["requirement_id"] for g in gold_reqs[q]}
        else:
            gold = list(gold_reqs[q])
            ref_of = {gold[gi]["requirement_id"]: d.requirements[pi].ref for gi, pi in align_requirements(gold, d.requirements or [])}
        pred = {(c.requirement_ref, c.chunk_id): c.status for c in d.coverage}
        for c in gold_q:  # unaligned gold requirement -> predicted "UNALIGNED" (always wrong)
            ref = ref_of.get(c["requirement_id"])
            pairs.append((c["coverage_status"], pred.get((ref, c["chunk_id"]), "UNALIGNED") if ref else "UNALIGNED"))
    return {"mode": "oracle_requirements (diagnostic)" if oracle else "end_to_end", **classification_report(pairs)}


def set_metrics(gold_sets: Sequence[Mapping[str, Any]], decisions: Mapping[str, GateDecision]) -> dict[str, Any]:
    rows = [(s, decisions[s["query_id"]]) for s in gold_sets if s["query_id"] in decisions]
    multi = [(s, d) for s, d in rows if s["cross_document"].get("needed")]
    return {
        "all_required_coverage_accuracy": _rate(sum(s["all_required_supported"] == d.is_sufficient for s, d in rows), len(rows)),
        "multi_document_sufficiency_accuracy": _rate(sum(s["all_required_supported"] == d.is_sufficient for s, d in multi), len(multi)),
        "insufficient_set_rejection": _rate(sum(not d.is_sufficient for s, d in rows if not s["all_required_supported"]),
                                            sum(not s["all_required_supported"] for s, _ in rows)),
        "sufficient_set_acceptance": _rate(sum(d.is_sufficient for s, d in rows if s["all_required_supported"]),
                                           sum(s["all_required_supported"] for s, _ in rows)),
        "note": "set sufficiency proxy for gates without coverage output = 'any evidence selected'",
    }


MISMATCH_TYPES = ("target_change", "condition_change", "negation_change")


def counterfactual_metrics(rows: Sequence[Mapping[str, Any]], predicted: Mapping[str, bool]) -> dict[str, Any]:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["variant_type"]].append(r["expected_sufficient"] == predicted[r["cf_id"]])
    mism = [r for r in rows if r["variant_type"] in MISMATCH_TYPES and not r["expected_sufficient"]]
    orig = [r for r in rows if r["variant_type"] == "original" and r["expected_sufficient"]]
    return {"accuracy": _rate(sum(r["expected_sufficient"] == predicted[r["cf_id"]] for r in rows), len(rows)),
            "accuracy_by_type": {t: _rate(sum(v), len(v)) for t, v in sorted(by_type.items())},
            "condition_mismatch_rejection_rate": _rate(sum(not predicted[r["cf_id"]] for r in mism), len(mism)),
            "info_removal_rejection_rate": _rate(sum(not predicted[r["cf_id"]] for r in rows if r["variant_type"] == "info_removal" and not r["expected_sufficient"]),
                                                 sum(r["variant_type"] == "info_removal" and not r["expected_sufficient"] for r in rows)),
            "original_acceptance_rate": _rate(sum(predicted[r["cf_id"]] for r in orig), len(orig)),
            "scope": "synthetic single-chunk evidence; not comparable to retrieval-based metrics"}


def _pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 3)


def cost_metrics(decisions: Mapping[str, GateDecision], latency_ms: Mapping[str, float]) -> dict[str, Any]:
    lat = list(latency_ms.values())
    return {"verification_call_ratio": _rate(sum(d.llm_calls > 0 for d in decisions.values()), len(decisions)),
            "llm_calls_total": sum(d.llm_calls for d in decisions.values()),
            "latency_ms": {"mean": round(sum(lat) / len(lat), 3) if lat else None, "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95),
                           "scope": "gate decision only (cached retrieval; excludes embedding, Chroma and generation)"}}


def risk_coverage(items: Sequence[Mapping[str, Any]], decisions: Mapping[str, GateDecision]) -> dict[str, Any]:
    """Coverage = answered / all questions; risk = wrong answers / answered.

    Answered = gate declares the evidence sufficient.  Wrong = answered an unanswerable question,
    or answered without any GT-relevant document selected.
    """
    rows = []
    for item in items:
        d = decisions[item["id"]]
        wrong = (not item["relevant"]) or not (set(d.selected_document_ids) & set(item["relevant"]))
        rows.append((d.confidence, d.is_sufficient, wrong))
    n = len(rows)
    answered = [r for r in rows if r[1]]
    point = {"coverage": round(len(answered) / n, 4) if n else None,
             "risk": round(sum(r[2] for r in answered) / len(answered), 4) if answered else None}
    if any(r[0] is None for r in answered) or not answered:
        return {"operating_point": point, "curve": None, "aurc": None, "note": "no confidence score: single operating point"}
    curve, ordered = [], sorted(answered, key=lambda r: -r[0])
    for k in range(1, len(ordered) + 1):
        top = ordered[:k]
        curve.append({"threshold": ordered[k - 1][0], "coverage": round(k / n, 4), "risk": round(sum(r[2] for r in top) / k, 4)})
    aurc = round(sum(c["risk"] for c in curve) / n, 4)
    return {"operating_point": point, "curve": curve, "aurc": aurc}


def check_success(metrics: Mapping[str, Any]) -> dict[str, Any]:
    def ok(rule, value):
        op, target = rule
        return None if value is None else {">": value > target, ">=": value >= target, "<=": value <= target}[op]
    return {"minimum": {k: ok(v, metrics.get(k)) for k, v in SUCCESS_MINIMUM.items()},
            "stretch": {k: ok(v, metrics.get(k)) for k, v in SUCCESS_STRETCH.items()},
            "note": "targets are development goals, not measured performance"}


def transitions_vs(items, base: Mapping[str, GateDecision], other: Mapping[str, GateDecision]) -> dict[str, Any]:
    rank = {"clean": 2, "accepted_with_unlabeled": 2, "correct_rejection": 2,
            "false_rejection": 0, "retrieval_failure": 0, "false_acceptance": 0}
    trans, change = Counter(), Counter()
    for i in items:
        top = [h["document_id"] for h in i["hits"][:TOP_K]]
        a = outcome(set(i["relevant"]), top, base[i["id"]].selected_document_ids)
        b = outcome(set(i["relevant"]), top, other[i["id"]].selected_document_ids)
        if a != b:
            trans[f"{a}->{b}"] += 1
        d = rank[b] - rank[a]
        change["improved" if d > 0 else "regressed" if d < 0 else "same"] += 1
    return {**dict(change), "transitions": dict(trans)}


def breakdown_by_failure(items, decisions, failure_cases: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        case = failure_cases.get(i["id"])
        if not case:
            continue
        top = [h["document_id"] for h in i["hits"][:TOP_K]]
        o = outcome(set(i["relevant"]), top, decisions[i["id"]].selected_document_ids)
        out[f"group:{case['group']}"][o] += 1
        out[f"primary:{case['primary_reason']}"][o] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


# ---------------------------------------------------------------- manifest


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def file_sha(path: Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.exists() else None


def build_manifest(*, cache: Path, gt: Path, labels: Path | None, gates: Mapping[str, EvidenceGate], label_set: Mapping[str, Any],
                   started: str, timings: Mapping[str, float]) -> dict[str, Any]:
    label_files = sorted(labels.glob("*.jsonl")) if labels and labels.exists() else []
    return {
        "schema_version": PHASE2_SCHEMA, "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"),
                "dirty": (_git("status", "--porcelain") or "").splitlines()},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "inputs": {"cache": {"path": str(cache), "sha256": file_sha(cache)},
                   "gt": {"path": str(gt), "sha256": file_sha(gt), "split": "dev"},
                   "labels": {p.name: file_sha(p) for p in label_files}, "label_set": dict(label_set)},
        "conditions": {"top_k": TOP_K, "retrieval": "cached BGE-M3 dense Top-5 (no live Chroma)", "guardrails": "excluded (evidence-gate only)"},
        "gates": {name: {"class": type(g).__name__, "config": g.config()} for name, g in gates.items()},
        "timings_s": dict(timings),
        "policy": {"tuning_split": "dev only", "test_split": "not opened in Phase 2; previously referenced during earlier development",
                   "gt_review": "238 GT reviewed by project owner; Phase 1 annotations and Phase 2 extension labels are unreviewed drafts"},
    }


# ---------------------------------------------------------------- runner


def run_gate(gate: EvidenceGate, requests: Mapping[str, GateRequest]) -> tuple[dict[str, GateDecision] | None, dict[str, float], str]:
    decisions, latency = {}, {}
    for qid, req in requests.items():
        t0 = perf_counter()
        try:
            decisions[qid] = gate.decide(req)
        except NotImplementedError:
            return None, {}, "not_implemented"
        latency[qid] = (perf_counter() - t0) * 1000
    return decisions, latency, "ok"


def counterfactual_requests(rows: Sequence[Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]]) -> dict[str, GateRequest]:
    base = {h["chunk_id"]: h for item in cache.values() for h in item["hits"]}
    out = {}
    for r in rows:
        b = base[r["base_chunk_id"]]
        hit = {"chunk_id": f"{r['base_chunk_id']}#cf:{r['variant_type']}", "document_id": b["document_id"], "score": b["score"],
               "text": r["text"], "metadata": {**b["metadata"], "content_sha256": r["text_sha256"], "synthetic": True}}
        out[r["cf_id"]] = GateRequest(r["query"], (hit,))
    return out


def run(cache_path: Path, gt_path: Path, out: Path, *, labels: Path | None, phase1: Path | None,
        gate_names: Sequence[str], allow_test: bool = False) -> dict[str, Any]:
    if "test" in gt_path.name.lower() and not allow_test:
        raise SystemExit("refusing to evaluate on a Test split in Phase 2 (Dev only)")
    started, timings = datetime.now(timezone.utc).isoformat(), {}
    items = r3.load_cache(cache_path)
    cache = {i["id"]: i for i in items}
    gt_ids = {r["id"] for r in read_jsonl(gt_path)}
    if set(cache) - gt_ids:
        raise SystemExit("cache contains ids that are not in the given GT split")
    lab = (lambda name: read_jsonl(labels / name) if labels and (labels / name).exists() else [])
    overlay = lab("gt_label_overlay_dev.jsonl") or []
    review = {r["query_id"]: r for r in lab("label_error_review_dev.jsonl")}
    overlay_rows = [{**review.get(r["query_id"], {}), **r} for r in overlay]
    items, label_set = apply_label_overlay(items, overlay_rows)
    reqs = defaultdict(list)
    for r in lab("requirements_dev.jsonl"):
        reqs[r["query_id"]].append(r)
    cells, sets, cf_rows = lab("coverage_cells_dev.jsonl"), lab("coverage_sets_dev.jsonl"), lab("counterfactual_dev.jsonl")
    sidecar = {r["chunk_id"]: r for r in lab("chunk_scope_sidecar_dev.jsonl")} or None
    failure_cases = {r["id"]: r for r in read_jsonl(phase1 / "failure-cases.jsonl")} if phase1 else {}
    requests = {i["id"]: gate_request(i, sidecar) for i in items}
    cf_requests = counterfactual_requests(cf_rows, cache) if cf_rows else {}
    gates = {n: g for n, g in registry().items() if n in gate_names}
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"questions": len(items), "label_set": label_set, "gates": {}}
    all_decisions = {}
    r3._backend()  # warm-up: keep one-time imports out of per-question latency
    if requests:
        FilterGate("warmup", use_category=True, use_keyword=True, production=True).decide(next(iter(requests.values())))
    for name, gate in gates.items():
        t0 = perf_counter()
        decisions, latency, status = run_gate(gate, requests)
        timings[name] = round(perf_counter() - t0, 3)
        if decisions is None:
            summary["gates"][name] = {"status": status, "metrics": None}
            continue
        all_decisions[name] = decisions
        selected = {q: d.selected_document_ids for q, d in decisions.items()}
        m = variant_metrics(items, selected)
        result = {"status": status, "selection": m, "selection_r3": r3.selection_metrics(items, selected),
                  "requirements": requirement_metrics(reqs, {q: d.requirements for q, d in decisions.items()}),
                  "coverage": coverage_metrics(cells, reqs, decisions, oracle=False),
                  "set_sufficiency": set_metrics(sets, decisions) if sets else None,
                  "cost": cost_metrics(decisions, latency), "risk_coverage": risk_coverage(items, decisions),
                  "success_criteria": check_success(m)}
        if cf_requests:
            cf_dec, _, _ = run_gate(gate, cf_requests)
            result["counterfactual"] = counterfactual_metrics(cf_rows, {k: d.is_sufficient for k, d in cf_dec.items()})
        if failure_cases:
            result["by_failure_type"] = breakdown_by_failure(items, decisions, failure_cases)
        summary["gates"][name] = result
        with (out / f"decisions-{name}.jsonl").open("w", encoding="utf-8") as fh:
            for i in items:
                d = decisions[i["id"]]
                top = [h["document_id"] for h in i["hits"][:TOP_K]]
                fh.write(json.dumps({"id": i["id"], "relevant": i["relevant"], **{k: v for k, v in asdict(d).items() if k not in ("requirements", "coverage")},
                                     "outcome": outcome(set(i["relevant"]), top, d.selected_document_ids),
                                     "latency_ms": round(latency[i["id"]], 3)}, ensure_ascii=False) + "\n")
    if "PROD_A2" in all_decisions:
        for name, dec in all_decisions.items():
            summary["gates"][name]["vs_PROD_A2"] = transitions_vs(items, all_decisions["PROD_A2"], dec)
        summary["a2_reproduction"] = reproduce_a2(items, all_decisions["PROD_A2"], phase1)
    if phase1 and (phase1 / "filter-ablation.json").exists():
        summary["baseline_lock"] = baseline_lock(summary, json.loads((phase1 / "filter-ablation.json").read_text(encoding="utf-8")))
    manifest = build_manifest(cache=cache_path, gt=gt_path, labels=labels, gates=gates, label_set=label_set, started=started, timings=timings)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def reproduce_a2(items, decisions: Mapping[str, GateDecision], phase1: Path | None) -> dict[str, Any]:
    result: dict[str, Any] = {"questions": len(items)}
    if phase1 and (phase1 / "a2-trace.jsonl").exists():
        trace = {r["id"]: r for r in read_jsonl(phase1 / "a2-trace.jsonl")}
        mism = [i["id"] for i in items if decisions[i["id"]].selected_chunk_ids != trace[i["id"]]["selected_chunk_ids"]]
        result["vs_phase1_trace"] = {"matched": len(items) - len(mism), "mismatched_ids": mism}
    m = variant_metrics(items, {q: d.selected_document_ids for q, d in decisions.items()})
    o = m["outcomes"]
    adopted = o["clean"] + o["accepted_with_unlabeled"]
    result["counts"] = {"adoption": [adopted, m["denominators"]["answerable"]],
                        "frr": [o["false_rejection"], m["denominators"]["retrieved"]],
                        "far": [o["false_acceptance"], m["denominators"]["unanswerable"]]}
    result["matches_reference"] = {k: tuple(v) == A2_REFERENCE[k] for k, v in result["counts"].items()}
    return result


def baseline_lock(summary: Mapping[str, Any], phase1_ablation: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("relevant_evidence_adoption", "false_rejection_rate", "false_acceptance_rate", "precision_label_micro", "recall_label_macro")
    out = {}
    for name, variant in PHASE1_VARIANT.items():
        got = (summary["gates"].get(name) or {}).get("selection")
        ref = phase1_ablation["variants"].get(variant)
        if got and ref:
            out[name] = {k: {"phase1": ref[k], "phase2": got[k], "equal": ref[k] == got[k]} for k in keys}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["run"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--labels", type=Path)
    p.add_argument("--phase1", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gates", default=",".join(registry()))
    p.add_argument("--allow-test", action="store_true", help="only after algorithm and parameters are frozen")
    a = p.parse_args(argv)
    s = run(a.cache, a.gt, a.out, labels=a.labels, phase1=a.phase1, gate_names=a.gates.split(","), allow_test=a.allow_test)
    brief = {n: (g["status"], g["selection"]["relevant_evidence_adoption"] if g.get("selection") else None,
                 g["selection"]["false_rejection_rate"] if g.get("selection") else None,
                 g["selection"]["false_acceptance_rate"] if g.get("selection") else None) for n, g in s["gates"].items()}
    print(json.dumps({"gates(status, adoption, frr, far)": brief, "a2_reproduction": s.get("a2_reproduction"),
                      "baseline_lock_equal": {n: all(v["equal"] for v in x.values()) for n, x in s.get("baseline_lock", {}).items()}},
                     ensure_ascii=False, indent=1))
    rep = s.get("a2_reproduction") or {}
    ok = all(rep.get("matches_reference", {}).values()) and not (rep.get("vs_phase1_trace") or {}).get("mismatched_ids")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
