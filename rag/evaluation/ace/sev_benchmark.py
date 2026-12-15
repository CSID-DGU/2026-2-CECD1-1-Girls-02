"""Phase 3-C-pre — SEV (Local LLM evidence verification) connection check and baseline benchmark.

Subcommands (outputs go to a Git-ignored run folder; the LLM address comes from the environment or
an env file, never from code)::

    python -m rag.evaluation.ace.sev_benchmark probe    --env .env --out RUN
    python -m rag.evaluation.ace.sev_benchmark run      --env .env --out RUN --subset dev --prompt sev-v1 \
        --cache-data CACHE [--limit N]
    python -m rag.evaluation.ace.sev_benchmark run      --env .env --out RUN --subset cf  --prompt sev-v1 \
        --labels LABELS [--types condition_change,target_change]
    python -m rag.evaluation.ace.sev_benchmark evaluate --out RUN --cache-data CACHE --labels LABELS [--phase3b RUN_3B]

* Requests are sequential (concurrency 1).  ``run`` stops after ``--max-consecutive-failures``
  transport failures (default 3) so a down or busy shared server is not hammered.
* Every call is stored in the SEV cache (``--sev-cache``, default
  ``data/evaluation/ace-gate/sev_cache/sev-cache.jsonl``) and reused only on an identical key.
* Dev only: GT / cache paths containing "test" or "blind" are refused.
* Only official KB chunks and de-identified evaluation questions are sent; queries pass ``redact_pii``.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEV_CACHE = ROOT / "data/evaluation/ace-gate/sev_cache/sev-cache.jsonl"
TOP_K = 5


def _backend():
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.ai import context as ctx
    from app.ai.evidence_gate import sev

    return sev, ctx


def _refuse_holdout(*paths: Path | None) -> None:
    for p in paths:
        if p is not None and any(w in p.name.lower() for w in ("test", "blind")):
            raise SystemExit(f"refusing {p.name}: Phase 3-C-pre is Dev only")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _host(url: str) -> dict[str, Any]:
    u = urlparse(url)
    return {"scheme": u.scheme, "host_sha256": hashlib.sha256((u.hostname or "").encode()).hexdigest()[:16], "port": u.port}


def _config(env_file: Path | None):
    sev, _ = _backend()
    from app.ai.evidence_gate.sev.config import read_env_file

    values = read_env_file(env_file) if env_file else None
    return sev.SevConfig.from_env(values)


# ---------------------------------------------------------------- probe


def probe(env_file: Path | None, out: Path) -> dict[str, Any]:
    import httpx

    sev, _ = _backend()
    cfg = _config(env_file)
    rep: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "endpoint": _host(cfg.base_url),
                           "model": cfg.model, "checks": {}}
    for path in ("/api/version", "/api/tags"):
        t0 = time.perf_counter()
        try:
            r = httpx.get(cfg.base_url + path, timeout=10)
            body = r.text[:2000]
            ctype = r.headers.get("content-type", "")
            rep["checks"][path] = {"http": r.status_code, "content_type": ctype, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                   "is_ollama_json": ctype.startswith("application/json") and ("models" in body or "version" in body),
                                   "body_head": body[:300]}
        except Exception as exc:  # noqa: BLE001
            rep["checks"][path] = {"error": sev.client.classify(exc).kind, "exception": type(exc).__name__,
                                   "ms": round((time.perf_counter() - t0) * 1000, 1)}
    adapter = sev.OllamaSevAdapter(cfg)
    rep["model_info"] = adapter.model_info()
    reachable = rep["checks"]["/api/tags"].get("is_ollama_json")
    if reachable and rep["model_info"].get("available"):
        tries = []
        for _ in range(3):
            try:
                call = adapter.generate('JSON 하나만 출력: {"ok": true, "decision": "UNCERTAIN"}')
                try:
                    parsed = json.loads(call.text)
                    js = isinstance(parsed, dict)
                except ValueError:
                    js = False
                tries.append({"latency_ms": call.latency_ms, "json_object": js, "prompt_tokens": call.prompt_tokens,
                              "completion_tokens": call.completion_tokens, "text_head": call.text[:200]})
            except sev.LlmFailure as exc:
                tries.append({"error": exc.kind})
        rep["minimal_inference"] = tries
    else:
        rep["minimal_inference"] = "skipped: Ollama API or model not confirmed"
    # failure handling against a closed local port (no remote load)
    bad = sev.OllamaSevAdapter(sev.SevConfig("http://127.0.0.1:9", cfg.model, timeout_seconds=2))
    try:
        bad.generate("x")
        rep["failure_handling"] = "unexpected success"
    except sev.LlmFailure as exc:
        rep["failure_handling"] = {"closed_port": exc.kind}
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


# ---------------------------------------------------------------- requests


def dev_requests(cache_data: Path) -> tuple[list[Any], dict[str, dict[str, str]]]:
    """One request per Dev question: the Top-5 hits that pass the unchanged official-evidence policy."""
    sev, ctx = _backend()
    reqs, doc_of = [], {}
    for item in _read_jsonl(cache_data):
        hits = item["hits"][:TOP_K]
        chunks = [ctx.RetrievedChunk(h["chunk_id"], h["text"], float(h.get("score") or 0.0), h.get("metadata") or {}) for h in hits]
        kept = set(ctx.build_official_context(chunks).selected_chunk_ids)
        ev = tuple(sev.EvidenceCandidate(h["chunk_id"], h["text"], h["document_id"]) for h in hits if h["chunk_id"] in kept)
        reqs.append(sev.SevRequest(item["id"], item["query"], ev))
        doc_of[item["id"]] = {h["chunk_id"]: h["document_id"] for h in hits}
    return reqs, doc_of


def cf_requests(labels: Path, types: Sequence[str] | None) -> tuple[list[Any], dict[str, dict[str, str]]]:
    sev, _ = _backend()
    reqs, doc_of = [], {}
    for r in _read_jsonl(labels / "counterfactual_dev.jsonl"):
        if types and r["variant_type"] not in types:
            continue
        eid = f"{r['base_chunk_id']}#cf:{r['variant_type']}"
        reqs.append(sev.SevRequest(r["cf_id"], r["query"], (sev.EvidenceCandidate(eid, r["text"], r["base_document_id"]),)))
        doc_of[r["cf_id"]] = {eid: r["base_document_id"]}
    return reqs, doc_of


def run(env_file: Path | None, out: Path, subset: str, prompt_version: str, *, cache_data: Path | None, labels: Path | None,
        types: Sequence[str] | None, limit: int | None, sev_cache: Path, max_consecutive_failures: int, client=None,
        ids: Sequence[str] | None = None, timed: bool = False, tag: str = "", requests=None) -> dict[str, Any]:
    sev, _ = _backend()
    if requests is not None:
        reqs = list(requests)
    else:
        reqs, _ = dev_requests(cache_data) if subset == "dev" else cf_requests(labels, types)
    if ids:
        order = {q: k for k, q in enumerate(ids)}
        reqs = sorted((r for r in reqs if r.query_id in order), key=lambda r: order[r.query_id])
    reqs = reqs[:limit] if limit else reqs
    if client is None:
        cfg = _config(env_file)
        from app.ai.evidence_gate.sev.prompt import STRUCTURED_VERSIONS
        client = sev.OllamaSevAdapter(cfg, timed=timed, structured=prompt_version in STRUCTURED_VERSIONS)
        info = client.model_info()
        if not info.get("available"):
            raise SystemExit(f"model not confirmed on the server: {info}")
        max_attempts = cfg.max_attempts
    else:
        info, max_attempts = {"model": client.model, "available": None, "note": "injected client"}, 1
    verifier = sev.SelectiveEvidenceVerifier(client, prompt_version=prompt_version, max_attempts=max_attempts)
    cache = sev.SevCache(sev_cache)
    options = client.options()
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"results-{subset}-{prompt_version}{tag}.jsonl"
    done_ids = {r["query_id"] for r in _read_jsonl(res_path)} if res_path.exists() else set()
    streak, stats = 0, {"cached": 0, "called": 0, "transport_errors": 0, "skipped_done": 0}
    stopped = None
    with res_path.open("a", encoding="utf-8") as f:
        for req in reqs:
            if req.query_id in done_ids:
                stats["skipped_done"] += 1
                continue
            built = verifier.build(req)
            key = sev.cache_key(model=client.model, model_digest=info.get("digest"), built=built, options=options)
            hit = cache.get(key)
            if hit:
                result, stats["cached"] = hit["result"], stats["cached"] + 1
            else:
                r = verifier.verify(req, built)
                cache.put(key, request=req, built=built, model=client.model, model_info=info, options=options, result=r,
                          run_tag=f"{out.name}:{subset}:{prompt_version}")
                result = json.loads(json.dumps(r.to_dict(), default=str))
                stats["called"] += 1
                if r.status is sev.SevStatus.TRANSPORT_ERROR:
                    stats["transport_errors"] += 1
                    streak += 1
                    if streak >= max_consecutive_failures:
                        stopped = f"stopped after {streak} consecutive transport failures ({r.error})"
                        break
                    continue  # failures are not written as results; a rerun retries them
                streak = 0
            f.write(json.dumps({"query_id": req.query_id, "cache_key": key, "result": result}, ensure_ascii=False) + "\n")
            f.flush()
    rep = {"subset": subset, "prompt_version": prompt_version, "requests": len(reqs), **stats, "stopped": stopped,
           "model_info": info, "options": options, "concurrency": 1}
    (out / f"run-{subset}-{prompt_version}{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


# ---------------------------------------------------------------- evaluation


def _mv_subsets(phase3b: Path | None) -> dict[str, set[str]]:
    if not phase3b or not (phase3b / "failure-analysis.jsonl").exists():
        return {}
    rows = [r for r in _read_jsonl(phase3b / "failure-analysis.jsonl") if r["matcher"] == "bge-m3-multivector"]
    return {"mv_false_acceptance (cv seed0)": {r["id"] for r in rows if r["cv_seed0"]["outcome"] == "false_acceptance"},
            "mv_false_rejection (cv seed0)": {r["id"] for r in rows if r["cv_seed0"]["outcome"] == "false_rejection"},
            "mv_clean (cv seed0)": {r["id"] for r in rows if r["cv_seed0"]["outcome"] == "clean"}}


def evaluate(out: Path, cache_data: Path | None, labels: Path | None, phase3b: Path | None) -> dict[str, Any]:
    from rag.evaluation.ace import sev_metrics as sm

    report: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "scope": "evidence-judgement only; answer generation accuracy is not measured"}
    for path in sorted(out.glob("results-*.jsonl")):
        _, subset, version = path.stem.split("-", 2)
        res = {r["query_id"]: r["result"] for r in _read_jsonl(path)}
        if subset == "dev" and cache_data:
            items = [i for i in _read_jsonl(cache_data) if i["id"] in res]
            _, doc_of = dev_requests(cache_data)
            report[f"dev/{version}"] = {"questions_with_result": len(items), "complete": len(items) == 143,
                                        **sm.dev_metrics(items, res, doc_of, _mv_subsets(phase3b))}
        elif subset == "cf" and labels:
            from rag.evaluation.ace.scope_condition_eval import CHANGE_KIND, PROVISIONAL_GROUP

            rows = _read_jsonl(labels / "counterfactual_dev.jsonl")
            report[f"cf/{version}"] = sm.counterfactual_metrics(rows, res, {"group": PROVISIONAL_GROUP, "kind": CHANGE_KIND})
    (out / "metrics-sev.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "run", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        if name in ("probe", "run"):
            s.add_argument("--env", type=Path, default=ROOT / ".env")
        if name in ("run", "evaluate"):
            s.add_argument("--cache-data", type=Path)
            s.add_argument("--labels", type=Path)
    r = sub.choices["run"]
    r.add_argument("--subset", choices=("dev", "cf"), required=True)
    r.add_argument("--prompt", default="sev-v1")
    r.add_argument("--types")
    r.add_argument("--limit", type=int)
    r.add_argument("--sev-cache", type=Path, default=DEFAULT_SEV_CACHE)
    r.add_argument("--max-consecutive-failures", type=int, default=3)
    sub.choices["evaluate"].add_argument("--phase3b", type=Path)
    a = p.parse_args(argv)
    _refuse_holdout(getattr(a, "cache_data", None), getattr(a, "labels", None))
    if a.cmd == "probe":
        rep = probe(a.env, a.out)
    elif a.cmd == "run":
        if a.subset == "dev" and not a.cache_data or a.subset == "cf" and not a.labels:
            raise SystemExit("--cache-data (dev) or --labels (cf) is required")
        rep = run(a.env, a.out, a.subset, a.prompt, cache_data=a.cache_data, labels=a.labels,
                  types=a.types.split(",") if a.types else None, limit=a.limit, sev_cache=a.sev_cache,
                  max_consecutive_failures=a.max_consecutive_failures)
    else:
        rep = evaluate(a.out, a.cache_data, a.labels, a.phase3b)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
