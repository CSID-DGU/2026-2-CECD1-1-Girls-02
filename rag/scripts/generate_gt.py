"""Generate pending GT candidates from the FAQ export.

    .venv-rag/bin/python -m rag.scripts.generate_gt \
      --source data/faq.json \
      --curated data/evaluation/gt_curated.jsonl \
      --output data/evaluation/gt_cases.jsonl

The default mode is deterministic and makes no network call. `--llm` adds
Local LLM paraphrases through Ollama; those stay `pending` like every record.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Callable
import urllib.request

from rag.app.evaluation.gt_dataset import (
    apply_policy_overlap, build_curated_cases, build_llm_cases, build_rule_cases, dedupe_cases,
    load_faq_source, load_policy_overlap, read_jsonl, summarize_cases, validate_cases, write_jsonl,
)

ROOT = Path(__file__).resolve().parents[2]
PROTECTED_NAMES = {"gt_reviewed.jsonl", "faq.json"}


def ollama_generator(base_url: str, model: str, timeout: float) -> Callable[[str], str]:
    def generate(prompt: str) -> str:
        payload = {"model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0}}
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/generate", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return str(json.loads(response.read().decode("utf-8")).get("response", ""))

    return generate


def _ollama_settings(args: argparse.Namespace) -> tuple[str, str]:
    values: dict[str, str] = {}
    try:
        from dotenv import dotenv_values

        values = {key: value for key, value in dotenv_values(ROOT / ".env").items() if value is not None}
    except ImportError:
        pass
    values.update(os.environ)
    base_url = args.ollama_base_url or values.get("OLLAMA_BASE_URL")
    model = args.ollama_model or values.get("OLLAMA_MODEL")
    if not base_url or not model:
        raise SystemExit("--llm requires OLLAMA_BASE_URL and OLLAMA_MODEL (env, .env, or flags)")
    return base_url, model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FAQ 기반 GT 후보(JSONL)를 생성한다. 모든 레코드는 pending이다.")
    parser.add_argument("--source", type=Path, default=Path("data/faq.json"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/gt_cases.jsonl"))
    parser.add_argument("--curated", type=Path, help="사람이 작성한 후보 JSONL (불만·이관·정답 없음·간접 표현 등)")
    parser.add_argument("--policy-overlap", type=Path,
                        help="사람이 정책 본문을 대조해 작성한 FAQ↔정책 문서 결정(JSON): 평가 보류 또는 정답 추가")
    parser.add_argument("--extra-document-ids", type=Path,
                        help="Chroma에서 확인한 FAQ 외 공식 문서 ID 목록(줄 단위). 정책 문서 ID 검증에 사용")
    parser.add_argument("--rule-sample-size", type=int, default=8, help="규칙 증강에 사용할 활성 FAQ 수 (카테고리 균등)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm", action="store_true", help="Ollama로 추가 질문을 생성한다 (기본 비활성)")
    parser.add_argument("--llm-sample-size", type=int, default=8)
    parser.add_argument("--llm-per-faq", type=int, default=2)
    parser.add_argument("--ollama-base-url")
    parser.add_argument("--ollama-model")
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    if args.output.name in PROTECTED_NAMES or args.output.resolve() == args.source.resolve():
        parser.error(f"{args.output} 에는 쓸 수 없다: 원본 또는 검토 완료 GT는 생성기가 덮어쓰지 않는다")
    if args.rule_sample_size < 0 or args.llm_sample_size < 0 or not 1 <= args.llm_per_faq <= 5:
        parser.error("sample size must be >= 0 and --llm-per-faq between 1 and 5")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    documents = load_faq_source(args.source)
    active = sum(doc.active for doc in documents)
    print(f"source: {len(documents)} FAQ ({active} active, {len(documents) - active} inactive)")

    cases = []
    if args.curated:
        curated_rows, curated_issues = read_jsonl(args.curated)
        if curated_issues:
            for issue in curated_issues:
                print(f"curated error: {issue.message}", file=sys.stderr)
            return 1
        cases.extend(build_curated_cases((row for _, row in curated_rows), documents))
    cases.extend(build_rule_cases(documents, sample_size=args.rule_sample_size, seed=args.seed))
    if args.llm:
        base_url, model = _ollama_settings(args)
        llm_cases, rejected = build_llm_cases(
            documents, ollama_generator(base_url, model, args.llm_timeout),
            sample_size=args.llm_sample_size, seed=args.seed, per_faq=args.llm_per_faq,
        )
        cases.extend(llm_cases)
        print(f"llm: kept={len(llm_cases)} rejected={dict(rejected)} model={model}")

    if args.policy_overlap:
        cases = apply_policy_overlap(cases, load_policy_overlap(args.policy_overlap))
    extra_ids: list[str] = []
    if args.extra_document_ids:
        extra_ids = [line.strip() for line in args.extra_document_ids.read_text(encoding="utf-8").splitlines() if line.strip()]

    kept, dropped = dedupe_cases(cases)
    write_jsonl(args.output, kept)
    print(f"written: {args.output} ({len(kept)} cases, {len(dropped)} duplicates removed)")
    for case in dropped:
        print(f"  duplicate removed: [{case['generation_method']}/{case['augmentation_type']}] {case['query']}")
    print(json.dumps(summarize_cases(kept, documents), ensure_ascii=False, indent=2))

    report = validate_cases(list(enumerate(kept, start=1)), documents, extra_document_ids=extra_ids)
    print(f"validation: {len(report.errors)} errors, {len(report.warnings)} warnings")
    for issue in report.issues:
        print(f"  {issue.severity} {issue.code} [{issue.case_id}] {issue.message}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
