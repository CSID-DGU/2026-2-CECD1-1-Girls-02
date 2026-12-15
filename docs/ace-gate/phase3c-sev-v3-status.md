# ACE-Gate Phase 3-C Final — sev-v3 작업 상태 및 재개 방법

> 기준 시각: 2026-12-15 01:30 KST
> 이 문서는 Git 추적 대상이므로 질문 원문, KB 원문, 모델 응답 원문은 싣지 않는다. 원자료는 Git 제외 경로에 있다.
> 최종 보고서 `phase3c-sev-v3-final.md`는 실험이 끝난 뒤 작성한다.

## 1. 현재 상태

| 항목 | 상태 |
|---|---|
| sev-v3 구현 (프롬프트, JSON Schema 구조화 출력, 검증기 필드, 어댑터 schema 경로) | 완료 |
| 평가 코드 (Pilot 선정, CF/xdoc 핵심 89건, v2/v3 비교, 호출 건수 일치 무작위 비교군, 그룹 bootstrap, 누출 점검) | 완료 |
| 단위 테스트 | backend 429 passed, rag 199 passed. 실패 3건은 모두 이전부터 실패하던 테스트 |
| 구조화 출력 실서버 검증 | 완료. enum, maxItems, maxLength가 강제됨 |
| sev-v3 실제 호출 | 시험 2건만 실행 (gt-5466d536ec, gt-d4e8c6f391) |
| Pilot 28건 | **미실행**. GPU 서버가 01:00에 일정대로 종료됨 |
| Dev 143, CF/xdoc 89건 재평가, 최종 보고서 | 미실행 |

**시험 2건 결과** [측정]
- 두 건 모두 이전 sev-v2 오류 사례다.
- 둘 다 SUFFICIENT + NEGATIVE_ANSWER로 판정됐고 인용 검증도 통과했다.
- 출력 토큰은 71~83개(sev-v2 평균 127)였다.
- 이 두 호출은 검증기를 직접 호출했기 때문에 캐시에 저장되지 않았다.
- 2건뿐이므로 성능 근거로 쓰지 않는다.

**재평가 코드 회귀 확인** [측정]
- 바꾼 평가 코드로 기존 sev-v2를 다시 평가했다. 27개 정책의 수치가 모두 이전과 정확히 일치한다.

## 2. 보존된 결과 (수정 금지)

| 경로 | 내용 |
|---|---|
| `data/evaluation/runs/20261214T190000Z-ace-phase3c-sev/` | sev-v2 Dev/CF/xdoc/paired 결과와 평가 |
| `data/evaluation/runs/20261214T190000Z-ace-phase3c-sev/superseded-sev-v2-draft/` | 수정 전 sev-v2 초안 결과 (평가에 쓰지 않음) |
| `data/evaluation/ace-gate/sev_cache/sev-cache.jsonl` | 공용 SEV 캐시 384행 (sev-v2). 덧붙이기만 함 |
| `data/evaluation/runs/20261215T020000Z-ace-phase3c-sev-v3/` | sev-v3 실행 폴더 (현재 비어 있음) |
| `docs/ace-gate/phase3c-sev-integration.md` | sev-v2 보고서 |

- sev-v2 프롬프트(`PROMPTS["sev-v2"]`)는 그대로 있다.
- 기본 프롬프트 버전(`DEFAULT_PROMPT_VERSION`)은 여전히 `sev-v2`다.

## 3. 내일 재개 순서

공통 변수:

```bash
cd 2026-2-CECD1-1-Girls-02
O=data/evaluation/runs/20261215T020000Z-ace-phase3c-sev-v3
C=data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl
G=../evoc-gt/data/evaluation/gt_v2_dev.jsonl
L=data/evaluation/runs/20261214T150000Z-ace-phase3b-lite
P=rag.evaluation.ace.sev_integration
```

1. **서버 확인**
   ```bash
   .venv-rag/bin/python -m rag.evaluation.ace.sev_benchmark probe --out $O/probe
   ```
   - `/api/version`이 200이고 `gemma3:12b`가 있는지 확인한다.
   - GPU 서버의 Tailscale 노드가 online이어야 한다.
2. **Pilot 28건** (실제 호출, 약 5분)
   ```bash
   .venv-rag/bin/python -m $P pilot-v3 --prompt sev-v3 --out $O --cache-data $C --gt $G --phase3b $L
   ```
   - `$O/pilot-summary.json`에서 다음을 확인한다: `check.stop_condition_met`, 유형별 복구 여부, enum/인용 유효율, 지연과 토큰.
   - **중단 조건**: 정상 거부 5건 중 2건 이상이 SUFFICIENT로 바뀌거나, 구조화 출력이 실패하면 전체 실행 전에 멈추고 보고한다.
3. **Dev 143 (E0)**
   ```bash
   .venv-rag/bin/python -m $P run --prompt sev-v3 --out $O --cache-data $C --gt $G --phase3b $L
   ```
   - Pilot 28건은 캐시에서 재사용된다.
4. **CF 59건 + xdoc 30건**
   ```bash
   .venv-rag/bin/python -m $P run-stage-d-core --prompt sev-v3 --out $O --cache-data $C --gt $G --phase3b $L
   ```
5. **평가 (호출 없음)**
   ```bash
   .venv-rag/bin/python -m $P compare --prompt sev-v3 --out $O --cache-data $C --gt $G --phase3b $L
   .venv-rag/bin/python -m $P evaluate --prompt sev-v3 --out $O --cache-data $C --gt $G --phase3b $L \
       --condition-run data/evaluation/runs/20261214T133513Z-ace-phase3-scope-condition
   ```
   - `compare`는 v2와 v3 정책 평가를 각각 `eval-sev-v2/`, `eval-sev-v3/`에 쓴다. 그리고 `compare-v2-v3.json`에 문항별 비교와 bootstrap 결과를 쓴다.
6. **보고서 작성**: `docs/ace-gate/phase3c-sev-v3-final.md`
   - CF/xdoc 보고 시 지시서 §7의 확인 항목을 반영한다: 조건부 답변 가능 사례를 별도로 분석하고, 라벨과 판정이 어긋나는 경우는 검토 대상으로 기록하며, xdoc 유형별 합계와 전체 오채택 수가 일치하는지 확인한다.

- 예상 소요는 Pilot 후 약 30분이다. [추정]
- 동시성은 1을 유지한다.

## 4. 독립 평가 전에 해결해야 할 항목

1. **질문 그룹 단위 CV 누출 가능성** [측정]
   - Lite CV(`matcher_metrics.folds`)는 질문 ID 하나를 그룹 하나로 나눈다.
   - 정규화한 질의가 같거나 같은 출처 문서를 공유하는 변형 그룹이 16개 있다. 이 중 13~16개가 seed마다 학습 fold와 평가 fold에 나뉜다.
   - 그래서 FEG-LR 임계값, P3/P4 위험 모델, 정책 수치가 낙관적일 수 있다.
   - 독립 평가 전에 그룹 단위 fold로 Lite와 SEV 정책을 다시 추정하거나, 그룹 정의를 확정해야 한다.
   - Lite 알고리즘과 분할을 바꾸는 일이므로 사용자 승인이 필요하다.
   - 이미 확인한 것: P3/P4 위험 모델의 학습·평가 질문 중복은 0건이다.
2. 정책 설정(P와 예산)을 같은 Dev에서 비교해 골랐으므로 선택 편향이 있다. 최종 정책은 동결한 뒤 독립 데이터로 평가해야 한다.
3. CF/xdoc 라벨이 검토 전 초안이다. 조건부 답변 가능 사례에 대한 라벨 검토가 필요하다.

## 5. 이번 작업의 변경 파일

모두 Git 미추적이며 커밋하지 않았다.

- `backend/app/ai/evidence_gate/sev/prompt.py`: `SEV_PROMPT_V3`, `output_schema`, `STRUCTURED_VERSIONS`, `BuiltPrompt.output_schema`, payload에 schema 해시 추가
- `backend/app/ai/evidence_gate/sev/response_validation.py`: sev-v3 필수 필드에서 `reason` 제외
- `backend/app/ai/evidence_gate/sev/verifier.py`: schema가 있으면 `generate(..., schema=)` 호출
- `backend/app/ai/evidence_gate/sev/client.py`: `ollama_payload(schema)`, `structured` 옵션, schema 요청은 직접 HTTP로 전송
- `rag/evaluation/ace/sev_benchmark.py`: 구조화 버전일 때 어댑터 `structured=True`
- `rag/evaluation/ace/sev_integration.py`: 다음 함수와 명령 추가
  - `pilot-v3`, `run-stage-d-core`, `compare` 명령
  - `question_groups`, `bootstrap`, `sev_pairs`
  - 같은 호출 건수의 무작위 비교군(MATCHED-RAND), 누출 점검, 추가 지표
- `backend/tests/test_evidence_gate_sev_integration.py`, `rag/tests/test_sev_integration.py`: sev-v3와 bootstrap 테스트 추가

수정하지 않은 것: `ollama.py`, Lite 모듈, 공통 `contracts.py`, `lite_benchmark.py`, GT와 라벨, 서버 설정.
