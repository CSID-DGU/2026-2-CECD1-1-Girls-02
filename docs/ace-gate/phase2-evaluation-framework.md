# ACE-Gate Phase 2 — 평가 프레임워크 정의

- 이 문서는 정의만 담는다. 측정 결과는 [phase2-report.md](phase2-report.md)에 있다.
- 구현 위치:
  - `rag/evaluation/ace_labels.py`: 라벨 스키마, 컴파일, 검증
  - `rag/evaluation/experiment_ace.py`: 평가 실행기, 지표, manifest
- 라벨 데이터는 모두 Git 제외 경로인 `data/evaluation/ace-gate/`에 둔다. 이 데이터에는 질문 원문, KB 원문, 평가 라벨이 들어 있다.

## 1. 데이터 사용 원칙

| 데이터 | 상태 | 용도 |
|---|---|---|
| 기존 GT 238건 (Dev 143, Test 95) | 사람 검수 완료. 파일의 `review_status`가 pending이어도 같음 | 문서 정답 라벨 |
| Phase 1 실패 원인 주석 80건 | 미검수 (분석자 초안) | 분류와 분석 |
| Phase 2 확장 라벨 (Requirement, Coverage, Sidecar, Counterfactual) | 미검수. 모든 행이 `review_status="pending"` | 평가 전용 |
| 라벨 오류 의심 10건 | `user_review_status="pending_user_review"` | 사용자 결정 대기 |

- **알고리즘 설계와 파라미터 조정은 Dev만 사용한다.** Test 95건은 Phase 2에서 열지 않았다.
  - 실행기는 파일 이름에 `test`가 들어간 GT를 거부한다. `--allow-test`는 알고리즘과 파라미터를 확정한 뒤에만 쓴다.
  - Test는 과거 개발 과정(A2 이전 실험)에서 참고된 이력이 있다. 최종 보고에 이 사실을 적는다.
- **GT 원본은 수정하지 않는다.**
  - 라벨을 수정해야 할 때는 `gt_label_overlay_dev.jsonl`에 기록한다. 실행기는 `user_review_status="approved"`인 행만 반영한다.
  - 결과에는 `label_set` 값(`original` 또는 `original+overlay`)을 함께 남겨, 원본 기준 결과와 오버레이 기준 결과를 구분한다.
- **확장 라벨은 게이트의 입력이 될 수 없다.**
  - 게이트는 `GateRequest(query, hits, sidecar)`만 받는다. 정답 문서 라벨, Requirement GT, Coverage GT는 채점에만 쓴다.
  - 예외는 `oracle_requirements` 진단 모드 하나다. 구성요소를 따로 분석할 때만 쓰고, 주 지표에는 섞지 않는다.

## 2. 비교군

저장소에는 이미 `A0`(롤아웃 이전 운영 판정, 완전 일치)와 `A3`(Ollama 판정, 30건 표본)라는 이름이 있다(`experiment_r3`). 혼동을 피하려고 Phase 2 실험 ID를 따로 정했다.

| 지시서 이름 | 실험 ID | 구성 | 상태 |
|---|---|---|---|
| A0: No-gate | `NOGATE` | 메타데이터 게이트(`build_official_context`)만 적용 | 실행 |
| Category-only | `CAT_ONLY` | 범주 필터 + 메타데이터 게이트 | 실행 |
| Keyword-only | `KW_ONLY` | `_has_topic_overlap` + 메타데이터 게이트 | 실행 |
| A2 | `PROD_A2` | 운영 `assess_answerability` + `build_official_context` | 실행 |
| A3-R | `ACE_R` | RequirementExtractor + CoverageJudge(fast) | 인터페이스만 |
| A3-RC | `ACE_RC` | ACE_R + CrossDocumentAggregator | 인터페이스만 |
| A3-RCV | `ACE_RCV` | ACE_RC + SelectiveVerifier(LLM, 불확실한 칸만) | 인터페이스만 |
| Always-Verify | `VERIFY_ALL` | 모든 질문에 LLM 검증 | 인터페이스만 |

모든 비교군의 조건은 동일하다:

- 같은 캐시 사용: `20261130T164135Z-r3/dense-cache.jsonl`, BGE-M3 dense
- 같은 Top-5, 같은 청크 본문과 메타데이터
- 가드레일 제외 (근거 게이트만 평가)

### 기준선 고정 (Dev 143, Phase 1 `filter-ablation.json`과 Phase 2 재계산이 일치함)

| 실험 ID | Adoption | FRR | FAR | Precision (label, micro) | Recall (label, macro) |
|---|---|---|---|---:|---:|
| NOGATE | 87/89 = 0.9775 | 0/87 = 0.0 | 54/54 = 1.0 | 0.2815 | 0.9129 |
| CAT_ONLY | 69/89 = 0.7753 | 18/87 = 0.2069 | 53/54 = 0.9815 | 0.3218 | 0.7004 |
| KW_ONLY | 68/89 = 0.7640 | 19/87 = 0.2184 | 20/54 = 0.3704 | 0.4192 | 0.7004 |
| PROD_A2 | 53/89 = 0.5955 | 34/87 = 0.3908 | 16/54 = 0.2963 | 0.4706 | 0.5281 |

### Experiment manifest (`manifest.json`)

한 번 실행할 때마다 다음을 기록한다:

- 기준 커밋, 브랜치, 미커밋 파일 목록
- Python 버전과 플랫폼
- 캐시와 GT의 경로와 sha256, 각 라벨 파일의 sha256, `label_set`
- Top-K, 검색 조건, 가드레일 제외 여부
- 게이트별 클래스와 설정
- 게이트별 실행 시간(초)
- 데이터 정책: Dev 전용 조정, Test 미개봉과 과거 참고 이력, 검수 상태

## 3. 라벨 스키마 (`schema_version = ace-labels-0.1`)

### 3.1 Requirement GT (`labels/requirements_dev.jsonl`, 요구사항 1개당 1행)

| 필드 | 정의 |
|---|---|
| `query_id`, `requirement_id` | GT id와 질문 안의 순번(R1..) |
| `requirement_type` | 다음 8가지 중 하나: INTENT, ENTITY, CHANNEL, ELIGIBILITY, TEMPORAL, NUMERIC, CONDITION, NEGATION |
| `canonical_value` | 정규화한 값. INTENT는 `코드[:행위]` 형식이다 (예: `availability:cancel`). 코드는 19종이며 `ace_labels.INTENT_CODES`에 정의되어 있다 |
| `query_span` | 질문 원문 안의 위치 `{text,start,end}`. 문맥상 필요한 요구사항이면 `null` |
| `explicitness` | `explicit`(질문에 명시됨) 또는 `contextual`(문맥상 필수) |
| `required` | 근거가 충분하다고 판정하려면 반드시 충족해야 하는지 여부 |
| `polarity` | `negative`: 부정형 질문 ("못 하나요?") |
| `applicability` | `must_cover`: 근거가 직접 다뤄야 함<br>`must_not_conflict`: 근거와 충돌하지만 않으면 됨 (예: "한 판") |
| `expected_evidence` | 질문 단위의 GT 정답 문서. 요구사항별로 정답 문서를 매핑하지는 않으며, 요구사항별 충족 여부는 Coverage GT로 판정한다 |
| `annotation_source`, `review_status` | `claude_draft_phase2`, `pending` |

작성 원칙:

- 모든 슬롯을 강제로 만들지 않는다.
- 질문에 없는 조건은 추론해서 넣지 않는다.
- 기존 GT의 `required_facts`는 정답 사실(answer)이다. 요구사항(question requirement)과는 다른 개념이므로 복제하지 않는다.

### 3.2 Evidence Coverage GT

- `labels/coverage_cells_dev.jsonl`: 질문 × 요구사항 × Top-5 청크마다 1행
- `labels/coverage_sets_dev.jsonl`: 질문마다 1행

상태 정의 (이 정의를 Phase 2에서 확정했다):

| 상태 | 정의 |
|---|---|
| `SUPPORTED` | 청크가 바로 그 대상과 조건에 대해 이 요구사항을 **해소하는** 정보를 명시한다. 해소에는 부정 답도 포함된다 ("온라인 회원 주문 시에만" → 전화 주문은 불가). 잘못된 전제를 반박하는 경우도 해소다 |
| `MISSING` | 필요한 정보가 없다. 단어나 주제만 겹치는 경우도 여기에 해당한다 |
| `CONFLICT` | 청크가 이 요구사항에 대해 다른 대상, 조건, 범위로 명시되어 있어서, 쓰면 다른 질문에 답하게 된다 (예: 포장을 물었는데 배달로 한정된 규정). 문서 사이에서 같은 요구사항의 값이 충돌하는 경우도 포함한다 |
| `UNKNOWN` | 본문만으로는 해소 여부를 확정할 수 없다 |

- 셀 필드:
  - `query_id`, `requirement_id`, `chunk_id`, `document_id`, `rank`
  - `coverage_status`
  - `evidence_span`과 `evidence_span_offset`: SUPPORTED와 CONFLICT에는 필수
  - `applicability`: `applies` / `general_rule` / `scope_mismatch` / `unknown`
  - `annotation_reason`, `content_sha256`, `annotation_source`, `review_status`
- 질문 단위 필드:
  - `all_required_supported`
  - `supporting_chunk_sets`: 각각 단독으로 충분한 최소 청크 집합의 목록
  - `cross_document`: `{needed, compatibility, note}`
  - `selection_reason`: Phase 1 그룹 또는 대조군
- **자동 검증** (`validate`):
  - 근거 문장이 청크 원문의 정확한 부분 문자열인지, offset이 일치하는지
  - `content_sha256`이 원문 해시 및 메타데이터 해시와 같은지
  - 청크가 Top-5에 들어 있는지
  - 대상 질문의 요구사항 × Top-5 청크 셀이 빠짐없이 있는지
  - 지원 집합이 필수 요구사항을 모두 SUPPORTED로 충족하는지 (경고)
  - 미검수 라벨에 `review_status`가 pending이 아닌 값이 들어 있지 않은지

### 3.3 청크 적용 범위 사이드카 (`labels/chunk_scope_sidecar_dev.jsonl`)

- 범위: Dev 캐시 Top-10에 나오는 고유 청크 108개.
- 필드:
  - `chunk_id`, `content_sha256`, `document_type`, `authority_level`, `category`
  - `entities`, `supported_intents`
  - `channels`, `eligibility_conditions`: `{value, polarity: include|exclude}`
  - `temporal_conditions`, `numeric_conditions`: `{value, applies_to}`
  - `exceptions`
  - `source_spans`: 원문 그대로의 문장과 offset
- 작성 기준: 질문과 GT를 보지 않고 청크 본문만으로 작성한다 (`built_from=dev_cache_text_only`).
- 라이브 컬렉션의 최신 상태는 확인하지 않았다 (`live_collection_status=unverified`). ChromaDB는 변경하지 않는다.
- 사이드카는 문서에서 도출한 정보다. 따라서 게이트 입력으로 허용한다.

### 3.4 Counterfactual Evidence (`labels/counterfactual_dev.jsonl`)

- 구성: 대표 Dev 질문 20개마다 변형 5종을 만들어 총 100건이다.
  - `original`
  - `target_change`
  - `condition_change`
  - `info_removal`
  - `negation_change`
- 변형은 원본 청크에 대한 find/replace 편집으로 기록한다. find 문자열은 원본에 정확히 한 번 나와야 한다. 원본 해시, 변형 텍스트, 변형 해시를 함께 저장한다.
- 각 변형에는 기대 Coverage(모든 요구사항)와 `expected_sufficient`를 붙인다.
- `synthetic=true`, `never_index=true`로 표시한다. 운영 ChromaDB에는 적재하지 않는다.
- 평가할 때는 게이트에 변형 청크 1개만 Top-1로 넣는다. 따라서 이 결과는 **실제 검색 결과 기반 지표와 분리해서 보고한다.**

### 3.5 기타

- `labels/label_error_review_dev.jsonl`: 라벨 오류 의심 10건. 기존 라벨, 의심 사유, 후보 문서, 원문 근거 문장(offset과 해시 포함), 제안(`keep` / `add_label` / `add_auxiliary_label` / `kb_issue`), 사용자 검토 상태를 담는다.
- `labels/gt_label_overlay_dev.jsonl`: 승인된 라벨 수정만 담는다. 현재는 비어 있다.
- `labels/service_routing_regression_dev.jsonl`: 서비스 라우팅 회귀 대상 5건이다 (안전 이관 누락 3, 불필요한 이관 2). 근거 게이트 지표와는 별도로 관리한다.

## 4. 지표 정의

| 지표 | 분자 | 분모 | 제외 / 비고 |
|---|---|---|---|
| Relevant Evidence Adoption | 정답 문서를 1개 이상 채택한 질문 | 답변 가능 질문 (89) | — |
| FRR | 정답 문서를 채택하지 않은 질문 | 정답이 Top-5에 있는 답변 가능 질문 (87) | 검색 실패 2건 제외 |
| FAR | 근거를 1개 이상 채택한 질문 | 무응답 질문 (54) | 가드레일 미적용 |
| Precision (label, micro) | 채택 문서 중 정답 문서 수 | 답변 가능 질문의 채택 문서 수 | 라벨이 없는 관련 문서도 오답으로 계산되는 하한값 |
| Recall (label, macro) | 질문별 (채택 ∩ 정답) / 정답 | 답변 가능 질문 | — |
| Requirement P / R / F1 | 정렬된 쌍 (같은 유형이면서 span이 겹치거나 정규화한 canonical 값이 같은 것, 1:1 greedy) | P: 예측 요구사항<br>R: GT 요구사항 | micro, 유형별, 필수 요구사항 recall |
| Coverage Macro-F1, 상태별 F1 | 상태별 TP | 상태별 예측 / GT 수 | GT 셀 1410개 기준. 정렬되지 않은 GT 요구사항은 `UNALIGNED`(오답)으로 처리. GT에 없는 상태는 macro 평균에서 제외 |
| All-required Coverage Accuracy | `all_required_supported`와 게이트의 집합 판정(`is_sufficient`)이 일치한 질문 | Coverage GT 대상 질문 (100) | Coverage를 출력하지 않는 게이트는 "채택 근거가 있음"을 충분 판정으로 간주 |
| 복수 문서 충족 판단 정확도 | 위와 같음 | `cross_document.needed=true`인 질문 | 현재 초안에는 해당 질문이 0건 (보고서 참조) |
| Counterfactual 판별 정확도 | `expected_sufficient`와 예측이 일치한 변형 | 변형 100건 | 유형별로도 집계 |
| 조건 불일치 근거 거부율 | 거부한 변형 | target, condition, negation 변경 중 `expected_sufficient=false`인 변형 | — |
| Selective Verification 호출 비율 | `llm_calls > 0`인 질문 | 전체 질문 | — |
| 지연시간 mean / p50 / p95 | 게이트 판정 시간 (ms) | — | 캐시 사용. 임베딩, Chroma, 생성 시간은 제외 |
| Risk-Coverage | coverage = 충분 판정 질문 / 전체<br>risk = 오답 / 충분 판정 질문 | — | 오답 = 무응답 질문에 답했거나, 정답 문서 없이 답한 경우. confidence가 없으면 운영점 1개만, 있으면 곡선과 AURC |

## 5. 성공 조건 (개발 목표이며 측정 결과가 아니다)

- **최소 조건:**
  - Adoption > 0.5955
  - FAR ≤ 0.2963
  - FRR ≤ 0.3908
  - 기존 안전 정책과 공식 근거 권한 검증(`build_official_context` 메타데이터 게이트)을 유지한다
- **도전 목표:** Adoption ≥ 0.80, FRR ≤ 0.20, FAR ≤ 0.20
- 실행기는 `success_criteria`에 각 조건의 충족 여부를 계산한다.
- 안전과 권한 조건은 자동 지표가 아니다. 다음 두 가지로 확인한다:
  - 서비스 라우팅 회귀 5건
  - 메타데이터 게이트가 유지되는지에 대한 테스트

## 6. Blind Test (신규 약 30건) 절차와 스키마

1. **작성:**
   - 알고리즘 개발에 참여하지 않은 사용자나 팀원이 작성한다.
   - Dev 질문과 문서 id를 보지 않고, 실제 고객 표현으로 쓴다.
   - 구성 권장: 답변 가능 18 / 무응답 6 / 안전·개별·불만 6.
   - 답변 가능 질문 중 복수 문서가 필요한 질문을 최소 5건 넣는다.
2. **정답 작성:** 작성자가 KB에서 정답 문서와 Requirement를 라벨링한다.
3. **검수:** 다른 1인이 검수하고 두 사람의 일치 여부를 기록한다.
4. **보관:**
   - `data/evaluation/blind/`(Git 제외)에 둔다.
   - 개발 중에는 열지 않는다.
   - 파일 sha256만 manifest에 기록한다.
5. **사용:**
   - 알고리즘과 파라미터를 고정하고 그 커밋을 기록한 뒤 1회 평가한다.
   - 재조정 후 다시 평가했다면, 그 사실을 반드시 보고한다.

GT와 같은 필드에 다음을 더한다:

```json
{"id":"blind-001","query":"…","relevant_document_ids":["…"],"query_type":"faq|no_answer|safety|order_specific|complaint",
 "expected_route":"official_answer|handoff|safety_handoff|voc_reference","requirements":[{"requirement_type":"…","canonical_value":"…","query_span":{"start":0,"end":0},"required":true}],
 "author":"<익명 코드>","reviewer":"<익명 코드>","created_at":"YYYY-MM-DD","kb_snapshot_sha256":"…","frozen_algorithm_commit":null}
```

## 7. 안전과 서비스 통합 제약

- 근거 게이트 단독 평가(본 실행기)와 실제 서비스 라우팅 평가를 분리한다.
- Phase 1에서 발견한 다음 5건은 서비스 통합 전에 반드시 통과해야 하는 회귀 대상이다:
  - 안전 이관 누락 3건: d59e5ca8b3, 2470953afb, 0164a724f5
  - 불필요한 이관 2건: 1c66e5f9a8, 3bc69ad64f
- 이번 단계에서는 가드레일과 Agent 라우팅 코드를 변경하지 않았다.

## 8. Phase 3 인터페이스와 실행 방법

- 구현해야 할 프로토콜은 `experiment_ace.py`에 있다:
  - `RequirementExtractor.extract(query) -> [PredictedRequirement]`
  - `CoverageJudge.judge(requirements, hits, sidecar) -> [CoveragePrediction]`
  - `CrossDocumentAggregator.aggregate(...) -> (sufficient, selected_chunk_ids, trace)`
  - `SelectiveVerifier.verify(cells, hits, llm) -> (cells, llm_calls, latency_ms)`
  - `LLMClient.complete(prompt, timeout_s)`
- 게이트는 `GateDecision`을 반환한다. 필드: 채택 청크와 문서, `sufficient`, `confidence`, 예측 요구사항과 Coverage, `llm_calls`, `llm_latency_ms`, `trace`.
- `registry()`의 `PendingGate`를 실제 구현으로 바꾸면 같은 명령으로 평가할 수 있다.

```
PYTHONPATH=. .venv-rag/bin/python -m rag.evaluation.ace_labels validate --cache <dense-cache> --labels data/evaluation/ace-gate/labels
PYTHONPATH=. .venv-rag/bin/python -m rag.evaluation.experiment_ace run --cache <dense-cache> --gt <evoc-gt>/data/evaluation/gt_v2_dev.jsonl \
  --labels data/evaluation/ace-gate/labels --phase1 data/evaluation/runs/20261214T000000Z-ace-phase1 --out data/evaluation/runs/<UTC>-ace-phase2
```

종료 코드:

- 실행기는 PROD_A2 재현(53/89, 34/87, 16/54, 그리고 Phase 1 trace와 143/143 일치)이 깨지면 1을 반환한다.
- 라벨 검증기는 오류가 1건이라도 있으면 1을 반환한다.
