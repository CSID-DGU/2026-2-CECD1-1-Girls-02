# ACE-Gate Phase 1 — Failure Intelligence 보고서

- 브랜치: `feat/ace-gate-phase1` (기준 커밋 `6364c87`, A2), 커밋하지 않음
- 데이터: Dev 143건, 기존 `dense-cache.jsonl`의 BGE-M3 Top-5 고정
- 이 문서의 수치는 모두 아래 스크립트를 실제로 실행해서 얻은 값이다. 추정치에는 "추정"이라고 표시했다.
- 설계 근거와 Phase 2 스키마: [phase1-design-rationale.md](phase1-design-rationale.md)

## 0. 전제와 데이터 사용 원칙

- **GT 검수 상태:** 238건(Dev 143, Test 95) 전체를 프로젝트 담당자가 직접 검수했다. 파일의 `review_status` 값(pending 등)은 그대로 두었다. trace에는 파일 값을 `review_status_file`로, 실제 검수 여부를 `human_reviewed`로 나누어 기록했다.
- **GT 원본은 수정하지 않았다.** 라벨 오류가 의심되는 사례는 4절에 따로 보고한다.
- **설계와 파라미터 판단에는 Dev만 썼다.** Test는 이번 단계에서 열지 않았다. 다만 Test는 이전 개발 과정(A2 이전 실험)에서 참고된 이력이 있으므로, 이후 Test 평가는 완전한 홀드아웃이 아니라는 점을 보고에 명시해야 한다.
- **환경 제약:**
  - Tailscale이 중지되어 원격 Chroma와 Ollama에 접근할 수 없다.
  - 따라서 모든 분석은 캐시 기반 오프라인 분석이다. LLM 생성과 실제 Agent 경로는 실행하지 않았다.

## 1. 재현

```
PYTHONPATH=. .venv-rag/bin/python -m rag.evaluation.ace_failure_analysis all \
  --cache data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl \
  --gt ../evoc-gt/data/evaluation/gt_v2_dev.jsonl \
  --reference data/evaluation/runs/20261130T170121Z-a2-rollout/answerability-after/per-query.jsonl \
  --out data/evaluation/runs/20261214T000000Z-ace-phase1 \
  --annotations <run>/annotations/fr.jsonl <run>/annotations/fa.jsonl <run>/annotations/mixed_retrieval.jsonl
```

재현 결과는 **143/143 일치**(`verification.json`, `reproduced: true`)다.

| 항목 | 값 |
|---|---:|
| 검사한 청크 | 715 |
| 키워드 판정 불일치 | 0 |
| 적격 집합 불일치 | 0 |
| 기존 A2 결과와 채택 문서 불일치 | 0 |
| 채택 청크 수 불일치 | 0 |

- 초기 실행에서 불일치 2건(a503248a3a, 5ffe2513b1)이 나왔다. 원인은 기존 결과 파일이 청크마다 문서 id를 기록해 중복이 생긴 데 있었다.
- 비교 방식을 "문서 순서 유지 + 중복 제거 + 청크 수 별도 검사"로 바꾼 뒤 일치했다.
- A2 코드 자체는 차이가 없었다.

## 2. A2 결과 분포 (Dev 143)

| 결과 | 건수 | 비고 |
|---|---:|---|
| clean | 25 | 정답 근거만 채택 |
| accepted_with_unlabeled | 28 | 정답 근거와 라벨 없는 근거를 함께 채택 |
| false_rejection | 34 | 범주 필터 18, 키워드 필터 16 |
| retrieval_failure | 2 | 정답 근거가 Top-5에 없음 (별도 분류) |
| correct_rejection | 38 | |
| false_acceptance | 16 | 무응답 대상 질문에서 근거를 채택 |

- Adoption 0.5955, FRR 0.3908, FAR 0.2963 (분모: 답변 가능 89, Top-5 검색 87, 무응답 54)
- 질의 범주 추론 결과: PRODUCT 35, 없음 34, ORDER 27, COUPON 16, DELIVERY 14, MEMBERSHIP 13, FRANCHISE 4

## 3. 실패 사례 심층 분석 (80건)

- 주석 파일: `annotations/*.jsonl`
- 집계 파일: `failure-taxonomy.json`
- 사례별 결과: `failure-cases.jsonl`
- 주석은 분석자 1인이 작성했고, 사람의 2차 검수는 하지 않았다.

### 3.1 False Rejection — 범주 필터 (18)

| 주원인 | 건수 | 예 |
|---|---:|---|
| category_taxonomy_mismatch | 11 | 질문 범주(예: PRODUCT)와 정답 문서 범주(ORDER/COUPON 등)가 체계상 어긋남 |
| category_multi_intent | 4 | cbed5f886d, f8de8a6d09, 499cbd0b86, bd92bcbf32: 두 범주에 걸친 질문을 첫 번째로 일치한 범주 하나로 고정함 |
| entity_masked_in_kb | 1 | 5473ec234a: 메뉴명이 KB에서 "메뉴"로 마스킹됨 |
| numeric_condition | 1 | e049b442de |
| handoff_route_reference | 1 | 5aeffeb5d5 |

관련 원인까지 포함하면 다음이 많다.

| 관련 원인 | 건수 |
|---|---:|
| subspan_in_long_chunk | 6 |
| multi_document | 5 |
| target_mismatch | 5 |

**범주 필터만 제거한 Keyword-only 변형에서 18건 중 15건이 회복된다.** 회복되지 않은 3건(5473ec234a, 499cbd0b86, e049b442de)은 키워드 필터에서도 걸린다.

### 3.2 False Rejection — 키워드 필터 (16)

| 주원인 | 건수 |
|---|---:|
| lexical_mismatch (동의어·축약·구어체) | 8 |
| handoff_route_reference (expected_route=official_handoff) | 3 |
| channel_condition | 2 |
| function_term_threshold | 1 |
| numeric_condition | 1 |
| entity_hierarchy | 1 |

- 관련 원인으로는 function_term_threshold가 9건이다. 질의 핵심어 가운데 어미나 일반어가 차지하는 비중이 커서 "2개 일치" 임계값을 채우지 못한 경우다.
- 정규화 과절삭 사례도 확인했다: '요기요'→'요기', '네이버페이'→'네이버페'.

### 3.3 False Acceptance (16)

| 주원인 | 건수 | 내용 |
|---|---:|---|
| safety_or_personal | 6 | 안전 사고·개인 주문 조회. 근거 게이트만으로 해결할 문제가 아니라 라우팅 문제다 |
| topical_not_answer | 4 | 주제는 같지만 답이 없음 |
| generic_term_overlap | 4 | 예: c5e9dc25d8은 '다음'과 '하나요' 두 기능어만으로 통과했다 (내용어 일치 0) |
| target_mismatch | 2 | 5de7134562(타 브랜드 쿠폰 → 자사 쿠폰 규칙), 994b848162('냉동' 다의어) |

- 관련 원인 기준으로는 topical_not_answer 12/16, generic_term_overlap 9/16이다.
- 5de7134562는 Top-5 점수가 0.62–0.63으로 높았다. **점수 임계값만으로는 거를 수 없는 FA다.**

### 3.4 정답 + 라벨 없는 근거 동시 채택 (28)

| 주원인 | 건수 |
|---|---:|
| generic_term_overlap | 17 |
| unlabeled_relevant_label_gap (라벨 없는 근거가 실제로는 관련 있음) | 6 |
| topical_not_answer | 3 |
| condition_mismatch | 1 |
| target_mismatch | 1 |

- **혼입된 근거가 모두 오답은 아니다.** 라벨 없는 문서 105개(FR·FA 포함 전체)를 판정한 결과는 다음과 같다.

  | 판정 | 개수 |
  |---|---:|
  | irrelevant | 42 |
  | topical_only | 34 |
  | partial_relevant | 13 |
  | target_mismatch | 9 |
  | relevant_plausible | 4 |
  | condition_mismatch | 3 |

- **위험한 혼입은 "조건어는 같고 대상이나 행위가 다른" 근거다.** 예:
  - 8740cb60c3: 당일 단체 "취소"를 물었는데 당일 단체 "주문" 문서가 채택됨
  - d49c457698: 18,000원이라는 숫자만 같은 제휴할인 조건이 채택됨

### 3.5 검색 실패 (2, 별도)

- **fac4e6c988 (가맹 로열티):** 정답 정책 청크가 Top-5 밖에 있었다. 게이트는 Top-5를 모두 올바르게 거부했다.
- **0164a724f5 (땅콩 알레르기):** 정답 FAQ가 Top-5 밖에 있었다. 일반어 '아이'와 '있는'만으로 메뉴 특징 문서가 채택되었다. 안전 문의이므로 고위험이다.

## 4. 라벨 오류 의심 및 review_required (10건, GT는 수정하지 않음)

| id | 의심 내용 |
|---|---|
| e39ba212e9 | faq:68 라벨 누락 가능 |
| a503248a3a | faq:87 라벨 누락 가능 |
| 5473ec234a | KB에서 메뉴명이 마스킹되어 required_fact를 근거 텍스트로 검증할 수 없음 (KB 문제) |
| 06f01706d7 | 무응답(voc_reference)으로 라벨됨. faq:118이 쿠폰 적용 절차를 부분적으로 답할 수 있음 |
| 63c25bde0b | 무응답(voc_reference)으로 라벨됨. faq:100이 적용 절차를 설명할 가능성 있음 |
| 27ed50ec73 | policy:27458f61f3ed:s004 보조 근거 라벨 누락 가능 |
| a54ef175ff, 7016c4ba9f | faq:63 라벨 누락 가능 (다른 GT에서는 같은 문서를 정답으로 둠 → 라벨 일관성 확인 필요) |
| c38dcab457 | faq:122가 잘못된 전제를 직접 반박함 → 라벨 누락 가능 |
| d49c457698 | faq:79 라벨 누락 가능 |

이 목록은 판단 후보일 뿐이다. 확정과 반영 여부는 GT 담당자가 결정한다.

## 5. 필터 Ablation (같은 Top-5, 모든 변형에서 메타데이터 게이트 유지, 가드레일 제외)

| 지표 | A2 | Category-only | Keyword-only | No-gate |
|---|---:|---:|---:|---:|
| Adoption | 0.5955 | 0.7753 | 0.7640 | 0.9775 |
| FRR | 0.3908 | 0.2069 | 0.2184 | 0.0 |
| FAR | 0.2963 | 0.9815 | 0.3704 | 1.0 |
| 라벨 Precision (micro) | 0.4706 | 0.3218 | 0.4192 | 0.2815 |
| 라벨 Recall (macro) | 0.5281 | 0.7004 | 0.7004 | 0.9129 |
| 다중 근거 질문에서 근거를 모두 채택한 비율 (36건) | 0.25 | 0.3889 | 0.4722 | 0.6389 |
| 평균 채택 문서 수 (답변 가능 / 무응답) | 1.719 / 0.444 | 3.247 / 3.778 | 2.573 / 0.685 | 4.91 / 4.889 |

A2 대비 변화:

| 변형 | 개선 | 회귀 | 주요 전이 | 새로 채택된 라벨 없는 문서 |
|---|---:|---:|---|---:|
| Category-only | 16 | 37 | FR→혼합 16 (모두 키워드 FR)<br>정답 거부→FA 37 | 115 |
| Keyword-only | 15 | 4 | FR→혼합 15 (모두 범주 FR)<br>clean→혼합 6<br>정답 거부→FA 4 (complaint 2, no_answer 2) | 52 |
| No-gate | 34 | 38 | — | 233 |

**해석:**

- **무응답 질문을 거르는 일은 사실상 키워드 필터가 다 한다.** 범주 필터 단독으로는 54건 중 1건만 거른다.
- **범주 필터의 기여는 주로 FR이다.** 범주 필터를 제거하면 FR 15건이 회복되고, 대가로 FA 4건과 혼입 6건이 생긴다.
- **키워드 필터를 제거하면 FR 16건이 회복되지만 FA가 37건 늘어난다.** 따라서 키워드 필터는 없애지 말고 정교하게 만드는 것(QRE와 Coverage)이 맞다.

## 6. 근거 게이트 평가 vs 서비스 라우팅 (추정)

- 이 절은 오프라인 추정이다. backend가 넘기는 플래그는 False로 가정했다.
- `service_routing` 필드에 따로 기록했고, 5절의 지표에는 섞지 않았다.
- FA 16건 중 4건은 입력 가드레일이 검색 전에 이관한다. 나머지 12건은 생성 경로로 간다.
- **안전 문의 3건이 가드레일에 잡히지 않고 생성 경로로 간다:** d59e5ca8b3, 2470953afb, 0164a724f5.
- **FR 34건 중 13건은 정답 근거가 없는 상태로 다른 근거가 채택되어 생성 경로로 간다.**
- **가드레일이 정답 질문 2건을 과잉 이관한다:** 1c66e5f9a8, 3bc69ad64f.

## 7. 산출물

Git 추적 대상 (데이터와 원문 없음):

- `rag/evaluation/ace_failure_analysis.py`: trace, 재현 검증, ablation, 리뷰 시트, 분류 집계
- `rag/tests/test_ace_failure_analysis.py`: 합성 데이터로만 테스트 (4건)
- `docs/ace-gate/phase1-failure-intelligence.md`: 본 보고서
- `docs/ace-gate/phase1-design-rationale.md`

Git 제외 (`data/evaluation/*`, KB 원문 포함 가능), 위치는 `data/evaluation/runs/20261214T000000Z-ace-phase1/`:

- `a2-trace.jsonl`
- `verification.json`
- `filter-ablation.json`
- `filter-ablation-per-query.jsonl`
- `overview.json`
- `review-sheet.md` (KB 원문 발췌 포함, 로컬 전용)
- `annotations/fr.jsonl`, `annotations/fa.jsonl`, `annotations/mixed_retrieval.jsonl`
- `failure-taxonomy.json`
- `failure-cases.jsonl`

테스트 결과:

- rag: 123 passed, 2 failed. 실패한 `test_demo_agent_routing`과 `test_evaluate_gt_live`는 Phase 0에서 이미 실패하던 테스트로, 이번 변경과 무관하다.

## 8. 실행하지 못한 항목

- Chroma와 Ollama에 접근할 수 없어 다음을 실행하지 못했다:
  - 실제 Agent 경로 평가 (LLM 생성 포함)
  - A3 / 하이브리드 검색 실험
  - Test 캐시 생성
- 6절 라우팅 결과는 실제 Agent 실행이 아닌 함수 단위 추정이다.
- 주석 80건은 분석자 1인의 판정이다. 평가자 간 일치도는 측정하지 않았다.
- 5절 가설(H1–H4, 설계 문서 참고)의 효과는 측정하지 않았다. ACE-Gate 본체는 구현하지 않았다.

## 9. Phase 2 진입 조건

1. 4절의 review_required 10건에 대해 GT 담당자가 처리 방향(라벨 유지, 확장 라벨로 보완, KB 문제로 분리)을 정한다.
2. Dev 143건에 대한 Requirement 확장 라벨(설계 문서 3절 스키마)을 작성하고 사람이 검수한다. 기존 GT 파일은 그대로 둔다.
3. Coverage GT를 작성한다. 최소한 실패 사례 80건의 Top-5 × 슬롯 판정이 필요하다.
4. 비교 기준선으로 A2와 Keyword-only를 고정하고, 목표 지표를 미리 정한다. 예: FAR ≤ A2(0.2963)를 유지하면서 Adoption을 개선한다. 목표 수치는 담당자와 합의한다.
5. 근거 게이트 지표와 서비스 라우팅 지표(안전 문의 미이관 3건, 과잉 이관 2건)를 별도 표로 보고하는 형식을 유지한다.
6. Test는 알고리즘과 파라미터를 확정한 뒤 한 번만 평가하고, Test의 이전 참고 이력을 함께 적는다.
