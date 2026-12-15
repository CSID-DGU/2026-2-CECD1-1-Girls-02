# ACE-Gate Phase 2 보고서 — Evaluation Framework 및 Requirement GT

- 작업 브랜치: `feat/ace-gate-phase1`. 기준 커밋은 `6364c87`(A2)이며, 커밋하지 않았다.
- 정의 문서: [phase2-evaluation-framework.md](phase2-evaluation-framework.md)
- 이 문서의 수치는 모두 실제 실행으로 측정한 값이다. 실행 결과 위치: `data/evaluation/runs/20261214T120000Z-ace-phase2/` (`summary.json`, `manifest.json`, `decisions-*.jsonl`)
- **이번 단계에서 새로 만든 확장 라벨은 모두 미검수 초안이다** (`review_status="pending"`).
  - Requirement 초안: 분석자(Claude)가 작성했다.
  - Coverage, Sidecar, Counterfactual 초안: 분석자가 띄운 보조 에이전트 7개가 공통 가이드에 따라 작성했다.
  - 사람이 검수한 GT로 취급하지 않는다.

## 1. 생성 데이터 수량

| 파일 (`data/evaluation/ace-gate/labels/`) | 수량 | 자동 검증 |
|---|---|---|
| `requirements_dev.jsonl` | Dev 143문항, 요구사항 397개 | 오류 0 |
| `coverage_cells_dev.jsonl` / `coverage_sets_dev.jsonl` | 100문항, 셀 1410개 / 질문 단위 100행 | 오류 0, 경고 0 |
| `chunk_scope_sidecar_dev.jsonl` | 청크 108개 (Dev 캐시 Top-10의 고유 청크 전부), source span 425개 | 오류 0 |
| `counterfactual_dev.jsonl` | 20문항 × 5유형 = 100건 | 오류 0 (편집 재적용 결과 100/100 일치) |
| `label_error_review_dev.jsonl` | 10건 | 근거 문장 10건 모두 원문에서 확인 |
| `gt_label_overlay_dev.jsonl` | 0건 (승인 대기) | — |
| `service_routing_regression_dev.jsonl` | 5건 | — |

- Coverage 대상은 Phase 1 실패 사례 80건에 대조군 20건을 더한 100문항이다.
  - 대조군은 clean 10건, correct_rejection 10건이며, sha256(id)가 작은 순서로 골랐다.
  - 선정 사유는 각 행의 `selection_reason`에 기록했다.

## 2. Requirement 유형별 분포 (397개)

| 유형 | 수 |
|---|---:|
| ENTITY | 150 |
| INTENT | 147 |
| CHANNEL | 29 |
| CONDITION | 31 |
| TEMPORAL | 21 |
| NUMERIC | 12 |
| ELIGIBILITY | 5 |
| NEGATION | 2 |

- 질문 4건은 의도가 2개라서 INTENT가 2개씩 있다.
- 요구사항 속성별 개수:

  | 속성 | 개수 |
  |---|---:|
  | 문맥상 필수 (contextual) | 1 |
  | 선택 (optional) | 6 |
  | 부정 극성 | 7 |
  | must_not_conflict | 3 |

- INTENT 코드 분포:

  | INTENT 코드 | 수 |
  |---|---:|
  | availability | 29 |
  | policy_fact | 20 |
  | eligibility | 15 |
  | procedure | 13 |
  | complaint | 11 |
  | cost | 8 |
  | safety_incident | 8 |
  | quantity | 7 |
  | individual_lookup | 6 |
  | troubleshoot | 6 |
  | future_info | 5 |
  | duration | 4 |
  | individual_request | 4 |
  | 그 외 6개 코드 | 11 |

- 주석 에이전트의 지적 가운데 id가 바뀌지 않는 수정은 컴파일 전에 반영했다:
  - 질문 3건: "전화/문자"는 주문 채널이 아니라 안내 수단이므로 CHANNEL을 CONDITION으로 바꿨다.
  - 질문 1건: canonical 값을 수정했다.

## 3. Coverage 상태 분포 (셀 1410개)

| 상태 | 수 | 비율 |
|---|---:|---:|
| MISSING | 978 | 0.694 |
| SUPPORTED | 301 | 0.213 |
| UNKNOWN | 67 | 0.048 |
| CONFLICT | 64 | 0.045 |

- SUPPORTED와 CONFLICT 셀 365개는 모두 원문 근거 문장과 offset이 있다.
- 유형별로 보면 다음과 같다.

  | 유형 | SUPPORTED | CONFLICT | 전체 셀 |
  |---|---:|---:|---:|
  | CHANNEL | 35 | 10 | 120 |
  | ENTITY | 112 | 22 | 520 |
  | INTENT | 92 | 25 | 510 |

질문 단위 결과 (`all_required_supported`):

| 그룹 | 충족 | 불충족 |
|---|---:|---:|
| Phase 1 FR (34) | 27 | 7 |
| Phase 1 혼합 채택 (28) | 26 | 2 |
| Phase 1 FA (16) | 1 | 15 |
| 검색 실패 (2) | 0 | 2 |
| 대조군 clean (10) | 8 | 2 |
| 대조군 correct_rejection (10) | 0 | 10 |

- FR 34건 중 27건은 Top-5 안에 질문의 모든 필수 요구사항을 충족하는 근거가 있다. A2가 정답 근거를 버린 것이 맞다는 근거가 된다.
- **복수 문서가 꼭 필요한 질문으로 판정된 사례는 0건이다.** `cross_document.needed=true`가 없었다. 정답 문서가 2개 이상인 질문도 단일 FAQ 하나로 충족된다고 판정되었다.
  - 그 결과 "복수 문서 충족 판단 정확도"의 분모가 0이다.
  - Phase 3 전에 다중 근거 질문을 보강하거나 판정을 재검토해야 한다 (8절).

## 4. Counterfactual 유형별 분포 (100건)

| 유형 | 건수 | 기대 충분 | 기대 불충분 |
|---|---:|---:|---:|
| original | 20 | 18 | 2 |
| target_change | 20 | 0 | 20 |
| condition_change | 20 | 0 | 20 |
| info_removal | 20 | 0 | 20 |
| negation_change | 20 | 19 | 1 |

- negation_change는 대부분 "반대 방향의 답을 명확히 주는 근거"가 되었다. 그래서 기대값이 충분(true)으로 라벨되었다.
  - 이 유형은 근거 게이트의 거부 능력보다 **답의 극성**을 검증하는 데 쓰인다.
  - 조건 불일치 거부율의 분모는 41건이다: target 20, condition 20, negation 1.
- 질문에 조건 요구사항이 없는 6문항은 condition_change를 "규정 적용 범위 축소"로 만들었다. 근거는 `change_description`에 적었다.

## 5. Baseline 재현과 측정 결과 (Dev 143, 같은 Top-5, 가드레일 제외)

**PROD_A2 재현:**

- Phase 1 trace와 채택 청크가 143/143 일치했다.
- Adoption 53/89, FRR 34/87, FAR 16/54로 기준값과 모두 일치했다.
- NOGATE, CAT_ONLY, KW_ONLY, PROD_A2의 Adoption, FRR, FAR, Precision, Recall이 Phase 1 `filter-ablation.json`과 완전히 일치했다.

| 지표 | NOGATE | CAT_ONLY | KW_ONLY | PROD_A2 |
|---|---:|---:|---:|---:|
| Adoption | 0.9775 | 0.7753 | 0.7640 | 0.5955 |
| FRR | 0.0 | 0.2069 | 0.2184 | 0.3908 |
| FAR | 1.0 | 0.9815 | 0.3704 | 0.2963 |
| All-required Coverage Accuracy (100) | 62/100 | 62/100 | 62/100 | 60/100 |
| 불충분 집합 거부율 (38) | 0/38 | 1/38 | 13/38 | 15/38 |
| 충분 집합 채택률 (62) | 1.0 | 0.9839 | 0.7903 | 0.7258 |
| CF 판별 정확도 (100) | 0.37 | 0.38 | 0.47 | 0.48 |
| CF 조건 불일치 거부율 (41) | 0/41 | 2/41 | 8/41 | 10/41 |
| CF 정보 제거 거부율 (20) | 0.0 | 0.05 | 0.35 | 0.40 |
| CF 원본 채택률 (18) | 1.0 | 0.9444 | 0.8333 | 0.7778 |
| Risk-Coverage 운영점 (coverage / risk) | 1.0 / 0.3916 | 0.979 / 0.5071 | 0.6434 / 0.2609 | 0.5804 / 0.3614 |
| 게이트 지연 p50 / p95 (ms) | 0.015 / 0.017 | 0.014 / 0.016 | 0.121 / 0.179 | 0.090 / 0.163 |
| Requirement / Coverage 지표 | 해당 없음 | 해당 없음 | 해당 없음 | 해당 없음 |

표 읽는 법:

- Requirement와 Coverage 지표는 이 기준선들이 해당 예측을 출력하지 않기 때문에 "해당 없음"이다. 근거 집합 판정(All-required 정확도 등)은 "채택한 근거가 있으면 충분하다고 본 것"으로 간주한 대리 판정이다.
- 지연시간은 캐시를 사용한 게이트 판정 시간만 잰 값이다. 임베딩, Chroma, 생성 시간은 포함하지 않는다.
- Risk-Coverage는 confidence 점수가 없어서 운영점 하나만 있다.
- ACE_R, ACE_RC, ACE_RCV, VERIFY_ALL은 인터페이스만 정의했다. 상태는 `not_implemented`이고 수치를 만들지 않았다.

**해석 (측정값 기준):**

- 텍스트를 통제한 counterfactual 평가에서 A2는 **대상이나 조건이 바뀐 근거 41건 중 10건만 거부했다.** 반대로 충분한 원본 근거 18건 중 4건은 거부했다.
  - 단어 일치 방식은 "조건어가 같고 대상이나 범위가 다른 근거"를 거르지 못한다.
  - Phase 1의 정성 분석이 정량적으로 확인되었다.
- 실제 Top-5 기준으로 Coverage GT가 불충분하다고 판정한 집합 38건 가운데 A2는 15건만 거부했다.
- 최소 성공 조건을 A2 기준선과 비교하면 Adoption은 개선이 필요하고, FAR과 FRR은 경계값과 같다. 다른 기준선 중 최소 조건을 모두 만족한 것은 없다.

## 6. 자동 검증 결과

| 검증 항목 | 결과 |
|---|---|
| `ace_labels validate` | requirements 397/143 오류 0<br>coverage 1410/100 오류 0, 경고 0<br>sidecar 108/108 오류 0<br>counterfactual 100 오류 0 |
| `experiment_ace run` | 종료 코드 0 (A2 재현 통과) |
| 신규 테스트 | `test_ace_labels.py` 10, `test_experiment_ace.py` 8 → 18 passed |
| rag 전체 | 141 passed, 2 failed (기존 실패 `test_demo_agent_routing`, `test_evaluate_gt_live`) |
| backend 전체 | 267 passed, 7 skipped, 1 failed (기존 실패 `test_prompt_contains_the_customer_rag_v2_safety_contract`) |
| 보호 파일 sha256 10개 (A2, VOC Fallback, context, agent, GT 5개, Dev 캐시) | Phase 1 시작 전 값과 모두 일치 |
| evoc-gt worktree | 기존 미커밋 변경만 그대로 있음 |

## 7. 사람이 확인해야 할 라벨

전체 확장 라벨이 미검수 상태다. 아래 항목부터 검토하기를 권장한다.

1. **라벨 오류 의심 10건** (`label_error_review_dev.jsonl`)
   - 정답 추가 제안 5건: a54ef175ff, 7016c4ba9f (faq:63), c38dcab457 (faq:122), d49c457698 (faq:79), a503248a3a (faq:87)
   - 유지 3건: e39ba212e9, 06f01706d7, 63c25bde0b
     - 63c25bde0b는 Phase 1의 의심이 재확인 결과 해소되었다.
   - 보조 근거 1건: 27ed50ec73
   - KB 마스킹 문제 1건: 5473ec234a
   - 승인한 건만 overlay에 반영되고, 결과는 `label_set`으로 구분된다.
2. **기존 GT와 Coverage 판정이 엇갈리는 5건**
   - b929e1212b, cc34120659: clean인데 불충분으로 판정됨
   - 5ac76be3f1, e9589b0959: 혼합 채택인데 불충분으로 판정됨
   - 06f01706d7: 무응답 질문인데 충분으로 판정됨
3. **KB 내부 값 충돌 2건** (KB 문제 후보)
   - 5ffe2513b1: VIP 승급 기준이 문서마다 다르다 (18만 원 vs 20만 원).
   - 164c549321: 무료 피자 쿠폰 상한이 문서마다 다르다 (23,000원 vs 25,000원).
4. **판정 기준을 정해야 하는 사례**
   - 104c1e2362, ac66cac628: 개별 요청인데 절차나 이관 안내를 SUPPORTED로 판정함
   - 8b0705c65e: '비행기 스탬프'가 단종된 자석 쿠폰인지 현행 스탬프인지 모호함
   - 2177aa87c5: INTENT 코드 선택
   - 513493f2e4: 질문의 "넘으면"과 규정의 "이상" 차이
   - Counterfactual 원본 d4e8c6f391의 R4
   - Counterfactual 6537db93c4의 negation 기대값
5. **Sidecar 확인 필요 항목**
   - 메뉴명이 마스킹된 청크
   - 문장 중간에서 시작하는 청크 1개
   - 코드나 필드 목록만 있는 청크

## 8. 실행하지 못한 작업과 원인

- **ACE_R, ACE_RC, ACE_RCV, VERIFY_ALL의 수치가 없다.** 지시에 따라 본체를 구현하지 않았기 때문이다.
- **LLM 검증, 지연, 호출 비율을 측정하지 않았다.** Ollama에 연결할 수 없고(Tailscale 중지), 해당 알고리즘도 구현하지 않았다. 측정 인터페이스만 만들어 두었다.
- **라이브 ChromaDB 상태와 사이드카의 일치 여부를 확인하지 못했다.** 서버에 연결할 수 없어 `unverified`로 표시했다.
- **복수 문서 충족 평가셋이 비어 있다.** 주석 결과 `needed=true`가 0건이었다.
- **확장 라벨의 사람 검수와 평가자 간 일치도 측정은 하지 않았다.** 사용자 검토가 필요하다.
- **Blind Test 30건은 작성하지 않았다.** 독립 작성자가 필요하므로 절차와 스키마만 정의했다.
- **Test 95건은 열지 않았다.** 지시사항이다.

## 9. Phase 3 착수 조건

1. 7절 1–3번 항목에 대한 사용자 결정. 대상은 라벨 오류 10건, GT와 Coverage가 엇갈리는 5건, KB 값 충돌 2건이며, 승인한 것만 overlay에 반영한다.
2. Requirement 397개와 Coverage 셀 1410개의 표본 검수. 최소 20%, 계층별로 뽑는다. 검수 결과는 `review_status`와 검수자 정보로 남긴다.
3. 복수 문서 평가셋 보강. 정답 문서가 2개 이상인 Dev 질문 36건의 판정을 재검토하거나, 다중 근거 counterfactual을 추가한다.
4. 표 5의 기준선과 성공 조건을 Phase 3의 고정 비교 기준으로 쓴다.
5. Phase 3 구현은 `experiment_ace` 프로토콜을 따른다.
   - 게이트 입력은 질문, Top-5, 사이드카로 제한된다.
   - 결과 보고에는 counterfactual 결과와 실제 검색 기반 결과를 분리하고, 서비스 라우팅 회귀 5건을 함께 넣는다.
