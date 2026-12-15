# ACE-Gate Phase 3-B — Lite 통합 구현 및 일괄 성능 검증 보고서

> 범위: SEV를 제외한 ACE-Gate Lite 파이프라인을 구현하고 Dev 143문항(고정된 Dense Top-5)에서 오프라인으로 통합 평가했다.
> 이 문서는 Git 추적 대상이므로 질문 원문, KB 원문, 문항별 결과를 싣지 않는다. 원본 결과는 Git 제외 경로 `data/evaluation/runs/20261214T150000Z-ace-phase3b-lite/`에 있다.
> 표기 규칙:
> - **[측정]** 이번 실행에서 계산한 값
> - **[해석]** 측정값에 대한 분석자의 판단
> - **[추정]** 측정하지 않은 값의 근사
> - **[목표]** 지시서의 목표 후보치
>
> Test 95문항과 Blind 데이터는 열지 않았다. SEV와 LLM은 한 번도 호출하지 않았다.

---

## 0. 요약 (먼저 읽을 것)

| 구분 | A2 (운영) | MV 단일 임계값 | **Lite 최종 = FEG-LR(MV+SV-1) + CDC** |
|---|---|---|---|
| 자동 답변(SUFFICIENT만) Adoption / FRR / FAR | 0.596 / 0.391 / 0.296 | 0.866 / 0.114 / 0.287 | **0.766 / 0.216 / 0.155** |
| 후보(SUFFICIENT + UNCERTAIN) Adoption / FRR / FAR | – | – | 0.910 / 0.069 / 0.261 |
| UNCERTAIN 비율 | 0 | 0 | 0.132 |
| 평균 입력 컨텍스트 토큰 | 275.7 | 352.9 | 363.4 (전체 Top-5는 691.4) |

- 모든 값은 [측정], 10 seed × 5-fold CV 평균이다. A2는 학습이 없어 단일 값이다.
- 최종 Lite의 auto 오거부는 평균 18.8건이다. A2는 34건이다.
- 목표 후보 세 가지(Adoption ≥ 80%, FRR ≤ 20%, FAR ≤ 15%)는 **동시에 달성하지 못했다.** 각각 76.6%, 21.6%, 15.5%로 세 지표 모두 근소하게 미달이다.
- 같은 모델에서 auto FAR 상한을 0.20으로 두면 Adoption 0.863, FRR 0.117, FAR 0.211이다(§6).

---

## 1. 아키텍처

```
[기존 Guardrail / 라우팅 / 권한]               ← 변경 없음, ACE-Gate 앞단
        │
QRE-Lite(질의 보존 + 명시 제약 추출)  +  Dense Top-5(기존 검색, 변경 없음)
        │
MV matcher (BGE-M3 multi-vector, 문서 벡터 캐시)
        │
ECM 행(=Evidence Feature Matrix): 근거 1건당 1행
   ├ dense_cosine, mv_score, sv1_score            (측정 점수)
   ├ faq_structure, faq_question_mv, faq_answer_mv (Answerability-Lite)
   ├ query_value_constraints, query_value_in_evidence, constraint_relation,
   │  query_negation, evidence_constraints         (Constraint-Lite)
   └ official_eligible (build_official_context 단건 적용), truncated, failures, trace, versions
        │
FEG: 근거 점수 → 이중 임계값(t_low ≤ t_high) → SUFFICIENT / UNCERTAIN / INSUFFICIENT
        │
CDC: FEG 채택 근거 중 명백한 중복만 제거 → FEG 재판정, 판정이 바뀌면 제거 취소
        │
최종 근거 재확인: build_official_context(기존, 최대 5청크·6,000자)
        │
SUFFICIENT → 기존 생성 경로
UNCERTAIN  → (SEV 연결 지점, 이번 미연결) → 기존 Fallback/Handoff
INSUFFICIENT → 기존 Fallback/Handoff
```

### 모듈별 책임

| 모듈 | 하는 일 | 하지 않는 일 |
|---|---|---|
| QRE-Lite | 질의를 보존하고 명시 제약을 추출한다 | 질의를 거부하지 않는다 |
| MV matcher | 토큰 정렬 점수를 계산한다 | 정렬 결과를 근거 span으로 취급하지 않는다 |
| Constraint-Lite | 질문과 문서 양쪽의 제약을 추출하고 정규화하며 offset을 남긴다 | 값 사이의 관계를 확정하지 않는다 |
| ECM | 행마다 신호와 상태를 기록한다 | 판정하지 않는다 |
| FEG | 판정한다 | — |
| CDC | 근거를 고른다 | 최소 충분 집합을 주장하지 않는다 |

### 근거 단위 판단과 질문 단위 판단의 분리

- FEG 점수는 근거 단위의 적합도 추정치다.
- 질문 단위 판정은 이 점수들을 다음과 같이 결합해 따로 내린다.
  - 하나라도 t_low 이상 → 후보
  - 위험 신호가 없는 근거가 하나라도 t_high 이상 → SUFFICIENT

---

## 2. 채택 / 제외 기능

| 기능 | 운영 판정 경로 | 근거 [측정] |
|---|---|---|
| MV 점수 | 채택 | 3.0b에서 채택이 확정되었고, 모든 FEG의 기반이다 |
| SV-1(IDF 가중 MV) | **채택(관련도 보조 신호)** | 제거하면 auto Adoption이 R은 −5.1pp, LR은 −9.0pp 떨어진다(§5) |
| Dense 코사인(LR 특징) | **제외** | 제거해도 auto Adoption은 +0.2pp, FAR은 동일하다 |
| Constraint-Lite 위험 신호 | **판정에서 제외**, 추출은 ECM과 SEV 전달용으로 유지 | 질문에 수치가 있는 Dev 질문은 5/143뿐이다. 신호를 제거했을 때 R은 +0.7pp, LR은 −0.8pp로 효과가 없다 |
| Constraint 비교기 | 단독 함수와 단위 테스트까지만 구현 | 질문 값과 문서 값의 관계를 확정할 방법이 없다. 운영 경로에서 `constraint_relation`은 항상 UNKNOWN 또는 NOT_APPLICABLE이다 |
| Answerability-Lite(FAQ 질문부·답변부 MV) | **판정에서 제외**, ECM에는 기록 | 제거하면 auto Adoption이 R +2.3pp, LR +3.8pp **오른다**. 특징을 넣으면 오히려 나빠진다 |
| SV-2, 독립 Scope 판정 | 제외 | 확정된 결정 사항이다 |
| CDC(중복 제거) | 채택(선택 사항) | 판정 지표는 변하지 않고 토큰은 −1.9% 줄며, GT 보존율은 1.0이다(§10) |
| SEV | 미구현, handoff만 정의 | 지시사항이다 |

**주의 [해석]:** 위의 "채택/제외"는 같은 Dev CV 결과를 보고 정했다. 따라서 최종 설정(§3의 `-final`)의 수치에는 선택 편향에 따른 **낙관적 편향**이 있다. 보류된 데이터에서 다시 확인해야 한다. 제외 전 전체 특징 버전(FEG-R, FEG-LR)의 수치도 함께 싣는다.

---

## 3. A2 / Dense / MV / Lite 비교표 [측정]

- 평가 조건: Dev 143문항, 질문 단위 층화 5-fold × 10 seed.
- 표 칸 형식: 평균 [최소, 최대].
- 임계값 선택 규칙
  - **t_low:** Phase 3.0b와 같은 목적함수(학습 fold에서 FAR ≤ 0.2963, FRR ≤ 0.3908을 만족하는 후보 중 Adoption 최대)
  - **t_high:** 학습 fold에서 auto FAR ≤ 0.15를 만족하는 최소값
- 분모: Adoption 89(답변 가능), FRR 87(검색 성공), FAR 54(답변 불가).

### 3.1 단일 게이트 (UNCERTAIN 없음)

| Arm | Adoption | FRR | FAR | 근거 F1 | 평균 청크 | 평균 토큰 |
|---|---|---|---|---|---|---|
| A2 (단일 값) | 0.596 | 0.391 | 0.296 | 0.480 | 2.16 | 275.7 |
| Dense | 0.851 [0.820, 0.865] | 0.130 [0.115, 0.161] | 0.274 [0.241, 0.296] | 0.467 | 3.24 | 379.0 |
| MV | 0.866 [0.854, 0.876] | 0.114 [0.103, 0.126] | 0.287 [0.241, 0.315] | 0.512 | 2.83 | 352.9 |
| MV+SV-1 (3.2a joint) | 0.893 [0.865, 0.910] | 0.086 [0.069, 0.115] | 0.280 [0.241, 0.315] | 0.539 | 2.88 | 364.3 |

### 3.2 Lite (3단계 판정)

"자동"은 SUFFICIENT만 답변한 경우이고, "후보"는 SUFFICIENT와 UNCERTAIN을 모두 답변한 경우다.

| Arm | 자동 Adoption | 자동 FRR | 자동 FAR | 자동 F1 | UNCERTAIN | 후보 Adoption | 후보 FRR | 후보 FAR | 후보 F1 |
|---|---|---|---|---|---|---|---|---|---|
| FEG-R (전체 특징) | 0.656 [0.618, 0.708] | 0.329 | 0.165 | 0.444 | 0.200 | 0.894 | 0.085 | 0.291 | 0.537 |
| FEG-LR (전체 특징 7개) | 0.727 [0.697, 0.764] | 0.256 | 0.155 | 0.492 | 0.159 | 0.902 | 0.077 | 0.272 | 0.546 |
| FEG-R-final + CDC | 0.685 [0.652, 0.730] | 0.299 [0.253, 0.333] | 0.165 [0.148, 0.185] | 0.455 | 0.182 | 0.894 | 0.085 | 0.291 | 0.537 |
| **FEG-LR-final + CDC** | **0.766 [0.719, 0.798]** | **0.216 [0.184, 0.264]** | **0.155 [0.148, 0.167]** | 0.501 | 0.132 [0.091, 0.161] | 0.910 [0.910, 0.910] | 0.069 | 0.261 [0.222, 0.296] | 0.550 |

**근거 정밀도와 재현율 (CV 평균)**

| Arm | 후보 P | 후보 R | 자동 P | 자동 R |
|---|---|---|---|---|
| FEG-LR-final + CDC | 0.400 | 0.881 | 0.378 | 0.741 |
| FEG-R-final + CDC | 0.394 | 0.845 | 0.354 | 0.637 |

**정확도 검증:** 벡터화한 임계값 탐색과 백엔드 `feg.decide`의 학습 fold 결과가 FEG-R, FEG-LR, FEG-LR-final의 5개 fold 모두에서 일치했다(불일치 0).

**[해석]**
- 후보 기준에서 Lite의 Adoption과 FRR은 MV+SV-1 단일 게이트와 같은 수준이고, FAR은 조금 낮다.
- 단일 게이트 대비 Lite의 차이는 하나의 임계값을 둘로 나눈 데 있다.
  - 확실한 경우만 자동 답변한다.
  - 중간 구간은 UNCERTAIN으로 분리한다.
- 그 대가로 FAR을 0.28에서 0.155로 낮출 수 있었지만, Adoption은 0.89에서 0.77로 떨어졌다.

---

## 4. FEG-R vs FEG-LR [측정]

| 항목 | FEG-R-final | FEG-LR-final |
|---|---|---|
| 점수 | mean(MV, SV-1). SV-1이 없으면 MV만 사용 | 로지스틱 회귀(L2, C=1.0, 표준화). 특징은 MV와 SV-1, 학습 fold 안에서만 fit |
| 위험 신호 | 청크 truncation만 | 청크 truncation만 |
| seed 0 fold 0 가중치(표준화) | — | MV −0.62, SV-1 +2.28 |
| 자동 Adoption | 0.685 | 0.766 |
| 자동 FAR | 0.165 | 0.155 |
| UNCERTAIN 비율 | 0.182 | 0.132 |
| seed별 비교(LR − R) | — | Adoption은 10/10 seed에서 LR이 높고 평균 +8.1pp. FAR은 5개 seed에서 같고 5개 seed에서 LR이 낮으며, 평균 −0.9pp |
| 판정 + CDC 지연(문항당) | 평균 0.068ms, p95 0.047ms | 평균 0.020ms, p95 0.037ms |

**LR 해석상의 주의 [해석]**
- 학습 표본은 "학습 fold 질문의 Top-5 근거 1건"이다.
- 목표값은 "해당 문서가 사람이 검수한 GT 관련 문서 집합에 속함"이다.
- 즉 LR 출력은 **근거 관련도 추정치**이며, 답변 충분성 확률이 아니다.
- MV와 SV-1은 서로 강하게 상관되어 있다. MV 가중치가 음수로 나온 것은 공선성에서 생긴 대비 효과이므로, 가중치를 개별 해석하지 않는다.
- R과 LR의 차이는 사실상 두 점수를 어떤 비율로 섞느냐의 차이다. LR은 SV-1에 더 큰 비중을 둔다.

---

## 5. Ablation [측정]

자동 Adoption과 자동 FAR의 CV 평균이다. 기준은 각 계열의 "전체 특징" 버전이다.

| 변형 | R 자동 A | R 자동 FAR | LR 자동 A | LR 자동 FAR |
|---|---|---|---|---|
| 전체 특징 | 0.656 | 0.165 | 0.727 | 0.155 |
| − SV-1 | 0.605 | 0.163 | 0.637 | 0.172 |
| − Constraint | 0.663 | 0.165 | 0.719 | 0.155 |
| − Answerability | 0.679 | 0.165 | 0.765 | 0.159 |
| − Dense (LR만) | — | — | 0.729 | 0.155 |
| MV만 | 0.631 | 0.163 | 0.631 | 0.163 |
| **final** (SV-1만 남김) | **0.685** | 0.165 | **0.766** | 0.155 |
| final, CDC 끔 → 켬 | 0.685 → 0.685 | 같음 | 0.766 → 0.766 | 같음 |

**SV-1 효과의 일관성:** MV만 쓴 버전 대비 final의 자동 Adoption이 R은 10/10 seed에서 +5.4pp, LR은 10/10 seed에서 +13.5pp 높았다.

**[해석]**
- **SV-1만 일관되게 도움이 된다.**
- Answerability-Lite 특징은 해롭다.
  - FAQ 질문부 점수가 답변부보다 높다는 것이 오답 신호가 되지 못했다.
  - 정답 FAQ도 질문부가 사용자 질문과 더 비슷한 경우가 흔하다.
- Constraint는 대상 질문이 거의 없어서 측정되는 효과가 없다.

---

## 6. Risk-Coverage와 동일 운영점 비교

### 6.1 auto FAR 상한별 운영점 (CV, 임계값은 학습 fold에서 선택) [측정]

| t_high 선택 기준(학습 auto FAR ≤) | R-final A / FRR / FAR / UNC | LR-final A / FRR / FAR / UNC |
|---|---|---|
| 0.05 | 0.501 / 0.487 / 0.065 / 0.337 | 0.553 / 0.434 / 0.063 / 0.304 |
| 0.10 | 0.558 / 0.429 / 0.109 / 0.285 | 0.612 / 0.373 / 0.117 / 0.245 |
| **0.15 (기본)** | 0.685 / 0.299 / 0.165 / 0.182 | **0.766 / 0.216 / 0.155 / 0.132** |
| 0.20 | 0.802 / 0.179 / 0.217 / 0.087 | 0.863 / 0.117 / 0.211 / 0.048 |
| 0.2963 (A2 FAR) | 0.894 / 0.085 / 0.291 / 0.000 | 0.910 / 0.069 / 0.261 / 0.000 |

### 6.2 동일 FAR에서의 Adoption, 동일 Adoption에서의 FAR

이 값들은 전체 Dev에서 임계값을 훑은 **기술적(in-sample) 운영 곡선**이며 CV 추정치가 아니다. LR 점수는 seed 0의 out-of-fold 점수를 썼고, fold마다 모델이 다르다.

| 점수 | AURC ↓ | A @ FAR ≤ 0.15 | A @ FAR ≤ 0.2963 | FAR @ A ≥ 0.5955(A2) | FAR @ A ≥ 0.80 | FRR @ FAR ≤ 0.15 |
|---|---|---|---|---|---|---|
| Dense | 0.162 | 0.596 | 0.865 | 0.148 | 0.204 | 0.391 |
| MV | 0.153 | 0.596 | 0.876 | 0.148 | 0.204 | 0.391 |
| FEG-R 점수 | 0.147 | 0.685 | 0.921 | 0.111 | 0.185 | 0.299 |
| FEG-LR-final 점수 | **0.140** | **0.809** | 0.921 | 0.111 | **0.148** | **0.172** |

비교 기준인 A2는 Adoption 0.596, FAR 0.296이다.

**[해석]**
- A2와 같은 FAR(0.296)에서는 Lite 계열이 Adoption 0.89~0.92를 얻는다(CV 기준 0.894~0.910).
- A2와 같은 Adoption(0.596)에서는 FAR을 0.11~0.12로 낮출 수 있다.
  - in-sample 곡선 기준 0.111
  - CV 기준 LR-final@0.10: Adoption 0.612, FAR 0.117
- in-sample 곡선에서 LR-final은 FAR ≤ 0.15에서 Adoption 0.809에 이르지만, CV에서는 0.766이다. 이 차이가 임계값 일반화 손실이다.

---

## 7. Counterfactual과 Cross-document [측정, 라벨은 미검수 초안]

### 7.1 Counterfactual (100건)

- 각 변형에는 원 질문이 held-out된 fold의 임계값과 모델을 적용했다.
- 칸 형식: seed 0 판정 수 (10 seed 평균 비율).

| 유형(20건씩) | FEG-LR-final: SUFF / UNC / INSUF | FEG-R-final: SUFF / UNC / INSUF |
|---|---|---|
| original (기대: 충분) | 18 / 2 / 0 (0.905 / 0.095 / 0.0) | 17 / 3 / 0 (0.755 / 0.245 / 0.0) |
| target_change | 12 / 4 / 4 (0.575 / 0.255 / 0.17) | 11 / 4 / 5 (0.55 / 0.18 / 0.27) |
| condition_change | 14 / 5 / 1 (0.73 / 0.21 / 0.06) | 12 / 7 / 1 (0.63 / 0.295 / 0.075) |
| └ 잠정 A 그룹(실제 근거 부족, 10건) | 6 / 3 / 1 | 5 / 4 / 1 |
| info_removal | 11 / 3 / 6 (0.535 / 0.165 / 0.30) | 10 / 3 / 7 (0.485 / 0.165 / 0.35) |
| negation_change | 19 / 0 / 1 (0.895 / 0.055 / 0.05) | 17 / 2 / 1 (0.835 / 0.115 / 0.05) |

**[해석]**
- 불일치 변형 80건 중 절반 이상이 자동 답변(SUFFICIENT)된다.
- 관련도 기반 Lite는 다음 경우를 거의 구분하지 못한다. 이는 3.2a와 condition-change 추가 평가의 결론과 같다.
  - 대상이나 조건이 바뀌었지만 주제는 그대로인 경우
  - 부정이 바뀐 경우
- 이 판정은 SEV의 몫이다.
- 이 결과는 합성되었고 검수되지 않은 데이터에서 나온 것이므로, 운영 성능으로 보지 않는다.

### 7.2 Cross-document xdoc v0.1 (40건)

조건:
- 임계값과 모델은 Dev 전체로 fit했다.
- 풀은 검색 결과가 아니라 구성한 것이다.
- 메타데이터가 없는 18행(합성 9건 포함)은 실험을 위해 eligible로 가정했다.

| 유형 | FEG-LR-final+CDC 판정 | FEG-R-final+CDC 판정 |
|---|---|---|
| A 결합 시 충분 (기대: SUFF) | SUFF 9, UNC 1 | SUFF 7, UNC 3 |
| B 결합 불가 (기대: INSUF 7, UNC 3) | SUFF 9, INSUF 1 | SUFF 8, UNC 1, INSUF 1 |
| C 충돌 (기대: UNC) | SUFF 10 | SUFF 9, UNC 1 |
| D 단일로 충분 (기대: SUFF) | SUFF 9, UNC 1 | SUFF 8, UNC 2 |
| CDC 후 기대 최소 집합 보존 | 19/20 | 18/20 |

**[해석]**
- Lite는 결합 불가(B)와 충돌(C)을 구분하지 못한다. 기대 판정이 UNCERTAIN 또는 INSUFFICIENT인 20건 중 LR-final은 19건, R-final은 17건을 SUFFICIENT로 판정했다.
- 그 원인은 다음과 같다.
  - 근거 단위 관련도만으로는 문서 사이의 적용 범위 차이나 값의 충돌을 볼 수 없다.
  - CDC는 서로 다른 조건값을 가진 청크를 지우지 않도록 설계했지만, 충돌을 탐지하지는 않는다.
- CDC가 A 유형의 문서 수를 줄인 경우는 없다(평균 LR-final 2.0 → 2.0, R-final 1.9 → 1.9).

---

## 8. A2 대비 오거부 감소 [측정]

| 항목 | A2 | MV+SV-1 단일 | Lite-LR-final 자동 | Lite-LR-final 후보 |
|---|---|---|---|---|
| 오거부(검색 성공 87건 중) | 34 | 7 (seed 0) | 평균 18.8 [16, 23] | 평균 6.0 [6, 6] |
| seed 0 전이(A2 → Lite 자동) | — | — | false_rejection→채택 22, 채택→false_rejection 7 | false_rejection→채택 29, clean→false_rejection 1 |

- 오거부는 A2 대비 자동 기준 약 45%, 후보 기준 약 82% 줄었다.
- 자동 기준에서 아직 남은 오거부(약 19건)의 대부분은 점수가 t_low와 t_high 사이라서 UNCERTAIN으로 간 경우다.
  - seed 0 기준 검색 성공 질문 중 UNCERTAIN 13건, INSUFFICIENT 5건
- **[해석]** 남은 오거부를 줄이는 방법은 두 가지다.
  - SEV가 UNCERTAIN을 검증하는 것
  - t_high를 낮추는 것. 이 경우 FAR이 함께 오른다(§6.1).

---

## 9. 오수용(FAR) 변화 [측정]

| 항목 | A2 | MV 단일 | Lite-LR-final 자동 | Lite-LR-final 후보 |
|---|---|---|---|---|
| 오수용(답변 불가 54건 중) | 16 | 15.5 (평균) | 평균 8.4 [8, 9] | 평균 14.1 [12, 16] |
| FAR | 0.296 | 0.287 | 0.155 | 0.261 |

**"낮은 점수 → UNCERTAIN" 구조의 한계 [측정 + 해석]**
- seed 0에서 LR-final이 SUFFICIENT로 자동 답변한 78건 중 9건이 답변 불가 질문이다(오수용).
- 이 9건은 점수가 높기 때문에 UNCERTAIN으로 가지 않는다. 그래서 SEV가 연결되더라도 **SEV는 이 오수용을 보지 못한다.** SEV는 UNCERTAIN만 받기 때문이다.
- UNCERTAIN 19건의 구성은 검색 성공 13건, 답변 불가 6건이다. 사유는 모두 `score_between_thresholds`다.
- 높은 점수로 생기는 오수용(주제는 맞지만 범위나 조건이 다른 경우)은 Counterfactual과 xdoc에서 확인한 실패 양상과 같다.

---

## 10. 토큰 절감과 GT 보존 [측정]

토큰 수 계산 기준:
- 토크나이저는 bge-m3다(생성 LLM 토크나이저가 아니다).
- 기존 `build_official_context`가 실제로 선택한 청크만 센다.
- 선택이 비어 있지 않은 질문만 평균에 넣는다.

| 구성 | 평균 청크 | 평균 토큰 | 전체 Top-5 대비 |
|---|---|---|---|
| 전체 Top-5 (모두 공식 근거) | 5.00 | 691.4 | — |
| A2 선택 | 2.16 | 275.7 | −60.1% |
| FEG-LR-final 선택 (CDC 없음) | 2.92 | 370.5 | −46.4% |
| FEG-LR-final 선택 + CDC | 2.85 | 363.4 | −47.4% |

- CDC 자체의 추가 절감은 청크 −2.5%, 토큰 −1.9%다.
- seed 0 기준 제거 내역:
  - 같은 문서의 후속 청크 3건
  - 근접 중복(dense cos ≥ 0.95이고 제약 시그니처가 같은 경우) 4건
  - 텍스트 포함 관계 0건
  - 판정이 바뀌어 제거를 취소한 경우 0건
- GT 보존: CDC 전 후보에 GT 문서가 있던 질문은 CDC 후에도 모두 GT 문서를 유지했다(seed 0 81/81, 10 seed 모두 1.0).
- **[해석]**
  - 토큰 절감의 대부분은 FEG의 근거 선택(t_low 필터)에서 나온다.
  - CDC는 보수적 규칙 때문에 효과가 작다. 다른 조건이나 예외를 담은 청크는 지우지 않기 때문이다.
  - 이 규칙 기반 CDC로는 MMR이나 부분집합 탐색을 정당화할 근거가 없었다. 중복 자체가 적다.

---

## 11. 지연과 자원 [측정, CPU fp32, Apple M4]

| 단계 (문항당) | 평균 | p95 |
|---|---|---|
| QRE-Lite(질의) | 0.04ms | 0.05ms |
| MV 질의 인코딩(추가 forward 1회) | 92.5ms | 102.2ms |
| Top-5 특징 계산(정렬, SV-1, FAQ 분할 점수, 제약, 적격성) | 0.77ms | 0.92ms |
| FEG + CDC (LR-final) | 0.020ms | 0.037ms |
| **Lite 추가 지연 합계** | **약 93ms** | **약 103ms** |
| 참고: A2 게이트 자체 | 0.09ms | 0.16ms |
| 문서 측 사실 추출(색인 시 1회, 청크당) | 0.14ms | 0.44ms |

- 메모리: 피크 RSS 2.48GB. 이는 실험 프로세스가 CPU에 모델을 따로 올렸기 때문이다.
- 운영에서는 Phase 3.2a에서 확인한 대로 기존 `BgeM3Embedder`의 모델 인스턴스를 공유할 수 있다(가중치 추가 메모리 0).
- **[측정, 3.2a 참조]** MPS에서 MV 질의 인코딩은 52ms다.
- MV 문서 캐시는 Dev 200청크 기준 93.6MB(float32)다.
- **[추정]** KB 전체 청크로 확장한 크기는 측정하지 않았다.

---

## 12. 변경 파일

모두 새 파일이며 아직 커밋하지 않았다. A2, 운영 경로, 검색기, Chroma, GT, VOC, LLM 서빙과 프롬프트는 수정하지 않았다(`git diff HEAD -- backend rag/app` 결과 없음).

| 파일 | 내용 |
|---|---|
| `backend/app/ai/evidence_gate/ecm.py` | ECM(Evidence Feature Matrix) 계약. FeatureStatus는 MEASURED / NOT_APPLICABLE / UNKNOWN / UNSUPPORTED / FAILED, FeatureKind는 score / fact / estimate |
| `backend/app/ai/evidence_gate/constraint_lite.py` | 양측 제약 추출, 값 존재 여부, 관계 확정이 필요한 비교기(SATISFIED / UNSATISFIED / UNKNOWN / NOT_APPLICABLE), CDC용 시그니처 |
| `backend/app/ai/evidence_gate/answerability_lite.py` | FAQ 질문부·답변부 분할(offset 기준)과 특징 상태 |
| `backend/app/ai/evidence_gate/feg.py` | FEG-R 점수와 위험 신호, LR 추론(`LogisticModel`), 3단계 결정(`decide`) |
| `backend/app/ai/evidence_gate/cdc.py` | 중복 제거, 재판정, 제거 취소, 제거·유지 사유 기록 |
| `backend/app/ai/evidence_gate/sev_handoff.py` | FEG→SEV handoff와 책임 경계(`apply_sev_verdict`). LLM 호출 없음 |
| `rag/evaluation/ace/lite_features.py` | ECM 행 생성(Dev, CF, xdoc). MV 점수는 3.2a와 일치(815쌍, 최대 차이 0), dense는 3.0b와 일치(최대 차이 3e-7) |
| `rag/evaluation/ace/lite_benchmark.py` | 통합 평가, CV, ablation, RC, CF, xdoc, SEV handoff 통계 |
| `backend/tests/test_evidence_gate_lite.py`, `rag/tests/test_lite_benchmark.py` | 신규 테스트 16개 + 4개 |

**작업 충돌 처리**
- 작업 중에 다른 세션이 `backend/app/ai/evidence_gate/sev/` 패키지(LLM 기반 SEV)를 만들었다.
- 처음에 만든 `evidence_gate/sev.py`가 이 패키지와 이름이 겹쳐서, 내 파일을 `sev_handoff.py`로 옮기고 `sev.py`는 삭제했다. `sev.py`는 이번 세션에서 직접 만든 파일이다.
- 다른 세션의 파일은 수정하지 않았다.
- handoff의 `request_fields()`는 그 패키지의 `SevRequest` 필드명(`query_id`, `query`, `evidence`, `ecm_signals`, `uncertain_reasons`, `explicit_conditions`)에 맞췄다. 다만 패키지를 import하지 않으므로 서로 결합되어 있지 않다.

**실시간 통합 / Feature flag: 이번에 하지 않았다.** 남은 작업은 다음과 같다.
1. `BgeM3Embedder`에서 MV 인코더를 공유하는 공개 접근자를 추가한다. 현재는 private `_model`이다.
2. 운영 KB 전체에 대한 MV 문서 캐시를 만들고, 무효화 정책을 정한다.
3. Agent의 A2 게이트 자리에 `ACE_GATE_MODE ∈ {a2, lite}` 플래그로 분기를 추가한다. 기본값은 `a2`다.
4. FEG 임계값과 LR 가중치를 버전 파일로 둔다.
5. UNCERTAIN을 기존 Fallback/Handoff로 연결한다.

1번과 3번은 운영 코드를 바꾸는 일이므로 이번 지시 범위(운영 코드 변경 금지)에 따라 보류했다.

---

## 13. 테스트 [측정]

| 범위 | 결과 |
|---|---|
| 신규 backend `test_evidence_gate_lite.py` | 16 passed |
| 신규 rag `test_lite_benchmark.py` | 4 passed |
| rag 전체 | 194 passed, 2 failed(기존: `test_demo_agent_routing`, `test_evaluate_gt_live`) |
| backend 전체 | 409 passed, 7 skipped, 1 failed(기존: `test_prompt_contains_the_customer_rag_v2_safety_contract`) |

신규 테스트가 다루는 내용:
- ECM: 결측 상태 5종 구분, 직렬화 왕복
- Constraint-Lite: 비교기는 관계가 확정된 경우에만 동작
- FAQ 분할 상태
- FEG: 3단계 판정, 위험 신호는 판정을 막을 뿐 거부하지 않음, 적격성이 없는 근거 제외
- CDC: 다른 조건을 담은 청크 유지, 판정이 바뀌면 제거 취소
- SEV 미연결 경로와 책임 경계
- 백엔드와 벡터화 계산의 일치

**고객·관리자 정책 회귀:** 기존 admin, guardrail, 권한 테스트는 모두 통과했다. 실패 3건은 이번 작업 전부터 있던 것이며, 수정하지 않았다.

**보호 확인**
- 보호 파일 10개의 체크섬이 일치한다(A2, VOC fallback, context, agent, GT 5종, dense cache).
- Phase 2 라벨 8개의 해시가 3.0b 매니페스트와 일치한다.
- xdoc v0.1 해시가 동결 값과 일치한다.
- Test 파일은 열지 않았다(러너가 거부한다).

---

## 14. 한계

1. **선택 편향:** 최종 특징 선택(SV-1만 유지)을 같은 Dev CV를 보고 했다. 보류 데이터에서 재확인이 필요하다.
2. **소표본:** Dev는 143문항이고 FAR 분모는 54다. FAR 1건이 1.85pp에 해당하므로, 0.15와 0.155의 차이는 1건 미만 수준이다.
3. **LR 학습 목표:** 목표는 문서 관련도(GT)이며 답변 충분성이 아니다. "관련 있는 문서가 있다"를 "답할 수 있다"로 해석하지 않는다.
4. **Constraint-Lite:** 질문에 숫자가 있는 경우가 5/143뿐이라 효과를 평가할 수 없다. 질문 값과 문서 값의 관계 확정은 구현하지 않았고, 이번 범위에서는 할 수 없다.
5. **Answerability-Lite:** 효과가 음수다. 질문부와 답변부의 대비는 이 KB에서 유효한 신호가 아니었다.
6. **높은 점수의 오수용과 의미 불일치:**
   - 대상 변경, 조건 변경, 부정, 결합 불가, 충돌을 Lite는 거의 구분하지 못한다.
   - UNCERTAIN은 "점수가 중간인 경우"만 잡기 때문에, SEV가 연결되더라도 점수가 높은 불일치는 SEV로 가지 않는다(§9).
7. **토큰:** bge-m3 토크나이저 기준이며 생성 모델 토큰과 다를 수 있다. 평균의 분모는 선택이 비어 있지 않은 질문이라 arm마다 다르다.
8. **xdoc:** 구성된 풀이고 미검수 라벨이며, 18행의 적격성을 가정했다.
9. **오프라인 평가만 했다:** 실시간 경로의 지연(MPS, 동시 요청)과 생성 결과의 품질은 측정하지 않았다.

---

## 15. 다음 SEV 단계 제안

1. **SEV 입력 범위 결정이 필요하다.**
   - 현재 경계는 "UNCERTAIN만 SEV로"다. 이 경우 §9의 높은 점수 오수용은 잡히지 않는다.
   - 대안은 다음과 같다. 대안 (b)의 비용은 [추정]이며 측정하지 않았다.

     | 대안 | 대상 | 규모 |
     |---|---|---|
     | (a) UNCERTAIN만 | 현행 | Dev 13% |
     | (b) SUFFICIENT 일부 표본까지 | 확대 | SUFFICIENT 54%까지, 지연·비용 증가 |
     | (c) t_high를 낮춰 UNCERTAIN을 키움 | 확대 | §6.1의 운영점 표 참조 |

2. handoff 계약 `sev_handoff.SevHandoff.request_fields()`는 SEV 패키지의 `SevRequest`와 필드명이 같다. 어댑터는 생성자 호출 한 줄이다.
   - 전달 내용: 공식 후보만, ECM 신호(상태 포함), UNCERTAIN 사유, 질문의 명시 조건, 값 불일치 후보 id
3. SEV의 SUFFICIENT는 전달받은 후보 id를 인용할 때만 받아들인다. 이미 구현과 테스트를 마쳤다.
4. SEV 평가는 Dev UNCERTAIN 집합(seed 0 기준 19건)과 CF, xdoc에서 시작하고, 판정이 바뀐 문항을 사람이 검수하는 것을 권한다.

---

## 16. 교수님 보고용 검증된 정량 요약

**전제:** 모든 값은 [측정]이다.
- Dev 143문항, 사람이 검수한 GT, 고정 Dense Top-5
- 질문 단위 5-fold × 10 seed CV이고 임계값·모델은 학습 fold에서만 fit했다
- Test와 Blind는 열지 않았다

- 운영 기준선 A2: Adoption 59.6%, FRR 39.1%, FAR 29.6%.
- **ACE-Gate Lite(MV + SV-1, 로지스틱 FEG, CDC), 자동 답변 기준:** Adoption **76.6%** (seed 범위 71.9~79.8), FRR **21.6%**, FAR **15.5%**, UNCERTAIN 13.2%.
  - A2 대비: Adoption +17.0pp, FRR −17.5pp, FAR −14.1pp
  - 오거부: 34건 → 평균 18.8건
  - 오수용: 16건 → 평균 8.4건
- 같은 Lite에서 SUFFICIENT와 UNCERTAIN을 모두 후보로 볼 때: Adoption 91.0%, FRR 6.9%, FAR 26.1%. 이는 SEV가 UNCERTAIN을 완벽히 처리한다고 가정한 상한이며, 운영 성능이 아니다.
- **목표 후보(80 / 20 / 15)는 동시에 달성하지 못했다.** 달성 가능한 운영점:
  - FAR 15% 수준: Adoption 77%
  - FAR 21% 허용 시: Adoption 86%, FRR 11.7%
- 입력 컨텍스트: 전체 Top-5 대비 토큰 −47.4%(691 → 363). GT 근거 보존율 100%.
- 추가 지연: 약 93ms/문항(CPU, MV 질의 인코딩이 대부분). 판정과 근거 선택은 0.1ms 미만이다.
- 기능 기여: SV-1만 일관되게 기여한다(10/10 seed에서 +13.5pp). Answerability-Lite와 Constraint-Lite는 효과가 없거나 해로워서 판정에서 제외했다.
- 한계: 조건·대상 변경, 결합 불가, 충돌 사례(미검수 합성 데이터)는 Lite가 거의 구분하지 못한다. 이는 다음 단계 SEV의 과제다.
