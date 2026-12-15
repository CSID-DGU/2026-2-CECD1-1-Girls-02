# ACE-Gate Phase 3.0b — Semantic Matcher 벤치마크

> 범위: ECM에 쓸 Semantic Matcher 후보 기술을 비교하는 실험만 수행했다. ACE-Gate 본체, ECM 운영 코드, SEV, Local LLM은 구현하지 않았다.
> 데이터: Dev 143문항과 고정 Dense Top-5 캐시만 사용했다. Test 95문항은 열지 않았다.
> 이 문서는 Git 추적 대상이므로 질문 원문과 KB 원문을 싣지 않는다. 사례는 ID와 요약으로만 기술한다.
> 원문 결과는 Git 제외 경로 `data/evaluation/runs/20261214T180000Z-ace-phase3-matcher/`에 있다.

## 1. 실험 조건

| 항목 | 값 |
|---|---|
| 입력 | 질문 원문과, 캐시된 Top-5 청크 원문만 사용(GT·라벨은 채점에만 사용) |
| 게이트 | `matcher score ≥ 임계값` 청크를 검색 순위 순서로 유지한 뒤, 변경하지 않은 `build_official_context`로 공식 문서 자격을 판정(Phase 2와 동일) |
| 제외 | Scope·Constraint Validator, Cross-document Coverage, FEG, LLM·SEV, 가드레일 |
| 분모 | Adoption /89, FRR /87, FAR /54 (Phase 2와 동일, `variant_metrics` 재사용) |
| 하드웨어 | Apple M4(10코어), RAM 24GB, CPU 추론(torch 2.15, 스레드 4), fp32, Top-5를 한 번에 배치 처리 |
| A2 재현 | 143/143 일치, 53/89 · 34/87 · 16/54 |

### 라벨 근거 구분

| 구분 | 대상 | 표기 |
|---|---|---|
| 검수 GT | GT relevant document ids. 청크 정답 기준은 "해당 청크의 문서가 GT relevant인가" | 핵심 지표 |
| 잠정(미검수) | Phase 2 Coverage·Counterfactual 초안, Phase 1 실패 유형 주석 | `provisional` |

Coverage 셀을 청크 클래스로 바꾸는 규칙(잠정)은 다음과 같다. Requirement 라벨을 질문-문서 정답으로 단순 변환하지 않는다.

| 클래스 | 정의 |
|---|---|
| sufficient | 필수 `must_cover` 요구사항을 이 청크 하나가 모두 SUPPORTED 하고, `must_not_conflict` 요구사항에 CONFLICT가 없음 |
| topic_only | sufficient가 아니고, INTENT는 미지원이며, ENTITY가 1개 이상 지원됨 |
| partial | sufficient·topic_only가 아니고, 필수 요구사항이 1개 이상 지원됨 |
| unsupported | 지원되는 필수 요구사항이 없음 |
| entity_mismatch / condition_mismatch | 해당 유형의 셀이 CONFLICT이거나 `scope_mismatch`이면서 sufficient가 아님 |

### 임계값 선정

- **목적함수:**
  1. 튜닝 질문에서 FAR ≤ 0.2963이고 FRR ≤ 0.3908인 후보 가운데 Adoption이 최대인 값을 고른다. 동률이면 FAR이 낮은 쪽, 그다음 중앙 후보를 고른다.
  2. 조건을 만족하는 후보가 없으면 Adoption − FAR이 최대인 값을 고른다.
- **후보 임계값:** 관측된 점수 사이의 모든 중간값. 0.5나 0.7 같은 고정값은 쓰지 않았다.
- **교차 검증:** 질문 단위 5-fold, 층화(답변 불가 / 검색 성공 / 검색 실패), 10회 반복. 한 질문의 Top-5 청크는 항상 같은 fold에 들어간다.
- **Counterfactual:** 원본 질문이 held-out된 fold의 임계값을 적용한다. 같은 질문에서 나온 변형은 같은 그룹이다.
- **전체 Dev 임계값:** 같은 데이터로 선정하고 적용한 참고값이다. 일반화 성능으로 해석하지 않는다.

## 2. 모델

| 후보 | 모델 / revision | 크기(디스크) | 라이선스 | 비고 |
|---|---|---|---|---|
| Baseline 2 Dense | `BAAI/bge-m3` `5617a9f6…` | 2,168MB(공유) | MIT | 검색에 쓰는 가중치 그대로. 재계산 점수와 캐시 점수 일치(1/(1+L2²) 단조 변환) |
| Candidate 2 Multi-vector | 같은 BGE-M3(`colbert_linear.pt` 포함) | 추가 모델 없음 | MIT | FlagEmbedding 1.4.2 `colbert_score`. 직접 계산한 값과 공식 값이 일치(테스트·런타임 확인) |
| Candidate 1-a MRC | `deepset/xlm-roberta-base-squad2` `a5fab990…` | 1,058MB | CC-BY-4.0 (base MIT) | SQuAD 2.0(무응답 포함) 학습, 카드 기준 EM 73.9 / F1 77.1. 한국어 평가는 없음(cross-lingual zero-shot) |
| Candidate 1-b MRC | `HoGeeny/klue-qa-model` `ff37f084…` / `checkpoint-2407` | 420MB | CC-BY-SA-4.0 (base klue/bert-base) | KLUE-MRC 1 epoch. 카드에 EM/F1과 무응답 처리 기술이 없음(trainer_state에는 eval_loss만 있음) |

조사했지만 채택하지 않은 체크포인트도 있다. KLUE-MRC/KorQuAD 미세조정 모델 다수가 해당한다(`monologg/koelectra-*-korquad`, `*/klue-mrc_koelectra_qa_model` 등).

- 카드·라이선스·평가가 없거나 KorQuAD v1 기반이다. KorQuAD v1은 무응답 학습 데이터가 아니다.
- 무응답 검증 체크포인트가 필요했으므로 SQuAD2 다국어 모델을 1-a로 추가했다.
- 1-b는 무응답 학습 여부를 확인할 수 없다. 따라서 `answerability_score`를 원시 best span score로만 보고하며, 무응답 확률로 해석하지 않는다.

## 3. PoC (27문항)

선정 규칙은 결정론적이다(`select-poc`). 층별로 ID 정렬 순서상 처음 나오는 문항을 고른다.

| 층 | 수 | 근거 |
|---|---|---|
| 표현 불일치 | 4 | Phase 1: lexical_mismatch / function_term_threshold / category_taxonomy_mismatch, A2 FR |
| 주제만 동일 | 3 | topical_not_answer |
| 상품·브랜드 불일치 | 3 | target_mismatch / entity_hierarchy |
| 요청 행위 불일치 | 3 | generic_term_overlap 등, A2 FA |
| 숫자·조건 불일치 | 3 | numeric / channel / condition |
| 부정·예외 | 2 | Phase 2 NEGATION 또는 negative polarity 요구사항 |
| 부분 근거 | 3 | partial_coverage / multi_document / subspan |
| 정상 답변 | 3 | Phase 2 control_clean |
| 무응답 | 3 | Phase 2 control_correct_rejection |

ID 목록은 Git 제외 경로의 `poc-selection.jsonl`에 있다.

| 지표 (PoC) | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|
| 실행 | 정상 | 정상 | 정상 | 정상 |
| 청크 AUROC (GT) | 0.797 | **0.833** | 0.706 | 0.717 |
| 청크 AUROC (sufficient, 잠정) | 0.839 | **0.873** | 0.746 | 0.695 |
| 무응답 질문 청크를 모델 자체 규칙으로 무응답 판정 | – | – | 50/50 | 검증 불가 |
| 모델 자체 규칙 적용 시 Adoption | – | – | 6/17 | – |
| best span이 원문에 그대로 존재 | – | – | 135/135 | 135/135 |
| Top-5 배치 평균(ms) | 94 | 91 | 229 | 225 |
| 판정 | Baseline | **PASS** | **CONDITIONAL** | **CONDITIONAL** |

판정 근거는 다음과 같다.

- **Multi-vector (PASS):**
  - 기존 가중치를 그대로 쓴다.
  - Dense보다 구분력이 높다.
  - 추가 지연이 거의 없다.
- **MRC 두 모델 (CONDITIONAL):**
  - 근거 구간은 유효하다.
  - 대상·조건 불일치 청크를 잘 거부한다(PoC 잠정: XLM-R entity 5/7, condition 4/5).
  - 반면 전체 구분력과 recall이 낮다.
  - 추가 비용이 작으므로 Dev 전체 평가를 진행했다. 1-b는 무응답 미검증 상태로 평가했다.

## 4. Dev 143 결과 — 검수 GT 기준

### 4.1 교차 검증 (seed 0 pooled out-of-fold, 괄호 안은 10회 반복 평균 [최소–최대])

| 지표 | A2 | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|---|
| Adoption | 53/89 = 0.596 | 77/89 = 0.865 (0.851 [0.820–0.865]) | 76/89 = 0.854 (**0.866** [0.854–0.876]) | 56/89 = 0.629 (0.626) | 18/89 = 0.202 (0.202) |
| FRR | 34/87 = 0.391 | 10/87 = 0.115 (0.130) | 11/87 = 0.126 (**0.114**) | 31/87 = 0.356 (0.360) | 69/87 = 0.793 |
| FAR | 16/54 = 0.296 | 14/54 = 0.259 (**0.274** [0.241–0.296]) | 16/54 = 0.296 (0.287 [0.241–0.315]) | 15/54 = 0.278 (0.300 [0.259–0.333]) | 4/54 = 0.074 (0.032) |
| Evidence P / R / F1 (문서 단위) | 0.407 / 0.585 / 0.480 | 0.347 / 0.813 / 0.487 (F1 0.467) | 0.374 / 0.805 / **0.510** (F1 **0.512**) | 0.356 / 0.545 / 0.431 | 0.610 / 0.203 / 0.305 |
| 답변 가능 질문당 평균 선택 문서 수 | 1.72 | 2.73 | 2.52 | 1.75 | 0.40 |
| No-answer P / R (질문 단위) | 38/60 / 38/54 | 40/52 / 40/54 | 38/50 / 38/54 | 39/61 / 39/54 | 50/116 / 50/54 |
| Phase 2 최소 조건 (seed 0) | – | 3/3 충족 | 3/3 충족 (FAR이 경계값) | 3/3 충족 | Adoption·FRR 미달 |
| fold 임계값 | – | 0.583–0.596 (cos) | 0.552–0.579 | −3.69 ~ −3.24 | 4.05–5.36, 5 fold 모두 조건 불충족 |

지표 정의는 다음과 같다.

- **Evidence P/R/F1:**
  - tp = 선택 ∩ relevant.
  - fp = 선택 − relevant. 답변 불가 질문에서 선택한 문서와, GT에 라벨이 없는 관련 문서를 포함한다.
  - fn = (relevant ∩ Top-5) − 선택.
  - Dense와 MV는 문서를 더 많이 선택하므로 precision이 A2보다 낮다. 일부는 라벨 누락의 영향이다(Phase 1 accepted_with_unlabeled 28건).
- **FAR:** Dense와 MV 모두 목적함수 제약(≤ 0.2963) 근처에 붙어 있다. 반복에 따라 MV는 0.315까지 올라간다.

### 4.2 청크 단위 구분력과 질문 단위 paired bootstrap (2,000회)

| 비교 | AUROC (GT) | 차이 | 95% CI |
|---|---|---|---|
| Multi-vector − Dense | 0.844 vs 0.817 | **+0.027** | [+0.011, +0.045] |
| MRC XLM-R − Dense | 0.728 vs 0.817 | −0.090 | [−0.145, −0.038] |
| MRC KLUE − Dense | 0.725 vs 0.817 | −0.092 | [−0.157, −0.032] |
| MRC XLM-R − Multi-vector | 0.728 vs 0.844 | −0.117 | [−0.169, −0.068] |

AUPRC는 Dense 0.586, MV 0.586, XLM-R 0.402, KLUE 0.426이다. 양성 비율은 127/715 = 0.178이다.

**보완성(탐색적):** MV가 채택한 청크(276개)만 놓고 다시 구분해 보면 AUROC가 XLM-R 0.621, KLUE 0.640, Dense 0.658이다. MRC를 두 번째 단계로 붙여도 얻는 신호는 약하다.

### 4.3 전체 Dev 임계값 (참고, 같은 데이터로 선정하고 적용)

| | 임계값 | Adoption | FRR | FAR |
|---|---|---|---|---|
| Dense | cos 0.5836 (캐시 점수 0.5456) | 77/89 | 10/87 | 15/54 |
| Multi-vector | 0.5683 | 78/89 | 9/87 | 16/54 |
| MRC XLM-R | −3.571 | 58/89 | 29/87 | 16/54 |
| MRC XLM-R 모델 자체 규칙(0) | 0 | 24/89 | 63/87 | 2/54 |
| MRC KLUE | 5.140 (조건 불충족) | 19/89 | 68/87 | 1/54 |

## 5. 잠정 라벨 기반 결과 (미검수)

전체 Dev 임계값에서 측정한 청크 단위 결과다. 청크는 100문항 × Top-5 = 500개이며, sufficient 84 / partial 9 / topic_only 25 / unsupported 382로 나뉜다.

| 지표 | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|
| sufficient vs 나머지 AUROC | 0.796 | **0.831** | 0.738 | 0.655 |
| sufficient 채택 | 71/84 | **74/84** | 51/84 | 12/84 |
| topic_only 거부 | 4/25 | 5/25 | 17/25 | 19/25 |
| partial 거부 | 3/9 | 3/9 | 5/9 | 9/9 |
| entity_mismatch 거부 | 5/23 | 2/23 | **18/23** | 22/23 |
| condition_mismatch 거부 | 4/16 | 3/16 | **11/16** | 15/16 |
| 표현 불일치 복구 (A2 FR 중 lexical/function-term, CV) | 12/18 | 12/18 | 6/18 | 3/18 |

### Counterfactual (100건, 합성 단일 청크, held-out fold 임계값)

| 유형 | 기대 | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|---|
| 전체 정확도 | – | 47/100 | 50/100 | **64/100** | 64/100 |
| original (18 sufficient) | 채택 | 18/20 | 18/20 | 17/20 | 5/20 |
| target_change → 거부 | 거부 | 4/20 | 5/20 | **12/20** | 17/20 |
| condition_change → 거부 | 거부 | 2/20 | 1/20 | **8/20** | 18/20 |
| info_removal → 거부 | 거부 | 5/20 | 8/20 | **14/20** | 19/20 |
| negation_change (19 sufficient) | 대부분 채택 | 18/20 | 18/20 | 13/20 | 5/20 |
| 원본 대비 점수가 낮아진 비율: target / condition / negation | | 20/20 · 16/20 · 7/20 | 19/20 · 17/20 · 6/20 | 17/20 · 13/20 · 11/20 | 15/20 · 8/20 · 12/20 |
| 원본 대비 평균 점수 변화: target / condition | | −0.070 / −0.019 | −0.069 / −0.024 | −2.53 / −0.93 | −0.56 / −0.32 |

Dense와 MV 점수는 대상이나 조건을 바꿔도 거의 그대로이며, 조건 변경의 평균 변화는 0.02 수준이다. 따라서 임계값만으로는 불일치를 거부할 수 없다.

KLUE의 높은 거부율은 원본도 5/20만 채택하는 전반적 저채택에서 나온 결과다. 불일치를 구분한 결과가 아니다.

### MRC 근거 구간

| 지표 | XLM-R | KLUE |
|---|---|---|
| best span이 원문에 그대로 존재 | 715/715 | 715/715 |
| sufficient 청크에서 초안 근거 구간과 비교(잠정): exact | 7/84 | 1/84 |
| 초안 근거 구간 내부에 포함 | 56/84 | 43/84 |
| 문자 F1 평균 | 0.510 | 0.221 |
| 답변 불가 질문 청크 중 모델 자체 규칙상 답이 있다고 본 비율 | 2/270 | 검증 불가 |
| 검수된 정답 Span 기반 EM / F1 | **미측정**: 검수된 Span 없음 | 미측정 |

## 6. 실패 유형별 비교 (CV seed 0, A2 대비 개선 + / 악화 − / 동일 =)

| Phase 1 유형 (미검수 주석) | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|
| A2 FR: category_filter (18) | +17 / =1 | +17 / =1 | +11 / =7 | +2 / =16 |
| A2 FR: keyword_filter (16) | +9 / =7 | +9 / =7 | +4 / =12 | +2 / =14 |
| A2 FA (16) | +9 / =7 | +9 / =7 | +13 / =3 | +15 / =1 |
| A2 clean (25) | −2 | −3 | −6 | −14 |
| A2 correct_rejection (38) | −7 | −9 | −12 | −3 |
| A2 accepted_with_unlabeled (28) | =28 | =28 | −6 | −25 |
| reason: category_taxonomy_mismatch (15) | +13 | +13 | +7 | +2 |
| reason: lexical_mismatch (18) | +12 | +12 | +6 | +3 |
| reason: topical_not_answer (21) | +13 | +13 | +12 / −1 | +11 / −3 |
| reason: target_mismatch (10) | +6 | +6 | +5 / −1 | +3 / −1 |
| reason: generic_term_overlap (28) | +6 | +6 | +8 / −4 | +9 / −15 |
| reason: subspan_in_long_chunk (8) | +7 | +8 | +3 | +1 |
| A2 대비 합계 | +35 / −9 | +35 / −12 | +28 / −24 | +19 / −42 |

### 질문별 확인 (MV, CV seed 0)

| 확인 항목 | 결과 |
|---|---|
| A2가 탈락시킨 정답 근거를 복구했는가 | 26/34 복구. category_filter 유형 17/18 |
| A2가 잘못 채택한 근거를 거부했는가 | 9/16 거부 |
| 정상 채택하던 근거를 새로 탈락시켰는가 | 3/53 |
| 답변 불가 질문을 새로 채택했는가 | 9/38(correct_rejection → FA). 대부분 불만이나 개인 주문 상태 문의로, FAQ와 의미가 가까움 |
| 표현 불일치는 개선됐지만 대상 불일치는 남는가 | 그렇다. lexical +12/18. target_change CF 거부 5/20 |
| 의미 유사도를 답변 가능성으로 오판하는가 | 그렇다. 아래 사례 C, D |
| 복합 질문에서 일부 근거만으로 충분하다고 보는가 | 그렇다. partial 청크의 6/9를 채택(잠정) |
| 숫자·부정을 처리하는가 | 하지 못한다. 조건 변경 CF에서 점수 변화는 −0.02 수준, 부정 변경에서는 +0.008 |
| MRC가 답 없는 문서에서 부적절한 Span을 뽑는가 | Span 자체는 항상 추출된다. XLM-R은 null score가 이겨 무응답으로 판정한다(268/270). 다만 답변 가능 문서에서도 답과 무관한 짧은 명사구가 best span으로 나오는 경우가 잦다 |

## 7. 대표 사례 (질문은 요약, 원문은 `failure-analysis.jsonl`)

| ID | 요약 | A2 | MV | Dense | XLM-R | 원인 |
|---|---|---|---|---|---|---|
| A gt-cbed5f886d | 사이드만 배달 가능 여부(복수 문서) | FR(카테고리) | clean | clean | 채택+미라벨 | 의미 점수로 카테고리 다중 의도 문제를 해소. 관련 문서 2개가 1·2위로 0.60 이상 |
| B gt-d7deffe27f | 구어체로 쓴 치즈 진위 문의 | FR(키워드) | clean | clean | FR | 표현 불일치를 MV가 흡수. XLM-R은 답 구간을 찾지만 null score를 넘지 못함(−5.99) |
| C gt-5d970c6390 / gt-d59e5ca8b3 | 음식·포장 냄새 문의(안전) | FA | 거부 | 거부 | 거부 | Top-5 전체가 0.53 이하. 임계값으로 거부 |
| D gt-ac2fff1eaa | 개인 주문의 배달 위치 문의 | 정상 거부 | **FA** | FA | FA | 배달 시간 FAQ와 의미가 가까움(0.61). XLM-R도 매장 관련 청크에서 짧은 구간 점수가 null을 넘음. 개인 조회 의도는 matcher가 판단하지 못함 |
| E gt-29e58619e2 | 식은 상태로 배달됐다는 불만 | 정상 거부 | **FA** | FA | FA | 피자 보관 FAQ와 의미 유사(0.66). 불만과 정보 요청을 구분하지 못함 |
| F gt-06f01706d7 | 무료 쿠폰이 결제 단계에서 선택되지 않음 | FA | FA | FA | FA | 쿠폰 정책 청크 5개 모두 0.58 이상. 증상 해결 정보가 없는데도 주제가 같아 채택(topic-only) |
| G gt-23c2069722 | 외부 제휴 이벤트 쿠폰 등록 | FA | FA | 거부 | 거부 | 대상 불일치를 MV는 놓치고 Dense·XLM-R은 거부. 단일 사례 차이 |
| H gt-68b3368256 | 치즈의 기름이 많아도 괜찮은지 | clean | **FR** | FR | clean | 관련 청크 MV 0.568: fold 임계값과 전체 임계값(0.5683) 바로 아래. XLM-R은 이 청크에서만 양수(+1.94) |
| I gt-96a08573e4 | 앱에서 원산지 정보 확인 가능 여부 | clean | **FR** | clean | FR | MV 0.560 < 임계값. Dense는 0.589로 통과. 짧은 질문에서 MV 평균이 불리 |

## 8. 실행 비용 (CPU, 같은 프로세스 조건, 모델당 별도 프로세스)

| 항목 | Dense | Multi-vector | MRC XLM-R | MRC KLUE |
|---|---|---|---|---|
| 추가 모델 | 없음(검색과 공유) | 없음(같은 가중치) | 1개 | 1개 |
| 파라미터 | 568.8M (공유) | 공유 | 277.5M | 110.0M |
| 디스크 | 2,168MB (기존) | 0 (+ 문서 벡터 캐시) | 1,058MB | 420MB |
| 첫 로딩 시간(OS 파일 캐시 warm) | 3.06s (공유) | 공유 | 1.37s | 0.57s |
| RSS 증가(로딩) / 최대 | +1,864MB / 2,449MB (공유) | 공유 | +958MB / 1,662MB | +623MB / 1,244MB |
| Top-5 배치 mean / p50 / p95 (ms) | 87.9 / 88.0 / 90.4 | 87.7 / 87.5 / 90.1 | 217 / 245 / 423 | 216 / 232 / 371 |
| 문서 사전 계산 | 기존 Chroma | 100청크 29.4s(dense와 colbert 동시, batch 8) | 불필요 | 불필요 |
| 캐시 용량 | – | fp16, 압축, 198항목(Dev 100 + CF) 45.8MB | – | – |
| 추가 의존성 | 없음 | 없음(FlagEmbedding 기존) | 없음(transformers 기존) | 없음 |
| VRAM | 해당 없음(CUDA 없음, CPU 실행) | 〃 | 〃 | 〃 |

측정 범위에 대한 주의:

- Dense·MV 지연에는 질문 인코딩이 포함된다. 운영 검색은 이미 질문을 인코딩하므로, `return_colbert_vecs=True`로 같은 호출에서 함께 받으면 MV의 추가 질문 처리 비용은 점수 계산(수 ms 미만)으로 줄어든다. 이 내용은 추정이며 운영 코드에서 측정하지 않았다.
- 모델 다운로드 시간은 지연에서 제외했다. XLM-R은 약 45s, KLUE는 약 18s였다.
- MPS(GPU) 측정은 수행하지 않았다.

## 9. 재현

```bash
P=.venv-rag/bin/python; export PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN=data/evaluation/runs/20261214T180000Z-ace-phase3-matcher
C=data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl; G=../evoc-gt/data/evaluation/gt_v2_dev.jsonl
L=data/evaluation/ace-gate/labels; P1=data/evaluation/runs/20261214T000000Z-ace-phase1
$P -m rag.evaluation.ace.matcher_benchmark select-poc --cache $C --labels $L --phase1 $P1 --out $RUN
for g in bge-m3 mrc-xlmr-squad2 mrc-klue-hogeeny; do $P -m rag.evaluation.ace.matcher_benchmark score --group $g --subset poc --cache $C --gt $G --labels $L --out $RUN; done
$P -m rag.evaluation.ace.matcher_benchmark evaluate --subset poc --cache $C --gt $G --labels $L --phase1 $P1 --out $RUN
for g in bge-m3 mrc-xlmr-squad2 mrc-klue-hogeeny; do $P -m rag.evaluation.ace.matcher_benchmark score --group $g --subset dev --cache $C --gt $G --labels $L --out $RUN; done
$P -m rag.evaluation.ace.matcher_benchmark evaluate --subset dev --cache $C --gt $G --labels $L --phase1 $P1 --out $RUN
```

`manifest.json`에 기록되는 항목: 명령, git 상태, 캐시·GT·라벨 sha256, 모델 revision, 실험 조건.

`evaluate`는 A2 재현이 깨지면 종료 코드 1을 반환한다.
