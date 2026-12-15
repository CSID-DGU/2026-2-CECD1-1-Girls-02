# ACE-Gate Phase 4 Part 2 — 최종 알고리즘 동결과 독립 평가

> 대상: **ACE-Gate Lite + sev-v2 + P3@0.2 + E0** (2026-12-15 사용자 동결 승인)
> 원자료(Git 제외):
> - 동결: `data/evaluation/ace-gate/frozen/20261215-final-v1/`
> - Test: `data/evaluation/runs/20261215T113000Z-ace-phase4-test/`
>
> 이 문서에는 ID와 집계값만 싣는다.
>
> 표기: **[측정]** 이번 실행에서 계산한 값, **[해석]** 분석자 판단
>
> 지킨 조건:
> - Test 결과를 보고 설정을 바꾸지 않았다.
> - 새 알고리즘, 프롬프트 수정은 없었다.
> - GT, 라벨, 분할을 바꾸지 않았다.
> - 커밋·푸시하지 않았다.

---

## 0. 요약 (Test 95, 동결 설정 그대로 적용) [측정]

| 구성 | Adoption | FRR | FAR | Evidence F1 | SEV 호출률 |
|---|---|---|---|---|---|
| A. 기존 A2 | 0.610 (36/59) | 0.345 (19/55) | 0.167 (6/36) | 0.491 | 0 |
| D. ACE-Gate Lite | 0.831 (49/59) | 0.109 (6/55) | 0.083 (3/36) | 0.539 | 0 |
| **F. 최종 ACE-Gate** | **0.831 (49/59)** | **0.109 (6/55)** | **0.028 (1/36)** | **0.546** | **0.084 (8/95)** |
| G. 같은 호출 건수 무작위 (오프라인) | 0.834 | 0.105 | 0.081 | 0.541 | 0.084 |
| H. Full SEV v2 | 0.475 (28/59) | 0.491 (27/55) | 0.000 (0/36) | 0.517 | 1.000 |

- **목표 대비**: FRR, FAR, 호출률 세 가지를 만족한다. Adoption은 0.831로 목표 0.85에 미달이다. 목표에 닿으려면 51/59가 필요한데 49/59였다.
- **A2 대비** Adoption +0.220, FRR −0.236, FAR −0.139다.
  - Adoption과 FRR은 그룹 bootstrap 95% CI가 0을 포함하지 않는다.
  - FAR의 CI는 [−0.282, 0.000]으로 상한이 0에 닿는다.
- **Lite 대비와 무작위 대비** FAR 감소(각각 −0.056, −0.054)는 방향은 Dev와 같다. 그러나 답변 불가 질문이 36건뿐이라(오채택 3 → 1건) 통계적으로 유의하지 않다.
- **Blind 평가는 미완료다**(§7).

---

## 1. 최종 알고리즘 동결

| 항목 | 결과 |
|---|---|
| 명령 | `freeze_prep --write data/evaluation/ace-gate/frozen/20261215-final-v1` |
| 학습 데이터 | Dev 143 전체. FEG-LR과 이중 임계값을 Dev 전체로 학습. 위험 모델은 Dev 5-fold **group** CV의 OOF FEG 판정으로 학습(seed 20261215) |
| dry-run과 비교 | t_low 0.13805, t_high 0.20604, t_call 0.80009. **dry-run과 같음**. 앞서 사용자 지시("freeze_prep")로 만든 `frozen/20261215-lite-sevv2-p3`와 설정 내용이 바이트 단위로 같음(sha256 `3897a8fa…`) |
| 재로딩 검증 | 저장된 설정만으로 Dev 143건을 다시 판정했다. 판정, 선택 근거, P3 호출 불일치 0건, 위험 점수 최대 차이 0.0 [측정] |
| `ace-gate-config.json` | sha256 `3897a8fa7979754db58bebb5f0e27d669a0d22f53c7819006c3279116f8ab252` |
| `freeze-manifest.json` | sha256 `8fe038068a32a480729a6c5fd27a53971579a548336f0d1ca6c11d44ccadb574` |
| 그 밖의 파일 | `dev-decisions.jsonl`(동결 시점 판정 기록), `sev-v2-prompt.txt` |

manifest에 기록한 항목:
- FEG-LR 가중치, 표준화 평균과 표준편차, C, 특성 순서(mv, sv1), 이중 임계값과 선정 규칙
- P3 위험 LR 가중치와 전처리, 특성 13개와 순서, t_call과 산정 규칙
- SV-1 `ScopeConfig`와 `idf.json` 해시
- 검색 설정: BGE-M3, 공식 컬렉션 이름, 공식 필터, Top-5
- multi-vector 인코더 revision `bge-m3@5617a9f6…`
- sev-v2 프롬프트 sha256 `c0179af6…`, gemma3:12b digest `b92b2185…`, 생성 옵션
- E0 Composer, Decision Fusion, CDC, timeout과 오류 처리 규칙
- KB 해시: `official_texts.jsonl` `ec0a7500…`, `official_document_ids.txt` `eafca82d…`
- 학습 데이터 해시: GT, dense cache, ECM, 청크 사실, 질문 그룹 구성
- Git HEAD `678f17e`와 미커밋 변경 목록(7개), 관련 코드 파일의 sha256

**P3@0.2의 의미**: 0.2는 Dev에서 t_call을 정하는 데 쓴 예산이다. Test에서는 동결된 t_call을 그대로 적용했고, 호출률을 20%에 맞추지 않았다(Test 호출률 8.4%).

---

## 2. Test 95 준비

| 항목 | 결과 [측정] |
|---|---|
| Test GT | `gt_v2_test.jsonl` 95건(답변 가능 59, 답변 불가 36). 그대로 사용했다. Phase 1 기록상 전체가 사람 검수됨(파일 상태값은 pending 76 / reviewed 19) |
| Dev와 ID 중복 | 0 |
| Dev와 정규화 질의 중복 | 0 |
| Dev와 질문 그룹 중복(출처 문서 집합 규칙) | 0 |
| Dev와 정답 FAQ 공유 (변형 관계는 아님) | 답변 가능 15건 |
| 과거 참조 이력 | v1 문항 19건은 A2 설계에 사용(2026-11 이전 실험). 신규 76건은 2026-11-30 dynamic-topk 검색 실험에서 평가에 사용. ACE-Gate Phase 0~4 Part 1에서는 열지 않음 |
| 보고 부분집합 | 전체 95 / 신규 76(v1 19건 제외) / 엄격 61(신규 76 중 Dev와 정답 FAQ를 공유하는 15건 제외) |

- **검색**: Dev와 같은 경로로 Test Dense Top-10을 한 번 수집했다(`experiment_r3.build_cache`: 공용 Chroma 공식 컬렉션, BGE-M3, 공식 필터).
  - Top-5 Hit 55/59 (0.932). 모든 비교군이 같은 검색 결과를 쓴다.
  - Test Top-5 근거 475개 중 474개가 Dev 캐시와 같은 청크 ID와 같은 본문이다. KB가 Dev 수집 때와 같은 상태임을 뜻한다.
  - 검색 실패 4건은 `retrieval_failure`로 따로 분류하고 FRR 분모(Top-5 검색 성공 55)에서 뺐다. 정의와 분모는 기존과 같다.
- **특성**: Dev와 같은 코드(`lite_features.build`)로 Test ECM을 만들었다. 문서 벡터는 Dev 캐시에서 470개를 재사용했고 5개만 새로 인코딩했다.
  - 이 스크립트에는 Dev 전용 차단이 있어, 명시적으로 `frozen_test=True`를 줬을 때만 Test를 허용하는 옵션을 추가했다.
- **Test GT 사용 범위**: 결과 채점에만 썼다. 검색, 특성, 근거 선택, SEV 입력, 호출 선택에는 쓰지 않았다(코드상 `relevant`는 outcome 계산에서만 읽음).

## 3. Test SEV 전체 캐시

- 서버: `.env`의 Tailscale Ollama(0.40.22), `gemma3:12b` digest `b92b218582c5…`. manifest와 같다.
- 설정: `/api/generate`, format json, temperature 0, timeout 90 s, 재시도 없음, 동시성 1. 프롬프트는 sev-v2다.
- 요청: 95건 모두 공식 근거가 있어 실행 자격을 충족했다. E0(공식 Top-5)이다.
- 캐시: Test 전용 `sev-cache-test.jsonl`, 결과는 `results-test-sev-v2-E0.jsonl`이다.
- 첫 실행은 Python 경로 문제로 모델을 호출하기 전에 종료됐다. 로그는 `sev-run-failed-import.log`에 보존했고, 그 뒤 다시 실행했다.

| 항목 [측정] | 값 |
|---|---|
| 실제 LLM 호출 | 95건 (캐시 재사용 0) |
| 전체 캐시 생성 시간 | 약 18.7분 (11:31:30 ~ 11:50:11) |
| 호출당 지연 mean / p50 / p95 / max | 11.84 / 11.46 / 17.48 / 32.29 s |
| 상태 | OK 84, DOWNGRADED 7 (원문 인용 검증 실패), INVALID_RESPONSE 4 (출력 형식 오류: decision에 `NEGATIVE_ANSWER`) |
| 서버 오류 / timeout | 0 / 0 |
| 토큰 평균 | 프롬프트 1,895, 출력 126 |

- INVALID 4건의 ID: gt-79fc88d0e7, gt-49e537382d, gt-87a836241a, gt-5984de6f5c
- 기존 규칙대로 INVALID와 DOWNGRADED는 보류로 처리했다. 성공으로 바꾸지 않았다.
- **최종 평가에는 P3가 선택한 8건의 응답만 쓴다.** 나머지 87건의 응답은 E(P1), G(무작위), H(Full) 비교군에서만 읽는다(`_fuse`는 호출 대상의 결과만 읽음).

## 4. 비교 실험 결과 [측정]

비교군 설정은 Test 결과를 보기 전에 Dev만으로 정해 `baseline-config.json`(sha256 `449901d4…`)에 저장했다.
- Dense-only와 MV-only는 Dev 전체 단일 임계값이다(Dense 0.5836, MV 0.5683, `choose_mv` 규칙).
- A2는 학습이 없다.
- 무작위는 P3의 non-UNCERTAIN 호출 수와 같게 하고, 기존과 같은 10 seed × 20회를 뽑는 오프라인 비교군이다.

### 4.1 전체 Test 95 (분모: 답변 가능 59, Top-5 검색 성공 55, 답변 불가 36)

| 구성 | Adoption | FRR | FAR | Evid. P / R / F1 | 최종 근거 수 | Context tokens |
|---|---|---|---|---|---|---|
| A. A2 | 0.610 (36) | 0.345 (19) | 0.167 (6) | 0.409 / 0.612 / 0.491 | 2.74 | 501 |
| B. Dense-only | 0.847 (50) | 0.091 (5) | 0.222 (8) | 0.323 / 0.871 / 0.471 | 3.84 | 609 |
| C. Multi-vector-only | 0.814 (48) | 0.127 (7) | 0.250 (9) | 0.367 / 0.859 / 0.514 | 3.40 | 540 |
| D. ACE-Gate Lite | 0.831 (49) | 0.109 (6) | 0.083 (3) | 0.383 / 0.906 / 0.539 | 3.82 | 654 |
| E. Lite + SEV P1 | 0.847 (50) | 0.091 (5) | 0.083 (3) | 0.384 / 0.918 / 0.542 | 3.72 | 638 |
| **F. 최종 (P3@0.2)** | **0.831 (49)** | **0.109 (6)** | **0.028 (1)** | **0.391 / 0.906 / 0.546** | **3.75** | **652** |
| G. 같은 호출 건수 무작위 | 0.834 [0.814, 0.847] | 0.105 [0.091, 0.127] | 0.081 [0.056, 0.083] | – / – / 0.541 | – | – |
| H. Full SEV v2 | 0.475 (28) | 0.491 (27) | 0.000 (0) | 0.886 / 0.365 / 0.517 | 1.09 | 183 |

- 괄호 안은 해당 문항 수다. G의 괄호는 200회 추첨의 2.5~97.5 백분위다.
- 최종 근거 수와 context tokens는 근거를 넘긴 질문의 평균이다.

| SEV 정책 상세 | 호출 | 정상 근거 회수 | 오채택 정정 | 새 오거부 | 새 오채택 | 보류 | INVALID | 질문당 추정 추가 지연 |
|---|---|---|---|---|---|---|---|---|
| E. P1 | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0.55 s |
| **F. P3@0.2** | **8** (UNCERTAIN 5 + SUFFICIENT 3) | **1** | **2** | **1** | **0** | 0 | 0 | **0.87 s** |
| G. 무작위 (평균) | 8 | 1 | 0.08 | 0.78 | 0 | 0.47 | 0.16 | 0.93 s |
| H. Full | 95 | 1 | 3 | 22 | 0 | 13 | 4 | 11.84 s |

### 4.2 부분집합 [측정]

| 부분집합 | 구성 | Adoption | FRR | FAR |
|---|---|---|---|---|
| 신규 76 (답 48 / 검색 44 / 불가 28) | A2 | 0.583 (28) | 0.364 (16) | 0.214 (6) |
| | Lite | 0.792 (38) | 0.136 (6) | 0.071 (2) |
| | **최종** | **0.792 (38)** | **0.136 (6)** | **0.036 (1)** |
| | 무작위 | 0.800 | 0.128 | 0.070 |
| 엄격 61 (답 33 / 검색 30 / 불가 28) | A2 | 0.606 (20) | 0.333 (10) | 0.214 (6) |
| | Lite | 0.818 (27) | 0.100 (3) | 0.071 (2) |
| | **최종** | **0.818 (27)** | **0.100 (3)** | **0.036 (1)** |
| | 무작위 | 0.836 | 0.081 | 0.070 |

[해석]
- 과거 참조 이력이 있는 v1 19건을 빼면 Adoption이 0.04 낮아지고(0.831 → 0.792) FRR이 0.03 높아진다.
- FAR은 세 부분집합 모두 0.03 안팎이다.
- 순위(A2 < Lite ≤ 최종)는 같다.

### 4.3 질문 그룹 단위 paired bootstrap (Test 그룹 83개, B = 2000) [측정]

| 비교 (뒤 − 앞) | ΔAdoption [95% CI] | ΔFRR [95% CI] | ΔFAR [95% CI] |
|---|---|---|---|
| A2 → 최종 | **+0.220 [+0.081, +0.375]** | **−0.236 [−0.406, −0.087]** | −0.139 [−0.282, 0.000] |
| A2 → Lite | **+0.220 [+0.091, +0.359]** | **−0.236 [−0.391, −0.095]** | −0.083 [−0.256, +0.094] |
| Lite → 최종 | 0.000 [−0.048, +0.044] | 0.000 [−0.048, +0.051] | −0.056 [−0.143, 0.000] |
| 무작위 → 최종 | −0.004 [−0.040, +0.016] | +0.004 [−0.017, +0.044] | −0.054 [−0.138, +0.001] |
| P1 → 최종 | −0.017 [−0.055, 0.000] | +0.018 [0.000, +0.060] | −0.056 [−0.143, 0.000] |
| Full SEV → 최종 | **+0.356 [+0.229, +0.486]** | **−0.382 [−0.523, −0.250]** | +0.028 [0.000, +0.097] |

[해석]
- A2 대비 채택 개선과 오거부 감소는 Test에서도 유의하다.
- 오채택 감소(A2 대비 −0.139, Lite 대비 −0.056, 무작위 대비 −0.054)는 Dev와 같은 방향이다. 그러나 Test의 답변 불가 36건, 오채택 1~6건이라는 작은 표본에서는 CI 끝이 0에 닿아 **유의하다고 주장하지 않는다.**
- Full SEV는 오채택을 0으로 만들지만, 정상 채택의 절반을 잃는다.

## 5. P3가 실제로 호출한 8건 (ID만) [측정]

| ID | 출처 | Lite 판정 | S-위험 | Lite 결과 → 최종 결과 | SEV |
|---|---|---|---|---|---|
| gt-1bf624faba | v1 | SUFFICIENT | 0.986 | false_acceptance → **correct_rejection** | INSUFFICIENT |
| gt-3e8a7a2dfb | 신규 | SUFFICIENT | 0.950 | false_acceptance → **correct_rejection** | INSUFFICIENT |
| gt-66ecf82648 | 신규 | SUFFICIENT | 0.915 | accepted_with_unlabeled → **false_rejection** | SUFFICIENT (정답이 아닌 근거 인용) |
| gt-fe83baa282 | 신규 | UNCERTAIN | 0.880 | false_rejection → **clean** | SUFFICIENT |
| gt-760fa89170 | 신규 | UNCERTAIN | 0.979 | false_rejection → false_rejection | SUFFICIENT (정답이 아닌 근거 인용) |
| gt-ae086e56ab | v1 | UNCERTAIN | 0.999 | correct_rejection → correct_rejection | INSUFFICIENT |
| gt-78fe86a400 | 신규 | UNCERTAIN | 0.775 | correct_rejection → correct_rejection | INSUFFICIENT |
| gt-456ba92659 | 신규 | UNCERTAIN | 0.988 | correct_rejection → correct_rejection | INSUFFICIENT |

- 오채택 정정 2건, 정상 회수 1건, 새 오거부 1건이다.
- 새 오거부 1건(gt-66ecf82648)은 SEV가 SUFFICIENT로 판정했지만, 인용으로 검증된 근거가 GT 정답 문서가 아니어서 정답 근거 채택이 사라진 경우다.

## 6. 실패 사례 (최종 구성, ID만) [측정]

- **오채택 1건**: gt-bd6eecc1ab. Lite가 SUFFICIENT였지만 S-위험이 t_call 미만이라 호출하지 않았다. A2는 이 질문을 올바르게 거절했다.
- **오거부 6건**:
  - INSUFFICIENT 4건: gt-c33bec949c, gt-1bd151d4fb, gt-1c498d2958, gt-00e32c3a02
  - SEV가 정답이 아닌 근거를 인용한 2건: gt-66ecf82648, gt-760fa89170
  - 이 중 gt-1c498d2958과 gt-00e32c3a02는 A2가 맞힌 질문이다.
- **검색 실패 4건**: gt-fc60fa875e, gt-c454c623a9, gt-d155cf79db, gt-e495a24d53. 게이트 실패와 따로 분류했다.
- **A2 대비 개선**: A2의 오채택 6건(gt-ada8b012dd, gt-b8e549e7e1, gt-77cd6435dd, gt-456ba92659, gt-dd91e7bb0e, gt-b369284dc5)을 모두 바로잡았다. A2 오거부 19건 중 15건을 정상 채택으로 바꿨다.
- **A2보다 나빠진 질문**: 3건(위의 오채택 1건과 오거부 2건).

## 7. Blind 평가

- **미완료.** `evoc-gt/data`와 `data/evaluation`에 독립적으로 구성·검토된 Blind 데이터가 없다.
- 데이터를 급히 자동 생성하지 않았고, Test를 Blind라고 부르지 않는다.
- 실행 조건: Dev/Test의 단순 변형이 아닐 것, 출력을 보기 전에 라벨을 확정할 것, 정답 근거와 답변 가능 여부를 검토할 것, 동결 설정을 그대로 적용할 것.

## 8. 추론 비용 (구분해서 보고) [측정]

| 구분 | 값 | 성격 |
|---|---|---|
| 전체 SEV 캐시 생성 | 95건 약 18.7분 | 비교 실험용 오프라인 작업 |
| SEV 호출당 지연 | mean 11.84 / p50 11.46 / p95 17.48 s (95건) | 실측, 단일 GPU, 동시성 1 |
| P3가 호출한 질문의 지연 | mean 10.33 / p50 9.19 / p95 13.68 s (8건) | 실측 |
| 최종 구성의 질문당 추정 추가 지연 | 0.87 s (= P3 호출 지연 합 / 95) | 실측 호출 지연으로 만든 추정 |
| Lite 판정 | Dev 측정 기준 ms 수준(질의 인코딩 포함) | 이번에 새로 측정하지 않음 |

- 위 값은 SEV 호출 자체의 지연이다. 운영 서비스의 end-to-end 응답 시간(검색, 답변 생성, 네트워크)은 아니다.

## 9. 변경 파일, 테스트, 재현

| 파일 | 변경 |
|---|---|
| `rag/evaluation/ace/freeze_prep.py` | manifest(해시, Git 상태, 설정)와 동결 시점 Dev 판정 기록 추가 |
| `rag/evaluation/ace/frozen_gate.py` (신규) | 동결 설정 적용(`decide`)과 재로딩 검증(`verify`) |
| `rag/evaluation/ace/test_eval.py` (신규) | Dev 기반 비교군 확정(`prepare`)과 Test 평가(`evaluate`) |
| `rag/evaluation/ace/lite_features.py` | `frozen_test` 옵션(기본 off, Dev 차단 유지), CF/xdoc 입력 생략 허용. 특성 계산 자체는 변경 없음 |
| `rag/tests/test_frozen_gate.py` (신규) | 위험 점수 계산, 동결되지 않은 설정 거부 |
| `docs/ace-gate/phase4-part2-independent-evaluation.md`, `docs/ace-gate/ace-gate-final-research-report.md` | 신규 |

- Part 1 파일(`group_cv.py`, `sev_integration.py` 인자 추가, `test_group_cv.py`, Part 1 보고서)도 미커밋 상태다.
- **테스트** [측정]
  - rag: 203 통과, 2 실패
  - backend: 429 통과, 7 건너뜀, 1 실패
  - 실패 3건은 모두 이전부터 실패하던 테스트다.
  - 신규 테스트 4건은 모두 통과한다.

```bash
T=data/evaluation/runs/20261215T113000Z-ace-phase4-test; F=data/evaluation/ace-gate/frozen/20261215-final-v1
TG=../evoc-gt/data/evaluation/gt_v2_test.jsonl
# 1) 검색 (Dev와 같은 경로)
.venv-rag/bin/python -c "from pathlib import Path; from rag.evaluation import experiment_r3 as r3; r3.build_cache(Path('$TG'), Path('$T/dense-cache-test.jsonl'), include_pending=True, env=Path('.env'))"
# 2) ECM
HF_HUB_OFFLINE=1 .venv-rag/bin/python -c "from pathlib import Path; from rag.evaluation.ace import lite_features as lf; lf.build(Path('$T/dense-cache-test.jsonl'), Path('$TG'), None, Path('data/evaluation/runs/20261214T132535Z-ace-phase3-scope'), None, Path('$T'), frozen_test=True)"; mv $T/ecm-dev.jsonl $T/ecm-test.jsonl
# 3) SEV 전체 (sev_benchmark.dev_requests로 E0 요청을 만들고 sb.run으로 subset="test", tag="-E0", Test 전용 캐시 사용)
# 4) 비교군 확정과 평가
.venv-rag/bin/python -m rag.evaluation.ace.test_eval prepare --dev-cache data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl --dev-gt ../evoc-gt/data/evaluation/gt_v2_dev.jsonl --phase3b data/evaluation/runs/20261214T150000Z-ace-phase3b-lite --out $T
.venv-rag/bin/python -m rag.evaluation.ace.test_eval evaluate --run $T --gt $TG --frozen $F --baseline-config $T/baseline-config.json --sev-results $T/results-test-sev-v2-E0.jsonl --out $T/eval
```

- 출력 파일이 이미 있으면 실행을 거부한다(덮어쓰기 방지).

## 10. 소요 시간

- Part 2 지시 수신 이후 약 11:27 ~ 11:53 (시스템 시계 기준, 약 26분)
- 그중 Test SEV 전체 호출이 약 18.7분이었다.
