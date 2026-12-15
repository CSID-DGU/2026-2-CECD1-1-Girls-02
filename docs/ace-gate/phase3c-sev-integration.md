# ACE-Gate Phase 3-C — SEV 통합 및 정책 평가 보고서

> 범위: ACE-Gate Lite(FEG-LR(MV+SV-1) + CDC) 위에 Local LLM SEV를 연결하고, 호출 정책 P0~P6과 근거 구성 방식 E0~E2를 Dev 143문항에서 평가했다.
> 이 문서는 Git 추적 대상이다. 질문 원문, KB 원문, 모델 응답 원문은 싣지 않고 ID만 쓴다. 원자료는 Git 제외 경로 `data/evaluation/runs/20261214T190000Z-ace-phase3c-sev/`에 있다.
> 표기 규칙:
> - **[측정]** 이번 실행에서 계산한 값
> - **[해석]** 측정값에 대한 분석자의 판단
> - **[추정]** 측정하지 않은 값의 근사
>
> 지키지 않은 항목은 없다.
> - Test 95문항과 Blind 데이터는 열지 않았다.
> - GT, 라벨, 데이터 분할, 평가 기준은 바꾸지 않았다.
> - Lite 알고리즘, A2, VOC, Agent, Chroma, GPU 서버 설정, `ollama.py`는 수정하지 않았다.
> - 커밋하지 않았다.

---

## 0. 요약

| 정책 (호출 대상) | Adoption | FRR | FAR | 호출률 | 질문당 추가 지연 |
|---|---|---|---|---|---|
| P0 Lite만 (회귀 기준) | 0.766 | 0.216 | 0.155 | 0 | 0 s |
| **P1 UNCERTAIN만** | **0.853** | **0.128** | 0.155 | 0.132 | 1.5 s |
| P3@0.2 UNCERTAIN + 위험 SUFFICIENT | 0.829 | 0.152 | **0.082** | 0.216 | 2.6 s |
| **P4@0.2 판정별 대상 선택** | **0.839** | **0.141** | **0.098** | 0.214 | 2.5 s |
| RAND@0.2 (호출 수 통제군) | 0.839 | 0.141 | 0.146 | 0.195 | 2.3 s |
| P5 SUFFICIENT + UNCERTAIN | 0.596 | 0.391 | 0.018 | 0.672 | 8.5 s |
| P6 전체 | 0.607 | 0.379 | 0.037 | 1.000 | 11.8 s |
| 목표 후보 | ≥ 0.85 | ≤ 0.15 | ≤ 0.10 | ≤ 0.40 | – |

- 모든 값은 [측정]이며 Dev 143문항, 10 seed × 5-fold CV 평균이다.
- SEV 결과는 문항마다 한 번만 호출해 캐시했다. 정책 평가는 캐시만 읽는다.

핵심:

1. **Lite 회귀 없음** [측정]
   - Lite를 다시 실행한 결과 Adoption 0.7663, FRR 0.2161, FAR 0.1555로, Phase 3-B 값(0.766/0.216/0.155)과 소수 셋째 자리까지 같다.
2. **목표 네 가지를 동시에 만족하는 정책은 없다.**
   - P4@0.2는 FRR, FAR, 호출률 세 가지를 만족한다. Adoption은 0.839로 목표 0.85에 0.011 모자란다.
   - P1은 Adoption, FRR, 호출률을 만족한다. FAR은 Lite와 같은 0.155다. P1은 SUFFICIENT를 다시 확인하지 않으므로 FAR이 바뀔 수 없다.
3. **SEV는 UNCERTAIN 회수에는 강하고, SUFFICIENT 전체 재검증에는 해롭다.** [측정]
   - UNCERTAIN에서 회수한 정답은 평균 7.7건이고, 새로 만든 오류는 0건이다.
   - SUFFICIENT 전체를 다시 확인하는 P5는 오류를 7.4건 바로잡았지만 새 오류를 22.9건 만들었다. 그 결과 Adoption이 A2 수준(0.596)까지 떨어진다.
4. **FAR 개선은 호출 수가 아니라 대상 선택에서 나온다.** [측정]
   - P4@0.2와 무작위 선택(RAND@0.2)은 호출률이 비슷하고 Adoption과 FRR이 같다.
   - FAR은 P4가 0.098, RAND가 0.146이다. 바로잡은 SUFFICIENT 오답은 P4가 3.2건, RAND가 0.6건이다.
5. **무효 응답 문제가 남아 있다.** [측정]
   - sev-v2는 Dev 143건 중 14건(9.8%)에서 `decision`에 reason code인 `NEGATIVE_ANSWER`를 넣었다.
   - 이 14건은 규칙대로 보류(UNCERTAIN)로 처리했다.
   - P5의 새 오류 23건(seed 0) 중 10건이 이 경우다. 프롬프트를 다시 고치면 SUFFICIENT 재검증의 손실이 줄 수 있다. [추정]

**권장** [해석]:
- 운영 후보는 **P4(판정별 대상 선택, 호출률 약 20%) + E0 또는 E1**이다.
- 보수적인 1단계 대안은 P1이다.
- 둘 다 결정하기 전에 프롬프트의 decision 오류를 고치고 Dev에서 다시 측정해야 한다(§9).

---

## 1. 아키텍처

```
[Guardrail / 라우팅 / 권한 / 공식근거 정책]          ← 변경 없음, 항상 우선
        │
Lite: QRE-Lite → Dense Top-5 → MV/SV-1 → ECM → FEG-LR(이중 임계값) → CDC   ← 변경 없음
        │ (FEG 판정, 점수, 임계값, ECM 신호 = 런타임 입력)
Verification Target Selector  (P0~P6; GT와 SEV 결과는 입력이 아님)
        │ 호출 대상만
Evidence Composer  (E0 공식 Top-5 / E1 Lite 선택 근거 / E2 E1 + 다른 문서 후보)
        │
Semantic Verifier  (gemma3:12b, sev-v2, 요청 1회, JSON 하나)
        │
Output Validator  (스키마, enum, 근거 ID, 인용 원문 대조, 모드 일관성 → 실패 시 UNCERTAIN; 재시도 없음)
        │
Decision Fusion
   SEV SUFFICIENT + 검증된 근거 → 자동 답변 후보 (근거 = SEV가 인용한 청크만)
   SEV INSUFFICIENT → 거절
   SEV UNCERTAIN / 무효 / 통신 오류 → 보류
   SEV 미호출 → FEG 판정 유지
```

| 구성 요소 | 파일 | 비고 |
|---|---|---|
| Selector / Composer / Fusion | `backend/app/ai/evidence_gate/sev/integration.py` (신규) | 모델 없음, 순수 함수 |
| Semantic Verifier | `sev/verifier.py` (기존) | 서버 시간 필드만 추가 |
| Output Validator | `sev/response_validation.py` (기존, 변경 없음) | 프로토타입과 같은 규칙 |
| 프롬프트 | `sev/prompt.py`에 `sev-v2` 추가 | `sev-v1`, `a3-v1`은 그대로 |
| 정책 평가 | `rag/evaluation/ace/sev_integration.py` (신규) | 캐시만 읽는 평가 |

### 1.1 CDC 연결

- SEV가 SUFFICIENT를 내면 답변 단계로 넘기는 근거는 **SEV가 인용하고 검증기가 원문 대조로 확인한 청크와 정확히 같다**(`verified_context_ok`).
- 이 집합에는 CDC 중복 제거를 다시 적용하지 않는다. 그래서 검증된 근거나 `applicable_conditions`가 빠지지 않는다.
- CDC는 E1을 만들 때 후보를 고르는 데만 쓴다.
- SEV가 인용한 ID가 보낸 후보 밖에 있으면 채택하지 않고 보류한다.
- Composer는 Lite가 가진 공식 후보 밖의 근거를 추가할 수 없다.

### 1.2 정책 정의

| 정책 | 호출 대상 | 기준 |
|---|---|---|
| P0 | 없음 | – |
| P1 | UNCERTAIN | 고정 |
| P2@b | UNCERTAIN + t_high에 가까운 SUFFICIENT | `top − t_high`가 작은 순서로 예산 b까지 |
| P3@b | UNCERTAIN + 위험 점수가 높은 SUFFICIENT | 위험 점수 순서로 예산 b까지 |
| P4@b | UNCERTAIN(회수) + SUFFICIENT(정정) + INSUFFICIENT(선택 회수) | 판정별 위험 점수 순서로 예산 b까지 |
| P5 | SUFFICIENT + UNCERTAIN | 고정 |
| P6 | 공식 근거가 있는 모든 질문 | 고정 |
| RAND@b | UNCERTAIN + 무작위 | 호출 수 통제군 |

- **위험 점수**:
  - 클래스 가중 LR이고, 입력은 런타임 신호 13개다: top score, 두 임계값까지의 거리, 1·2위 점수 차, 채택 근거 수와 문서 수, MV, SV-1, |MV−SV-1|, 값 누락 플래그, FAQ 질문/답변 점수 차, 명시 제약 수, Dense.
  - SUFFICIENT 모델은 "자동 답변이 정답 문서를 채택하지 못함"을, INSUFFICIENT 모델은 "Top-5에 정답 문서가 있음"을 학습한다.
  - 두 모델 모두 **해당 fold의 학습 질문으로만** 학습한다. 질문의 변형은 Lite CV와 같은 질문 단위 fold로 묶는다.
- **예산 b**:
  - 학습 fold에서 호출률이 b가 되는 임계값을 정하고 평가 fold에 적용한다.
  - UNCERTAIN은 항상 호출하고, 남는 예산만 다른 질문에 쓴다.
  - b는 {0.2, 0.3, 0.4, 0.5, 0.6}이다.
- **native 변형**:
  - P2: `top − t_high ≤ 0.05`
  - P3/P4: 위험 점수 ≥ 0.5

---

## 2. 실행 환경과 비용

**서버와 모델** [측정]
- Ollama 0.40.22, `gemma3:12b` Q4_K_M, digest `b92b2185…`
- context 4096. 일부만 GPU에 올라가 있다(VRAM 5.4 GB / 전체 8.9 GB).
- 동시성 1, `temperature 0`, `format json`, `think false`, timeout 90 s, 재시도 없음.

**Pilot 10건** [측정] (정상 채택 2, 오채택 2, 오거부 2, 조건 불일치 위험 1, 정보 부족 1, 다문서 2)
- JSON 유효 10/10, 통신 오류 0
- 평균 13.8 s / 호출, 예상 전체 시간 약 85분(2시간 이내) → 대규모 실행 진행

**Dev 143 (E0) 비용** [측정]

| 항목 | 평균 | p50 | p95 | 최대 |
|---|---|---|---|---|
| prompt tokens | 1,847 | 1,803 | 2,422 | 3,028 |
| completion tokens | 127 | 117 | 195 | 297 |
| prompt eval (ms) | 1,326 | 1,212 | 2,016 | 5,699 |
| generation (ms) | 10,356 | 9,568 | 16,294 | 25,257 |
| total (ms) | 11,753 | 10,797 | 17,556 | 26,908 |
| wall latency (ms) | 11,814 | 10,874 | 17,606 | 26,944 |

- [해석] 지연의 약 88%는 출력 생성(~127 token, ≈12 tok/s)이다. 입력을 줄여도(E1) 지연은 거의 줄지 않는다(§5).
  지연을 줄이려면 출력 스키마를 줄이는 것(`reason`, `quote` 길이)이 효과적이다.
- 통신 오류와 timeout은 0건이다.
- 실제 호출은 Dev 133건(10건은 Pilot 캐시 재사용), paired 80건, CF 100건, xdoc 40건이다. 걸린 시간은 약 70분(23:53–01:05)이다.

**응답 품질 (Dev 143)** [측정]

| 항목 | 값 |
|---|---|
| JSON 파싱 성공 | 143 / 143 |
| 필수 필드와 enum 유효 | 129 / 143 (무효 14건, 모두 `decision = NEGATIVE_ANSWER`) |
| 모델 SUFFICIENT 중 인용 원문 검증 성공 | 56 / 60 (4건은 인용이 원문에 없어 UNCERTAIN으로 하향) |
| 최종 SEV 판정 | SUFFICIENT 56, INSUFFICIENT 62, UNCERTAIN 25 |
| answer_mode | DIRECT 56, CONDITIONAL 3, NONE 84 |

---

## 3. 정책 비교 (Dev 143, 10 seed × 5-fold CV 평균)

| 정책 | Adoption | FRR | FAR | Evidence F1 | 호출률 | 회수 | 정정 | 새 오류 | 최종 보류율 | 질문당 지연 |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 | 0.766 | 0.216 | 0.155 | 0.500 | 0.000 | 0 | 0 | 0 | 0.132 | 0.0 s |
| P1 | 0.853 | 0.128 | 0.155 | 0.532 | 0.132 | 7.7 | 0 | 0 | 0.025 | 1.5 s |
| P2@native | 0.819 | 0.162 | 0.148 | 0.515 | 0.175 | 7.7 | 0.4 | 3.0 | 0.039 | 2.1 s |
| P2@0.2 | 0.800 | 0.182 | 0.126 | 0.515 | 0.208 | 7.7 | 1.6 | 4.7 | 0.056 | 2.6 s |
| P2@0.3 | 0.774 | 0.208 | 0.072 | 0.518 | 0.298 | 7.7 | 4.5 | 7.0 | 0.069 | 3.8 s |
| P2@0.4 | 0.728 | 0.255 | 0.037 | 0.526 | 0.394 | 7.7 | 6.4 | 11.1 | 0.096 | 5.0 s |
| P3@native | 0.810 | 0.171 | 0.061 | 0.551 | 0.275 | 7.7 | 5.1 | 3.8 | 0.057 | 3.3 s |
| P3@0.2 | 0.829 | 0.152 | 0.082 | 0.548 | 0.216 | 7.7 | 4.0 | 2.1 | 0.045 | 2.6 s |
| P3@0.3 | 0.791 | 0.191 | 0.050 | 0.552 | 0.305 | 7.7 | 5.7 | 5.5 | 0.066 | 3.8 s |
| P3@0.4 | 0.727 | 0.256 | 0.018 | 0.558 | 0.407 | 7.7 | 7.4 | 11.2 | 0.094 | 5.1 s |
| P4@native | 0.810 | 0.171 | 0.069 | 0.551 | 0.362 | 7.7 | 5.1 | 4.2 | 0.064 | 4.2 s |
| **P4@0.2** | **0.839** | **0.141** | **0.098** | 0.548 | 0.214 | 7.7 | 3.2 | 1.3 | 0.044 | 2.5 s |
| P4@0.3 | 0.828 | 0.153 | 0.076 | 0.551 | 0.291 | 7.7 | 4.5 | 2.4 | 0.052 | 3.4 s |
| P4@0.4 | 0.801 | 0.180 | 0.061 | 0.549 | 0.375 | 7.8 | 5.5 | 5.1 | 0.069 | 4.3 s |
| P4@0.5 | 0.767 | 0.215 | 0.048 | 0.550 | 0.483 | 7.8 | 6.4 | 8.3 | 0.090 | 5.6 s |
| RAND@0.2 | 0.839 | 0.141 | 0.146 | 0.536 | 0.195 | 7.8 | 0.6 | 1.4 | 0.034 | 2.3 s |
| RAND@0.3 | 0.814 | 0.168 | 0.137 | 0.537 | 0.284 | 7.9 | 1.2 | 3.9 | 0.050 | 3.3 s |
| RAND@0.4 | 0.777 | 0.205 | 0.113 | 0.546 | 0.389 | 8.1 | 2.6 | 7.4 | 0.071 | 4.6 s |
| P5 | 0.596 | 0.391 | 0.018 | 0.603 | 0.672 | 7.7 | 7.4 | 22.9 | 0.133 | 8.5 s |
| P6 | 0.607 | 0.379 | 0.037 | 0.608 | 1.000 | 8.7 | 7.4 | 23.9 | 0.175 | 11.8 s |

- 회수, 정정, 새 오류는 seed마다 센 건수의 평균이다(평가 fold 질문 143개 기준).
  - 회수: FEG UNCERTAIN/INSUFFICIENT가 정답 채택으로 바뀐 경우
  - 정정: FEG SUFFICIENT 오답이 바르게 바뀐 경우
  - 새 오류: 바르던 결과가 틀리게 바뀐 경우
- 전체 표(P2/P3/P4/RAND × 5개 예산, 최소·최대 포함)는 `metrics-integration.json`에 있다.
- seed별 범위 [측정]:
  - P1: Adoption 0.832–0.876, FAR 0.148–0.167
  - P4@0.2: Adoption 0.820–0.865, FRR 0.115–0.161, FAR 0.093–0.111
  - [해석] 0.01 단위 차이는 seed 변동폭 안에 있다.

### 3.1 호출을 늘려서 생긴 이득과 대상 선택이 좋아서 생긴 이득

- **P4@0.2와 RAND@0.2** [측정]
  - 호출률(0.214 / 0.195), Adoption, FRR은 거의 같다.
  - FAR은 0.098과 0.146, 정정 건수는 3.2와 0.6이다.
  - [해석] Adoption과 FRR 이득은 거의 모두 UNCERTAIN 회수(P1 부분)에서 나온다. 같은 예산에서 FAR 이득은 대상 선택에서 나온다.
- **P2(경계 근접)와 P3/P4(위험 점수)** [측정]
  - 같은 예산 0.2에서 P2는 새 오류 4.7건, P4는 1.3건이다.
  - [해석] t_high 근처의 SUFFICIENT는 대부분 실제로 정답이다. 그런 질문을 다시 확인하면 SEV 오거부만 늘어난다. 위험 점수가 정정할 대상을 더 잘 고른다.
- **호출률을 높일수록 모든 정책에서 Adoption이 떨어진다.**
  - 예산 0.3 이상에서는 SEV가 맞던 SUFFICIENT를 거절하는 비용이 정정 이득보다 크다.
  - [해석] 지금 SEV는 "정답이 있는데 확신하지 못하는" 경우에 보수적이다(§4). 그래서 호출을 넓히는 것보다 좁고 정확하게 고르는 편이 낫다.
- **INSUFFICIENT 선택 회수(P4가 P3보다 추가로 하는 일)** [측정]
  - 회수가 7.7건에서 7.8건으로 늘어 효과가 거의 없다.
  - FEG INSUFFICIENT 중 Top-5에 정답이 있는 경우는 seed 0 기준 5건뿐이다.
  - P4와 P3의 차이는 대부분 SUFFICIENT 위험 모델의 학습 대상에서 나온다. P4가 P3보다 나은 원인을 확정할 수는 없다. [해석]

### 3.2 FEG 점수 구간별 결과 (seed 0)

| top score 구간 | P0 오답 | P1 오답 | P6 오답 |
|---|---|---|---|
| 0.0–0.1 | FR 4 | FR 4 | FR 3, FA 1 |
| 0.1–0.2 | FR 7 | FR 2 | FR 2 |
| 0.2–0.3 | FR 7, FA 2 | FR 5, FA 2 | FR 9 |
| 0.3–0.5 | FR 1, FA 6 | FA 6 | FR 7, FA 1 |
| 0.5–0.7 | FA 1 | FA 1 | FR 8 |
| 0.7–1.0 | 0 | 0 | FR 4 |

FR = false rejection, FA = false acceptance. [측정]

- [해석] Lite의 오답은 0.1–0.5 구간에 몰려 있다. 0.5 이상에서는 Lite가 거의 틀리지 않는다.
- 반면 SEV는 고득점 구간에서도 FR을 12건 만든다. 고득점 SUFFICIENT를 SEV에 보내지 않아야 하는 근거다.

---

## 4. 성공 사례와 실패 사례 (ID만)

**P4@0.2 seed 0 결과 변화** [측정]
- false_rejection → clean: 8건 (UNCERTAIN 회수)
- false_acceptance → correct_rejection: 4건 (정정)
- accepted_with_unlabeled → clean: 3건 (SEV가 근거를 좁힘)
- accepted_with_unlabeled → false_rejection: 1건 (새 오류)

**SEV 단독(P6) Dev 오거부 33건의 원인** [측정]

| 원인 | 건수 | 비고 |
|---|---|---|
| `decision = NEGATIVE_ANSWER` (enum 무효 → 보류) | 13 | 근거가 "불가/미제공"으로 답하는 질문 |
| INSUFFICIENT + `PERSONAL_DATA_REQUIRED` | 12 | 근거가 특정 주문 채널에만 적용된다고 범위를 한정하는데, 질문한 다른 채널에 대한 부정 답을 추론하지 못하고 개인 정보 확인이 필요하다고 판단함 |
| 인용이 원문에 없음 (하향) | 4 | 검증기가 정상 동작 |
| INSUFFICIENT + `MISSING_INFORMATION` | 4 | |

- 예시 ID: gt-d4e8c6f391, gt-ebaeb78e54(같은 질문의 변형), gt-e39ba212e9
- [해석] 두 번째 유형은 condition_change 분석의 C그룹(적용 범위를 밝히고 답할 수 있음)과 같은 현상이다. "근거에만 있는 제한 → CONDITIONAL"이라는 규칙을 모델이 따르지 않았다. CONDITIONAL은 3건뿐이었다.
- `PERSONAL_DATA_REQUIRED` 사용 [측정]
  - 답변 불가 질문 54건 중 29건에서 썼다. 대부분 정답 방향(INSUFFICIENT)이다.
  - 답변 가능 질문 89건 중 13건에서도 썼다. 이 13건은 과잉 사용이다.

**성공 패턴** [측정]
- UNCERTAIN 회수에서는 새 오류가 0건이다.
- 오채택(Lite SUFFICIENT인 답변 불가 질문) 9건 중 P5 기준 8건을 거절 또는 보류로 바꿨다.

---

## 5. 근거 구성 E0 / E1 / E2 (paired, 40문항)

- 대상(seed 0 Lite 기준): UNCERTAIN 19 + SUFFICIENT 오채택 9 + 다른 SUFFICIENT 12, ID 정렬 순
- 구성 방식마다 별도로 호출했고 캐시는 공유하지 않았다.

| 구성 | 평균 근거 수 | prompt tokens | 지연 | 정답 채택 | 오채택 | 오거부 | 무효/하향 |
|---|---|---|---|---|---|---|---|
| E0 공식 Top-5 | 5 | 1,833 | 12.3 s | 19 | 1 | 6 | 5 |
| E1 Lite 선택 근거 | 2.4 | 1,410 (−23%) | 12.2 s | 19 | 1 | 6 | 4 |
| E2 E1 + 다른 문서 후보 | 4.0 | 1,652 | 11.1 s | 19 | 1 | 6 | 5 |

[측정]
- E0와 E1 사이에서 결과가 바뀐 문항은 2건이다(오거부 → 정답 1, 정답 → 오거부 1). E0와 E2는 같다.

[해석]
- 근거를 줄여도 정확도는 유지되고 입력 토큰은 23% 줄었다.
- 지연은 줄지 않았다. 생성이 지연의 대부분을 차지하기 때문이다.
- E2의 대안 근거 추가는 이 표본에서 효과가 없었다.
- 40문항 규모로는 구성 방식 사이의 차이를 판단할 수 없다. 운영 기본값은 E0를 유지하고, 컨텍스트 길이가 문제가 될 때 E1을 쓰는 것을 권장한다.

---

## 6. Counterfactual / xdoc (Stage D, 초안 라벨)

> 라벨, condition 그룹(A/B/C/D), xdoc 라벨은 **검토 전 초안(draft)**이다. 운영 성능으로 해석하지 않는다.
> CF는 질문 1개와 변형 근거 1개로 만든 요청이다. xdoc는 미리 구성한 근거 풀(2–3개)을 쓴다.
> Lite 판정은 seed 0 fold 모델로 냈다. 실제 호출: CF 100건, xdoc 40건, 통신 오류 0건.

### 6.1 Counterfactual 100건 [측정]

표기: S = SUFFICIENT, U = UNCERTAIN, I = INSUFFICIENT

| 변형 | 기대 | SEV 단독 | Lite | P1 결합 | P5 결합 |
|---|---|---|---|---|---|
| original | S 18, I 2 | S14 U3 I3 | S18 U2 | S19 U1 | S14 U3 I3 |
| target_change (대상 교체) | I 20 | S7 U5 I8 | S12 U4 I4 | S14 U1 I5 | S6 U4 I10 |
| condition_change (조건 교체) | I 20 | S11 U1 I8 | S14 U5 I1 | S17 I3 | S10 U1 I9 |
| ├ replace 12 | I | S4 U1 I7 | S9 U2 I1 | S10 I2 | S3 U1 I8 |
| ├ add 7 (문서에만 있는 조건 추가) | I | S6 I1 | S5 U2 | S6 I1 | S6 I1 |
| └ remove 1 | I | S1 | U1 | S1 | S1 |
| ├ 그룹 A (실제로 근거 부족) 10 | I | S5 I5 | S6 U3 I1 | S8 I2 | S4 I6 |
| ├ 그룹 C (적용 범위를 밝히면 답변 가능) 6 | I | S5 I1 | S4 U2 | S5 I1 | S5 I1 |
| info_removal (정보 제거) | I 20 | S4 I16 | S11 U3 I6 | S12 I8 | S2 I18 |
| negation_change (부정 전환) | S 19, I 1 | S13 U4 I3 | S19 I1 | S19 I1 | S13 U4 I3 |

**[해석]**
- **정보 제거**: SEV가 가장 잘 잡는 유형이다(16/20 거절). Lite는 6/20을 거절한다. 다만 Lite가 SUFFICIENT로 판정하면 P1은 SEV를 호출하지 않는다. 그래서 P1의 거절은 8/20에 그친다.
  - 고득점 오채택은 SUFFICIENT 쪽 호출(P3/P4)로만 잡을 수 있다. Phase 3-B의 예측과 같다.
- **조건 교체(replace)**: SEV가 7/12를 거절한다. Lite는 1/12를 거절한다.
- **문서에만 있는 조건 추가(add)**: SEV도 6/7을 SUFFICIENT로 판정했다. CONDITIONAL로 답한 경우는 없다.
  - 프롬프트 규칙("근거에만 있는 제한 → CONDITIONAL")이 이 모델에서는 작동하지 않는다.
- **그룹 C**: SEV가 5/6을 SUFFICIENT로 판정했다. 적용 범위를 밝히고 답할 수 있는 경우라 초안 라벨(I)과 달리 이 판정이 맞을 수도 있다. 라벨 검토가 필요하다.
- **부정 전환과 original**: SEV의 오거부, 보류(각 6/20)가 Lite보다 많다. Dev에서 본 "맞던 답을 거절" 현상과 같다.

### 6.2 xdoc 40건 (구성된 근거 풀) [측정]

| 유형 | SEV 판정 |
|---|---|
| A 호환·보완 (기대 S) | S9 U1 |
| B 결합 불가 | S5 U1 I4 |
| C 충돌 | S3 U7 (`POLICY_CONFLICT` 4건) |
| D 단일 문서로 충분 (기대 S) | S6 U1 I3 |

- 기대 SUFFICIENT인 경우 SEV가 SUFFICIENT를 낸 15건 중 최소 근거 집합을 모두 인용한 경우는 14건(0.933)이다.
- 기대 INSUFFICIENT인 경우 4건을 SUFFICIENT로 판정했다(주로 B 유형).
- [해석]
  - 충돌(C)을 보류로 보내는 동작은 의도대로 대체로 작동한다(7/10).
  - 적용 범위가 다른 문서를 합치지 말라는 규칙(B)은 절반만 지켜졌다(5/10 SUFFICIENT).
  - 다문서 보완(A)은 잘 처리한다.

### 6.3 무효 응답 (CF + xdoc 140건) [측정]

- `decision = NEGATIVE_ANSWER`(enum 무효): 11건(7.9%)
- 인용 검증 실패로 하향: 7건
- Dev와 같은 문제가 이 데이터에서도 재현된다.

---

## 7. 목표 대비 결과

| 목표 | P1 | P4@0.2 | 판정 |
|---|---|---|---|
| Adoption ≥ 0.85 | 0.853 ✓ | 0.839 ✗ | P4는 0.011 미달 |
| FRR ≤ 0.15 | 0.128 ✓ | 0.141 ✓ | |
| FAR ≤ 0.10 | 0.155 ✗ | 0.098 ✓ | P1은 구조적으로 FAR을 바꾸지 못함 |
| 호출률 ≤ 0.40 | 0.132 ✓ | 0.214 ✓ | |

- 네 목표를 동시에 만족한 설정은 없다. [측정]
- GT, 기준, 분할은 바꾸지 않았다.

## 8. 권장 정책 [해석]

1. **1순위: P4(호출률 약 0.2) + E0**
   - 네 목표 중 세 개를 만족한다. Adoption은 Lite보다 +0.07, FAR은 −0.06이다.
   - 질문당 평균 추가 지연은 2.5 s다. 호출된 질문(약 21%)은 약 12 s를 기다린다.
2. **보수적 대안: P1**
   - 새 오류가 0건이고 구현도 가장 단순하다.
   - 다만 FAR은 Lite와 같아서 오채택 위험은 그대로 남는다.
3. **P5와 P6은 권장하지 않는다.**
   - 현재 SEV는 맞던 답을 거절하는 비율이 높다. 넓게 호출할수록 Adoption이 떨어진다.

**주의**
- 정책 설정(P와 b)을 같은 Dev에서 비교해 골랐다. 그래서 1순위 수치는 낙관적이다.
- 예산 임계값과 위험 모델은 fold를 분리했지만, 27개 설정 중 최선을 고른 선택 편향은 남는다.
- 확정하기 전에 다른 데이터로 확인해야 한다.

## 9. 남은 문제와 다음 단계

1. **decision enum 오류(9.8%)**
   - `sev-v2`를 고친 뒤에도 남아 있다. Pilot 10건에서는 재현되지 않아 놓쳤다.
   - 후보 수정: JSON 템플릿에 `"decision": "SUFFICIENT|INSUFFICIENT|UNCERTAIN"`을 직접 쓰고, `NEGATIVE_ANSWER` 설명을 reason_codes 쪽으로만 옮긴다.
   - 검증기에서 `NEGATIVE_ANSWER`를 SUFFICIENT로 바꿔 읽는 방식은 판정을 사후에 느슨하게 만드는 것이라 쓰지 않는다.
   - 수정 후 Dev 143을 다시 실행하는 데 약 30분 걸린다. [추정]
2. **적용 범위 한정 → 부정 답변 추론 실패(12건)**
   - 프롬프트 예시를 추가하거나 CONDITIONAL 규칙을 강화하는 방안을 검토한다.
3. **지연**
   - 생성 토큰을 줄이면(`reason` 생략, 인용 길이 상한 축소) 호출당 지연을 줄일 수 있다. [추정]
4. **운영 연결은 하지 않았다.**
   - feature flag와 런타임 배선은 범위 밖이다.

## 10. 변경 파일

**신규**
- `backend/app/ai/evidence_gate/sev/integration.py`
- `backend/tests/test_evidence_gate_sev_integration.py`
- `rag/evaluation/ace/sev_integration.py`
- `rag/tests/test_sev_integration.py`
- `docs/ace-gate/phase3c-sev-integration.md`

**수정** (모두 이전 SEV 작업에서 만든 미추적 파일)
- `sev/client.py`: `timed` 경로, `ollama_payload`, 서버 시간 필드
- `sev/contracts.py`: `SevRequest.evidence_mode`, `SevResult` 시간 필드
- `sev/verifier.py`: 시간 필드 전달
- `sev/prompt.py`: `sev-v2`, 기본값 변경, 입력 payload에 `evidence_mode` 추가
- `sev/cache.py`: 캐시 키에 `evidence_mode` 추가
- `sev/__init__.py`: `integration` 노출
- `rag/evaluation/ace/sev_benchmark.py`: `run(ids, timed, tag, requests)` 옵션

**수정하지 않음**
- `ollama.py`, Lite 모듈(FEG, CDC, ECM, Constraint-Lite, Answerability-Lite, `sev_handoff`), 공통 `contracts.py`, `lite_benchmark.py`, GT와 라벨

## 11. 테스트

- 신규 테스트 18건이 통과했다(backend 13, rag 5).
  - 정책별 호출 여부, Composer가 후보 밖 근거를 추가하지 않는지, Fusion 규칙과 정책 차단 우선
  - 구성 방식별 캐시 키 분리, sev-v2의 여섯 가지 점검, timed 어댑터 payload가 프로젝트 클라이언트와 같은지
  - 예산 우선순위, 주입 클라이언트로 E1/E2 캐시 분리
- 전체 테스트:
  - backend: 423 passed, 7 skipped, 1 failed
  - rag: 198 passed, 2 failed
  - 실패 3건은 모두 이전부터 실패하던 테스트다: `test_draft_orchestrator::test_prompt_contains_the_customer_rag_v2_safety_contract`, `test_demo_agent_routing`, `test_evaluate_gt_live`
  - 새로 생긴 실패는 없다.

## 12. 재현 명령

```bash
O=data/evaluation/runs/20261214T190000Z-ace-phase3c-sev
C=data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl
G=../evoc-gt/data/evaluation/gt_v2_dev.jsonl
L=data/evaluation/runs/20261214T150000Z-ace-phase3b-lite
P=rag.evaluation.ace.sev_integration
.venv-rag/bin/python -m $P pilot       --out $O --cache-data $C --gt $G --phase3b $L   # 실제 호출 10건
.venv-rag/bin/python -m $P run         --out $O --cache-data $C --gt $G --phase3b $L   # Dev 143 E0
.venv-rag/bin/python -m $P run-paired  --out $O --cache-data $C --gt $G --phase3b $L   # E1/E2 40문항씩
.venv-rag/bin/python -m $P run-stage-d --out $O --cache-data $C --gt $G --phase3b $L   # CF 100 + xdoc 40
.venv-rag/bin/python -m $P evaluate    --out $O --cache-data $C --gt $G --phase3b $L \
    --condition-run data/evaluation/runs/20261214T133513Z-ace-phase3-scope-condition  # 캐시만 사용, 호출 없음
```

- 같은 모델 digest, 프롬프트 해시, 옵션, 입력이면 SEV 캐시(`data/evaluation/ace-gate/sev_cache/`)를 다시 쓰므로 재호출하지 않는다.

**산출물**
- `metrics-integration.json`: 정책 표
- `per-question-seed0.jsonl`
- `metrics-paired-staged.json`: paired 비교와 Stage D
- `paired-E0-E1-E2.jsonl`
- `results-*.jsonl`: SEV 원응답 포함
- `pilot-summary.json`
- `superseded-sev-v2-draft/`: 수정 전 프롬프트 결과, 평가에 쓰지 않음
