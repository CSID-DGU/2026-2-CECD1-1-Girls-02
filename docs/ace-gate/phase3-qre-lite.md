# ACE-Gate Phase 3.1-pre — QRE-Lite

- 작업 브랜치: `feat/ace-gate-phase1` (기준 커밋 `6364c87`). 커밋하지 않았다.
- 코드: `backend/app/ai/evidence_gate/query/` (운영 코드에서 호출하지 않는 독립 모듈)
- 측정 결과: `data/evaluation/runs/20261214T103650Z-qre-lite/` (`summary.json`, `analyses.jsonl`, Git 제외 경로)
- 이 문서의 예시 질문은 모두 합성 질문이다. Dev 질문 원문은 Git 제외 경로에만 있다.

## 1. 역할과 범위

QRE-Lite는 질문의 의미를 구조화하지 않는다. 의미 판단은 이후 ECM의 Semantic Matcher가 맡는다. QRE-Lite가 하는 일은 두 가지다.

1. **원문 보존**: 사용자 입력을 그대로 두고, 최소 정규화한 문장을 따로 만든다.
2. **명시적 조건 추출**: 숫자로 쓰인 값과 글자 그대로의 부정 단서처럼 표면에서 확실한 것만 뽑는다.

기존 Phase 2 Requirement 설계(8유형, INTENT 19종)는 폐기한다. Phase 2 Requirement 라벨은 평가 자료로만 보존한다. QRE-Lite는 이 라벨을 런타임에 참조하지 않는다.

## 2. 구조

```text
backend/app/ai/evidence_gate/
├── __init__.py          # 공개 API: analyze_query, 계약 타입
├── contracts.py         # 공통 데이터 계약 (phase3-common-contracts.md)
└── query/
    ├── __init__.py
    ├── normalization.py # NFC·보이지 않는 문자·공백 정규화 + 원문 offset 맵
    ├── constraints.py   # 정규식 기반 명시적 조건 추출
    └── analyzer.py      # analyze_query(query) -> QueryAnalysis
```

- 의존성은 Python 표준 라이브러리(`re`, `unicodedata`, `decimal`, `dataclasses`, `enum`)뿐이다.
- 형태소 분석기, Kiwi, 사전, LLM, 임베딩 모델을 쓰지 않는다.
- 기존 정규화 코드 재사용 검토 결과:
  - A2(`answerability.py`)의 정규화는 NFC + `​` 제거 + `casefold`이고, 조사와 어미 제거 로직과 결합되어 있다.
  - `gt_dataset.py`는 NFKC를 쓴다. NFKC는 전각 숫자와 호환 문자를 바꾸므로 원문 보존 원칙과 맞지 않는다.
  - 따라서 별도의 최소 구현을 만들었다. A2 코드는 변경하지 않았다.

## 3. 정규화 (`normalize_query`)

| 단계 | 처리 | 하지 않는 것 |
|---|---|---|
| 1 | Unicode **NFC** (분해된 한글을 조합) | NFKC, 대소문자 변환 |
| 2 | 보이지 않는 문자 제거: U+200B/C/D, U+2060, U+FEFF, U+00AD, U+200E/F. 공백이 아닌 제어 문자(Cc) 제거 | 그 밖의 서식 문자 일괄 제거 |
| 3 | 공백 연속(탭, 줄바꿈, NBSP, 전각 공백 포함)을 공백 하나로 바꾸고 앞뒤 공백 제거 | 문장부호, 기호, 숫자, 부정어 변경 |

- 정규화한 문자마다 원문의 `[start, end)` 범위를 기록한다. 그래서 정규화 문장에서 찾은 구간을 원문 위치로 되돌릴 수 있다.
  - NFC 때문에 길이가 바뀌어도, 독립적으로 조합되는 구간 단위로 정확히 대응시킨다.
- 처리 내용은 `warnings`에 `normalization:*` 코드로 남는다.
  - `unicode_nfc_applied`, `zero_width_removed`, `control_char_removed`, `whitespace_normalized`
- 불용어 제거, 형태소 분석, 조사·어미 제거, 어간 추출, 동의어 치환, 재작성, 의도 분류, 상품·브랜드 추출은 하지 않는다.

## 4. 명시적 조건 추출 (`extract_constraints`)

| 유형 | 지원 패턴 (숫자 표기만) | normalized_value | unit |
|---|---|---|---|
| AMOUNT | `18,000원`, `18000원`, `2만원`, `1.5만원`, `5천원`, `1만 5천원` | 원 단위 정수 | `KRW` |
| QUANTITY | 숫자 + `개 판 장 조각 명 회 건 매 박스 잔 인분 세트 봉지 병 캔 g kg ml` | 수 | 단위 원문 |
| DATE | `2026년 12월 31일`, `2026-12-31`/`2026.12.31`, `12월 31일`, `2026년 12월`, `2026년` | `{year, month, day}` (없는 칸은 null) | — |
| DURATION | 숫자 + `개월 달 주(일) 일 시간 분 초 년`(+`간`) | 수 | `month week day hour minute second year` |
| RATIO | 숫자 + `% ％ 퍼센트 프로` | 수 | `percent` |
| COMPARISON | 값 뒤에 붙은 `이상/이하/초과/미만/이내` → 해당 값의 `operator`<br>값 없이 단독으로 쓰인 `초과/미만/이하/이내` → COMPARISON | — | — |
| NEGATION | 단서: `않-`, `못`, `없-`, `아니-/아닌`, `불가(능)`, 띄어 쓴 `안`, `안돼/안되` | null (단서만) | — |

`operator` 값:

| 값 | 의미 |
|---|---|
| `gte`, `lte`, `gt`, `lt` | 명시적인 비교어 |
| `exceeds_unspecified` | `넘다`. 경계값 포함 여부를 알 수 없어 그대로 둔다 |
| `approx` | `약`, `정도`, `쯤`이 붙은 값. 수는 그대로 두고 근사임만 표시한다 |
| `range` | `2~3개` → `{min, max}` |

결과 필드: `constraint_type`, `raw_text`(원문 구간), `source_span`(정규화 문장 구간), `start_offset`/`end_offset`(정규화 기준), `original_start_offset`/`original_end_offset`(원문 기준), `normalized_value`, `unit`, `operator`

### 추론하지 않는 것 (경고만 남김)

| 경고 코드 | 상황 | 예 |
|---|---|---|
| `vague_quantity_not_normalized` | 모호한 수량 | 두세 개, 몇 판, 여러 장 |
| `word_numeral_not_normalized` | 한글 수사 | 한 판, 만오천원 |
| `unitless_number_not_typed` | 단위 없는 숫자, 잘못된 자릿수 구분 | 전화번호, `1,8000원`, `１８，０００원` |
| `two_digit_year_not_expanded` | 두 자리 연도 | `19년 5월 1일` → year=null |
| `day_count_may_be_calendar_day` | `N일`이 기간인지 날짜인지 모호함 | — |
| `negation_scope_unresolved` | 부정 단서가 있음 | 부정 범위와 질문 전체의 극성은 결정하지 않는다 |

추가로 다음은 하지 않는다:

- 숫자와 조건이 무엇에 적용되는지 결정
- 상대 날짜(내일, 다음 주) 해석
- 시각(`11시`) 추출
- `3개월`과 `90일` 사이 환산
- 뜻이 "이상하다"인 경우가 있어 단독 `이상`은 추출하지 않는다
- 뜻이 "넘어지다"인 경우가 있어 값 없이 쓰인 단독 `넘-`은 추출하지 않는다

조건이 없거나 빈 질문도 정상 입력이다. 빈 질문에는 `empty_query` 경고만 붙고 거부하지 않는다.

## 5. 처리 예시 (합성 질문)

| 입력 | 정규화 | 조건 | 경고 |
|---|---|---|---|
| `2026년 12월 31일까지 쿠폰 2개 이상 쓸 수 있나요?` | 동일 | DATE `{2026,12,31}`<br>QUANTITY `2 개 gte` | — |
| `KT 15% 할인은 1일 1회, 20만원 이하만 되나요?` | 동일 | RATIO `15 percent`<br>DURATION `1 day`<br>QUANTITY `1 회`<br>AMOUNT `200000 KRW lte` | day_count… |
| `18,000원 미만이면 안 돼요?` | 동일 | AMOUNT `18000 lt`<br>NEGATION `안` | negation_scope_unresolved |
| `2만원 넘으면 배달돼요?` | 동일 | AMOUNT `20000 exceeds_unspecified` | — |
| `두세 개 정도 주문하면 사용할 수 없는 경우가 있나요?` | 동일 | NEGATION `없는` | negation…<br>vague_quantity… |
| `"  쿠폰​  3개   이상 "` | `쿠폰 3개 이상` | QUANTITY `3 개 gte`<br>raw_text=`3개   이상`, source_span=`3개 이상` | zero_width, whitespace |
| NFD로 분해된 `쿠폰 20% 할인` | NFC 조합 | RATIO `20`<br>원문 offset은 분해된 문자열 기준 | unicode_nfc_applied |

## 6. 경량성 측정 (Dev 143문항, 2026-12-14)

측정 명령:

```
PYTHONPATH=backend:. .venv-rag/bin/python backend/scripts/evaluate_qre_lite.py \
  --gt ../evoc-gt/data/evaluation/gt_v2_dev.jsonl \
  --requirements data/evaluation/ace-gate/labels/requirements_dev.jsonl \
  --out data/evaluation/runs/<UTC>-qre-lite
```

환경: Python 3.14.6, macOS arm64. 질문마다 200회씩 반복해 총 28,600회 호출했다.

| 항목 | 값 |
|---|---|
| 평균 | 0.0133 ms |
| p50 | 0.0128 ms |
| p95 | 0.0191 ms |
| 가장 느린 질문의 평균 | 0.0231 ms |
| 첫 호출 (cold) | 0.046 ms |
| 패키지 import | 0.063 s<br>상위 패키지 `app.ai`가 A2·agent 모듈을 함께 import하기 때문이며, QRE 자체 비용이 아니다 |
| 추가 의존성 | 없음 (표준 라이브러리만) |
| 모델 로딩 | 없음. torch, transformers, sentence_transformers, kiwipiepy, chromadb, onnxruntime, numpy 모두 미로딩 |

- 지연시간은 `analyze_query` 호출만 잰 값이다. Phase 2에서 측정한 A2 게이트 판정 지연(p50 0.090 ms)보다 작다.
- 원문 보존: 143/143이 입력과 같았다.
  - Dev 질문 중 정규화로 바뀐 문장은 0건이었다. 기존 GT에 보이지 않는 문자나 연속 공백이 없기 때문이다.
  - 추출한 조건 전체에서 원문과 정규화 문장 양쪽의 offset이 왕복 검증을 통과했다.
- 추출 결과:
  - 조건이 있는 질문: 31/143
  - 유형별 추출 수: NEGATION 28, AMOUNT 3, QUANTITY 1, DURATION 1
  - 경고: negation_scope_unresolved 27, vague_quantity 8, word_numeral 4, unitless_number 1
  - Dev 질문 대부분은 숫자 조건 없이 구어체로 쓰여 있다. 이 분포는 QRE-Lite가 핵심 의미 판단기가 될 수 없다는 판단을 뒷받침한다.

### Phase 2 Requirement 라벨과의 비교 (잠정: 라벨 미검수)

| 범주 | 결과 |
|---|---|
| NUMERIC/TEMPORAL 중 질문 구간에 숫자가 있는 라벨 (지원 범위) | 5/5 검출 |
| NUMERIC/TEMPORAL 중 한글 수사, 상대 시간 (`한 시간 넘게`, `어제`, `만오천원어치` 등) | 28건. 의도적으로 지원하지 않으므로 미검출로 세지 않음 |
| NEGATION 유형 또는 polarity=negative 요구사항 | 9건 중 8건에서 부정 단서 검출 |

- NEGATION에서 검출되지 않은 1건은 `빼고`(제외 표현)이다. 이는 부정 단서가 아니라 제외 조건이며, 지원하지 않는다.
- INTENT, ENTITY, CHANNEL 등 의도적으로 제외한 유형은 비교하지 않았다.

### 정성 확인 (Dev 질문의 부정 단서 28건)

- 모두 표면상 부정 표현이었다: 못, 안, 없-, 아니-, 불가.
- 이 중 `맛없어요`, `없어져요`, `상관없나요`, `아니면`(선택)은 질문의 논리적 부정이 아니다. 단서로만 전달하고 극성을 결정하지 않는 설계가 필요한 이유다.
- 측정 중 띄어쓰기 없는 문장에서 `불가` 단서가 문장 끝까지 확장되는 문제를 발견해 수정했다. 단서 뒤에 붙는 글자 수를 제한했고, 회귀 테스트를 추가했다.

## 7. 테스트

- `backend/tests/test_evidence_gate_qre_lite.py`: 85개 (파라미터화 포함)
- `backend/tests/test_evidence_gate_contracts.py`: 6개
- 테스트 질문은 모두 합성 질문이다. Dev 질문을 하드코딩하지 않았다.
- 같은 패턴을 여러 변형으로 확인한다: 띄어쓰기, 단위, 조사, 부정어가 들어간 다른 단어.
- 의미 이해를 가정하는 검증은 없다. 예를 들어 부정 범위나 숫자의 적용 대상은 검사하지 않는다.

## 8. 알려진 한계

- 한글 수사와 상대 시간은 추출하지 않는다. Dev의 NUMERIC/TEMPORAL 요구사항 33건 중 28건이 여기에 해당한다. 경고로만 ECM에 전달된다.
- `N일`이 기간인지 날짜인지 구분하지 않는다. DURATION으로 두고 경고를 붙인다.
- 부정 단서는 어휘 수준이다. `안` 뒤에 띄어쓰기 없이 다른 글자가 오는 경우(`안들어왔어요`)는 놓친다. 반대로 `맛없다` 같은 비논리적 부정도 단서로 잡는다.
- `넘다` 계열은 값 바로 뒤에 붙은 경우만 연산자로 기록한다. `안 넘으면`처럼 부정이 사이에 있으면 값과 부정 단서만 따로 남는다.
