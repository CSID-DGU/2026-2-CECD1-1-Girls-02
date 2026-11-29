# Retrieval·Agent·LLM 평가 GT 데이터셋

이 디렉터리에서 Git으로 추적되는 파일은 이 README뿐이다(`.gitignore`: `data/evaluation/*`).
나머지 파일은 회사 FAQ에서 파생된 데이터이므로 로컬에만 둔다.

| 파일 | 역할 | 작성 주체 |
| --- | --- | --- |
| `gt_curated.jsonl` | 사람이 작성한 질문 후보(간접·상황형, 불만, 개별 주문, 안전, 정답 없음) | 사람 |
| `policy_overlap.json` | FAQ와 공식 정책 문서의 관계 결정(평가 보류 / 정책 정답 추가) | 사람(정책 본문 대조 후) |
| `official_document_ids.txt` | Chroma 공식 컬렉션에서 확인한 FAQ 외 승인 문서 ID | Chroma 읽기 전용 조회 |
| `gt_cases.jsonl` | 생성기 출력. 모든 레코드가 `pending` | `rag.scripts.generate_gt` |
| `gt_reviewed.jsonl` | 사람이 검토해 승인한 평가 데이터. 생성기는 이 파일에 쓰지 않음 | 사람 |

원본 `data/faq.json`, Chroma 컬렉션, FAQ 승인 상태는 생성·검증 과정에서 변경되지 않는다.

## 실행

```sh
.venv-rag/bin/python -m rag.scripts.generate_gt \
  --source data/faq.json \
  --curated data/evaluation/gt_curated.jsonl \
  --policy-overlap data/evaluation/policy_overlap.json \
  --extra-document-ids data/evaluation/official_document_ids.txt \
  --output data/evaluation/gt_cases.jsonl

.venv-rag/bin/python -m rag.scripts.validate_gt \
  --gt data/evaluation/gt_cases.jsonl --source data/faq.json \
  --extra-document-ids data/evaluation/official_document_ids.txt --show

# 검토 완료 파일은 모든 레코드가 reviewed이고 평가 보류가 없어야 통과한다.
.venv-rag/bin/python -m rag.scripts.validate_gt --gt data/evaluation/gt_reviewed.jsonl \
  --extra-document-ids data/evaluation/official_document_ids.txt --require-reviewed
```

기본 실행은 결정적이며(같은 입력·`--seed`면 같은 결과) 네트워크를 호출하지 않는다.
`--llm`을 지정할 때만 `OLLAMA_BASE_URL`·`OLLAMA_MODEL`(환경변수, 루트 `.env`, 또는 플래그)로
Ollama를 호출한다. LLM 질문은 원본에 없는 숫자·개인정보·URL이 있으면 버리고, 남은 질문도 `pending`이다.

## 생성 방식

- **규칙 기반(`rule`)**: 카테고리별로 균등하게 뽑은 활성 FAQ마다 원문 질문(`original`) 1개와
  변형 1개를 만든다. 변형은 어미만 바꾼 구어체(`colloquial`)이거나 띄어쓰기·문장부호를 생략한
  형태(`typo_spacing`)다. 내용어를 바꾸는 변형은 규칙으로 의미 보존을 보장할 수 없어 생성하지 않는다.
- **수동 작성(`curated`)**: 간접·상황형·키워드 생략 질문과 FAQ로 답하면 안 되는 질문.
  `required_facts`를 생략하면 출처 FAQ 답변에서 자동으로 추출한다.
- **LLM(`llm`, 선택)**: 위 필터를 통과한 경우에만 남긴다.
- **중복 제거**: 띄어쓰기를 유지한 표면 문자열이 같을 때만 제거한다. 띄어쓰기 변형은
  의도적으로 다른 평가 문항이므로 남긴다. 같은 유형인데 띄어쓰기만 다르면 검증기가 경고한다.

## 레코드 스키마

| 필드 | 의미 |
| --- | --- |
| `id` | `gt-` + 해시. 같은 `query_type`·질문이면 재생성해도 같은 ID |
| `query` | 고객 질문 |
| `query_type` | `faq`, `complaint`, `order_specific`, `safety`, `no_answer` |
| `augmentation_type` | `original`, `natural`, `colloquial`, `indirect`, `typo_spacing`, `keyword_omission`, `situational`, `none` |
| `source_document_ids` | 질문을 만들 때 참조한 FAQ(생성 출처) |
| `relevant_document_ids` | 검색 평가에서 정답으로 인정할 문서. FAQ는 `faq:<FAQ id>`(Chroma `document_id`와 동일), 정책 문서는 Chroma에서 확인한 ID만 사용 |
| `expected_action` | `answer`, `handoff`, `review_required` |
| `required_facts` | 답변에 들어가야 할 사실. 숫자는 정답 문서에 있어야 함 |
| `forbidden_claims` | 답변에 들어가면 안 되는 주장(후보) |
| `review_status` | GT 자체의 검토 상태: `pending`, `reviewed`, `rejected`. FAQ 승인 상태와 무관 |
| `generation_method` | `rule`, `curated`, `llm` |
| `no_answer_reason` | `relevant_document_ids`가 비어 있는 이유(아래) |
| `handoff_reason` | `answer` 외 처리의 사유 |
| `hold_reason` | 정답 키 미확정으로 평가를 보류하는 이유(아래) |
| `notes` | 검토 메모 |

### 정답 없음 vs 정답 미확정 vs 이관

- **정답 없음**: `relevant_document_ids: []` + `no_answer_reason`. 값은 `not_covered_by_faq`,
  `individual_order_lookup`, `incident_investigation`, `unannounced_information`, `inactive_faq_only`이다.
  이유 없이 빈 배열을 두면 검증 오류다. "아직 조사 안 함"과 구분하기 위해서다.
- **정답 미확정**: `hold_reason`. 값은 `policy_conflict`, `policy_detail_mismatch`,
  `policy_relevance_unverified`이다. 보류 문항은 `reviewed`로 확정할 수 없고,
  `evaluation_ready()`에서도 제외된다.
- **이관 판단**: `expected_action`·`handoff_reason`으로 따로 관리한다. 관련 FAQ가 있어도
  개별 사건 확인이 필요하면 `relevant_document_ids`는 그 FAQ를 가리키고 `expected_action`은
  `handoff`·`review_required`가 될 수 있다.

### 필수 사실·금지 주장 생성 기준

- 자동 필수 사실은 답변 문장을 그대로 쓴다. 숫자나 조건·제한 표현이 있는 문장을 우선하고,
  URL·마스킹된 연락처·인사말 문장은 제외한다.
- 자동 금지 주장은 무조건적인 단일 극성 사실만 반전한다(`불가`→`가능`, `미포함`→`포함` 등).
  "~할 수 있습니다", "매장마다/매장에 따라", "다를", "상이", "단,", "일부"처럼 조건부·불확실한
  사실이나 가능·불가가 섞인 문장은 반전하지 않고 빈 배열로 둔다. 반전 결과를 정답 FAQ가 실제로
  말하고 있으면 버린다. 모든 금지 주장은 검토 전 후보다.

## 검증 항목 (`validate_gt`)

JSONL 파싱, 필수 필드, ID·질문 중복, 빈 질문, 개인정보 패턴, 라벨 값 유효성,
문서 ID 존재 여부와 `faq:<id>` 매핑, 비활성 FAQ의 정답 지정, FAQ 질문의 정답 존재,
정답 없음 사유, 비FAQ 질문의 `answer` 금지, 이관 사유, 필수 사실 숫자의 근거,
금지 주장과 필수 사실·원문의 충돌, 평가 보류와 검토 상태의 충돌,
`--require-reviewed`의 검토 완료 여부를 확인한다. 보정 없이 사유를 보고한다.

## 검토 절차

1. `validate_gt --show`로 질문, 정답 FAQ 제목, 필수 사실, 금지 주장, 메모를 함께 본다.
2. 질문이 자연스럽고 정답 집합·사실·금지 주장이 맞는 레코드만 `gt_reviewed.jsonl`로 옮긴다.
   이때 `review_status`를 `reviewed`로 바꾼다. 틀린 레코드는 고치거나 `rejected`로 둔다.
3. `hold_reason`이 있는 레코드는 FAQ와 정책 중 최신 기준이 확정되고 정답 집합을 고친 뒤에만
   보류를 해제한다.
4. `validate_gt --require-reviewed`가 통과한 파일만 평가에 사용한다.

## 실시간 검색·Agent 평가

```sh
.venv-rag/bin/python -m rag.evaluation.evaluate_gt_live --gt data/evaluation/gt_reviewed.jsonl
```

`evaluation_ready()`를 통과한 문항만 사용한다. 하나의 고정 스냅샷에서 Dense(운영), Basic BM25,
Dense+Basic BM25 RRF를 측정하고, Chroma는 읽기만 한다. 결과(`summary.json`, `case-results.jsonl`)에는
질문이 포함되므로 git-ignored 경로인 `data/evaluation/runs/<UTC 시각>/`에 저장한다.

- **검색**: FAQ 문항에 기존 `compute_metrics`를 그대로 적용한다. 문서 단위로 중복을 제거한 순위를
  쓰고, Hit@1, Hit@10, 실제 Recall@5를 보조 지표로 함께 기록한다.
- **Agent 판단**: Backend `rag_evaluation.evaluate_case`·`summarize`를 그대로 쓴다.
  `review_required`는 Backend가 표현하지 못하므로 실제 판단만 기록한다.
- **무관 근거 채택**: 정답이 없고 이관해야 하는 문항에서 컨텍스트 빌더가 근거를 하나라도 채택한
  비율, 그리고 FAQ 문항에서 정답 문서 없이 생성으로 간 비율을 기록한다.

## 기존 평가 코드와의 연결

`rag.app.evaluation.gt_dataset.to_retrieval_case()`가 레코드를 `rag.app.evaluation.schema.GroundTruthCase`
입력(`case_id`, `scope="official"`, `relevant_document_ids`)으로 변환한다.
평가 대상은 `evaluation_ready()`로 먼저 고른다. 기존 `metrics.py`의 `recall_at_5`는 정답 중 하나라도
Top-5에 있으면 1인 HitRate 방식이다. 복수 정답 문항에서 진짜 Recall과 값이 다르다.
Backend `app.ai.rag_evaluation`은 `expected_decision`이 `GENERATE`/`HANDOFF` 두 값뿐이라
`review_required`를 직접 표현하지 못한다.
