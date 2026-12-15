# ACE-Gate Phase 3.2a — Scope Validator 설계 (Multi-vector 정렬 + KB IDF)

- 상태: **기술 검증용 구현**. 최종 Applicability 판정 정책은 정하지 않았다(ECM 상세 설계에서 결정).
- 실험 결과: [`phase3-scope-validator-report.md`](phase3-scope-validator-report.md)
- 운영 Agent, A2, VOC Fallback, Retrieval, ChromaDB는 연결·변경하지 않았다.

## 1. 구현 구조

| 위치 | 내용 | 의존성 |
|---|---|---|
| `rag/app/semantic/multivector.py` | BGE-M3 Multi-vector 인코딩, 토큰 정렬, 문서 벡터 캐시 | numpy, FlagEmbedding(지연 import) |
| `backend/app/ai/evidence_gate/scope/idf.py` | KB IDF 생성·저장·조회·버전 검증 | 표준 라이브러리 |
| `backend/app/ai/evidence_gate/scope/importance.py` | 토큰 범주(Unicode 속성만 사용)와 중요도 가중치 | 표준 라이브러리 |
| `backend/app/ai/evidence_gate/scope/validator.py` | SV-1 / SV-2 신호 계산, `ScopeAssessment` 생성 | 표준 라이브러리 |
| `backend/app/ai/evidence_gate/contracts.py` | `ApplicabilityStatus`, `ScopeAssessment`, `WeakAlignment` 추가 (`ace-contracts-0.2`) | — |
| `rag/evaluation/ace/scope_benchmark.py` | 비교 평가 실행기 (실험 전용) | — |
| `rag/evaluation/ace/matchers/multivector.py` | Phase 3.0b 실험 어댑터. 이제 위 모듈에 위임한다 (점수 계산 중복 제거) | — |

권장 구조(`backend/.../evidence_gate/semantic/`)와 다르게 모델 연산을 `rag/app`에 둔 이유:

- backend는 이미 같은 프로세스에서 `rag.app.retrieval.dense.BgeM3Embedder`를 import한다(`backend/app/ai/runtime.py`).
- BGE-M3, torch, numpy 의존성은 rag 쪽에만 있다. backend `pyproject.toml`에는 없다.
- Scope 판단은 순수 Python이다. 정렬 결과를 `AlignmentLike` Protocol로만 읽으므로 backend가 rag 타입을 import하지 않는다.
- 빈 `semantic/` 모듈은 만들지 않았다.

## 2. Multi-vector 재사용 방식

- 질문-청크 쌍마다 유사도 행렬을 **한 번** 계산한다. 같은 행렬에서 다음을 모두 얻는다.
  - 기존 점수: 질문 토큰별 최댓값의 평균. `BGEM3FlagModel.colbert_score`와 같은 식이다.
  - 토큰별 최대 유사도
  - 정렬 위치
- 동등성 확인:
  - 815쌍(Dev Top-5 715 + Counterfactual 100)에서 Phase 3.0b 공식 점수와의 최대 차이가 3.6×10⁻⁷이다.
  - 단위 테스트로 공식 함수와도 비교한다.
- Scope Validator는 저장된 정렬 결과만 읽는다. 질문과 문서에 대해 MV 연산을 다시 하지 않는다.
- 질문 인코딩은 요청당 1회다. 문서 벡터는 캐시에서 재사용한다(측정: 820 조회 중 적중 820).

### 문서 벡터 캐시 (`DocumentVectorCache`)

| 항목 | 정책 |
|---|---|
| 키 | `chunk_id` + 원문 sha256 |
| 파일 단위 검증 | 인코더 fingerprint(모델 id, revision, max_length, fp16 여부, 점수 종류)가 다르면 **파일 전체를 로드하지 않는다** (`cache_fingerprint_mismatch`) |
| 누락 / 원문 변경 | `on_miss="encode"`: 즉시 인코딩하고 경고를 남긴다(`document_vectors_missing_encoded_at_request` / `..._content_changed_...`)<br>`on_miss="error"`: `KeyError` (실험에서 사용) |
| 저장 | npz(float32 기본) + JSON manifest(토큰 id, 토큰, offset, 특수 토큰 여부, truncation) |
| 위치 | Chroma에 넣지 않는다. 실험 캐시는 Git 제외 run 폴더에 둔다 |

## 3. 토큰 정렬 정보

`MultiVectorAlignment` 필드:

- 기본 정보: `chunk_id`, `model_name`, `model_revision`, `score_type`, `relevance_score`
- 질문 토큰: `query_token_ids`, `query_tokens`, `query_token_offsets`, `query_token_is_special`
- 문서 토큰: `document_token_ids`
- 정렬 결과: `token_max_similarity`, `matched_document_token_index`, `matched_document_token`, `matched_document_token_offset`
- 상태: `query_truncated`, `document_truncated`, `latency_ms`, `warnings`

토큰 대응 규칙(FlagEmbedding 구현을 그대로 따른다):

1. 토크나이저를 `truncation=True`와 같은 `max_length`(512)로 호출한다.
2. colbert 벡터는 `input_ids[1:]`에 대응한다. CLS는 제외하고, 마지막 `</s>`는 포함한다. 패딩은 제거한다.
3. 벡터 수와 토큰 수가 다르면 **예외를 낸다**. 토큰 라벨이 다른 벡터에 붙는 일이 없게 하기 위해서다.
4. offset은 fast tokenizer의 offset mapping을 사용한다.
   - sentencepiece 앞 공백은 제거한다.
   - 다음 경우에는 위치를 만들지 않고 `None`으로 둔다.
     - 특수 토큰
     - 글자가 없는 단어 경계 토큰 `▁`: fast tokenizer가 다음 글자 위치를 붙여 반환하는 경우가 있었다
     - 공백만 남는 구간
5. truncation은 원문 전체 토큰 수가 `max_length`를 넘을 때 표시한다. Phase 3.0b 진단 코드는 truncation 시 마지막 토큰 라벨이 어긋났는데, 이번에 수정했다. 점수에는 영향이 없었다.

검증 결과:

| 대상 | offset 원문 일치 | 위치 없음 | 불일치 |
|---|---|---|---|
| 질문 토큰 | 3,089 | 178 (모두 `▁`) | 0 |
| 문서 토큰 | 23,220 | 942 (모두 `▁`) | 0 |

**정렬 위치는 의미상 가장 비슷한 토큰의 위치일 뿐이다. 답을 뒷받침하는 검증된 `EvidenceSpan`이 아니다.**

## 4. Dense Retrieval과의 공유

| 항목 | 결과 (측정) |
|---|---|
| 모델 인스턴스 | `MultiVectorEncoder.from_embedder(embedder)`가 `BgeM3Embedder`의 `BGEM3FlagModel`을 그대로 사용한다. 동일 객체(`is`)이고 Dense 벡터 차이는 0이다 |
| 접근 방식 | `BgeM3Embedder`에 공개 접근자가 없어 비공개 속성 `_model`을 읽는다. 공개 접근자를 만들려면 `dense.py` 수정이 필요하다(이번 범위 밖) |
| 질문 forward pass | **질문당 2회로 늘어난다.** Retrieval 호출이 dense 벡터만 요청하기 때문이다. 질문 MV 인코딩 비용: CPU mean 91~102 ms (실행별), MPS mean 52 ms |
| 문서 벡터 | Chroma에는 dense 벡터만 있다. MV 문서 벡터는 별도 캐시가 필요하다(청크 200개 기준 float32 93.6 MB) |
| 디바이스 | 운영 `BgeM3Embedder`는 이 Mac에서 MPS를 자동 선택한다. 실험은 CPU로 측정했다 |

공유 시 모델 메모리는 추가되지 않는다. 다만 RSS로는 확인하지 못했다(MPS 메모리는 RSS에 잡히지 않는다). 공유 여부는 객체 동일성으로 확인했다.

통합할 때 결정할 것:

- (a) Retrieval 질문 인코딩에서 colbert 벡터를 함께 받을지. 이렇게 하면 forward 1회로 줄지만 `dense.py`를 수정해야 한다.
- (b) 공식 KB 적재(`ingestion`) 시점에 MV 문서 캐시를 생성하고 검증하는 절차.
- (c) 캐시 누락 시 정책. 운영 기본값 후보는 `encode` + 경고다.

## 5. KB IDF

`IDF(t) = log((N + 1) / (df(t) + 1)) + 1`

| 항목 | 정책 |
|---|---|
| 코퍼스 | 공식 컬렉션 문서 스냅샷 `official_texts.jsonl` (evoc-gt, Git 제외). 103 문서 = FAQ 72 + 정책 섹션 31. VOC와 평가 질문은 쓰지 않는다 |
| 집계 단위 | `document_id`. 같은 문서의 여러 청크는 합친 뒤 1회만 센다. 검색 청크 108개는 모두 해당 문서 원문의 부분 문자열이었다 |
| 토큰 | BGE-M3 토크나이저 id. 정렬 결과와 같은 id 체계다. 특수 토큰은 제외한다 |
| 문장부호 | IDF는 계산하되 중요도 가중치는 0이다. Unicode 범주 P/S/Z/C로만 구성되거나 `▁`만 있는 토큰이 해당한다 |
| KB 밖 토큰 | IDF는 df = 0 값(최댓값 5.64)이고 `in_kb=False`로 보고한다. 가중치 정책은 두 가지다: `formula`(그대로 사용) / `exclude`(0) |
| 값 범위 | 1.00 ~ 4.95 (KB 밖 5.64). N이 작아 상한이 정해져 있으므로 별도 cap은 두지 않았다 |
| 버전 | 토크나이저 id·revision과 코퍼스 sha256을 기록한다. `check()`가 불일치를 보고한다. KB나 토크나이저가 바뀌면 재생성한다 |
| 런타임 | 오프라인으로 생성한 JSON(16 KB)을 조회만 한다. 로드 1.6 ms, 상주 메모리 약 0.22 MB, 조회 0.09 µs/토큰 |

**IDF는 희소도 추정이며, 대상 토큰이라는 판정이 아니다.** 실험에서 IDF 상위 토큰은 대부분 질문의 구어체 어미나 기능어였다. 원인은 KB가 격식체 FAQ/정책 문서이기 때문이다(보고서 §7).

## 6. Scope Validator 신호와 출력 계약

`w_i`는 내용 토큰이면 IDF, 특수·문장부호 토큰이면 0이다. `s_i`는 질문 토큰 i의 최대 유사도다.

| 신호 | 식 | 비고 |
|---|---|---|
| SV-0 `relevance_score` | 기존 MV 평균 (변경 없음) | 기준선 |
| SV-1 `weighted_relevance_score` | Σ w_i s_i / Σ w_i | MV 점수를 대체하지 않는 별도 값 |
| SV-2a `important_token_coverage` | Σ w_i [s_i ≥ τ] / Σ w_i | |
| SV-2b `top_important_coverage` | 상위 k개(기본 3) 중요 토큰 중 s_i ≥ τ 비율 | |
| SV-2c `weakest_important_similarity` | 상위 k개 중요 토큰의 최소 s_i | τ 없음 |

`ScopeAssessment` 필드:

- 점수: `chunk_id`, `relevance_score`, `weighted_relevance_score`, `important_token_coverage`, `top_important_coverage`, `weakest_important_similarity`
- 정렬 근거: `weak_alignment_tokens` (질문 토큰과 위치, 유사도, 중요도, 정렬된 문서 토큰과 위치), `token_importance`, `matched_document_positions`
- 판정 관련: `mismatch_candidate`, `applicability`, `uncertainty_reasons`
- 기타: `latency_ms`, `warnings`, `version`

판정 규칙:

- `applicability`는 이번 단계에서 **항상 `UNKNOWN`**이다. 낮은 커버리지를 MISMATCH로 확정하지 않는다. 신호가 적용 범위 판정으로 검증되지 않았기 때문이다.
- `mismatch_candidate`는 상위 k개 중요 토큰 중 하나라도 s_i < τ이면 참이다. 판정이 아니라 후보 표시다.
- `uncertainty_reasons`에 들어가는 값:
  - `important_token_weakly_aligned`
  - `query_tokens_out_of_kb:<n>`
  - `query_truncated`, `document_truncated`
  - `no_weighted_tokens`, `few_weighted_tokens`
  - IDF 버전 불일치 코드
- `ScopeConfig` 기본값(τ = 0.5, k = 3, `oov_policy="formula"`)은 실험용이며 검증된 정책이 아니다.
- `ApplicabilityStatus`(적용 대상 일치)와 `CoverageStatus`(필요 정보 존재)는 별개 축이다. Phase 2 라벨과 CONFLICT 63개는 변환하지 않았다.

## 7. 이번 단계에서 하지 않은 것

- Constraint Validator, Answerability, ECM, FEG, CDC, SEV/LLM
- 문서 사이드카 기반 Scope 판정, Localized Matching, 브랜드 구분
- 형태소 분석기, 수작업 사전, 동의어 사전
- Agent·Guardrail·Retrieval·ChromaDB 변경
