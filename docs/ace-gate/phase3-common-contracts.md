# ACE-Gate Phase 3.1-pre — 공통 데이터 계약

- 코드: `backend/app/ai/evidence_gate/contracts.py` (`CONTRACT_VERSION = "ace-contracts-0.2"`)
- 0.2 (Phase 3.2a): `ApplicabilityStatus`, `ScopeAssessment`, `WeakAlignment` 추가. 기존 타입은 그대로다. 정의는 [`phase3-scope-validator-design.md`](phase3-scope-validator-design.md) §6 참조
- 범위: 모듈 사이에서 주고받는 **최소 데이터 구조와 상태의 의미**만 정의한다. 상태를 판정하는 알고리즘(ECM, FEG, Cross-document Coverage)은 구현하지 않았다.
- Semantic Matcher가 MRC로 선정되든 BGE-M3 Multi-vector로 선정되든 바꿀 필요가 없도록 만들었다. 모델에 따라 달라지는 필드(점수 종류, 토큰 정렬 등)는 넣지 않았다.

## 1. 정의한 타입

| 타입 | 종류 | 생산자 → 소비자 |
|---|---|---|
| `QueryAnalysis` | frozen dataclass | QRE-Lite → ECM |
| `ExplicitConstraint` | frozen dataclass | QRE-Lite → ECM (Constraint Validator 예정) |
| `ConstraintType` | StrEnum | — |
| `EvidenceSpan` | frozen dataclass + 원문 검증 | ECM, Matcher → FEG, Trace |
| `CoverageStatus` | StrEnum | ECM → FEG |
| `GateDecision` | StrEnum | FEG → 호출자 (Agent 통합 예정) |

### QueryAnalysis

| 필드 | 설명 |
|---|---|
| `original_query` | 입력 원문 그대로 |
| `normalized_query` | NFC, 보이지 않는 문자, 공백만 정규화한 문장 |
| `explicit_constraints` | `ExplicitConstraint` 튜플. 비어 있어도 정상 |
| `warnings` | 처리 경고 코드 (`normalization:*`, `empty_query`, 미정규화 표현) |
| `version` | 계약 버전 |

### ExplicitConstraint

| 필드 | 설명 |
|---|---|
| `constraint_type` | AMOUNT, QUANTITY, DATE, DURATION, RATIO, COMPARISON, NEGATION |
| `raw_text` | 원문의 해당 구간 |
| `source_span` | 정규화 문장의 해당 구간 |
| `start_offset`, `end_offset` | 정규화 문장 기준 |
| `original_start_offset`, `original_end_offset` | 원문 기준 |
| `normalized_value`, `unit` | 숫자로 쓰인 값의 정규화. 확실하지 않으면 null |
| `operator` | 값에 붙어 쓰인 비교어만 기록한다 (`gte`, `lte`, `gt`, `lt`, `exceeds_unspecified`, `approx`, `range`)<br>**조건이 무엇에 적용되는지는 담지 않는다** |

### EvidenceSpan

| 필드 | 설명 |
|---|---|
| `chunk_id`, `document_id` | 검색 결과 청크와 문서 |
| `text` | 원문 그대로의 근거 구간 |
| `start_offset`, `end_offset` | 검색이 반환한 청크 원문 기준 |
| `source_sha256` | 선택 필드. 원문 해시 |

- 생성할 때 offset이 음수가 아니고 길이가 `text`와 같은지 확인한다.
- `check(source_text)`는 문제 목록을 반환한다:
  - `source_sha256_mismatch`
  - `offset_out_of_range`
  - `text_not_at_offsets`: 원문에 있지만 위치가 다름
  - `text_not_in_source`
- 빈 목록이면 원문에 근거가 있는 것이다. Phase 2 라벨 검증과 같은 규칙(정확한 부분 문자열, offset 일치, 해시 일치)을 따른다.

## 2. CoverageStatus 정의

근거 하나와 질문이 필요로 하는 정보 하나 사이의 관계다.

| 상태 | 의미 | 예 |
|---|---|---|
| `SUPPORTED` | 질문이 물은 대상과 범위에 대해 **답을 판단할 수 있는** 근거가 있다. 명확한 부정 답, 사용자의 잘못된 전제를 반박하는 근거도 포함한다 | "6개월 맞죠?" → 근거 "3개월": SUPPORTED |
| `MISSING` | 필요한 정보가 근거에 없다. 단어나 주제만 겹치는 경우를 포함한다. **다른 대상이나 조건에 한정된 규정**도 이 질문에 답하지 못하므로 MISSING이다 | 포장을 물었는데 근거가 배달 한정 규정인 경우 |
| `UNKNOWN` | 의미나 적용 범위가 불확실해서 판단할 수 없다 | "회원"에 간편 로그인 회원이 포함되는지 모르는 경우 |
| `CONFLICT` | **같은 적용 범위에서** 양립할 수 없는 근거가 함께 확인된 상태. 근거 하나만으로는 성립하지 않고 집합 수준에서 부여된다 | 같은 쿠폰의 상한이 23,000원과 25,000원으로 서로 다른 경우 |

- 사용자의 조건이 정책 조건과 다르다는 이유만으로 CONFLICT를 부여하지 않는다. 이 경우는 SUPPORTED(전제 반박)이거나 MISSING이다.
- 적용 대상이나 정책 시점이 다른 두 문서도 CONFLICT가 아니다. 이런 사례는 평가 데이터의 B 유형(결합 불가)이다.

### Phase 2 라벨과의 차이 (중요)

- Phase 2의 CONFLICT 정의에는 "다른 대상, 조건, 범위로 명시된 청크"가 포함되어 있었다.
- Phase 2 Coverage 셀의 CONFLICT 64개 중 **63개가 `applicability=scope_mismatch`**(28문항)다. 새 정의에서는 이 셀들이 MISSING(또는 UNKNOWN)이다. 동일 범위의 값 충돌은 1개(5ffe2513b1)뿐이다.
- 이 차이 때문에 질문 단위 `all_required_supported`가 바뀌지는 않는다. CONFLICT도 MISSING도 SUPPORTED가 아니기 때문이다.
- 다만 상태별 F1과 Macro-F1은 바뀐다.
- **원본 라벨은 수정하지 않았다.** Phase 3 채점 전에 다음 중 하나를 사용자가 결정해야 한다 (검수 대기열 참조):
  - (a) 평가 시 `CONFLICT + scope_mismatch`를 MISSING으로 바꿔 읽는 변환 규칙을 적용한다
  - (b) overlay로 라벨을 갱신한다

## 3. GateDecision 정의

질문 하나와 검색된 근거 집합 전체에 대한 최종 판정이다.

| 값 | 의미 |
|---|---|
| `SUFFICIENT` | 어떤 근거 집합이 질문이 필요로 하는 모든 정보를 SUPPORTED로 충족한다. 한 문서일 수도 있고, 서로 호환되는 여러 문서일 수도 있다 |
| `UNCERTAIN` | 자동으로 확정할 수 없다. 필요한 정보에 UNKNOWN이나 CONFLICT가 남아 있는 경우다. 검증이나 이관 대상이다 |
| `INSUFFICIENT` | 필요한 정보가 근거에 없다 |

- 이름 충돌 주의: `rag/evaluation/experiment_ace.py`의 `GateDecision`은 평가 실행기의 기록 구조체다. 채택 청크, `sufficient: bool`, trace 등을 담는다.
- 두 구조는 서로 다르다. ECM이 구현되면 실행기 쪽에 다음 매핑을 둔다:

| 이 계약의 값 | 실행기 `sufficient` |
|---|---|
| SUFFICIENT | `True` |
| INSUFFICIENT | `False` |
| UNCERTAIN | 운영점에 따라 다름 (기본값 `False`, 별도 지표로 집계) |

- 이번 작업에서는 `experiment_ace.py`를 수정하지 않았다. Phase 3.0b가 이 파일을 사용 중일 수 있기 때문이다.

## 4. Matcher 출력에 대한 요구사항 (문서 수준, 구조 확정 안 함)

Phase 3.0b에서 `MatcherOutput`을 설계 중이다. 중복을 피하려고 여기서는 타입을 만들지 않고 통합할 때 만족해야 할 요구사항만 적는다.

1. 질문 하나 × 청크 하나(또는 정보 요구 하나 × 청크 하나)마다 결과를 낸다.
2. 근거 구간은 `EvidenceSpan`으로 변환할 수 있어야 한다.
   - MRC: 정답 span의 문자 offset
   - Multi-vector: 최고 정렬 문장 또는 토큰 구간의 문자 offset
   - 토큰 offset을 쓰면 문자 offset으로 바꾸는 책임은 Matcher 쪽에 있다.
3. 점수는 모델별 원점수(`raw_score`)와 점수 종류(`score_kind`)를 함께 낸다. 확률로 보정한 값은 별도 필드로 둔다. CoverageStatus로 매핑하는 기준값은 Matcher 밖(ECM)에서 관리한다.
4. 답이 없다는 판단(MRC의 no-answer, Multi-vector의 기준값 미달)을 명시적으로 표현한다. 이는 MISSING 후보다.
5. 모델 ID와 버전, 처리시간(ms)을 기록한다.
6. 질문 쪽 입력은 `QueryAnalysis.normalized_query`를 기본으로 한다. `explicit_constraints`는 Matcher의 입력이 아니라 이후 Constraint Validator의 입력이다.

Phase 3.0b의 현재 초안 `rag/evaluation/ace/matchers/base.py::MatcherOutput`과 대조한 결과다 (2026-12-14 읽기만 했다):

| 요구사항 | 대응 필드 | 상태 |
|---|---|---|
| 1 | `chunk_id` | 충족 |
| 2 | `candidate_spans{text,start,end}` | 그대로 `EvidenceSpan`으로 변환 가능 |
| 4 | `no_answer_score` | 충족 |
| 5 | `model_name`, `latency_ms` | 충족. 모델 버전은 아직 없음 |
| 3 | — | 통합 시 `score_kind`나 이에 준하는 표기를 추가해야 함 |

- 기술 선정 전이므로 이 계약 쪽에서 해당 구조를 확정하지 않았다.

## 5. Decision Trace 기록 항목 (향후 구현)

질문 하나마다 레코드 하나를 남긴다. 수집기, DB 적재, UI는 구현하지 않았다.

| 구역 | 항목 |
|---|---|
| `meta` | trace_id, 요청 시각, 계약 버전, 코드 커밋, 설정 해시 |
| `query` | `QueryAnalysis` 전체 (원문 포함 여부는 개인정보 정책에 따름) |
| `retrieval` | 검색 방식, Top-K, (chunk_id, document_id, rank, score, content_sha256, authority_level, category) |
| `eligibility` | 청크별 자격 검사 결과. 메타데이터 게이트(`build_official_context`), 권한 수준, 문서 유형, 통과/탈락 사유 코드 |
| `matcher` | 모델 ID와 버전, (정보 요구 × 청크)별 출력 (4절 요구사항), 처리시간 |
| `coverage` | (정보 요구 × 청크)별 `CoverageStatus`, `EvidenceSpan`, 판정 근거 코드 (Matcher 점수 / scope / constraint) |
| `aggregation` | 후보 근거 집합, 집합별 충족 여부, 문서 사이 호환성과 충돌 판단, **선택한 최소 충분 집합과 근거 선택 이유**, **제외한 청크와 제외 이유** |
| `decision` | `GateDecision`, 결정 사유 코드, 검증(SEV) 호출 여부 |
| `timing_ms` | qre, retrieval, eligibility, matcher, coverage, aggregation, verification, total |

- 원칙: trace에서 판정을 다시 계산할 수 있어야 한다. 그래서 청크 원문 대신 `content_sha256`과 span offset을 남긴다.
- 원문 저장 여부는 운영 로그 정책에 따른다.

## 6. 폴더 구조

현재 구조 (실제로 쓰는 패키지만 만들었다):

```text
backend/app/ai/evidence_gate/
├── __init__.py
├── contracts.py
└── query/
    ├── __init__.py
    ├── normalization.py
    ├── constraints.py
    └── analyzer.py
```

향후 확장 예정 구조 (아직 만들지 않음):

```text
evidence_gate/
├── coverage/{semantic,validation}/
├── decision/
├── verification/
└── tracing/
```

- 빈 디렉터리, 추상 기반 클래스, Protocol은 만들지 않았다. 평가용 Protocol은 이미 `experiment_ace.py`에 있다.
- A2(`answerability.py`), Agent, VOC Fallback, Retrieval에 연결하지 않았다. 운영 코드에서 이 패키지를 import하는 곳은 없다.
