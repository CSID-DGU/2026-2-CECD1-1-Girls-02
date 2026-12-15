# Phase 7 — ACE-Gate Decision Inspector

- 작성일: 2026-12-15
- 브랜치: `feat/ace-gate-phase1`. 기준 커밋은 `d62e617`이며, 이번 변경은 커밋하지 않았다.
- 바꾸지 않은 것:
  - 동결 알고리즘(ACE-Gate Lite + sev-v2 + P3@0.2 + E0), 가중치, 임계값, SEV 프롬프트
  - GT, KB, Chroma, VOC 정책, Guardrail
  - 서비스의 `ACE_GATE_MODE`. 기본값 OFF를 그대로 유지했다.
- 이 문서에는 질문 ID, 문서 ID, 집계만 적는다. 질문, KB, 응답 원문은 Git 제외 경로에 있다.

## 1. 개발 목적

- 관리자가 질문 하나를 넣으면 다음을 한 화면에서 확인할 수 있게 한다.
  - 같은 공식 검색 결과에 대한 A2와 동결 ACE-Gate의 판정
  - 근거별 점수, FEG/P3/SEV/Fusion/CDC 단계
  - 예상 대응 경로
- 화면은 기존 eVOC 관리자 프론트엔드 안에 추가했다.
- Phase 4 연구 집계는 실시간 분석과 분리된 탭에 보여준다.

## 2. 기존 프론트엔드 구조와 디자인 재사용 방식

**확인한 구조**

| 항목 | 실제 코드 |
|---|---|
| 프레임워크 | React 19 + Vite 8, JavaScript (TypeScript 사용 안 함) |
| 라우팅 | 라우터 라이브러리 없음. `App.jsx`의 `view` state로 화면 전환 |
| 메뉴 | 사이드바 없음. 상단 `Header.jsx`의 `ADMIN_MENU` (상담원 워크스페이스, 대시보드) |
| 공통 컴포넌트 | `Common.jsx`의 `ErrorBox`, `Loading`, `Pagination`, `SourceList` |
| 디자인 클래스 | `.panel`, `.chip`/`.chip-row`, `.inquiry-status` 배지, `.metric-list`, `.stat-card`, `.empty-state`, `.form-field`, `.primary`/`.secondary` |
| API Client | `api.js`의 `request()` (`{status, code, message, data}` 계약, `ApiError`) |
| 인증 | 프론트엔드 로그인은 시연용 화면. 기존 관리자 API도 "시연용: 인증 생략" |
| 차트, 아이콘, 탭, 테이블 | 라이브러리와 공통 컴포넌트 없음 |
| 테스트 | 프론트엔드 테스트 도구 없음 |
| 다크 모드 | 없음 |

**재사용 방식**

- 새 UI 라이브러리를 설치하지 않았다.
- 페이지 머리말은 기존 `customer-page-heading`, `eyebrow`, 제목, 설명 구조를 그대로 썼다.
- 탭은 FAQ 분류 선택에 쓰던 `.chip-row`/`.chip.selected`를 재사용했다.
- 판정·상태 배지는 기존 `.inquiry-status`의 색 tone을 썼다.
  - answered(초록), reviewing(노랑), escalated(주황), received(파랑), closed(회색)
- 처리 시간은 `.metric-list`, 연구 목표는 `.stat-card`, 빈 화면은 `.empty-state`를 썼다.
- 오류는 `ErrorBox`, 입력은 `.form-field`, 버튼은 `.primary`/`.secondary`를 썼다.
- 전용 스타일은 `frontend/src/ace-gate.css` 한 파일에 `ace-` 접두사로만 두었다.
  - 테이블, 막대, 경계 구간 시각화에만 쓴다.
  - 색은 기존 팔레트(#2868d9, #36ae70, #e4a460, #9fb4d4 등)만 사용했다.
- 기존 공통 CSS는 수정하지 않았다.
- 반응형은 기존 900px, 620px breakpoint를 따랐다.

## 3. 관리자 메뉴와 라우팅

| 항목 | 내용 |
|---|---|
| 메뉴 | 상단 관리자 메뉴 마지막에 **ACE-Gate 분석** 추가 (`Header.jsx`의 `ADMIN_MENU`) |
| 경로 | URL 라우팅이 없는 프로젝트이므로 `view = "ace-gate"`로 진입 (`App.jsx`). `/admin/ace-gate` 같은 URL은 없다 |
| 접근 제어 | 메뉴 숨김 대신 Backend에서 검사한다(§13) |

- 기존 화면은 고객 메뉴와 관리자 메뉴를 한 줄에 모두 노출한다. 역할 구분은 원래 없다.
- 이 구조는 바꾸지 않았다. 고객용 메뉴 분리는 기존 인증이 생긴 뒤의 과제다.

## 4. 실제 구현 화면 구성

| 탭 | 내용 |
|---|---|
| 실시간 분석 | 질문 입력(1,000자 제한, 글자 수), 요청 유형(고객 문의 / 관리자 AI 초안), 관리자 토큰, 실행·초기화·다시 분석하기 버튼, 로딩·오류·빈 상태 |
| | A2 vs ACE-Gate 비교 카드, 판정 차이 안내, 예상 대응 경로(A2 / ACE-Gate), 단계별 처리 시간 |
| 근거 분석 | Top-5 근거 테이블, 문서별 Dense/MV/SV1 막대, 발췌 펼치기, SEV 인용 근거 (원문 검증 통과분만) |
| 판정 상세 | 11단계 파이프라인 상태, FEG Decision Boundary, P3 Selector, SEV Inspector, Decision Fusion, CDC, QRE-Lite, ECM 특징표 |
| 연구 결과 | 목표 달성 카드, Test 95 표, Dev Group CV 표, 지표별 막대, 유의성 표, 연구 한계 |

**결과 관리 방식**

- 분석 결과는 페이지 state에 한 번만 저장한다.
- 근거 분석과 판정 상세 탭은 같은 결과를 재사용한다. 탭을 바꿔도 API를 다시 호출하지 않는다(§16에서 실측).
- 매 요청에 순번을 붙인다. 순번이 다른 이전 응답은 버려서, 이전 결과와 새 결과가 섞이지 않는다.
- 분석 중에는 실행 버튼을 비활성화한다.

## 5. Backend 분석 API

`POST /api/v1/admin/ace-gate/analyze` (`backend/app/api/admin_ace_gate.py`)

**입력**

- `question`: 1~1,000자. 공백만 있으면 거부한다. 고객 챗봇 API와 같은 제한이다.
- `requestType`: `CUSTOMER_CHAT` 또는 `AGENT_DRAFT`

**처리 순서** (`backend/app/ai/evidence_gate/runtime/inspector.py`)

1. 관리자 검사(§13)와 입력 검증
2. 기존 Guardrail과 가맹 상담 규칙. 차단되면 이후 단계를 실행하지 않는다.
3. 기존 `OfficialRetrievalAdapter.search_official` 1회
4. 같은 hits로 기존 A2(`assess_answerability` + `build_official_context`)
5. 같은 hits로 동결 `AceGate.assess`. SEV는 P3가 선택한 경우에만, 기존 `SevGuard`로 호출한다(동시성 1, digest 확인, 재시도 없음).
6. 예상 경로 계산. 공식 근거가 있으면 기존 `DraftOrchestrator._required_escalation_reason`을 그대로 적용한다.
7. 정제된 결과 반환

**응답 필드**

- `analysis_id`, `algorithm_version`, `frozen_config_version`, `request_type`
- `guardrail`, `retrieval`, `a2_result`, `ace_gate_result`, `comparison`, `evidence`, `pipeline`
- `frozen`, `qre`, `ecm`, `feg`, `selector`, `sev`, `fusion`, `cdc`
- `expected_route`, `timings`, `errors`
- 실행되지 않은 단계는 null이다. 판정과 경로는 모두 서버가 계산하며, 프론트엔드는 재계산하지 않는다.

**운영 코드 재사용과 변경 범위**

- 연구용 `rag/evaluation` 코드는 연결하지 않았다.
- 동결 게이트에는 `inspect` 인자를 추가했다. 기본값은 None이다.
  - 전달된 경우에만 같은 호출의 중간 객체(특징, Lite 판정, SEV 결과)를 담아 준다.
  - 판정에는 관여하지 않는다(§15에서 parity로 확인).
- `RequestFeatures`에는 `query_analysis` 필드를 추가했다(관측용).

**실행 모드 격리** (`backend/app/ai/runtime.py`의 `get_ace_gate_inspector`)

- 서비스 모드가 OFF이면 별도의 ACTIVE 게이트를 만든다.
  - 설정은 `settings.model_copy(update={"ace_gate_mode": "ACTIVE"})` 복사본을 쓴다. 환경 변수는 바꾸지 않는다.
  - 기존 BGE-M3 인스턴스(`RagAgentRuntime.embedder`)를 공유한다.
- 서비스가 SHADOW나 ACTIVE이면 그 게이트를 그대로 쓴다. 따라서 SEV 동시 호출 제한도 공유된다.
- 고객 챗봇과 관리자 초안 그래프의 모드는 변하지 않는다(테스트로 확인).

**부작용 없음**

- 답변 생성, VOC 검색, DB 세션, 문의·초안·상담원 연결 생성을 하지 않는다.
- 신규 테이블이나 migration이 없다.
- 결과는 응답으로만 반환하고 저장하지 않는다.

## 6. A2 vs ACE-Gate 비교 구조

| 구분 | 표시 항목 |
|---|---|
| A2 | 채택/거부, 카테고리 판정(추론 카테고리), 키워드 판정, 거부 사유(기존 문구), 채택 근거 수와 ID, 판정 시간 |
| ACE-Gate | FEG 초기 판정, 최종 판정(출처 feg/sev), 최고 FEG 점수, P3 선정, SEV 호출·상태·판정, 채택 근거 수와 ID, 판정 시간 |
| 차이 | `comparison.decided_at`: SEV가 판정을 바꿨으면 SEV, 아니면 FEG |

- 차이 안내에는 "정답(GT)이 없는 실시간 질문이므로 판정 차이만 표시합니다. 판정 차이는 개선 여부를 뜻하지 않습니다."를 함께 표시한다.
- 카테고리 거부와 키워드 거부의 구분은 다음 값으로만 계산한 표시용 분류다. A2 판정 자체는 재구현하지 않았다.
  - `assess_answerability`가 반환한 `inferred_categories`
  - `rejected_chunk_ids`
  - 문서 카테고리
- 근거 ID는 문서 ID와 짧은 해시로 표시한다. 전체 chunk ID는 tooltip으로 볼 수 있다.

## 7. 검색 근거 시각화

**테이블 열**

- 순위, 문서 ID·제목, 카테고리
- 검색 점수, Dense, MV, SV1, FEG 점수
- A2 채택, FEG 채택, CDC 선택, SEV 근거, 최종 채택
- 최종 채택 행은 배경색으로 구분한다.
- 값이 없으면 `N/A`로 표시한다. 0으로 대체하지 않는다.

**막대 차트**

- 문서마다 Dense, MV, SV1 막대를 그리고 "최종 채택 / 미채택" 배지를 붙였다(CSS 막대).
- 축 범위는 실제 점수의 최솟값과 최댓값을 0.1 단위로 내림·올림해 정한다. 실측 예: 0.5–0.7.

**함께 표시하는 안내**

- 세 점수는 정의가 다르다. 점수는 정답 확률이 아니며, 점수 크기만으로 충분성을 확정하지 않는다.

**발췌**

- 최대 160자이며 PII를 마스킹한다(`redact_pii`). 원문 전체는 응답에 넣지 않는다.
- SEV 인용은 `quote_found = True`(원문 일치 검증 통과)인 것만 텍스트로 보낸다. 검증에 실패한 인용은 텍스트 없이 "불일치"만 보낸다.

## 8. FEG 및 P3 시각화

**FEG Decision Boundary**

- 세 구간을 표시한다: INSUFFICIENT, UNCERTAIN, SUFFICIENT.
- 근거별 FEG 점수를 표시하고, 최고 점수는 굵게 강조한다.
- 임계값 t_low 0.138, t_high 0.206은 프론트엔드에 하드코딩하지 않았다. 서버가 동결 모델에서 읽어 `frozen` 필드로 보낸다.
- 경계 규칙: score ≥ t_low이면 UNCERTAIN, score ≥ t_high이면 SUFFICIENT (`feg.decide`와 같다).
- 읽기 전용이며 변경 기능은 없다. 확률이나 백분율로 표현하지 않았다.

**P3 Selector**

- 표시 항목: FEG 초기 판정, S-risk와 t_call(0.800), 선정 여부, 실제 호출 여부, 사유
- 사유 5종: uncertain, sufficient_high_risk, sufficient_low_risk, insufficient_skip, no_official_evidence
- "호출 대상이지만 서버 또는 실행 조건으로 검증하지 못함" 경로도 구분해 표시한다.
- S-risk 막대에 t_call 기준선을 함께 그린다.
- "P3@0.2는 Dev에서 선정한 정책 설정이며 모든 요청 집합에서 호출률 20%를 뜻하지 않음 (Test 실측 8.4%)"을 명시했다.

## 9. SEV 검증 결과 표시

**호출된 경우**

- 모델, 프롬프트 버전, 검증 상태, 판정(answer_mode), reason codes
- 검증된 근거 ID, 인용별 원문 일치 여부
- 적용 조건, 누락 정보, 처리 시간과 시도 횟수

**미호출인 경우**

- P3 사유를 보여준다.

**호출 대상인데 실패한 경우**

- 장애 유형을 보여주고 "UNCERTAIN(보류)으로 처리, 정상 SUFFICIENT 아님"을 표시한다.

**노출하지 않는 것**

- SEV 프롬프트와 자유 형식 `reason`은 응답에 포함하지 않는다.
- 적용 조건과 누락 정보는 계약 필드이므로 표시한다. 단, "모델 출력(정책 아님)"으로 표시하고 200자로 자른다.

**경고 문구**

- 상시 표시: "SEV SUFFICIENT는 모델의 검증 판정이며 정답을 보장하지 않습니다. Phase 6에서 관련 없는 근거를 SUFFICIENT로 인정한 의미적 오판정이 확인되었습니다."

## 10. Decision Fusion 및 CDC 표시

**Fusion**

- FEG → SEV(또는 SKIP) → 최종 흐름
- 변경 여부와 방향(상향/하향)
- 근거 수 흐름: 후보 → FEG 채택 → 최종
- 최종 근거 ID, fusion notes

**CDC**

- 입력(FEG 채택), 선택, 제거(사유 포함), 취소 여부

**함께 표시하는 안내**

- "근거 수 감소를 품질 향상으로 판단하지 않습니다."
- 토큰 절감률은 이 경로에서 실측하지 않으므로 표시하지 않았다.

## 11. 예상 대응 경로

| 코드 | 화면 표시 | 판단 근거 (기존 정책) |
|---|---|---|
| `OFFICIAL_ANSWER_POSSIBLE` | 공식 근거 답변 가능 | 채택 근거가 있고 Orchestrator 사전 규칙에 걸리지 않음 |
| `HANDOFF_EXPECTED` | 상담원 연결 예상 | 근거 부족, 또는 Orchestrator 규칙(안전·긴급 등) |
| `VOC_FALLBACK_REVIEW` | 관리자 VOC Fallback 검토 가능 | 관리자 초안이고 공식 근거가 없으며 `is_safety_risk`가 아님. VOC 검색은 실행하지 않음 |
| `GUARDRAIL_BLOCKED` | 기존 Guardrail 차단 | `evaluate_input_guardrail` 또는 가맹 상담 규칙 |
| `RETRIEVAL_FAILURE` | 공식 검색 장애 | `OfficialRetrievalUnavailable` |
| `A2_FALLBACK` | A2_FALLBACK (ACE-Gate 미실행) | 동결 모델, IDF, schema, 특징 계산 실패. 서비스의 on_error=a2와 같은 의미이며, 대체 경로는 A2 기준으로 함께 표시 |

- 화면에는 "기존 라우팅 정책에 따른 예상 경로이며 답변 생성·VOC 초안·상담원 연결은 실행하지 않았습니다."를 항상 표시한다.
- 생성 단계의 형식 검증 실패처럼 실제 생성을 해야 알 수 있는 결과는 예측하지 않는다.

## 12. 연구 결과 탭

- 출처: Phase 4 Part 1(Group CV), Part 2(Test 95) 보고서. 수치는 보고서와 대조했다.
- 데이터는 `frontend/src/lib/aceGateResearch.js`에 공개 가능한 집계값만 정적으로 둔다. GT, 질문, KB는 번들에 없다.
- 탭 맨 위에 "연구 평가 집계입니다 (실시간 분석과 무관)"를 표시한다.

**목표 달성 현황 (Test 최종)**

| 지표 | 결과 | 목표 | 판정 |
|---|---|---|---|
| Adoption | 83.1% | ≥ 85% | 미달 |
| FRR | 10.9% | ≤ 15% | 달성 |
| FAR | 2.8% | ≤ 10% | 달성 |
| SEV 호출률 | 8.4% | ≤ 40% | 달성 |

**유의성 표기** (질문 그룹 단위 paired bootstrap)

| 평가 | 비교 | 결과 |
|---|---|---|
| Test | A2 대비 Adoption, FRR | 유의 |
| Test | A2 대비 FAR | 유의하지 않음 (CI [−0.282, 0.000]) |
| Test | 무작위 대비 FAR | 유의하지 않음 |
| Dev | 무작위 대비 FAR | 유의 (−0.061 [−0.114, −0.019]) |

**연구 한계 (7항목)**

- Adoption 목표 미달
- Test 95의 과거 참조 이력
- 독립 Blind 평가 미완료
- Test FAR 개선의 유의성 미확보
- Phase 6 사람 평가 미완료와 자동 라우팅 결과의 성격
- SEV 의미적 오판정 사례
- LLM Judge 결과는 잠정

## 13. 접근 제어와 민감 정보 보호

**발견 사항**

- 기존 프로젝트에는 관리자 인증이 없다. 기존 관리자 API에도 "시연용: 인증 생략"이라고 적혀 있다.
- 사용할 기존 인증이 없으므로, 새 인증 체계를 만들지 않고 이 API에만 최소 보호를 넣었다.

**넣은 보호**

| 설정 | 동작 |
|---|---|
| `ACE_GATE_INSPECTOR_ENABLED` | 기본 false. false이면 404 `ACE_GATE_INSPECTOR_DISABLED`이며 런타임도 만들지 않음 |
| `ACE_GATE_INSPECTOR_ADMIN_TOKEN` | 활성화된 경우 `X-Admin-Token`이 이 값과 일치해야 함 (`hmac.compare_digest`) |

- 토큰이 없으면 401, 다르면 403이다.
- 서버에 토큰이 설정되지 않았으면 모든 요청을 403으로 거부한다.
- 검사는 Backend에서 한다. 프론트엔드는 토큰을 React state에만 두고 저장하지 않는다.

**민감 정보 보호**

- 응답에 들어가지 않는 것:
  - 질문 원문
  - KB 원문 전체 (발췌만 160자 이하, PII 마스킹)
  - VOC 내용
  - SEV 프롬프트와 자유 형식 사유
  - 내부 서버 주소
- 서버 로그에는 분석 ID와 판정 같은 ID·상태만 남는다(INFO).
  - Smoke 동안 서버 로그를 확인했고, 질문 원문은 0건 기록됐다.
- 질문과 토큰은 localStorage와 sessionStorage에 저장하지 않는다.
  - 브라우저에서 확인한 결과 기존 키 `evoc.chat.sessionKey`만 있었다.

## 14. 자원 및 장애 처리

**자원**

- BGE-M3는 서비스 인스턴스를 공유한다.
- 검색은 1회이며, A2와 ACE-Gate는 같은 hits를 쓴다.
- SEV는 P3가 선택한 경우에만 1회 호출하고 재시도하지 않는다. 기존 동시성 제한(1)과 큐 대기(5 s)를 그대로 쓴다.
- 분석 동시 실행은 서버에서 1건으로 제한한다. 초과하면 429 `ACE_GATE_ANALYSIS_BUSY`다.
- 화면은 분석 중 실행 버튼을 비활성화한다.

**장애 표시** (UI 문구 기준)

| 장애 | 표시 |
|---|---|
| 동결 모델 미설치 | FROZEN_NOT_INSTALLED |
| IDF 파일 누락 | IDF_MISSING |
| 모델 또는 schema 불일치 | SCHEMA_MISMATCH |
| 특징 계산 실패 | FEATURE_FAILURE |
| 공식 검색 장애 | RETRIEVAL_FAILURE |
| Ollama(SEV) 오프라인 | SEV_SERVER_OFFLINE |
| SEV 처리 | SEV_TIMEOUT, SEV_INVALID_OUTPUT(JSON/enum), SEV_QUOTE_VERIFICATION_FAILED, SEV_MODEL_MISMATCH, SEV_BUSY |
| 관리자 권한 오류 | 401, 403 메시지 |

- 게이트 장애는 `A2_FALLBACK`으로 표시하며 ACE-Gate 판정으로 보이지 않게 했다.
- SEV 장애는 UNCERTAIN으로 표시하며 SUFFICIENT로 보이지 않는다.

**서비스 격리**

- 분석은 별도 엔드포인트와 별도 슬롯에서 실행된다. 고객과 관리자 서비스 그래프를 호출하지 않는다.

## 15. 테스트 결과

**신규 테스트** (`backend/tests/test_ace_gate_inspector.py`, 30건 통과)

- 접근 제어: 비활성 기본값, 토큰 없음 401, 잘못된 토큰 403, 서버 토큰 미설정 시 403
- 입력 오류: 공백, 1,001자, 잘못된 유형, 누락
- 경로별 동작:
  - Guardrail과 가맹 규칙 차단 시 검색 0회
  - 검색 1회이며 A2와 ACE-Gate가 같은 hits 사용
  - 동결 판정이 게이트 직접 호출 결과와 같음
  - P3 미선택 시 SEV 0회, 선택 시 1회와 인용 검증
  - 검증되지 않은 인용은 미노출이며 SUFFICIENT가 아님
  - SEV 오프라인 시 UNCERTAIN과 오류 표시
  - INSUFFICIENT이고 관리자 초안이면 VOC 검토 경로
  - 동결 파일, IDF, schema, 해시 오류 시 A2_FALLBACK
  - 특징 실패 표시, 검색 장애 표시
- 자원과 격리:
  - 동시 실행 제한, 429
  - 응답에 질문, 원문, 서버 주소 없음
  - 서비스가 OFF일 때 별도 게이트를 쓰고 모드를 바꾸지 않음
  - 서비스 게이트가 있으면 재사용
  - 동시 요청 결과가 섞이지 않음

**전체 회귀 테스트**

| 스위트 | 결과 | 실패 내역 |
|---|---|---|
| backend | 501 통과 (기존 471 + 신규 30), 7 skip, 1 실패 | 기존 `test_draft_orchestrator::test_prompt_contains_the_customer_rag_v2_safety_contract`. Phase 5·6 보고서의 기존 실패와 같음 |
| rag | 210 통과, 2 실패 | 기존 `test_demo_agent_routing`, `test_evaluate_gt_live` |

신규 실패는 없다.

**정적 검사와 빌드**

- ruff: 이번 변경 파일에서 위반 0건. 저장소 전체에 있는 다른 파일의 기존 경고는 수정하지 않았다.
- 프론트엔드: `npm run build` 성공.
- 프론트엔드 테스트 도구가 없어 새 프레임워크는 도입하지 않았다. 실제 브라우저 확인(§16)으로 대신했다.

**동결 알고리즘 회귀**

- 설정 sha256 `3897a8fa…` 그대로
- SEV 프롬프트 sha256 `c0179af6…`가 manifest와 일치
- `evidence_gate/sev`, `frozen` 디렉터리 diff 없음
- Dev 143 parity (`service_parity`, 결과 `parity-dev.json`):

| 비교 | 판정 | 근거 선택 | P3 호출 | S-risk 최대 차이 |
|---|---|---|---|---|
| logic | 0 | 0 | 0 | 5.0e-13 |
| pipeline (MPS) | 0 | 0 | 0 | 6.1e-6 |

## 16. 실제 서비스 Smoke Test

**환경**

- 로컬 Backend(uvicorn) 설정: `ACE_GATE_MODE=OFF`, Inspector 활성화, 임시 토큰
- 실제 Chroma와 GPU Ollama(gemma3:12b)에 연결
- Vite dev server
- 격리된 headless Chrome 프로필(사용자 프로필과 분리)을 DevTools Protocol로 조작
- 결과: `data/evaluation/runs/20261215T210000Z-ace-phase7-inspector/smoke.jsonl` (Git 제외)
- 스크린샷: 로컬 scratchpad (KB 발췌가 포함되어 Git에 넣지 않음)

**API 사례** (ID만, 기존 Phase 6 사례 재사용, 새로운 성능 평가 아님)

| 사례 | ID | A2 | ACE-Gate (FEG → 최종) | P3 / SEV | 예상 경로 A2 / ACE |
|---|---|---|---|---|---|
| 토큰 없음 / 잘못된 토큰 | – | – | – | – | 401 / 403 |
| 1. 둘 다 채택 | gt-31ca6391fc | 채택 1 | SUFF → SUFF (5건) | low risk, 미호출 | 답변 가능 / 답변 가능 |
| 2. A2 거부, ACE 채택 | gt-612d7b018d | 거부 | SUFF → SUFF | low risk, 미호출 | 상담원 / 답변 가능 |
| 3. UNCERTAIN과 SEV 호출 | gt-760fa89170 | 거부 | UNC → SUFF | uncertain, SEV OK SUFF | 상담원 / **상담원** (Orchestrator 안전 규칙) |
| 4. 근거 부족 | gt-78fe86a400 | 거부 | UNC → INSUFF | uncertain, SEV OK INSUFF | 상담원 / 상담원 |
| 5. 관리자 VOC 검토 | gt-a24ebc4b5d, gt-aa6661c03d | 거부 | INSUFF | insufficient_skip | VOC 검토 / VOC 검토 |
| 6. Guardrail 차단 | 합성 질문 | – | – | – | Guardrail 차단 (검색 0회) |
| 7. SEV 서버 장애 | gt-760fa89170 | 거부 | UNC → **UNC** | SEV_SERVER_OFFLINE | 상담원 / 상담원 |
| 8. Phase 6 의미적 오판정 | gt-66ecf82648 | 거부 | SUFF → SUFF | high risk 0.915, SEV OK SUFF (`faq:95`) | 상담원 / 답변 가능 |
| 9. 가맹 정책 확인 | gt-150d96f51c | 거부 | SUFF → SUFF | low risk, 미호출 | 상담원 / 답변 가능 |

- **SEV 장애 시뮬레이션 (사례 7)**: SEV 주소만 닿지 않는 로컬 주소로 둔 두 번째 로컬 인스턴스에서 실행했다. 공유 서버 설정은 바꾸지 않았다.
- **사례 3, 4의 첫 실행**: SEV가 30 s timeout(기존 설정)으로 실패했다. GPU 서버의 모델 로딩 때문으로 보인다.
  - 화면에는 `SEV_TIMEOUT`, 최종 UNCERTAIN으로 정상 표시됐다.
  - 모델이 로드된 뒤 다시 실행한 결과를 위 표에 적었다.
- **사례 8**: Phase 6에서 발견한 오판정이 재현됐다. Inspector로 다음을 바로 확인할 수 있었다.
  - SEV가 인정한 근거는 `faq:95`이고, GT 관련 문서 `faq:78`은 FEG와 CDC는 통과했지만 SEV 근거가 아니다.
  - 그 결과 최종 채택이 `faq:95` 한 건으로 줄었다.
- **지연**:
  - SEV 미호출: 0.1~0.4 s (첫 요청은 검색 warm-up으로 5.9 s)
  - SEV 호출: 9~13 s

**브라우저 확인 결과**

- 상단 메뉴에 "ACE-Gate 분석"이 표시되고 페이지 진입이 정상이다.
- 기존 대시보드와 상담원 워크스페이스로 이동해도 정상 동작한다.
- 화면 상태:
  - 토큰 없이 실행하면 오류 문구가 표시된다.
  - 실제 분석(사례 8)에서 4개 탭이 모두 렌더링된다.
  - Guardrail 차단 시 근거 탭은 빈 상태로 표시된다.
- 분석 API 호출은 모두 2회였다(토큰 없음 1회, 실제 1회).
  - 분석 중 실행 버튼을 다시 눌러도 추가 요청이 없었다.
  - 탭을 4번 전환해도 재호출이 없었다.
- 콘솔 오류 0건, 화면에 `NaN`·`undefined` 표시 0건
- 1440px, 390px 폭 모두 확인했다.
  - 390px 폭에서 처음에는 가로 넘침이 있었다. grid 자식의 `min-width`를 수정한 뒤 해소됐다.
  - 넓은 테이블은 카드 안에서 가로로 스크롤된다.

## 17. 변경 파일 목록 (미커밋)

| 파일 | 변경 |
|---|---|
| `backend/app/ai/evidence_gate/runtime/inspector.py` | 신규: 분석 서비스 |
| `backend/app/api/admin_ace_gate.py` | 신규: 관리자 분석 API와 토큰 검사 |
| `backend/tests/test_ace_gate_inspector.py` | 신규: 30개 테스트 |
| `backend/app/ai/evidence_gate/runtime/gate.py` | `assess(..., inspect=None)` 추가 (판정 불변) |
| `backend/app/ai/evidence_gate/runtime/features.py` | `RequestFeatures.query_analysis` 추가 (관측용) |
| `backend/app/ai/runtime.py` | `RagAgentRuntime.embedder` 필드, `get_ace_gate_inspector()` |
| `backend/app/core/config.py` | `ace_gate_inspector_enabled`(False), `ace_gate_inspector_admin_token` |
| `backend/app/core/errors.py` | 오류 코드 4개 추가 |
| `backend/app/main.py` | 라우터 등록 |
| `frontend/src/pages/AceGateInspector.jsx` | 신규: 4개 탭 페이지 |
| `frontend/src/ace-gate.css` | 신규: `ace-` 전용 스타일 |
| `frontend/src/lib/aceGateResearch.js` | 신규: Phase 4 공개 집계 |
| `frontend/src/api.js`, `App.jsx`, `components/Header.jsx` | API 함수, 화면 전환, 메뉴 1개 |
| `docs/ace-gate/phase7-decision-inspector.md` | 본 보고서 |

`docs/rag-experiments/`는 이전처럼 이번 작업과 무관하며 손대지 않았다.

## 18. 실행 및 시연 방법

1. 루트 `.env`(Git 제외)에 다음 값을 추가한다. 서비스 모드 `ACE_GATE_MODE`는 바꾸지 않는다.

   ```bash
   ACE_GATE_INSPECTOR_ENABLED=true
   ACE_GATE_INSPECTOR_ADMIN_TOKEN=<임의의 긴 비밀값>
   ACE_GATE_IDF_PATH=<idf.json>
   ACE_GATE_DOC_CACHE_PATH=<mv-doc-cache.npz>     # 선택
   ```

2. Backend를 실행한다.

   ```bash
   cd backend && PYTHONPATH=..:. uvicorn app.main:app
   ```

3. Frontend를 실행한다. Backend 주소가 기본값과 다르면 `VITE_API_BASE_URL`을 지정한다.

   ```bash
   cd frontend && npm run dev
   ```

4. 로그인 화면(시연용)에서 진입한 뒤, 상단 **ACE-Gate 분석**을 연다.
5. 질문, 요청 유형, 관리자 토큰을 입력하고 **분석 실행**을 누른다.

**시연 순서 권장**

| 순서 | 사례 | 보여줄 내용 |
|---|---|---|
| 1 | §16의 사례 2 | A2 거부 / ACE 채택 |
| 2 | 사례 3 | SEV가 판정을 상향하지만 기존 안전 규칙으로 상담원 연결 |
| 3 | 사례 8 | SEV 오판정을 근거 탭에서 확인 |
| 4 | 관리자 AI 초안 | VOC 검토 경로 |
| 5 | Guardrail 차단 | 차단 상태 |
| 6 | 연구 결과 탭 | 목표 달성 현황과 연구 한계 |

## 19. 미검증 범위와 남은 위험

1. **가맹 문의 정책 확인 (§15 지시 사항)**
   - 결론: 코드 정책의 우회는 발견되지 않았다.
     - `gt-150d96f51c`에 대해 Guardrail(`backend/app/ai/guardrails.py:139`)과 Orchestrator 규칙을 모두 실행했다. 둘 다 handoff 조건에 해당하지 않았다.
     - 기존 규칙 `requires_franchise_handoff`(`backend/app/ai/handoff.py:42`)는 의도적으로 "개별 상담 요청"만 연결하고, 일반 가맹 정보 질문은 허용한다.
     - 분석 API와 ACTIVE 서비스는 이 규칙을 그대로 적용한다.
   - 차이의 정체: 이 문항의 GT 기대 경로(`official_handoff`)와 코드 정책 사이의 불일치다.
   - 결정(2026-12-15): 기존 코드 정책을 유지한다. GT와 운영 정책의 불일치는 별도 검토 대상으로 기록하고, 기존 실험 결과는 그대로 보존한다.
2. **관리자 인증**
   - 프로젝트 공용 관리자 인증이 없어 공유 토큰 방식을 썼다. 사용자별 권한과 감사 기록은 없다.
   - 상단 메뉴는 기존처럼 모든 사용자에게 보인다. API는 토큰이 없으면 거부한다.
3. **SEV 첫 호출 timeout**
   - GPU 서버에 모델이 내려가 있으면 첫 SEV가 30 s를 넘길 수 있다(실측 2건).
   - 화면은 보류로 정상 표시한다. 시연 전에는 warm-up 분석을 1회 해 두는 것을 권장한다.
4. **IDF 누락과 schema 불일치의 실제 화면**
   - 단위 테스트로만 확인했다. 실제 서버를 일부러 망가뜨려 확인하지는 않았다.
5. **환경 범위**
   - Linux와 CPU 서버, 다크 모드(기존에 없음), 프론트엔드 자동 테스트(도구 없음)는 확인하지 않았다.
6. **예상 경로의 한계**
   - 생성 단계 결과(형식 검증 실패 등)는 예측하지 않는다. VOC 검색 결과 유무도 확인하지 않는다(검색하지 않음).
7. **연구 결과 탭의 수치**
   - 정적 파일이다. 보고서가 바뀌면 함께 갱신해야 한다.
8. **SEV 의미적 오판정**
   - Phase 6의 사례가 그대로 재현된다(사례 8). 알고리즘은 수정하지 않았다.
