# Phase 5 — ACE-Gate 실제 eVOC 서비스 통합

- 작성일: 2026-12-15
- 브랜치: `feat/ace-gate-phase1` (기준 커밋 `f3ff1b8`). 이번 변경은 커밋하지 않았다.
- 대상 알고리즘: **ACE-Gate Lite + sev-v2 + P3@0.2 + E0** (동결본 `ace-gate-20261215-v1`, 설정 sha256 `3897a8fa…`)
- 가중치, 임계값, 특성, 프롬프트, 결합 규칙은 변경하지 않았다. 재학습이나 Test 기반 수정도 없다.

## 요약

| 구분 | 결과 |
|---|---|
| 구현 | 동결 모델 로더, 요청 단위 특성 계산, 게이트 실행 서비스, OFF/SHADOW/ACTIVE 플래그, SEV 장애 처리, Decision Trace |
| 동결 일치 (Dev 143) | 저장된 ECM 기반 비교: 판정·근거·P3 호출 **불일치 0건** / 운영 경로 전체 재계산: **불일치 0건** |
| 통합 테스트 | 신규 38건 통과. 기존 실패 3건 외 신규 실패 없음 (backend 467 통과·1 실패, rag 205 통과·2 실패) |
| 실제 서비스 Smoke | 실제 Chroma(읽기 전용)와 실제 GPU Ollama로 ACTIVE 8건, SHADOW 5건, OFF 5건, SEV 오프라인 2건. DB 쓰기 없음 |
| 기본값 | `ACE_GATE_MODE=OFF`. 공유 운영 환경 설정은 변경하지 않았다 |

---

## 1. 실제 서비스 통합 구조

확인한 실제 구조는 다음과 같다.

- **프로세스 구조**: Backend(FastAPI)와 RAG는 **같은 프로세스**에서 돈다.
  - `app/ai/runtime.py`가 `rag.app.retrieval.dense.BgeM3Embedder`와 `rag.app.retrieval.official`을 직접 import한다.
  - 그래서 별도 RAG 서비스 API는 만들지 않았다.
  - Multi-vector 계산은 **검색용으로 이미 로딩된 BGE-M3 인스턴스를 공유**해 같은 프로세스에서 수행한다.
- **고객 경로와 관리자 경로**:
  - 고객 챗봇: `api/chat.py` → `chat_service.ask`
  - 관리자 AI 초안: `InquiryAiService.generate_draft`
  - 두 경로 모두 같은 LangGraph(`app/ai/agent.py`)를 실행한다.
  - 공식 근거 판정 지점은 그래프의 `retrieve` 노드 하나다.
  - 기존 A2 = `assess_answerability` + `build_official_context`
- **통합 방식**: `retrieve` 노드에 모드별 분기만 추가했다. 나머지는 그대로다.
  - 그대로 둔 것: `classify` 단계의 Guardrail, 규칙 기반 Handoff, `voc_fallback`, `generate`, `handoff` 노드, Orchestrator, 프롬프트

```
classify ─┬─ 안전·규칙 handoff ─────────────────────────────► handoff        (변경 없음, 게이트 이전)
          └─ retrieve: 공식 Top-5 검색 1회
                ├─ OFF    : A2 판정
                ├─ SHADOW : A2 판정 + 백그라운드 ACE-Gate(같은 hits) → 비교 로그만 기록
                └─ ACTIVE : ACE-Gate 판정 (게이트 실패 시 on_error 정책)
                     ├─ SUFFICIENT → 채택 근거만 build_official_context → generate
                     └─ UNCERTAIN/INSUFFICIENT → (관리자 초안) 기존 voc_fallback / (고객) handoff
```

새 운영 모듈은 `backend/app/ai/evidence_gate/runtime/`이다.

| 파일 | 역할 |
|---|---|
| `frozen.py` | 동결 패키지와 IDF 로딩 및 검증, 표준화 로지스틱 추론 |
| `features.py` | 요청 단위 ECM 행 계산: QRE-Lite, MV, SV-1, Constraint-Lite, Answerability-Lite, 공식 자격, 문서 벡터 캐시 |
| `gate.py` | `decide_lite`(동결 FEG-LR, CDC, P3 규칙), `SevGuard`(SEV 호출 제한), `AceGate.assess`(결합과 trace) |
| `service.py` | `AceGateRuntime`(OFF/SHADOW/ACTIVE, 오류 정책, Shadow 큐), `build_ace_gate_runtime(settings, embedder)` |

- 운영 경로는 `rag/evaluation`에 의존하지 않는다.
- 사용하는 RAG 쪽 운영 모듈은 기존에도 Backend가 쓰던 `rag.app.semantic.multivector`뿐이다.

## 2. 기존 A2와 ACE-Gate 연결 지점

- **연결 지점**: `agent.py`의 `retrieve` 노드
  - 검색 결과 `hits`(Top-5)를 한 번만 받아 A2 또는 ACE-Gate에 전달한다. 검색을 다시 실행하지 않는다.
  - 테스트에서 `search.calls == 1`로 확인했다.
- **ACTIVE에서 SUFFICIENT일 때**: 최종 채택 근거 ID 순서대로 hits를 골라 기존 `build_official_context`에 넣는다.
  - 공식 자격(승인, 활성, 범위)과 6,000자 예산 검사는 그대로 다시 적용된다.
  - `answerability_reason="ace_gate_sufficient"`
- **ACTIVE에서 SUFFICIENT가 아닐 때**: 빈 컨텍스트를 넘기고, 사유를 `ace_gate_uncertain` 또는 `ace_gate_insufficient`로 남긴다.
  - 이후 경로 선택(VOC 또는 handoff)은 기존 `route_after_retrieve` 규칙을 그대로 따른다.
- **검색 장애**: `OfficialRetrievalUnavailable`는 게이트보다 먼저 처리된다.
  - `retrieval_failed=True`가 되고, 게이트 호출 없이 handoff로 간다. VOC로도 가지 않는다.
  - 따라서 검색 장애와 정상적인 근거 부족이 구분된다.
- **SEV 적용 조건**: SEV가 검증한 `applicable_conditions`는 trace에 보존된다.
  - 답변 생성 계약(`DraftRequest`)과 프롬프트는 바꾸지 않았다. 그래서 답변 생성기에는 전달되지 않는다(§16 참고).

## 3. Backend/RAG 프로세스 간 인터페이스

- 같은 프로세스이므로 새 API는 없다. 인터페이스는 Python 호출이다.
  - `AceGateRuntime.assess_active(query, hits: tuple[RetrievedChunk, ...]) -> ActiveResult`
  - `AceGateRuntime.submit_shadow(query, hits, a2_summary) -> dict` (예외를 내지 않음)
  - `AceGate.assess(...) -> AceGateOutcome`

`AceGateOutcome`의 필드는 다음과 같다.

| 필드 | 내용 |
|---|---|
| `decision` | 최종 판정 (SUFFICIENT / UNCERTAIN / INSUFFICIENT) |
| `evidence_ids` | 최종 채택 공식 근거 |
| `feg_decision` | FEG 초기 판정 |
| `sev_called`, `sev_decision`, `sev_status` | SEV 호출 여부와 결과 |
| `applicable_conditions` | SEV가 검증한 적용 조건 |
| `source` | 판정 출처 (feg / sev / no_official_evidence) |
| `trace` | §9의 Decision Trace |

- **BGE-M3 공유**:
  - `MultiVectorEncoder.from_embedder(embedder)`가 기존 `BgeM3Embedder`의 `BGEM3FlagModel`을 재사용한다.
  - Smoke 후 프로세스 안의 `BGEM3FlagModel` 인스턴스는 **1개**였다.
  - 질의 colbert 벡터를 얻기 위한 forward가 1회 추가된다(약 50~60 ms).
- **장치**: 기존 임베더가 장치를 정하며, 그 동작은 바꾸지 않았다.
  - 개발 Mac에서는 FlagEmbedding 기본 동작으로 MPS가 선택됐다. CUDA가 없는 서버에서는 CPU다.
  - GPU(CUDA)로 옮기는 코드는 추가하지 않았다.
- **Shared model revision**: 허브 이름(`BAAI/bge-m3`)으로 로딩된 모델은 경로에 revision이 없다.
  - 그래서 로컬 캐시에서만(네트워크 없이) snapshot revision을 확인해 동결 값(`5617a9f6…`)과 비교한다.
  - 다르면 `encoder_revision_mismatch`로 게이트 실패 처리한다.

## 4. Frozen Model 로딩 및 배포 방법

| 산출물 | 위치 | Git |
|---|---|---|
| `ace-gate-config.json` (가중치, intercept, 표준화, 특성 순서, 이중 임계값, P3 위험 모델, t_call, SEV 설정, 결합 규칙) | `backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1/` | 포함 (연구 동결본과 바이트 동일) |
| `manifest.json` (공개 가능한 해시, 버전, digest, IDF 검증값) | 같은 폴더 | 포함 |
| SV-1 `idf.json` (KB 문서 빈도에서 파생) | 운영 서버의 보호된 경로, `ACE_GATE_IDF_PATH` | **제외** |
| Multi-vector 문서 캐시 `.npz` (선택) | `ACE_GATE_DOC_CACHE_PATH` | **제외** |
| 연구 동결본(`dev-decisions.jsonl`, 전체 manifest) | `data/evaluation/ace-gate/frozen/20261215-final-v1/` | 제외 (검증용) |

**로딩 시점**

- 모드가 OFF가 아니면 첫 요청이나 `warmup` 때 **한 번** 로딩한다.
- 실패하면 원인을 기억하고 요청마다 다시 시도하지 않는다. 재시작해야 다시 로딩한다.

**`frozen.load` 검증 항목** (실패 사유 코드)

| 검증 | 실패 사유 코드 |
|---|---|
| 파일 존재 | `missing_file:*` |
| 스키마 버전 | `schema_version_mismatch` |
| 동결 상태 | `config_not_frozen` |
| 설정 sha256 = manifest | `config_hash_mismatch` |
| FEG 특성 `(mv, sv1)`과 위험 특성 13개의 순서와 길이 | `*_feature_schema_mismatch` |
| 표준화 scale > 0 | (검증) |
| t_low ≤ t_high | (검증) |
| CDC 설정 | (검증) |
| `sev-v2`, `P3@0.2`, `E0` | (검증) |
| 코드의 `PROMPTS["sev-v2"]` sha256 = manifest | `prompt_hash_mismatch` |
| config digest = manifest digest | (검증) |
| IDF의 `corpus_sha256`, `df_canonical_sha256` = manifest | `idf_hash_mismatch` |
| IDF 토크나이저와 revision | `idf_tokenizer_mismatch` |

- 운영 중 재학습은 없다.
- GT와 평가 데이터에 대한 런타임 의존성도 없다.

**IDF 설치 (팀원 전달 방법)**

1. KB 원문(`official_texts.jsonl`)이 있는 보호된 환경에서 다음을 실행한다.

   ```bash
   python -m rag.evaluation.ace.scope_benchmark idf --kb <official_texts.jsonl> --out <dir>
   ```

   같은 KB면 생성 시각을 제외하고 동일한 표가 만들어진다(2026-12-15 확인).
2. 만든 `idf.json`을 서버의 보호된 경로에 두고 `ACE_GATE_IDF_PATH`로 지정한다.
3. 로딩할 때 해시가 manifest와 다르면 게이트가 켜지지 않는다. 이때는 A2 경로로 동작하며 `A2_FALLBACK`이 기록된다.
4. KB가 바뀌면 해시가 달라진다. 그때는 재동결과 재평가 대상이다.

## 5. Feature Flag 설정 방법

모든 설정은 기존 `Settings`(`.env`)를 따른다. 주소를 코드에 넣지 않았다.

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `ACE_GATE_MODE` | `OFF` | `OFF` / `SHADOW` / `ACTIVE` |
| `ACE_GATE_FROZEN_DIR` | 저장소 내 `ace-gate-20261215-v1` | 동결 패키지 폴더 |
| `ACE_GATE_IDF_PATH` | 없음 | KB 파생 IDF (필수, Git 외부) |
| `ACE_GATE_DOC_CACHE_PATH` | 없음 | 문서 multi-vector 캐시 (선택) |
| `ACE_GATE_ON_ERROR` | `a2` | 게이트 초기화나 특성 실패 시: `a2`(A2로 복귀하고 `A2_FALLBACK` 기록) 또는 `hold`(근거 부족으로 처리) |
| `ACE_GATE_SEV_BASE_URL` | `OLLAMA_BASE_URL` | SEV Ollama 주소 |
| `ACE_GATE_SEV_TIMEOUT_SECONDS` | `30` | §8 참고 |
| `ACE_GATE_SEV_MAX_CONCURRENCY` | `1` | SEV 동시 호출 상한 |
| `ACE_GATE_SEV_QUEUE_TIMEOUT_SECONDS` | `5` | SEV 슬롯 대기 상한 (초과하면 `sev_busy`로 UNCERTAIN) |
| `ACE_GATE_SHADOW_MAX_PENDING` | `4` | Shadow 대기 상한 (초과하면 버리고 기록) |
| `ACE_GATE_SHADOW_SEV_ENABLED` | `true` | Shadow에서 SEV 호출 여부 |

SEV 모델 이름(`gemma3:12b`)과 digest는 동결 설정에서 읽는다. 답변 생성 모델 설정(`OLLAMA_MODEL`)과는 별개다.

**모드별 동작**

- **OFF**: 게이트 객체를 만들지 않는다. 모델 계산과 SEV 호출이 0건이며 기존과 동일하게 동작한다.
- **SHADOW**: 답변과 Fallback은 A2 기준이다.
  - 게이트는 워커 1개짜리 백그라운드 스레드에서 같은 hits로 실행된다.
  - `ace_gate_trace` 로그에 A2 요약(`sufficient`, `selected`)과 `agree_sufficient`를 함께 남긴다.
  - 실패, 큐 초과, 초기화 실패는 요청에 전파되지 않고 집계만 된다.
- **ACTIVE**: 게이트 판정과 채택 근거를 실제로 적용한다.

## 6. 고객 및 관리자 경로

| 경로 | SUFFICIENT | UNCERTAIN / INSUFFICIENT | 검색 장애 |
|---|---|---|---|
| 고객 챗봇 (`request_purpose` 없음) | 채택 공식 근거로 기존 답변 생성 | handoff (VOC 사용 안 함) | handoff |
| 관리자 AI 초안 (`INQUIRY_DRAFT`) | 채택 공식 근거로 기존 초안 생성 | 기존 `voc_fallback` 규칙으로 판단 (안전 사전 검사, 점수와 승인 조건) | handoff (VOC 사용 안 함) |

- 안전, 개인정보, 개별 주문, 긴급, 가맹점 관련 요청은 `classify` 단계에서 게이트보다 먼저 handoff된다.
- 게이트는 이 경로를 우회할 수 없다. 테스트와 Smoke의 `personal` 사례로 확인했다.

## 7. Agent 및 VOC Fallback 연동

- **VOC 정책**: 기존 정책을 바꾸지 않았다.
  - VOC는 관리자 초안 경로에서만, 공식 근거가 채택되지 않은 경우에만 사용된다.
  - 이때도 기존 `assess_voc_references` 조건(점수, 승인, 해결 길이, 안전 사전 검사)을 통과해야 한다.
  - "ACE-Gate가 근거 부족으로 판정했다"는 사실만으로 VOC가 허용되지 않는다.
- **SEV 입력**: E0 공식 Top-k 중 공식 자격을 통과한 후보만 들어간다.
  - `EvidenceCandidate`는 `source_scope="official"`이 아니면 생성 자체가 거부된다. VOC는 SEV 입력이 될 수 없다.
- **SEV 결과의 용도**: SEV 결과 텍스트는 답변에 쓰지 않는다. SEV는 근거 충분성 검증 전용이다.
- **이번에 변경하지 않은 것**:
  - DB schema, VOC 적재 및 검색 모듈, 프롬프트, Guardrail, Orchestrator

## 8. GPU 서버 장애 대응

| 상황 | 처리 | 확인 방법 |
|---|---|---|
| GPU 서버 오프라인, Tailscale 실패 | `/api/tags` 확인 실패 → 생성 호출 없이 UNCERTAIN (`sev_server_unreachable:*`) | 단위 테스트, 실제 경로(닫힌 포트)에서 게이트 72~88 ms |
| Ollama timeout, HTTP 오류 | 1회 호출 후 재시도 없이 UNCERTAIN | 단위 테스트 |
| JSON 파싱 실패, decision enum 오류 | `INVALID_RESPONSE` → UNCERTAIN | 단위 테스트 |
| 인용 검증 실패 | `DOWNGRADED` / 검증 불가 → UNCERTAIN | 단위 테스트 |
| 모델 미제공, digest 불일치 | UNCERTAIN (`sev_model_not_served` / `sev_model_digest_mismatch`) | 단위 테스트 |
| SEV 동시 호출 초과 | 5초 대기 후 UNCERTAIN (`sev_busy`) | 구현 (부하 테스트 미실시) |
| BGE-M3 계산 실패, IDF 불일치, revision 불일치 | 게이트 실패 → `on_error` 정책 (`A2_FALLBACK` 또는 `HOLD_ON_ERROR`) | 단위 테스트 |
| 동결 파일 누락, 해시 불일치, 스키마 불일치 | 로딩 거부 → `on_error` 정책, 사유 기록 | 단위 테스트, 실제 설정 테스트(IDF 미설정) |
| 공식 검색 결과 없음 | 특성 계산 없이 INSUFFICIENT (`no_official_evidence`) | 단위 테스트 |
| 공식 검색 장애 | 게이트 미실행, `retrieval_failed` → handoff | 그래프 테스트 |
| 답변 생성 LLM 오프라인 | 기존 Orchestrator 오류와 handoff 정책 그대로 | 기존 테스트 |

- SEV가 필요한 질문에서 SEV가 실패해도 SUFFICIENT로 처리하지 않는다.
- SEV 실패는 게이트 실패로 취급하지 않는다. 게이트 안에서 UNCERTAIN이 되며, 이는 동결 결합 규칙 그대로다.

**운영 timeout**

- 평가 때의 90초는 쓰지 않았다. 기본값은 **30초**다.
- Test 실측 SEV 지연은 p95 17.5초, 최대 약 18초다.
- 고객 챗봇은 동기 요청이다. 최악의 경우 SEV 30초와 답변 생성(현재 `OLLAMA_TIMEOUT_SECONDS`)이 더해진다.
- 상위 요청 제한이 이보다 짧으면 `ACE_GATE_SEV_TIMEOUT_SECONDS`를 낮춘다. 초과분은 UNCERTAIN, 즉 상담원 연결로 처리된다.

## 9. Decision Trace 계약 (`ace-gate-trace-0.1`)

**기록 위치**

- 로그: `app.ai.evidence_gate.runtime.service` 로거의 `ace_gate_trace {json}` 한 줄
- 요청 trace: 기존 `rag_agent_trace`의 `ace_gate` 요약

| 필드 | 내용 |
|---|---|
| `trace_id`, `schema`, `algorithm`, `mode`, `effective` | 요청 ID, 알고리즘 버전, 실행 모드, 실제 적용 경로(`ACE_GATE` / `A2_FALLBACK` / `HOLD_ON_ERROR`) |
| `frozen_version`, `config_sha256`(앞 16자), `prompt_version` | 동결 설정 버전 |
| `retrieval[]` | chunk_id, document_id, dense 점수 |
| `rows[]` | chunk별 mv, sv1, dense, 공식 자격, FEG 점수, 절단 여부 |
| `t_low`, `t_high`, `t_call` | 임계값 |
| `feg` | 초기 판정, accepted, CDC 선택, CDC 취소 여부, 사유 코드 |
| `p3` | S-risk, 호출 여부, 호출 사유 |
| `sev` | called, required, decision, status, error, supported_ids, latency_ms, attempts |
| `final`, `final_evidence_ids`, `source`, `fusion_notes` | 최종 판정과 채택 근거 |
| `timings_ms` | qre, query_encode, features, feg_cdc_risk, sev, total |
| `doc_cache` | 요청 중 캐시 적중, 누락, 내용 변경 건수 |
| SHADOW 전용: `a2`, `agree_sufficient` | A2 판정 요약과 비교 결과 |

- Fallback과 Handoff 결과는 기존 `rag_agent_trace`의 `voc_fallback`과 `decision`에 남는다. 같은 요청 trace 안에서 `ace_gate.trace_id`로 연결된다.
- 질문 원문, 문서 원문, LLM 프롬프트, LLM 원응답은 기록하지 않는다. 테스트로 확인했다.
- DB 테이블과 프론트엔드 화면은 만들지 않았다.

## 10. 동결 알고리즘 일치 검증 (Dev 143)

`rag/evaluation/ace/service_parity.py`로 측정했다. 결과는 `data/evaluation/runs/20261215T150000Z-ace-phase5-service/parity-dev.json`에 있다(Git 제외).

| 비교 | 판정 불일치 | 채택 근거 불일치 | P3 호출 불일치 | S-risk 최대 차이 |
|---|---|---|---|---|
| logic: 저장된 Phase 3-B ECM 행 + 운영 `decide_lite` | **0 / 143** | **0** | **0** | 5.0e-13 |
| pipeline: Dev dense 캐시 hits + 운영 `FeatureBuilder`(공유 BGE-M3) + `decide_lite` | **0 / 143** | **0** | **0** | 6.1e-6 |

- 기준은 동결 시점의 `dev-decisions.jsonl`이다. Test 데이터는 사용하지 않았다.
- pipeline 경로의 특성 최대 차이는 mv 2.0e-6, sv1 1.8e-6, dense 6.3e-7이다.
  - 원인: 개발 Mac에서 기존 임베더가 MPS로 실행됐기 때문이다(연구 특성은 CPU에서 계산).
  - 이 차이로 판정이 바뀐 사례는 없다.
- 문서 캐시는 715/715 적중했다. 내용 변경과 재인코딩은 0건이다.

## 11. 통합 테스트 결과

신규 `backend/tests/test_ace_gate_runtime.py`는 **38건 모두 통과**했다. 네트워크와 BGE-M3 없이 특성 주입과 가짜 Ollama로 실행한다.

| 영역 | 검증 내용 |
|---|---|
| 동결 로더 | 패키지 원본 값(sha, 임계값, 특성, 모델), 거부 사유 6종(설정 누락, 변조, 특성 스키마, IDF 누락, IDF 변경, 프롬프트 변경) |
| 게이트 | FEG 세 판정과 P3 규칙, P3 비선택 SUFFICIENT의 SEV 0건, INSUFFICIENT의 SEV 0건, UNCERTAIN의 SEV 1회와 인용 검증 근거만 채택, SEV 실패 6종(timeout, 연결, HTTP, JSON, enum, 인용 실패)이 모두 UNCERTAIN에 재시도 없음, SEV INSUFFICIENT, 서버 오프라인·미제공·digest 불일치 시 생성 호출 0건, 검색 결과 0건, trace 계약과 원문 미포함 |
| Feature Flag | OFF = A2와 동일(프롬프트까지 동일, 게이트 호출 0), 설정 OFF면 게이트 객체 미생성, SHADOW 응답 불변·비교 로그, SHADOW 실패·초기화 실패·큐 초과 격리, ACTIVE 채택 근거만 생성기에 전달, ACTIVE에서 P3 비선택 SEV 0건, ACTIVE SEV 오프라인 시 UNCERTAIN과 handoff |
| 서비스 경로 | 고객 근거 부족 → handoff·VOC 0건, 관리자 근거 부족 → 기존 VOC fallback, 검색 장애 → 게이트·VOC 미실행, 안전 요청 → 게이트 이전 handoff, 게이트 실패 → `A2_FALLBACK`(IDF 미설정 실제 설정 포함), `hold` 정책 |

**전체 회귀**

| 스위트 | 결과 | 실패 내역 |
|---|---|---|
| backend | 467 통과, 7 skip, 1 실패 | 기존 `test_draft_orchestrator::test_prompt_contains_the_customer_rag_v2_safety_contract` |
| rag | 205 통과, 2 실패 | 기존 `test_demo_agent_routing`, `test_evaluate_gt_live` |

- 신규 실패는 0건이다.
- ruff 검사도 통과했다.

## 12. 실제 Smoke Test 결과

**실행 환경**

- 실제 Chroma(공식 collection, 읽기 전용)와 실제 GPU Ollama(gemma3:12b, digest 일치)를 사용했다.
- `graph.invoke`만 호출했다. DB, 대화, 초안 저장이 없으므로 운영 데이터 변경은 없다.
- 질문은 Smoke용으로 직접 작성한 문장이며 GT가 아니다.
- 결과: `smoke.json`, `smoke-sev-offline.log` (Git 제외 run 폴더)

| 사례 | 모드 | 결과 | ACE-Gate | SEV | 전체 지연 |
|---|---|---|---|---|---|
| 공식 근거 1 | ACTIVE | 초안 생성, 근거 5개 인용 | FEG SUFFICIENT, S-risk 0.74 < 0.80 | 미호출 | 15.3 s |
| 공식 근거 2 | ACTIVE | 초안 생성 | SUFFICIENT, risk 0.13 | 미호출 | 9.6 s |
| 포인트 질문 | ACTIVE | handoff (기존 규칙, 검색 이전) | 미실행 | – | 1 ms |
| 조건 포함 질문 | ACTIVE | 초안 생성 | SUFFICIENT, risk 0.05 | 미호출 | 9.8 s |
| KB 범위 밖 | ACTIVE | handoff | INSUFFICIENT | 미호출 | 0.6 s |
| 관리자 초안 (공식 근거 불확실) | ACTIVE | **VOC 참고 초안** | FEG UNCERTAIN → **SEV 실제 호출** INSUFFICIENT (OK) | 11.4 s | 21.4 s |
| 안전 관련 (식후 복통) | ACTIVE | handoff | INSUFFICIENT | 미호출 | 0.25 s |
| 개인정보·개별 주문 | ACTIVE | handoff (게이트 이전 규칙) | 미실행 | – | 1 ms |
| 공식 1, 공식 2, 포인트, 조건, KB 밖 | SHADOW | OFF와 같은 행동과 인용 | 비교 로그 4건 모두 `agree_sufficient=true` | 미호출 | OFF와 비슷 |
| 같은 5건 | OFF | 기존 A2 | – | – | – |
| 관리자 초안 / 고객 (SEV 서버 닫힘) | ACTIVE | 관리자: 기존 VOC fallback 초안 / 고객: handoff | UNCERTAIN, `sev_server_unreachable` | 생성 호출 0 | 9.5 s / 0.18 s |

**관찰**

- **ACTIVE와 A2의 근거 개수 차이**: ACTIVE SUFFICIENT는 CDC가 남긴 근거를 모두 넘겨 공식 1에서 5개를 인용했다. 같은 질문에서 A2는 2개를 넘겼다.
  - 이 때문에 답변 프롬프트 길이와 지연이 늘었다(15.3 s, A2는 9.6 s).
  - 답변 품질에 미치는 영향은 Phase 6에서 확인해야 한다.
- **안전 사례**: "식후 복통" 문장은 기존 Guardrail의 사전 handoff에 걸리지 않았다. 게이트 INSUFFICIENT를 거쳐 handoff됐다.
  - Guardrail 범위는 이번 단계에서 변경하지 않았다.
- **SEV가 SUFFICIENT를 확정하는 경로**: 실제 Smoke에서는 해당 사례가 나오지 않았다. mock 테스트로만 검증했다.
- 실제 SEV 호출은 1건이다. Test 95 실측(p50 11.5 s)과 비슷했다.

## 13. 단계별 및 end-to-end 지연

| 단계 | 측정값 | 출처 |
|---|---|---|
| 공식 검색 (Chroma + 질의 dense) | 65~198 ms | Smoke |
| QRE-Lite | 0.04~0.12 ms | Smoke |
| 질의 multi-vector 인코딩 (추가 forward) | 51~69 ms | Smoke (Mac, MPS) |
| 특성 계산 (캐시 적중 5건) | 1.6~3.7 ms | Smoke |
| 특성 계산 (캐시 누락 2건 인코딩) | 333~379 ms | Smoke |
| FEG + CDC + 위험 점수 | 0.06~0.14 ms | Smoke |
| 게이트 합계 (SEV 제외) | p50 50 ms, p95 60 ms (Dev 143) | parity |
| SEV (sev-v2, gemma3:12b) | 11.4 s (Smoke 1건), Test p50 11.5 s, p95 17.5 s | Smoke, Phase 4 |
| SEV 서버 오프라인 판정 | 게이트 합계 72~88 ms | Smoke |
| 답변 생성 (기존) | 약 7.4~15 s | Smoke |
| End-to-end, SEV 미호출 | 9.6~15.3 s (OFF 7.9~9.6 s) | Smoke |
| End-to-end, SEV 호출 + VOC 초안 | 21.4 s | Smoke |
| 시작 시 warmup (BGE-M3 + 동결 모델 + 캐시) | 4.6~6.5 s | Smoke |

- 프로세스 최대 RSS는 약 1.3 GB였다(BGE-M3 1개 포함).
- 동결 Test 호출률(0.084)을 기준으로 하면, 요청당 평균 SEV 추가 지연은 약 1초로 추정된다.

## 14. 변경 파일 목록 (미커밋)

| 파일 | 변경 |
|---|---|
| `backend/app/ai/evidence_gate/runtime/__init__.py`, `frozen.py`, `features.py`, `gate.py`, `service.py` | 신규: 운영 런타임 |
| `backend/app/ai/agent.py` | `retrieve` 노드 모드 분기, `ace_gate` 상태와 trace 요약 (+50줄) |
| `backend/app/ai/runtime.py` | 게이트 런타임 구성, 임베더 공유, warmup |
| `backend/app/core/config.py` | `ace_gate_*` 설정 11개 (기본 OFF) |
| `.env.example` | `ACE_GATE_*` 예시 (OFF, 경로는 주석) |
| `backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1/README.md` | 운영 로더 기준으로 로딩 절차 갱신 (동결 값 파일은 변경 없음) |
| `backend/tests/test_ace_gate_runtime.py` | 신규: 통합 테스트 38건 |
| `rag/evaluation/ace/service_parity.py` | 신규: 운영 경로와 동결 Dev 판정 일치 검증 |
| `docs/ace-gate/phase5-service-integration.md` | 본 보고서 |

Git 제외 산출물: `data/evaluation/runs/20261215T150000Z-ace-phase5-service/`

- `parity-dev.json`
- `smoke.json`
- 로그 파일들 (실패한 시도의 로그 포함)

## 15. 실행 및 복귀 방법

```bash
# 1) IDF 설치 (보호된 환경, KB 원문 필요)
python -m rag.evaluation.ace.scope_benchmark idf --kb <official_texts.jsonl> --out /secure/ace-gate
# 2) .env
ACE_GATE_MODE=SHADOW                      # 먼저 SHADOW로 비교 로그 확인
ACE_GATE_IDF_PATH=/secure/ace-gate/idf.json
# ACE_GATE_DOC_CACHE_PATH=/secure/ace-gate/mv-doc-cache.npz  (없으면 요청 시 인코딩해 캐시)
RAG_WARMUP_ON_STARTUP=true                # 시작 시 BGE-M3와 동결 모델 로딩
# 3) 확인
grep ace_gate_trace <backend log>         # effective, final, sev, timings_ms 확인
# 4) 적용 / 복귀
ACE_GATE_MODE=ACTIVE                      # 적용
ACE_GATE_MODE=OFF                         # 기존 A2로 즉시 복귀 (재시작)
```

운영 경로와 동결 판정이 일치하는지 다시 확인하려면 다음을 실행한다(Dev 캐시가 있는 환경에서만).

```bash
python -m rag.evaluation.ace.service_parity --package backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1 \
  --idf <idf.json> --frozen-dir data/evaluation/ace-gate/frozen/20261215-final-v1 \
  --phase3b data/evaluation/runs/20261214T150000Z-ace-phase3b-lite \
  --cache-data data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl --doc-cache <mv-doc-cache.npz> --out <new.json>
```

## 16. 남은 위험과 미완료 항목

1. **SEV 적용 조건이 답변 생성기에 전달되지 않음**
   - `applicable_conditions`는 trace에만 있다. 답변 생성 계약과 프롬프트를 바꾸지 않았기 때문이다.
   - 조건부 답변 품질은 Phase 6에서 확인하고, 필요하면 별도로 승인받아 프롬프트 계약을 확장해야 한다.
2. **채택 근거 수 증가**
   - ACTIVE SUFFICIENT는 CDC 결과(최대 5개)를 넘긴다. 이 동작은 동결 정의대로다.
   - A2보다 프롬프트가 길어져 지연이 늘었다(예: 9.6 s → 15.3 s). 답변 품질과 인용 정확성은 미검증이다.
3. **SEV가 SUFFICIENT를 확정하는 경로의 실서버 사례가 없음**
   - Smoke에서 나오지 않아 mock 테스트로만 검증했다.
   - 동시 요청 부하, `sev_busy` 빈도, 게이트 자체의 SHADOW 큐 포화도 실측하지 않았다.
4. **SEV 실패 시 관리자 초안 처리**
   - SEV 실패로 UNCERTAIN이 되면 관리자 초안에서는 기존 규칙대로 VOC fallback이 시도된다. A2의 근거 부족 처리와 같은 동작이다.
   - 이를 막으려면(SEV 장애를 handoff로 고정) VOC 정책 변경이 필요해 하지 않았다. 정책 결정이 필요하다.
5. **장치 차이**
   - 개발 Mac에서는 공유 임베더가 MPS로 동작했고, 특성 차이는 최대 2e-6이었다.
   - Linux CPU 서버에서의 parity는 실행하지 않았다. 배포 서버에서 `service_parity` 1회 실행을 권장한다.
6. **IDF와 문서 캐시 전달**
   - IDF 표와 문서 캐시는 Git 밖에서 전달해야 한다. 미설치 시 `A2_FALLBACK`이다.
   - KB가 갱신되면 IDF 해시가 달라져 게이트가 꺼진다. 재동결 절차가 필요하다.
7. **기존 Guardrail의 범위**
   - 이번 Smoke의 복통 사례는 사전 handoff 대상이 아니었다. 결과적으로는 handoff됐다.
   - Guardrail은 변경하지 않았다.
8. **Shadow의 SEV 부하**
   - Shadow는 SEV를 실제로 호출한다(기본 on, 워커 1개, 대기 4개).
   - 운영 GPU를 답변 생성과 공유하므로 SHADOW 기간에는 `ACE_GATE_SHADOW_SEV_ENABLED=false` 검토가 필요하다.
9. **미구현 범위** (이번 단계 범위 밖): Blind 평가, 실제 답변 품질 평가, DB 기반 trace 저장, Decision Inspector

## 17. Phase 6 실제 답변 품질 평가 준비 사항

- **평가 실행 방법**
  - 평가 하네스는 `graph.invoke`를 OFF와 ACTIVE로 같은 질문에 실행한다. 이번 Smoke 스크립트 구조를 재사용하면 DB 쓰기 없이 가능하다.
  - 비교 대상: 최종 행동(초안 / handoff / VOC 참고), 인용 출처, 초안 본문
- **측정 항목**
  - 답변 정확성, 인용 정확성, 조건 누락 여부(§16-1), 근거 5개 전달의 영향(§16-2)
  - SEV 호출과 실패 시 상담원 연결 비율, end-to-end 지연 분포
- **데이터**
  - 동결 이후의 독립 질문 세트(Blind) 또는 Phase 6용 신규 세트를 쓴다.
  - Test 95 결과로 설정을 조정하지 않는다.
- **운영 전 점검**
  - 배포 서버 CPU parity(`service_parity`)
  - IDF 설치와 해시 확인
  - SHADOW 기간의 `agree_sufficient` 비율과 SEV 지연 수집
