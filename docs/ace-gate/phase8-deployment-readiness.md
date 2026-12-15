# Phase 8 — 최종 배포 준비

- 작성일: 2026-12-15
- 기준: `origin/main` @ `0c74950`, Phase 7 `feat/ace-gate-phase1` @ `48decf6`
- **통합 대상 브랜치: `feat/ace-gate-final-integration`** (= `origin/main` + Phase 7 + Phase 8-A 호환성 복구, §8)
- Phase 8은 배포 준비 문서 정리, Phase 8-A는 최신 `main`과의 호환성 복구다. ACE-Gate 담당자의 마지막 개발 작업이다.
  - 새 기능, 알고리즘 변경, 추가 성능 실험, 실제 배포, ACTIVE 전환, 공유 서버 설정 변경, main 병합을 하지 않았다.
- 비밀값은 이 문서에 적지 않는다. 서버 주소는 `<GPU_HOST>`처럼 자리표시자로 쓴다.

## 1. 현재 배포 구조 (저장소 기준 사실)

| 구성 | 현재 상태 | 근거 |
|---|---|---|
| FastAPI 앱 | Backend, AI Orchestrator, RAG Retrieval, ACE-Gate가 **한 프로세스**. `uvicorn app.main:app` | `docs/architecture.md`, `README.md` |
| PostgreSQL | `docker-compose.yml`의 `postgres:16-alpine` (볼륨 `postgres_data`) | `docker-compose.yml` |
| Chroma | `chromadb/chroma:1.0.0` HTTP 서버 모드 (볼륨 `chroma_data`). 현재 팀 개발은 공용 Chroma 서버를 사용 | `docker-compose.yml`, 루트 `.env` |
| Ollama | 별도 GPU 서버. 답변 생성과 SEV가 같은 서버를 사용(`ACE_GATE_SEV_BASE_URL` 미설정 시) | `docs/architecture.md` |
| Frontend | React + Vite 정적 빌드(`npm run build` → `frontend/dist`) | `frontend/package.json` |
| Backend / Frontend 컨테이너 | **없음**. Dockerfile, systemd unit, nginx 설정, 배포 스크립트도 없음 | 저장소 검색 결과 |
| 마이그레이션 | Alembic (`cd backend && alembic upgrade head`) | `README.md` |

**정리**

- 저장소에는 "인프라만 Compose로 띄우고 앱은 직접 실행"하는 구조만 있다.
- 최종 서버에서 앱 프로세스를 띄우는 방식(가상환경 + uvicorn, 프로세스 관리자, 리버스 프록시)은 팀이 정해야 한다. 아래 절차는 저장소에 있는 명령만 사용한다.
- `main`에는 배포용 상대 API 주소 지원(`7b069d9`)이 들어가 있다.
  - Frontend를 Backend와 같은 origin(리버스 프록시)으로 서빙하면, `VITE_API_BASE_URL`을 상대 경로로 둘 수 있다.

## 2. 실행 방식

| 대상 | 명령 |
|---|---|
| 인프라 | `docker compose up -d postgres` (Chroma는 공용 서버를 쓰면 생략, 자체 운영 시 `chroma` 포함) |
| DB 스키마 | `cd backend && alembic upgrade head` (시연 데이터가 필요하면 `python scripts/seed_demo.py`) |
| Backend | `cd backend && PYTHONPATH=..:. uvicorn app.main:app --host 0.0.0.0 --port 8000`. 루트 `.env`를 읽는다 |
| Frontend | `cd frontend && npm ci && npm run build`. `dist/`를 정적 서빙한다. 빌드 시점에 `VITE_API_BASE_URL`, `VITE_BRAND_CODE`가 번들에 들어간다 |
| 의존성 | `pip install -e ".[dev,agent]" -e ../rag`, `pip install -r ../rag/requirements.txt` (README) |

- **Backend 워커 수는 1로 둔다.**
  - BGE-M3 인스턴스, SEV 동시성 제한(semaphore), 분석 API 동시 실행 제한, SHADOW 큐는 모두 프로세스 내부 상태다.
  - 워커를 늘리면 프로세스마다 BGE-M3를 따로 로드해 메모리가 커진다. 또 SEV 동시 호출 상한이 워커 수만큼 늘어난다.

## 3. 환경 변수 전체 목록

`backend/app/core/config.py`의 `Settings` 기준이며, 이름은 대문자 환경 변수로 읽는다.

### 3.1 기존 변수 (ACE-Gate 이전부터 있던 것)

| 변수 | 기본값 | 배포 시 확인 |
|---|---|---|
| `APP_ENV`, `APP_NAME`, `APP_VERSION` | local, eVOC API, 0.1.0 | 선택 |
| `DATABASE_URL` | 없음 | **필수**. 없으면 DB를 쓰는 API가 실패한다(Phase 7 로컬 확인 때 실제로 발생) |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | – | Compose용. 비밀번호는 비밀 저장소에서 주입 |
| `CHROMA_HOST`, `CHROMA_PORT` | localhost, 8001 | 공용 Chroma 주소 |
| `CHROMA_OFFICIAL_COLLECTION` | brand_a_official_knowledge | ACE-Gate IDF를 만든 KB와 같은 컬렉션이어야 함(§5) |
| `CHROMA_VOC_COLLECTION`, `CHROMA_VOC_HOST`, `CHROMA_VOC_PORT` | brand_a_voc_cases, –, – | VOC가 다른 서버일 때만 host/port 지정 |
| `RAG_EMBEDDING_MODEL` | BAAI/bge-m3 | 변경 금지(동결 revision 검사) |
| `RAG_TOP_K` | 5 | **5 유지**. ACE-Gate는 Top-5 기준으로 동결됨 |
| `RAG_WARMUP_ON_STARTUP` | false | 배포 시 true 권장. 실패하면 서버가 시작되지 않음 |
| `RAG_VOC_FALLBACK_ENABLED`, `RAG_VOC_MIN_SCORE`, `RAG_VOC_MAX_REFERENCES`, `RAG_VOC_MIN_RESOLUTION_CHARS` | true, 0.55, 3, 20 | 기존 정책값 유지 |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS` | localhost:11434, qwen3:8b, 20 | 실험 환경은 gemma3:12b, 30 s. 운영값은 팀 결정 |
| `DEFAULT_BRAND_CODE` | brand_a | – |
| `CORS_ORIGINS` | http://localhost:5173 | **배포 도메인으로 변경 필요**. 쉼표로 여러 개 지정 |
| Frontend `VITE_API_BASE_URL`, `VITE_BRAND_CODE` | http://localhost:8000, brand_a | 빌드 시 지정 |

### 3.2 ACE-Gate 추가 변수 (Phase 5~7)

| 변수 | 기본값 | 추가 단계 | 설명 |
|---|---|---|---|
| `ACE_GATE_MODE` | `OFF` | 5 | OFF / SHADOW / ACTIVE. **배포 직후 OFF 유지** |
| `ACE_GATE_FROZEN_DIR` | 저장소 내 `ace-gate-20261215-v1` | 5 | 보통 지정하지 않음 |
| `ACE_GATE_IDF_PATH` | 없음 | 5 | SHADOW, ACTIVE, Inspector에 필수. Git 외부 보호 경로 |
| `ACE_GATE_DOC_CACHE_PATH` | 없음 | 5 | 선택. 문서 multi-vector 캐시(.npz). 없으면 요청 때 인코딩해 메모리에 캐시 |
| `ACE_GATE_ON_ERROR` | `a2` | 5 | 게이트 실패 시 A2로 대체(`A2_FALLBACK`) 또는 `hold` |
| `ACE_GATE_SEV_BASE_URL` | 없음(=`OLLAMA_BASE_URL`) | 5 | SEV 전용 Ollama가 다를 때만 |
| `ACE_GATE_SEV_TIMEOUT_SECONDS` | 30 | 5 | 첫 호출의 모델 로딩 시간 주의(§9) |
| `ACE_GATE_SEV_MAX_CONCURRENCY` | 1 | 5 | 동결 실험 조건 |
| `ACE_GATE_SEV_QUEUE_TIMEOUT_SECONDS` | 5 | 5 | **`.env.example`에 없음** |
| `ACE_GATE_SHADOW_MAX_PENDING` | 4 | 5 | – |
| `ACE_GATE_SHADOW_SEV_ENABLED` | true | 5 | SHADOW에서 SEV 호출 여부 (GPU 부하 고려) |
| `ACE_GATE_INSPECTOR_ENABLED` | `false` | 7 | 관리자 분석 API. **`.env.example`에 없음** |
| `ACE_GATE_INSPECTOR_ADMIN_TOKEN` | 없음 | 7 | 비밀값. 미설정이면 Inspector는 모든 요청을 403으로 거부. **`.env.example`에 없음** |

### 3.3 `.env.example`와 문서의 누락 (수정하지 않고 기록만 함)

| 항목 | 상태 |
|---|---|
| `CORS_ORIGINS` | `.env.example`에 없음. 배포 도메인 설정에 필요 |
| `ACE_GATE_SEV_QUEUE_TIMEOUT_SECONDS`, `ACE_GATE_FROZEN_DIR` | `.env.example`에 없음 (기본값으로 동작) |
| `ACE_GATE_INSPECTOR_ENABLED`, `ACE_GATE_INSPECTOR_ADMIN_TOKEN` | `.env.example`과 README에 없음 (Phase 7 보고서에만 있음) |
| `.env.example`의 `OLLAMA_MODEL=qwen3:8b`, `OLLAMA_TIMEOUT_SECONDS=20` | Phase 6 실험값(gemma3:12b, 30 s)과 다름. 운영값 결정 필요 |
| 팀 공용 루트 `.env` | `DATABASE_URL`과 `POSTGRES_*`가 없음. 로컬에서 DB 기능을 쓸 수 없는 상태 |
| README | ACE-Gate 설정, Inspector, 워커 수 1 권장에 대한 안내 없음 |

`.env.example`에 추가하기를 제안하는 블록 (주석 상태로, 비밀값 없음):

```ini
# CORS (배포 도메인, 쉼표 구분)
# CORS_ORIGINS=https://<frontend-domain>
# ACE-Gate admin Decision Inspector (Phase 7). Off by default; requires X-Admin-Token.
# ACE_GATE_INSPECTOR_ENABLED=false
# ACE_GATE_INSPECTOR_ADMIN_TOKEN=          # long random secret, never commit
# ACE_GATE_SEV_QUEUE_TIMEOUT_SECONDS=5
```

## 4. BGE-M3 CPU와 GPU Ollama

**BGE-M3**

- `BgeM3Embedder`(FlagEmbedding)는 CUDA가 있으면 fp16 GPU를 쓰고, 없으면 CPU를 쓴다. 지정은 자동이다.
- Linux CPU 서버에서는 CPU fp32로 실행된다. ACE-Gate의 multi-vector와 SV1도 **같은 인스턴스를 공유**한다.
- 동결 검사 항목: HF 캐시의 BGE-M3 snapshot revision이 manifest의 `5617a9f61b028005a4858fdac845db406aefb181`과 같아야 한다.
  - 다르면 특징 계산이 거부되고 `A2_FALLBACK`이 된다.
  - 서버에서 모델을 받을 때 이 revision을 고정한다.
- 개발 Mac은 MPS로 실행됐다. Linux CPU에서의 parity는 아직 측정하지 않았다(§7).
- `RAG_WARMUP_ON_STARTUP=true`를 권장한다.
  - 첫 요청의 모델 로딩(실측 수 초)을 시작 단계로 옮긴다.
  - ACE-Gate가 OFF가 아니면 동결 모델도 함께 warm-up한다.

**GPU Ollama**

- 답변 모델: `OLLAMA_MODEL`
- SEV 모델: `gemma3:12b`, digest `b92b2185…`
  - 서버에 이 digest로 설치돼 있어야 한다. 다르면 SEV를 실행하지 않고 판정을 보류(UNCERTAIN)한다.
- 네트워크: Backend 서버에서 `<GPU_HOST>:11434`로 접근할 수 있어야 한다.
- 모델이 메모리에서 내려가 있으면 첫 SEV가 30 s를 넘길 수 있다(Phase 7 실측 2건).
  - GPU 서버의 keep-alive 설정은 공유 서버 설정이므로 바꾸지 않았다. 운영 전 담당자와 협의한다.

## 5. 동결 모델과 IDF 배치

| 파일 | 위치 | Git |
|---|---|---|
| `ace-gate-config.json` (sha256 `3897a8fa…`), `manifest.json`, `README.md` | `backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1/` | 포함 |
| `idf.json` (KB 파생) | 서버의 보호된 경로 → `ACE_GATE_IDF_PATH` | **제외** |
| multi-vector 문서 캐시 `.npz` (선택) | 보호된 경로 → `ACE_GATE_DOC_CACHE_PATH` | **제외** |

**IDF 생성 절차** (KB 원문 접근 권한이 있는 보호된 환경)

```bash
python -m rag.evaluation.ace.scope_benchmark idf --kb <official_texts.jsonl> --out /secure/ace-gate
```

- 생성된 `idf.json`의 `corpus_sha256`이 `b620356c…`, `df_canonical_sha256`이 `9a196612…`(manifest 값)과 같아야 한다.
  - 다르면 로더가 `idf_hash_mismatch`로 거부하고 `A2_FALLBACK`이 된다.
- **운영 Chroma의 공식 KB는 IDF를 만든 KB와 같아야 한다.**
  - KB가 바뀌면 IDF 해시가 달라지고, 그 경우 재동결과 재평가가 필요하다.
- 파일 권한: 서비스 계정만 읽을 수 있게 한다(예: 0600).
- 저장소 위치: 저장소 밖에 둔다. 저장소 안이라면 Git 제외 경로에만 둔다.

## 6. 관리자 분석 페이지와 접근 제어

**활성화 설정**

```ini
ACE_GATE_INSPECTOR_ENABLED=true
ACE_GATE_INSPECTOR_ADMIN_TOKEN=<비밀 저장소에서 주입>
ACE_GATE_IDF_PATH=/secure/ace-gate/idf.json
```

**동작**

- 서비스 모드(`ACE_GATE_MODE`)와 무관하다. OFF여도 Inspector는 별도 게이트로 분석한다.
- 고객 응답에는 영향이 없다.

**토큰 운영**

- 길고 무작위인 값을 쓴다(예: 32바이트 hex).
- 전달 경로: 관리자에게만 전달한다. 채팅이나 문서에 남기지 않는다.
- 교체 방법: 값을 바꾸고 재시작한다.
- 토큰이 없거나 다르면 서버가 401 또는 403을 반환한다.

**한계**

- 공용 관리자 인증이 없어 공유 토큰 하나뿐이다. 사용자 구분과 감사 로그가 없다.
- 상단 메뉴는 모든 사용자에게 보인다(API는 토큰 없이는 거부).
- 운영 공개 전에 다음 중 하나가 필요하다.
  - 프로젝트 공용 관리자 인증 도입
  - Inspector 경로를 내부망이나 리버스 프록시의 접근 제어 뒤에 두기
- 리버스 프록시를 쓰면 `X-Admin-Token` 헤더가 전달되는지 확인한다.

## 7. Linux CPU 환경 service_parity 검증 방법

`rag/evaluation/ace/service_parity.py`는 운영 경로(`FeatureBuilder` + `decide_lite`)를 Dev 143 동결 판정과 비교한다.

**필요한 Git 제외 입력**

| 입력 | 위치 |
|---|---|
| `idf.json` | §5 |
| 연구 동결 폴더 | `data/evaluation/ace-gate/frozen/20261215-final-v1` |
| Phase 3-B 산출물 | `data/evaluation/runs/20261214T150000Z-ace-phase3b-lite` |
| Dev dense 캐시 | `data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl` |
| (선택) 문서 multi-vector 캐시 | – |

- 모두 기업 데이터에서 파생된 파일이므로 보호된 경로로 옮겨야 하며 Git에 넣지 않는다.

```bash
PYTHONPATH=.:backend python -m rag.evaluation.ace.service_parity \
  --package backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1 \
  --idf /secure/ace-gate/idf.json \
  --frozen-dir data/evaluation/ace-gate/frozen/20261215-final-v1 \
  --phase3b data/evaluation/runs/20261214T150000Z-ace-phase3b-lite \
  --cache-data data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl \
  --mode both --out /secure/ace-gate/parity-linux-cpu.json
```

**합격 기준** (개발 환경 결과와 같은 기준)

- `logic`, `pipeline` 모두 판정, 근거 선택, P3 호출 불일치가 0건이어야 한다.
- `device`가 `cpu`로 기록돼야 한다.
- S-risk 최대 차이는 기록한다. 개발 Mac MPS 실측은 6.1e-6이었다.

**불일치가 나면**

- ACTIVE 전환을 보류한다.
- 불일치 ID와 특징 차이(`feature_max_abs_diff`)를 보고한다. 임계값은 바꾸지 않는다.

## 8. 최신 main 호환성 복구 결과 (Phase 8-A)

### 8.1 브랜치

| 항목 | 값 |
|---|---|
| 최신 `main` | `0c74950` (PR #56). Phase 0~6 포함, Phase 7 미포함 |
| 기존 feature 브랜치 | `feat/ace-gate-phase1` @ `48decf6` (보존, 변경 없음) |
| 통합 대상 브랜치 | `feat/ace-gate-final-integration`: `origin/main`에서 만들고 Phase 7을 `--no-ff` 병합(텍스트 충돌 없음) + 아래 수정. **커밋·푸시 전 상태** |
| 작업 위치 | 별도 worktree `../ace-gate-final-integration` (기존 작업 트리 영향 없음) |

`main` 이후 팀원 커밋: `060adcf` 추가 정보 묻기(clarify), `c2ffd71` 안전 Guardrail, `93060d8` warm-up 로그, `7b069d9` 배포용 상대 API 주소, PR merge 4건.

### 8.2 `KeyError: 'result'`의 정확한 원인

- `060adcf`가 `route_after_retrieve`에 `clarify` 분기를 추가했다. 고객 경로에서 공식 근거가 없고, 검색 장애가 아니며, `clarification_for()`가 질문 범주(COUPON / MEMBERSHIP / DELIVERY)를 인식하고, 대화에서 아직 추가 질문을 하지 않았으면(`clarification_count == 0`) `clarify` 노드로 간다.
- `clarify` 노드는 `intent`, `missing_slots`, `clarification_question`만 반환하고 바로 `END`다. `result`(DraftResult)와 `retrieval_trace`를 만들지 않는다.
- **이것이 의도된 서비스 계약이다.** `chat_service.send_message`가 `clarification_question`을 먼저 확인해 `ChatDecision.CLARIFY` 메시지로 저장하고, API는 `mode="CLARIFY"`로 응답한다. 관리자 초안(`service.py`)은 `INQUIRY_DRAFT` 목적이라 clarify에 도달하지 않는다.
- 실패한 테스트의 질문은 `"가상쿠폰 전화 주문 가능한가요?"`(COUPON), `"멤버십 혜택이 궁금해요."`(MEMBERSHIP)라서, 첫 대화 + 근거 부족이면 이제 clarify로 끝난다. 그래서 `state["result"]`가 없다.
- 따라서 코드 결함이 아니라 **기능 변경 후 테스트 기대값 불일치**이며, `result`를 임의로 만들지 않았다.

### 8.3 기존 실패 14건의 개별 처리

분류: (1) 실제 코드 결함 (2) 반환 계약 불일치 (3) Clarify·ACE-Gate 호환성 (4) Guardrail 회귀 (5) 의도된 변경에 따른 기대값 불일치 (6) 범위 무관

| # | 테스트 | 수정 전 | 분류 | 처리 | 수정 후 |
|---|---|---|---|---|---|
| 1 | `test_ace_gate_runtime::TestAgentModes::test_off_is_identical_to_the_a2_path_and_loads_nothing` | KeyError `result` | 3, 5 | 모드 테스트 헬퍼 `run_graph`가 추가 질문 이후 턴(`clarification_count=1`)을 기본으로 사용. 첫 턴은 신규 `TestClarifyCompatibility`로 분리 검증 | 통과 |
| 2 | `…::test_shadow_never_changes_the_response_and_logs_a_comparison` | KeyError `result` | 3, 5 | 같음 | 통과 |
| 3 | `…::test_shadow_failure_and_queue_limit_are_isolated` | KeyError `retrieval_trace` | 3, 5 | 같음 | 통과 |
| 4, 5 | `…::test_active_not_sufficient_customer_goes_to_handoff_without_voc[UNCERTAIN / INSUFFICIENT]` | KeyError `result` | 3, 5 | 같음 (추가 질문 이후 근거 부족 → handoff, VOC 0건) | 통과 |
| 6 | `…::test_active_gate_failure_falls_back_to_a2_and_is_recorded` | KeyError `retrieval_trace` | 3, 5 | 같음 | 통과 |
| 7 | `…::test_active_gate_failure_hold_policy_does_not_answer` | KeyError `retrieval_trace` | 3, 5 | 같음 | 통과 |
| 8 | `…::test_active_sev_offline_holds_and_hands_off` | KeyError `retrieval_trace` | 3, 5 | 같음 | 통과 |
| 9 | `…::TestConditionHints::test_feg_only_sufficient_and_off_shadow_send_no_hints` | KeyError `result` | 3, 5 | 같음 | 통과 |
| 10 | `test_agent_graph::test_voc_or_pending_hits_cannot_become_llm_context` | KeyError `result` | 5 | 추가 질문 이후 턴으로 기존 assertion 유지 + 첫 턴 clarify(모델 호출 0, 공식 근거 0) 신규 테스트 | 통과 |
| 11 | `test_agent_graph::test_category_mismatched_official_hit_escalates_without_calling_model` | KeyError `result` | 5 | 같음 | 통과 |
| 12 | `test_guardrails::test_food_safety_health_and_allergy_concerns_are_handed_off_before_retrieval` | `"배가 아파요."` 미차단 | **1, 4** | **코드 수정**: 정규식 `배.{0,3}아프`가 활용형 `아파`를 놓침 → `배.{0,3}아(?:프\|픈\|팠\|파(?!트))`. 안전 강화 방향이며 `아파트` 오탐 제외 | 통과 |
| 13 | `test_voc_fallback::test_health_or_foreign_object_complaint_never_reaches_voc_even_if_guardrail_misses_it` | reason `rule_or_safety_handoff` ≠ `voc_safety_precheck` | 5 | 이제 Guardrail이 먼저 차단(`rule_or_safety_handoff`)함을 검증하고, 테스트 이름의 목적대로 Guardrail 누락을 monkeypatch로 재현해 VOC 사전 차단(`voc_safety_precheck`)도 검증 | 통과 |
| 14 | `test_draft_orchestrator::test_prompt_contains_the_customer_rag_v2_safety_contract` | `customer-rag-v3` ≠ `v2` | 5 | `bae0b6f`(11-28)에서 버전만 v3로 올라감. 버전 기대값만 갱신, 안전 계약 문자열 assertion 유지 | 통과 |

추가로 발견한 연쇄 영향:

- `rag/tests/test_demo_agent_routing`: `"피자를 먹고 배가 아파요."`를 "일반 질문 → retrieve" 예시로 쓰고 있었는데, #12의 정규식 누락 때문에만 통과하던 기대값이었다. Guardrail 의도(`c2ffd71`의 건강 증상 handoff 테스트와 코드 주석)에 맞춰 이 질문을 handoff 검증 테스트로 분리하고, 일반 질문(`갈릭디핑소스`) 검증은 유지했다. **팀원 확인 필요**.
- `rag/tests/test_evaluate_gt_live::test_scores_retrieval_agent_decision_and_irrelevant_evidence`: `main`에서도 실패(분류 6). 평가 도구 내부(검색 어댑터 + Answerability) 문제로 Clarify·ACE-Gate와 무관해 수정하지 않았다.

### 8.4 수정 파일

| 파일 | 변경 | 이유 |
|---|---|---|
| `backend/app/ai/agent.py` | 그래프 안의 `route_after_retrieve`를 모듈 수준 순수 함수 `route_after_official_retrieval(state)`로 옮김. 그래프는 같은 함수를 사용 | 분석 API가 같은 라우팅 규칙을 재사용(중복 구현 방지). 동작 동일 |
| `backend/app/ai/guardrails.py` | 식품 안전 정규식 1줄 | #12 실제 결함 |
| `backend/app/ai/evidence_gate/runtime/inspector.py` | 예상 경로를 `route_after_official_retrieval` 기반으로 계산. `CLARIFY_EXPECTED`(intent, missing_slots만) 추가 | 최신 Clarify 정책 반영 |
| `frontend/src/pages/AceGateInspector.jsx` | 경로 라벨 1줄 `CLARIFY_EXPECTED: "추가 정보 요청 예상"` | 기존 디자인·Badge 재사용 |
| `backend/tests/test_ace_gate_runtime.py` | §8.3 + 신규 `TestClarifyCompatibility` 10건 | 호환성 검증 |
| `backend/tests/test_ace_gate_inspector.py` | 신규 3건(Clarify 예상, 관리자 초안은 VOC 검토 유지, Agent 라우팅 함수 재사용) | Inspector 검증 |
| `backend/tests/test_agent_graph.py`, `test_voc_fallback.py`, `test_draft_orchestrator.py`, `rag/tests/test_demo_agent_routing.py` | §8.3 | 기대값 갱신, 기존 안전 assertion 유지 |

동결 알고리즘(QRE-Lite, Multi-vector, SV1, ECM, FEG, P3, SEV v2 프롬프트, E0, Fusion, CDC), `gate.py`, `features.py`, `frozen.py`, `service.py`, `rag/app`, 동결 패키지는 변경하지 않았다.

### 8.5 최종 실행 구조 (Guardrail → 공식 판정 → Agent 라우팅)

```
classify ─┬─ Guardrail(개별 주문·안전·품질·개인정보) / 규칙 플래그 / 가맹 개별 요청 ──► handoff   (ACE-Gate, SEV, clarify 미실행)
          └─ retrieve (공식 Top-5 1회)
               ├─ 검색 장애 ───────────────────────────────────────────────────────► handoff   (게이트·VOC·clarify 미실행)
               └─ 공식 근거 판정: OFF·SHADOW = A2 / ACTIVE = ACE-Gate(FEG → P3 → SEV → Fusion → CDC)
                    route_after_official_retrieval
                    ├─ 공식 근거 있음 ─────────────────────────► generate (규칙상 escalate 가능)
                    ├─ 근거 없음 + 관리자 초안 ────────────────► voc_fallback ─► generate_reference / handoff
                    ├─ 근거 없음 + 고객 + 범주 인식 + 첫 추가 질문 ► clarify (1회, 모델 호출 없음)
                    └─ 그 외 ──────────────────────────────────► handoff
```

- ACE-Gate는 **공식 근거 충분성과 채택 근거만** 결정한다. Clarify·Handoff·VOC 결정은 기존 Agent 규칙이 한다. ACE-Gate의 INSUFFICIENT/UNCERTAIN은 A2 거부와 똑같이 취급된다.
- SEV 장애는 UNCERTAIN으로 남고 SUFFICIENT로 승격되지 않는다. 첫 대화의 범주 인식 질문이면 clarify, 아니면 handoff다.
- Guardrail은 retrieve 전에 실행되므로 ACE-Gate, SEV, Clarify가 Guardrail을 우회할 수 없다(테스트 확인).
- 고객 경로에는 VOC가 없다(clarify 포함, VOC 호출 0건 테스트 확인).

### 8.6 테스트와 동결 판정 결과

| 트리 | Backend | RAG |
|---|---|---|
| `origin/main` (수정 전) | 493 통과, **14 실패** | 211 통과, 1 실패 (`test_evaluate_gt_live`) |
| 통합 브랜치, 수정 전 | 493 통과, 14 실패 (목록 동일, Phase 7 병합에 따른 신규 실패 0) | – |
| 통합 브랜치, 수정 후 | **521 통과, 0 실패** (7 skip) | 212 통과, 1 실패 (`test_evaluate_gt_live`, `main`부터 있던 문제) |

- 신규 실패 0건. Frontend `npm run build` 성공.
- 변경 파일 ruff: 신규 경고 0 (남은 2건은 `main`에 원래 있던 미사용 import와 import 정렬).
- **Dev 143 `service_parity` (통합 브랜치)**: logic, pipeline 모두 판정 / 채택 근거 / P3 호출 불일치 **0 / 0 / 0**. 최대 S-risk 차이는 logic 5.0e-13, pipeline 6.1e-6(mps)로 이전과 같다. 설정 sha256 `3897a8fa…` 동일, BGE-M3 revision `5617a9f6…` 동일.
- 위 결과는 **동결 알고리즘의 근거 판정**이 같다는 뜻이다. **최종 대응 경로**는 최신 `main`의 Clarify 정책 때문에 바뀔 수 있다(근거 부족 + 범주 인식 질문의 첫 턴: handoff → clarify). 이 변화는 ACE-Gate가 아니라 Agent 정책이 만든 것이다.

### 8.7 팀원 확인이 필요한 정책 사항

1. **ACE-Gate가 UNCERTAIN(SEV 장애 포함)이거나 `ACE_GATE_ON_ERROR=hold`일 때도 clarify를 하는가.** 현재 코드는 A2 거부와 같게 처리해 첫 턴에 clarify한다(답변을 만들지 않으므로 안전). 기존 코드에서 별도 의도를 찾지 못해 바꾸지 않았다.
2. `"피자를 먹고 배가 아파요."` 같은 건강 증상은 Guardrail handoff가 맞는지(`test_guardrails`와 `test_demo_agent_routing`의 기대가 서로 달랐음).
3. `voc_fallback.is_safety_risk`(VOC 2차 차단)는 `"배가 아파요."`를 위험으로 보지 않는다. 1차 Guardrail이 막으므로 현재는 영향이 없지만, 어휘를 맞출지 검토.
4. clarify 경로는 `rag_agent_trace` 로그와 AI 실행 기록을 남기지 않는다(ACE-Gate의 `ace_gate_trace` 로그는 남음). 운영 추적 요구가 있으면 팀이 결정.
5. Inspector는 "첫 대화" 기준으로 예상 경로를 계산한다. 같은 대화의 두 번째 질문이면 clarify 대신 handoff다.

## 9. 최종 서비스 실행 절차와 롤백

**배포 순서** (실제 배포와 ACTIVE 전환은 이번 단계에서 하지 않음)

1. 통합 브랜치 `feat/ace-gate-final-integration`을 PR로 올려 팀 리뷰 후 `main`에 병합한다(§8).
2. 서버를 준비한다.
   - Python 가상환경과 의존성 설치
   - HF 캐시에 BGE-M3 revision `5617a9f6…` 고정
   - Node 빌드
3. 비밀값과 설정을 주입한다(§3).
   - `DATABASE_URL`, `CORS_ORIGINS`, `OLLAMA_*`, `CHROMA_*`
   - `ACE_GATE_MODE=OFF`, `RAG_WARMUP_ON_STARTUP=true`
4. `alembic upgrade head`를 실행한다.
5. Backend를 워커 1개로 시작하고, `/healthz`가 DB, Ollama, Chroma 모두 UP인지 확인한다.
6. Frontend를 빌드하고 서빙한다.
7. `idf.json`을 배치하고 §7 parity를 통과시킨다.
8. `ACE_GATE_MODE=SHADOW`로 재시작한다.
   - 비교 로그(`ace_gate_trace`, `agree_sufficient`, `shadow_dropped`)를 일정 기간 관찰한다.
   - GPU 부하가 걱정되면 `ACE_GATE_SHADOW_SEV_ENABLED=false`로 둔다.
9. ACTIVE 전환은 팀이 승인한 뒤에만 한다(`ACE_GATE_MODE=ACTIVE`, `ACE_GATE_ON_ERROR=a2`).

**롤백**

| 상황 | 조치 | 효과 |
|---|---|---|
| ACE-Gate 문제 | `ACE_GATE_MODE=OFF`로 바꾸고 재시작 | 게이트 객체를 만들지 않음. A2 경로와 프롬프트가 기존과 같음(Phase 5 테스트) |
| Inspector 문제 | `ACE_GATE_INSPECTOR_ENABLED=false`로 바꾸고 재시작 | API가 404. 메뉴는 남지만 기능은 거부됨 |
| SEV 서버 장애 | 조치 불필요 | SEV 대상 질문이 자동으로 UNCERTAIN(보류)이 됨. 답변이 생성되지 않으므로 안전 |
| 코드 롤백 | 이전 태그나 커밋으로 재배포 | Phase 7은 migration이 없어 DB 롤백이 불필요 |

- 롤백 후에는 `/healthz`, 고객 챗봇 1건, 관리자 초안 1건으로 확인한다.

## 10. 이미 수행한 개발 환경 검증 (Phase 5~7, 재실험하지 않음)

| 항목 | 결과 | 출처 |
|---|---|---|
| Dev 143 동결 판정 일치 (Mac MPS) | logic, pipeline 모두 0/0/0 (Phase 5, 6, 7 각각 확인) | Phase 5~7 보고서 |
| OFF/SHADOW/ACTIVE와 장애 처리 | 단위 테스트, 실제 서버 Smoke (ACTIVE 8, SHADOW 5, OFF 5, SEV 오프라인 2) | Phase 5 |
| 실제 답변 생성 비교 | 86회 실행. 자동 라우팅 고객 21/30 → 25/30. 사람 평가 미완료 | Phase 6 |
| Inspector | 신규 테스트 30건, 실제 서버 9개 시나리오, 실제 브라우저 확인 | Phase 7 |
| 최신 main 호환성 | Backend 521 통과 / 0 실패, Clarify 호환 신규 테스트 14건, Dev 143 parity 0/0/0 | Phase 8-A (§8) |
| 미검증 | Linux CPU parity, 동시 부하, 운영 DB 연동 E2E, 공용 관리자 인증 | – |

## 11. 배포 후 E2E 검증 체크리스트

**원칙**

- 운영 DB에서는 격리된 테스트 브랜드나 계정과 `[E2E]` 표시가 붙은 테스트 문의만 사용한다.
- 검증이 끝나면 테스트 데이터를 종료(CLOSED) 처리하고 기록한다.
- 실제 고객 데이터와 업무 상태는 건드리지 않는다.

| # | 항목 | 절차 | 합격 기준 |
|---|---|---|---|
| 1 | PostgreSQL·Chroma·Ollama 연동 | `/healthz` | 세 서비스 UP |
| 2 | 고객 챗봇 | 공식 FAQ로 답할 수 있는 테스트 질문 | 공식 근거 인용 답변, `requestId` 추적 가능 |
| 3 | 공식 근거 활용 | 2번 응답의 출처 | 인용 ID가 공식 컬렉션에 존재, VOC 노출 없음 |
| 4 | 상담원 연결 | 개별 주문이나 안전 관련 테스트 질문 | 생성 없이 handoff, 사유 표시 |
| 5 | 고객 문의 등록 | 테스트 계정으로 1:1 문의 | 접수 번호 발급, DB 저장 |
| 6 | 관리자 문의 조회 | 상담원 워크스페이스 | 5번 문의 표시 |
| 7 | AI 초안 생성 | 5번 문의 초안 | 초안 또는 handoff, AI 실행 기록 |
| 8 | VOC Fallback | 공식 근거가 없는 관리자 초안 테스트 문의 | VOC 참고 초안(관리자 전용) 또는 handoff. 고객 경로에 VOC 없음 |
| 9 | 관리자 검토와 답변 완료 | 초안 수정, 승인 | 상태가 답변 완료, 고객 조회에 반영 |
| 10 | ACE-Gate 분석 페이지 | 토큰 없음 / 잘못된 토큰 / 정상 | 401 / 403 / 분석 결과 표시, 탭 전환 시 재요청 없음 |
| 11 | 실제 SEV 호출 | Inspector에서 P3가 선택하는 질문 | SEV 상태 OK, 모델 digest 일치, 9~15 s 내외 |
| 12 | SEV 서버 장애 | 스테이징에서 `ACE_GATE_SEV_BASE_URL`을 닿지 않는 주소로 두고 실행 (공유 GPU 서버는 건드리지 않음) | `SEV_SERVER_OFFLINE`, 판정 UNCERTAIN, SUFFICIENT 아님 |
| 13 | Linux CPU 동결 판정 일치 | §7 | 불일치 0/0/0, device cpu |
| 14 | SHADOW 관찰 | `ACE_GATE_MODE=SHADOW` | 고객 응답이 OFF와 동일, 비교 로그 기록, 큐 드롭 확인 |
| 15 | ACTIVE 전환과 OFF 롤백 | 승인 후 스테이징에서 ACTIVE → 2·4·7 재확인 → OFF로 재시작 | ACTIVE에서 정상 동작, OFF 복귀 후 A2와 동일 동작 |
| 16 | 로그 점검 | 서버 로그 | 질문 원문, KB 원문, 토큰이 로그에 없음 |
| 17 | 추가 정보 요청 (Clarify) | 공식 근거가 없는 일반 정책 테스트 질문(쿠폰·멤버십·배달 범주) 첫 턴 → 답변 → 같은 대화 두 번째 턴 | 첫 턴 `mode=CLARIFY`, 모델 호출·VOC 없음 / 두 번째 턴은 다시 clarify하지 않고 답변 또는 handoff (무한 반복 없음) |
| 18 | Clarify와 ACE-Gate | 17번을 OFF, SHADOW, ACTIVE에서 각각 실행 | 세 모드 모두 첫 턴 clarify. ACTIVE에서 SUFFICIENT면 clarify 없이 답변 |
| 19 | Clarify와 안전 | 건강 증상·개별 주문 테스트 질문 | clarify 없이 handoff (Guardrail 우선) |
| 20 | Inspector Clarify 예상 | 17번 질문을 고객/관리자 유형으로 분석 | 고객 `추가 정보 요청 예상`, 관리자 `관리자 VOC Fallback 검토 가능` |

## 12. 남은 결정과 위험

1. §8.7의 Clarify·Guardrail 정책 확인 사항 5건 (팀원 결정)
2. 앱 프로세스 배포 방식(프로세스 관리자, 리버스 프록시) 미정
3. 공용 관리자 인증 부재. Inspector는 공유 토큰뿐
4. Linux CPU parity 미측정
5. 운영 `OLLAMA_MODEL`과 timeout 결정, GPU keep-alive 협의
6. 운영 KB와 IDF의 일치 유지. KB 변경 시 재동결 필요
7. 가맹 문의: 기존 코드 정책 유지. GT와 운영 정책의 불일치는 별도 검토(`gt-150d96f51c`)
8. Phase 6 사람 평가와 독립 Blind 평가 미완료
9. `.env.example`과 README 보완(§3.3). 이번 단계에서는 수정하지 않음
10. `rag/tests/test_evaluate_gt_live` 1건 실패(`main`부터 존재, 평가 도구)
11. SEV 의미적 오판정(`gt-66ecf82648`), SEV 조건 전달의 실제 성공 사례 부족, LLM Judge 신뢰성 한계, 사람 평가 43건 미완료. 이번 단계에서 알고리즘을 튜닝하지 않았다

## 13. 팀원 인수인계: 남은 작업

ACE-Gate 담당자의 개발은 Phase 8-A로 끝난다. 아래는 다른 팀원이 진행한다.

| # | 작업 | 명령 / 위치 | 합격 기준 |
|---|---|---|---|
| 1 | 통합 브랜치 커밋·푸시, PR 생성, `main` 병합 | `feat/ace-gate-final-integration` (worktree `../ace-gate-final-integration`) | 리뷰 승인, CI 또는 로컬 `pytest` Backend 0 실패 |
| 2 | 공용 ENV 확정 | §3, `.env.example` 보완 | 비밀값은 비밀 저장소, `ACE_GATE_MODE=OFF`로 시작 |
| 3 | PostgreSQL·Chroma 설정 | `docker compose up -d postgres`, `alembic upgrade head`, `CHROMA_*` | `/healthz` UP |
| 4 | 동결 모델·IDF 배치 | §5 | 로딩 시 `FrozenModelError` 없음, IDF 해시 = manifest |
| 5 | BGE-M3 Linux CPU 확인 | HF 캐시 revision `5617a9f6…` | 특징 계산에서 `encoder_revision_mismatch` 없음 |
| 6 | Ollama GPU 연결, 모델 digest, warm-up | `OLLAMA_BASE_URL`, `gemma3:12b` digest `b92b2185…`, `RAG_WARMUP_ON_STARTUP=true` | digest 일치, 첫 SEV timeout 없음 |
| 7 | Linux CPU `service_parity` | §7 | 0 / 0 / 0, device `cpu` |
| 8 | 실제 서버 배포 | §2, §9 (워커 1개) | 고객·관리자 화면 접속 |
| 9 | 관리자 인증·접근 제어 검토 | §6 | Inspector는 내부망 또는 인증 뒤 |
| 10 | SHADOW 검증 | `ACE_GATE_MODE=SHADOW` | 응답이 OFF와 동일, 비교 로그 확인 |
| 11 | 전체 서비스 E2E | §11 (1~20번) | 전 항목 합격 |
| 12 | ACTIVE 전환 승인 | 팀 결정 | 승인 기록 |
| 13 | OFF 롤백 검증 | §9 롤백 | OFF 복귀 후 A2와 동일 동작 |

**배포 시 주의 사항**

- Backend 워커는 1개로 유지한다(§2).
- 관리자 인증이 없고 Inspector 보호는 공유 토큰뿐이다(§6).
- SEV 첫 호출은 모델 로딩 때문에 30 s timeout을 넘길 수 있다(§4). 이 경우 판정은 UNCERTAIN이다.
- SEV는 의미적으로 오판정할 수 있다(`gt-66ecf82648`). ACTIVE에서도 관리자 검토 체계를 유지한다.
- KB가 바뀌면 IDF 해시가 달라져 ACE-Gate가 `A2_FALLBACK`이 된다. 재동결과 재평가가 필요하다(§5).
- 사람 평가와 독립 Blind 평가가 끝나지 않았다. ACTIVE 전환 근거로 쓸 때 이 한계를 함께 밝힌다.
