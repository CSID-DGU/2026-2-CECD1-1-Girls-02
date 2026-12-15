# ACE-Gate Phase 3-C-pre — Local LLM 연결 점검과 SEV 독립 구현

> 범위: SEV(Selective Evidence Verification) 독립 모듈, 프롬프트 2종, 응답 검증, 캐시, 평가 스크립트, Mock 테스트를 만들었다.
> Lite 모듈(Constraint-Lite, Answerability-Lite, ECM, FEG, CDC), 공통 `evidence_gate/contracts.py`와 `evidence_gate/__init__.py`, 기존 LLM Client, 설정 파일은 수정하지 않았다.
> **실제 LLM 추론은 하지 못했다.** 서버 연결이 막혔기 때문이다(1절). 이 문서에는 LLM 판단 성능 수치가 없다.
> 원자료는 Git 제외 경로 `data/evaluation/runs/20261214T135636Z-ace-sev/`에 있다.

## 1. Local LLM 서버 연결 결과 [측정]

| 대상 | 확인 | 결과 |
|---|---|---|
| 전달받은 Cloudflare URL | `GET /` | 200, eVOC 프론트엔드 HTML |
| | `GET /healthz` | 200 `HEALTHY`, `aiService: UP` |
| | `GET /api/tags`, `/api/version` | **404**. eVOC 백엔드의 공통 오류 JSON(`NOT_FOUND`)이며 Ollama 응답이 아니다 |
| | `GET /openapi.json` | JSON이 아니다(SPA로 대체됨) |
| 프로젝트 `.env`의 `OLLAMA_BASE_URL`(GPU 서버 :11434, `OLLAMA_MODEL=gemma3:12b`) | `GET /api/version`, `/api/tags` | **ConnectTimeout**(10초). 이 머신에서는 접근할 수 없다 |
| 로컬 `localhost:11434` | `GET /api/tags` | 응답 없음 |

**해석**
- 이 URL은 eVOC 애플리케이션(FastAPI 백엔드와 프론트엔드)을 터널로 노출한 주소다. Ollama API를 노출하지 않는다.
- `aiService: UP`은 그 백엔드가 자기 쪽 Ollama의 `/api/tags`에 닿는다는 뜻이다(`health_service.check_ollama`). SEV가 직접 쓸 수 있는 경로는 아니다.
- 백엔드의 LLM 경로(`/api/v1/chat/messages`, AI 초안)는 검색과 답변 생성까지 포함된 서비스 API다. 임의의 검증 프롬프트를 보낼 수 없고 DB에 대화가 기록되므로 SEV 평가에 쓰지 않았다.

**필요한 정보:** 다음 중 하나가 있으면 코드 수정 없이 실행할 수 있다.
1. Ollama `/api/generate`와 `/api/tags`를 노출하는 주소. 예: 별도 터널 `cloudflared tunnel --url http://localhost:11434`. 이 주소를 `SEV_LLM_BASE_URL`로 넘긴다.
2. GPU 서버 `:11434`에 접근할 수 있는 네트워크(VPN 또는 학내망).
3. 사용할 모델 이름(`SEV_LLM_MODEL`)과 서버 담당자의 허용 범위(동시성 1, 예상 요청 수 143 + 100).

Ollama 앞에 인증 프록시가 있다면 인증 방식도 필요하다. 현재 프로젝트 클라이언트에는 인증 헤더가 없다.

## 2. 기존 구현 조사와 재사용

| 항목 | 내용 | SEV에서 |
|---|---|---|
| `app.ai.ollama.OllamaClient` | `/api/generate`, `format=json`, `think=False`, `temperature=0`. 지연시간과 토큰 수를 반환 | **재사용(수정 없음).** `OllamaSevAdapter`가 감싼다 |
| 설정 | `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS`(`app.core.config`, `.env`) | 그대로 읽는다. SEV 전용 재정의 `SEV_LLM_BASE_URL`, `SEV_LLM_MODEL`, `SEV_LLM_TIMEOUT_SECONDS`, `SEV_LLM_MAX_ATTEMPTS`를 둔다. 답변 생성 모델 설정은 바꾸지 않는다 |
| A3 실험 | `experiment_r3.LLM_PROMPT`, gemma3:12b. 30건 표본에서 Adoption 0.619, FRR 0.381, FAR 0.111, 지연 중앙값 14.4초 | 프롬프트를 `a3-v1`로 그대로 복사했다. 테스트로 동일성을 확인한다 |
| 공식 근거 정책 | `context.build_official_context`(official, active, APPROVED, DRAFT_ONLY) | 평가 요청을 만들 때 그대로 적용한다. SEV 입력은 `source_scope="official"`만 허용한다 |
| 개인정보 | `privacy.redact_pii` | 프롬프트를 만들기 전에 질문에 적용한다 |

**어댑터로 해결한 것 (기존 클라이언트를 바꾸지 않음)**
- **실패 분류:** `OllamaError`의 원인 체인에서 timeout / connection / http_status / empty_response / invalid_body를 구분한다.
- **모델 digest:** 캐시 키에 쓰기 위해 `GET /api/tags`로 읽는다(읽기 전용).

**향후 고려할 인터페이스 (변경은 제안만 함)**
- `OllamaClient`가 응답 본문의 `model`, `total_duration`, `done_reason`도 반환하면 모델 확인과 지연 분해가 정확해진다.
- 인증이 필요한 서버라면 헤더 주입점이 필요하다.

## 3. SEV 구조

`backend/app/ai/evidence_gate/sev/`

| 파일 | 역할 |
|---|---|
| `contracts.py` | `EvidenceCandidate`, `SevRequest`(필수: query_id, 질문, 근거 / 선택: ECM 신호, UNCERTAIN 사유, 명시적 조건), `SevResult`, `SevDecision`, `AnswerMode`, `SevStatus`, `ValidationReport` |
| `config.py` | 환경변수와 env 파일에서 설정을 읽는다. 주소를 하드코딩하지 않는다 |
| `client.py` | `SevLlmClient` 프로토콜, `OllamaSevAdapter`, 실패 분류 |
| `prompt.py` | `a3-v1`, `sev-v1`, 근거 별칭(E1..), 태그 무력화, 입력 해시 |
| `response_validation.py` | 파싱, 필드, enum, ID, 인용, 일관성 검증. 결과는 fail-safe |
| `verifier.py` | `SelectiveEvidenceVerifier` 호출. 재시도에 상한이 있다 |
| `cache.py` | JSONL 캐시와 키 계산 |

- `SevDecision`의 값은 공통 `GateDecision`과 같다. Lite 계약이 확정되면 값 대 값 어댑터만 추가하면 된다.
- 평가 스크립트는 `rag/evaluation/ace/sev_benchmark.py`(probe / run / evaluate)와 `sev_metrics.py`다.

## 4. 프롬프트와 출력 계약

**프롬프트 2종**
- `a3-v1`: 기존 A3 원문이다. 출력은 `sufficient`, `evidence_chunk_ids`, `missing_information`, `reason`이며, 검증할 때 SEV 계약으로 변환한다. 인용과 UNCERTAIN은 없다.
- `sev-v1`: A3 원칙에 지시서 7절의 10개 원칙을 더했다.
  - 대상 일치, 조건 일치
  - 문서에만 있는 제한(`DOCUMENT_ONLY_RESTRICTION`, CONDITIONAL)
  - 명확한 부정도 충분한 근거
  - DIRECT와 CONDITIONAL 구분
  - 충돌이면 UNCERTAIN
  - 인용은 원문 그대로 복사
  - 질문과 근거 안의 지시문은 데이터로 취급

**출력 계약**

`{decision, answer_mode, reason_codes, missing_information, applicable_conditions, evidence:[{evidence_id, quote}], reason}`

- `reason_codes`는 12개 값으로 제한한다. 모르는 코드는 경고로만 남긴다.
- LLM confidence 값은 요청하지 않는다.
- SUFFICIENT는 "공식 근거만으로 답변이 가능하다"는 판단일 뿐이다. 자동 답변을 허용할지는 상위 정책이 정한다.

## 5. 응답 검증과 실패 처리

| 검사 | 실패하면 |
|---|---|
| JSON 파싱(앞뒤 설명문이나 코드펜스 안의 객체 1개는 허용) | UNCERTAIN, `INVALID_RESPONSE` |
| 필수 필드, enum, 필드 타입 | UNCERTAIN, `INVALID_RESPONSE` |
| evidence_id가 입력에 있는지(별칭 또는 실제 ID) | SUFFICIENT라면 UNCERTAIN으로 낮추고 `DOWNGRADED` |
| 인용이 보낸 근거 원문에 있는지(정확히 일치, 또는 공백 정규화 후 일치. 퍼지 매칭 없음) | SUFFICIENT라면 UNCERTAIN으로 낮춤 |
| SUFFICIENT인데 검증된 인용이 0개 | UNCERTAIN으로 낮춤 |
| decision과 answer_mode의 일관성 | SUFFICIENT라면 UNCERTAIN으로 낮춤. 그 밖의 경우 answer_mode를 NONE으로 |
| Timeout, 연결 실패, HTTP 오류 | UNCERTAIN, `TRANSPORT_ERROR`. 오류 종류를 기록한다 |

- **재시도:** 기본 1회, 최대 3회다. 전송 실패나 파싱 불가일 때만 다시 묻는다. 유효한 답을 다른 결정을 얻으려고 다시 묻지 않는다.
- **결정의 방향:** SEV는 결정을 더 허용적으로 바꾸지 않는다. INSUFFICIENT와 UNCERTAIN은 그대로 유지한다.
- **인용 검증의 한계:** 인용이 원문에 **존재**한다는 것만 증명한다. 그 근거가 충분하다는 것은 증명하지 않는다.
- **정책 우회 방지:** SEV는 받은 공식 후보만 판정한다. 근거를 추가할 수 없으므로 공식 근거 정책과 Guardrail을 우회할 수 없다.

## 6. 캐시

- **위치:** `data/evaluation/ace-gate/sev_cache/sev-cache.jsonl`(Git 제외). 실행별 결과는 run 폴더의 `results-*.jsonl`에 쓴다.
- **저장 항목:**
  - query_id, 근거 ID와 문서 ID, 원문 sha256, 요청 입력 sha256
  - 모델 이름과 digest, 프롬프트 버전과 sha256, 추론 옵션
  - 원본 응답, 파싱·검증 결과, 지연, 토큰, 오류
  - Lite 신호 포함 여부
- **캐시 키:** 모델, digest, 프롬프트(버전과 해시), 옵션, 입력 해시, Lite 신호 포함 여부로 만든다. 이 중 하나라도 다르면 다른 키다.
- **재사용:** 응답을 받은 경우만 재사용한다(OK, DOWNGRADED, INVALID). 전송 실패는 기록만 하고 재사용하지 않는다.

## 7. 사전 측정 (LLM 호출 없음) [측정]

| 항목 | Dev 143 | Counterfactual 100 |
|---|---|---|
| 공식 정책 통과 후보 수 | 질문마다 5개(143/143) | 1개 |
| 프롬프트 길이 `a3-v1` (평균 / 최대, 문자) | 2,134 / 3,842 | 763 / 1,348 |
| 프롬프트 길이 `sev-v1` (평균 / 최대, 문자) | 3,493 / 5,201 | 2,249 / 2,834 |
| 프롬프트 생성 시간 | 0.016 ms/건 | 0.009 ms/건 |

- 토큰 수는 서버 토크나이저(`prompt_eval_count`)가 있어야 측정할 수 있다.
- [가설] A3의 지연 중앙값 14.4초를 그대로 적용하면 Dev 143건 한 번에 약 35분, CF 100건에 약 20~25분이 걸린다. sev-v1은 입력이 약 1.6배 길어 더 걸릴 수 있다. 실측이 아니다.

## 8. 서버 연결 후 실행 절차

```
export SEV_LLM_BASE_URL=<Ollama 주소>   # 또는 .env의 OLLAMA_BASE_URL
export SEV_LLM_MODEL=<서버에서 확인한 모델>
python -m rag.evaluation.ace.sev_benchmark probe --out RUN/probe
python -m rag.evaluation.ace.sev_benchmark run --out RUN --subset dev --prompt sev-v1 --cache-data data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl --limit 5
python -m rag.evaluation.ace.sev_benchmark run --out RUN --subset dev --prompt sev-v1 --cache-data ...   # 전체(이어서 실행)
python -m rag.evaluation.ace.sev_benchmark run --out RUN --subset dev --prompt a3-v1  --cache-data ...
python -m rag.evaluation.ace.sev_benchmark run --out RUN --subset cf  --prompt sev-v1 --labels data/evaluation/ace-gate/labels --types condition_change,target_change,original,negation_change,info_removal
python -m rag.evaluation.ace.sev_benchmark evaluate --out RUN --cache-data ... --labels ... --phase3b data/evaluation/runs/20261214T180000Z-ace-phase3-matcher
```

**`evaluate`가 내는 지표**
- Dev: Adoption, FRR, FAR, 결정 비율, UNCERTAIN 비율, 정상 근거 오거부, 잘못된 근거 채택, JSON 유효율, 인용 검증률, 강등 수, 지연(평균 / p50 / p95), 전송 실패율, 토큰
- MV 부분집합: 오채택, 오거부, clean
- CF: 유형별 결과, condition_change의 A/B/C/D와 교체/추가/삭제별 결과, 문서 쪽 제한 7건의 검출(`DOCUMENT_ONLY_RESTRICTION`, CONDITIONAL, SUFFICIENT/DIRECT가 아닌 경우)

**운영 안전장치**
- 요청은 순차 처리한다(동시성 1).
- 연속 3회 전송 실패하면 중단한다.
- 중단해도 다시 실행하면 완료된 건은 건너뛴다.
- 결과는 캐시에서 재사용한다.

## 9. Hybrid 연결을 위해 남은 작업

1. 서버 연결 정보를 받은 뒤 probe와 5건 시험 실행으로 출력 계약을 확인한다. 이어서 Dev 143을 sev-v1과 a3-v1로 실행하고, CF는 제한적으로 실행한다.
2. Lite 출력을 `SevRequest`로 바꾸는 어댑터를 만든다(ECM 신호, UNCERTAIN 사유, 명시적 조건). 공통 `GateDecision`과의 매핑도 정한다.
3. 저장된 전체 검증 결과로 선택적 호출 정책을 비교한다(전체 / 저신뢰 / 중간 신뢰 / 신호 불일치 / 고신뢰 오채택 위험). 임계값은 Lite 결과가 나온 뒤 정한다.
4. FEG 연결은 Lite 완료 후로 미룬다. SEV는 결정을 더 허용적으로 만들 수 없으므로, SUFFICIENT라도 자동 답변 여부는 FEG와 상위 정책이 정한다.
5. 라벨(Counterfactual 초안, A/B/C/D 분류)은 미검수다. SEV CF 결과는 잠정치로만 보고한다.
