# ACE-Gate 연구·구현 체크포인트 (Phase 0 ~ 3-C)

> 작성일: 2026-12-15
> 이 커밋은 **최종 알고리즘 동결이 아니다.** 독립 평가 전의 연구·구현 체크포인트다.
> 이 문서와 `docs/ace-gate/`의 보고서에는 질문, KB, VOC 원문과 개인정보를 싣지 않는다(ID와 집계값만).

## 1. 현재 연구 상태

| 항목 | 상태 |
|---|---|
| 잠정 최종 후보 | **ACE-Gate Lite + sev-v2 + P3@0.2** |
| Adoption | 0.829 |
| FRR | 0.152 |
| FAR | 0.082 |
| SEV 호출률 | 0.216 |
| 성능 목표 (Adoption ≥ 0.85, FRR ≤ 0.15, FAR ≤ 0.10, 호출률 ≤ 0.40) | **네 가지를 동시에 달성하지 못함.** FAR과 호출률만 충족 |
| sev-v3 | 출력 구조(enum 오류 0)와 지연(−37%)은 개선했다. 그러나 NEGATIVE_ANSWER 과잉 추론으로 오채택이 늘어 최종 후보에서 제외했다 |
| 질문 그룹 단위 CV 재평가 | **필요 (미완료)**. 기존 fold는 질문 ID 단위라 변형 질문이 학습 fold와 평가 fold에 나뉜다 |
| 최종 알고리즘 동결 / 독립 평가(Test) | **미완료** |
| 실제 운영 서비스 연결 | **미완료**. feature flag와 런타임 배선 없음. 기존 A2 경로는 바꾸지 않았다 |

- 수치는 Dev 143문항, 10 seed × 5-fold CV 평균이다.
- 설정을 같은 Dev에서 골랐으므로 수치는 낙관적이다.
- 근거는 `phase3c-sev-v3-final.md` §4와 §9다.

## 2. 구성 요소와 위치

| 구성 요소 | 코드 | 상태 |
|---|---|---|
| 공통 계약 | `backend/app/ai/evidence_gate/contracts.py` | 사용 중 |
| QRE-Lite (질의 보존과 명시 제약 추출) | `backend/app/ai/evidence_gate/query/` | 사용 중 |
| BGE-M3 Multi-vector 정렬 | `rag/app/semantic/multivector.py` | 사용 중 |
| Scope Validator SV-1 | `backend/app/ai/evidence_gate/scope/` | 사용 중 (FEG 입력) |
| Constraint-Lite / Answerability-Lite | `constraint_lite.py`, `answerability_lite.py` | ECM에 기록만 하고 판정에는 쓰지 않음 (효과 없음) |
| ECM (Evidence Feature Matrix) | `ecm.py` | 사용 중 |
| FEG (FEG-LR, MV + SV-1, 이중 임계값) | `feg.py` | 사용 중 |
| CDC (중복 제거 근거 선택) | `cdc.py` | 사용 중 |
| SEV (LLM 근거 검증, 프롬프트 a3-v1 / sev-v1 / sev-v2 / sev-v3) | `backend/app/ai/evidence_gate/sev/` | sev-v2 채택. v1과 v3는 연구 기록으로 보존 |
| 선택적 검증 정책 P0~P6, Evidence Composer, Decision Fusion | `sev/integration.py` | P3@0.2 채택 |
| Lite → SEV 전달 | `sev_handoff.py` | 보존 |
| 평가 프레임워크 | `rag/evaluation/ace/`, `rag/evaluation/{experiment_ace,ace_labels,ace_failure_analysis,cross_document_dataset}.py` | 오프라인 전용 |
| 평가 전용 의존성 | `rag/evaluation/ace/requirements-eval.txt` | scikit-learn, psutil |

- 실험에서 채택하지 않은 모듈(Extractive QA 매처, FEG-R, Constraint/Answerability 판정 경로, sev-v1, sev-v3)도 재현성을 위해 남겨 두었다.

## 3. 보고서 색인

| Phase | 문서 |
|---|---|
| 1 실패 분석과 설계 근거 | `phase1-failure-intelligence.md`, `phase1-design-rationale.md` |
| 2 평가 프레임워크 | `phase2-evaluation-framework.md`, `phase2-report.md` |
| 3.0 매처 선정 | `phase3-semantic-matcher-benchmark.md`, `phase3-matcher-selection.md` |
| 3.1 계약, QRE, 다문서 데이터셋 | `phase3-common-contracts.md`, `phase3-qre-lite.md`, `phase3-cross-document-dataset.md` |
| 3.2 Scope Validator | `phase3-scope-validator-design.md`, `phase3-scope-validator-report.md`, `phase3-scope-condition-change.md` |
| 3-B Lite 통합 | `phase3b-lite-report.md` |
| 3-C SEV | `phase3-sev.md`, `phase3c-sev-integration.md`, `phase3c-sev-v3-status.md`, `phase3c-sev-v3-final.md` |

## 4. 커밋에서 제외한 것

- `.env`, 인증정보, 서버 주소
- 기업 KB와 VOC 원문, 고객 개인정보
- GT 원문, 검토 전 라벨: `../evoc-gt/`, `data/evaluation/ace-gate/labels/`
- 실험 원자료, 모델 응답과 SEV 캐시, 임베딩과 문서 벡터 캐시: `data/evaluation/runs/`, `data/evaluation/ace-gate/`
- 모델 가중치, 로컬 가상환경, `__pycache__`, 임시 파일
- `docs/rag-experiments/`: ACE-Gate 이전의 RAG 실험 문서로, 이번 범위가 아니다

테스트의 질문과 근거 문장은 모두 가상 문장이다(실제 KB와 GT 문장을 겹치는지 대조해 확인함).

## 5. 다음 작업 (동결 전)

1. 질문 그룹 단위 fold로 Lite와 SEV 정책을 다시 추정한다(Lite 분할 변경이므로 승인 필요).
2. 동결 구성의 위험 LR과 임계값을 Dev 전체로 다시 학습하고 가중치를 파일로 고정한다.
3. CF와 xdoc 라벨을 검토한다.
4. 알고리즘을 동결한 뒤 독립 평가(Test 95)를 한 번만 수행한다.
5. 운영 연결을 설계한다: feature flag, 지연 예산, GPU 서버 종료 시 fallback.
