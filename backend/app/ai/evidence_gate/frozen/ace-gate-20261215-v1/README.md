# ACE-Gate 동결 배포 패키지 (2026-12-15, v1)

**ACE-Gate Lite (FEG-LR(MV+SV1) + CDC) + sev-v2 + P3@0.2 + E0**의 동결 가중치, 임계값, 규칙이다.

- 이 폴더에는 데이터 원문, GT, 캐시, 서버 주소, 모델 가중치가 없다.
- 값은 바꾸지 않는다. 새 값은 새 버전 폴더로 만든다.

| 파일 | 내용 |
|---|---|
| `ace-gate-config.json` | 연구 동결 원본(`data/evaluation/ace-gate/frozen/20261215-final-v1/`)과 바이트 단위로 같은 파일. sha256 `3897a8fa7979754db58bebb5f0e27d669a0d22f53c7819006c3279116f8ab252`. FEG-LR 가중치·표준화·이중 임계값, P3 위험 LR 가중치·특성 순서·t_call, SEV 설정, 결합 규칙 |
| `manifest.json` | 공개 가능한 출처 정보: 해시, 버전, 모델 digest, 프롬프트 해시, IDF 재생성 검증값, 평가 요약 |

## 로딩 (참조 구현)

```python
from pathlib import Path
from rag.evaluation.ace import frozen_gate as fg
cfg = fg.load(Path("backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1"))   # status FROZEN 확인
dec = fg.decide(cfg, units, M, ctx)   # 질문별 FEG 판정, CDC 근거, S-위험, P3 호출 여부
```

- `units`, `M`, `ctx`는 런타임 ECM 행(`lite_features` 경로)과 청크 사실(토큰 수, 제약 서명, dense 벡터)이다.
- SEV 호출과 결합은 `app.ai.evidence_gate.sev`(`sev-v2`, E0)와 `integration.fuse`를 쓴다.
- 로딩할 때 다음을 확인한다.
  1. 설정 sha256이 위 값과 같은지
  2. `PROMPTS["sev-v2"]`의 sha256이 manifest의 `sev.prompt_sha256`과 같은지
  3. Ollama `gemma3:12b` digest가 manifest와 같은지
  4. BGE-M3 revision이 manifest의 `multivector.encoder`와 같은지

## SV-1 IDF 표 (버전 관리하지 않음)

- IDF 표는 KB 문서의 어휘별 문서 빈도라 KB에서 파생된 정보다. 그래서 Git에 넣지 않는다.
- 같은 KB에서 결정론적으로 다시 만들 수 있다. 2026-12-15에 재생성해 같은 결과임을 확인했다.

```bash
python -m rag.evaluation.ace.scope_benchmark idf --kb <official_texts.jsonl> --out <dir>
```

- 재생성한 표는 `corpus_sha256`과 `df_canonical_sha256`이 manifest와 같아야 한다.
- 정규화 방식: `sha256(json.dumps(sorted((int(token_id), df))))`
- KB가 바뀌면 값이 달라지고, 그때는 재동결과 재평가가 필요하다.

## 평가 요약

| 데이터 | Adoption | FRR | FAR | SEV 호출률 |
|---|---|---|---|---|
| Dev Group CV (10 seed × 5-fold) | 0.830 | 0.151 | 0.091 | 0.209 |
| Test 95 | 0.831 | 0.109 | 0.028 | 0.084 |

- A2 대비 Adoption과 FRR 개선은 유의하다.
- Test FAR 개선과 무작위 대비 차이는 유의성을 확보하지 못했다.
- Blind 평가와 운영 답변 품질 평가는 미완료다.
- 근거 문서: `docs/ace-gate/ace-gate-final-research-report.md`
