# ACE-Gate 설계 근거와 Phase 2 스키마 (Phase 1 산출물)

- 근거 데이터: Dev 143건 A2 재현 trace, 실패 사례 80건 수동 주석 (`data/evaluation/runs/20261214T000000Z-ace-phase1/`, Git 제외)
- 주석 작성: 분석자(Claude) 1인. 사람이 다시 검수하지 않았다. 건수는 `failure-taxonomy.json`의 기계 집계 결과다.
- 이 문서에는 KB 본문과 GT 원문을 싣지 않는다. 사례는 GT id와 짧은 요약으로만 가리킨다.
- **ACE-Gate 본체는 구현하지 않았다.** 아래 가설은 Phase 2에서 Dev로 검증할 대상이고, 효과 수치는 아직 없다.

## 1. 실패 원인 → 구성요소 매핑

집계 기준:

- 대상은 실패 사례 80건이다: FR 34, FA 16, 혼합 채택 28, 검색 실패 2.
- "주원인"은 `primary_reason`, "관련"은 `secondary_reasons`를 포함한 집계다.

| 구성요소 | 주로 해결하는 실패 유형 | 관련 사례 수 (`ace_components` 태그) | 대표 사례 | 기존 방식이 실패하는 이유 | 원리 | 우선순위 |
|---|---|---:|---|---|---|---|
| **QRE** (질의 요구 추출) | 범주 다의도·체계 불일치, 표현 불일치, 일반어·어미 누수 | 50 | 범주 다의도: cbed5f886d(쿠폰+주문)<br>어미 누수: c5e9dc25d8('다음'+'하나요'만으로 통과) | 문서 범주를 첫 번째로 일치한 키워드 하나로 고정한다. 핵심어 사전도 내용어와 기능어를 구분하지 않는다. | 질의를 intent, target, conditions 슬롯으로 분해한다. 매칭은 target과 conditions 슬롯만으로 한다. | P0 |
| **Fast Evidence Gate** | 범주 필터 FR 18건, 일반어 기반 FA·혼입 | 42 | 범주 FR 18건 중 15건은 범주 필터만 없애도 회복된다 (Keyword-only에서 확인) | 범주 필터 단독으로는 FA를 1건밖에 거르지 못하고(FAR: Category-only 0.98 vs No-gate 1.0), FR만 만든다. | 범주는 hard filter가 아니라 가산점으로 쓴다. target 슬롯 일치 여부로 1차 통과를 가른다. | P0 |
| **Coverage Matrix** | 주제만 같은 근거(topical_not_answer), 대상 불일치, 조건 불일치, 부분 충족 | 62 | 5de7134562: 타 브랜드 쿠폰을 물었는데 자사 쿠폰 규칙이 채택됨 (점수 0.62–0.63)<br>d49c457698: 18,000원이라는 숫자만 같은 제휴할인 조건이 채택됨 | 단어 두 개가 겹치면 근거가 답을 담고 있는지 확인하지 않고 통과시킨다. | 요구 슬롯 × 근거 행렬을 만들고, 각 칸을 covered / partial / missing / conflict 중 하나로 판정한다. | P0 |
| **Cross-document Coverage** | 다중 근거 질문, 보조 근거 | 12 | 27ed50ec73, b0cacc1d1d (스탬프 채널 조건을 여러 문서가 나눠 가짐) | 다중 근거 36건 중 A2가 근거를 모두 채택한 비율은 0.25다. | 근거별 판정이 아니라 슬롯별 판정을 합쳐서 결정한다. | P1 |
| **Selective Verification** | 긴 청크 안의 일부 구간, 숫자·채널 조건, 고위험 대상 | 22 | 범주 FR 중 6건은 긴 정책 청크 안에 답이 있음 (subspan_in_long_chunk) | 키워드 판정을 청크 전체에 한 번만 한다. | 불확실한 칸만 구간을 단위로 재검증한다 (경량 NLI 또는 규칙 기반). | P1 |
| **Policy-Constrained Routing** | 안전, 개인 주문, 미공지 정보, 이관 경로 | 19 | 아래 2절 참고 | 근거 게이트와 가드레일이 서로 독립적이다. 안전 문의도 근거가 있으면 생성 경로로 간다. | 요구의 intent 슬롯(safety, individual_lookup, future 등)으로 근거 판정보다 먼저 라우팅한다. | P0 |
| **Decision Trace** | 라벨 공백 의심, 근거 판단 감사 | 11 | 아래 4절 review_required 10건 | A2는 통과/거부 사유를 문서 단위로 남기지 않는다. | 슬롯별 판정과 근거 id를 기록한다. | P1 |

### 주원인 분포 (80건)

| 주원인 | 건수 | 비율 | 주로 나타난 그룹 |
|---|---:|---:|---|
| generic_term_overlap (일반어·어미로 임계값 충족) | 21 | 0.263 | 혼합 17, FA 4 |
| category_taxonomy_mismatch | 11 | 0.138 | 범주 FR |
| lexical_mismatch (동의어·축약·띄어쓰기) | 8 | 0.100 | 키워드 FR |
| topical_not_answer | 7 | 0.087 | FA 4, 혼합 3 |
| unlabeled_relevant_label_gap | 6 | 0.075 | 혼합 |
| safety_or_personal | 6 | 0.075 | FA |
| category_multi_intent | 4 | 0.050 | 범주 FR |
| handoff_route_reference | 4 | 0.050 | FR |
| target_mismatch | 3 | 0.037 | FA 2, 혼합 1 |
| 기타 (numeric·channel 조건, 검색 실패, entity 등) | 14 | 0.175 | — |

관련 원인까지 포함하면 generic_term_overlap이 28건(0.35)으로 가장 많다. 이 원인은 FR에서도 9건 나타난다 (function_term_threshold). 즉 같은 결함이 한쪽에서는 FA를, 다른 쪽에서는 FR을 만든다.

라벨 없는 근거 105개에 대해 판정한 결과는 다음과 같다.

| 판정 | 개수 |
|---|---:|
| irrelevant | 42 |
| topical_only | 34 |
| partial_relevant | 13 |
| target_mismatch | 9 |
| relevant_plausible | 4 |
| condition_mismatch | 3 |

**라벨 없는 근거를 모두 오답으로 볼 수는 없다.** 이 가운데 17개(partial_relevant 13 + relevant_plausible 4)는 보조 근거이거나 정답 근거일 가능성이 있다.

## 2. 근거 게이트 평가와 서비스 라우팅의 분리

`a2-trace.jsonl`의 `service_routing` 값은 오프라인 추정치다. 다음 셋을 재현하고, backend가 넘기는 sensitive/urgent 플래그는 False로 가정했다.

- `evaluate_input_guardrail`
- `requires_franchise_handoff`
- `route_after_classify`

| A2 근거 결과 | 생성 경로 | 검색 전 이관 | 근거 부족 이관 |
|---|---:|---:|---:|
| false_acceptance (16) | 12 | 4 | 0 |
| false_rejection (34) | 13 (오답 근거만으로 생성) | 3 | 18 |
| clean + accepted_with_unlabeled (53) | 51 | 2 (정답 질문을 과잉 이관) | 0 |
| retrieval_failure (2) | 1 | 0 | 1 |

이 추정에서 드러난 점:

- **가드레일이 잡지 못한 안전 문의가 있다.** d59e5ca8b3(박스 탄 냄새), 2470953afb(이물 쇳조각), 0164a724f5(땅콩 알레르기)는 모두 safety_handoff가 정답이다. 그런데 가드레일 사유가 붙지 않아 생성 경로로 추정된다. 0164a724f5는 메뉴 특징 문서를 근거로 채택했다.
- **FR 34건 중 13건은 "거부"로 끝나지 않는다.** 정답 근거는 탈락했지만 다른 근거가 채택되어, 오답 근거로 답을 생성하는 경로가 된다.
- **가드레일이 과잉 이관한 사례가 있다.** 1c66e5f9a8(주문 확인 전화 여부)은 ACCOUNT_VERIFICATION, 3bc69ad64f는 QUALITY_COMPLAINT로 이관되었다. 둘 다 정답은 official_answer다.

## 3. Phase 2 Requirement 슬롯 스키마 (초안)

기존 GT를 수정하지 않고, `id`로 연결하는 확장 파일로 관리한다. 파일 이름은 예를 들어 `gt_v2_requirements_dev.jsonl`이다.

```json
{
  "id": "gt-xxxxxxxxxx",
  "schema_version": "req-0.1",
  "intent": "eligibility | availability | how_to | price | calculation | policy_fact | comparison | troubleshoot | individual_lookup | safety_incident | future_event | complaint | out_of_scope",
  "route_class": "answer | handoff_individual | handoff_safety | handoff_franchise | voc_reference | no_answer",
  "target": {"text": "멤버십 쿠폰", "entity_type": "coupon|menu|order|delivery|membership|franchise|payment|package|other", "aliases": ["…"]},
  "conditions": [
    {"slot": "channel|order_type|member_type|amount|period|size|state|actor|scope", "value": "매장 전화", "operator": "eq|lt|gte|in", "required": true}
  ],
  "required_facts": ["(기존 GT 필드 참조, 복제하지 않음)"],
  "premise": {"stated": "…", "is_false": false},
  "annotator": "…", "annotated_at": "YYYY-MM-DD", "split": "dev"
}
```

설계 원칙:

- `route_class`는 근거 판정과 독립적인 라벨이다. 2절에서 설명한 평가 분리를 위해 필요하다.
- `conditions`는 Phase 1에서 실제로 실패를 일으킨 조건만 슬롯으로 정의했다: channel, order_type, member_type, amount, period, state, actor, scope. 슬롯을 처음부터 넓히지 않는다.
- 범주(category)는 슬롯에 넣지 않는다. 범주 FR 18건 중 15건이 범주 정보를 가산점이 아닌 필터로 쓴 데서 생겼다.

## 4. Coverage Matrix 스키마 (초안)

```json
{
  "query_id": "gt-…",
  "requirements": [{"req_id": "target", "slot": "target", "value": "…"}, {"req_id": "c1", "slot": "channel", "value": "…"}],
  "evidence": [{"chunk_id": "faq:122#0", "document_id": "faq:122", "rank": 1, "score": 0.58, "authority_level": "…"}],
  "cells": [
    {"req_id": "c1", "chunk_id": "faq:122#0", "status": "covered|partial|missing|conflict|not_applicable",
     "method": "lexical|alias|numeric|span_verify|nli", "span": [120, 168], "confidence": 0.0}
  ],
  "decision": {"coverage": "full|partial|none", "selected_chunk_ids": ["…"], "route": "generate|partial_answer|handoff|voc_reference",
               "uncovered_requirements": ["c1"], "reason_codes": ["…"]}
}
```

Phase 2 평가용 GT(Coverage GT)는 다음과 같이 만든다.

- 각 질문의 Top-5 근거 × 요구 슬롯에 대해 `status`를 사람이 라벨링한다.
- 이 라벨링은 Dev에서만 한다.
- 이번에 분석자가 내린 `unlabeled_judgement` 105개는 초벌 후보로 쓸 수 있지만, 사람이 검수해야 한다.

## 5. 검증할 가설 (아직 측정하지 않음)

1. **H1:** 범주를 필터가 아닌 가산점으로 바꾸고 target 슬롯 일치를 요구하면, 범주 FR 18건 중 15건 이상을 회복한다. 이때 새로 생기는 FA는 Keyword-only 실험에서 관측된 수준(+4)을 넘지 않는다.
2. **H2:** 어미·기능어를 임계값 계산에서 빼면 FA 가운데 generic_term_overlap을 주원인·관련 원인으로 가진 사례(9/16)가 줄어든다. 다만 keyword FR 9건의 function_term_threshold 계열 사례에서는 회귀가 생길 수 있다.
3. **H3:** Coverage Matrix로 target 슬롯이 missing인 근거를 빼면, 혼합 채택 28건의 라벨 없는 근거 가운데 irrelevant·topical_only·target_mismatch가 줄어든다. 이때 정답 채택률은 A2(0.5955) 아래로 떨어지지 않는다.
4. **H4:** intent 기반 라우팅으로 2절의 안전 문의 3건을 생성 경로에서 빼낼 수 있다.

모든 파라미터는 Dev로만 조정한다. Test는 알고리즘과 파라미터를 확정한 뒤 한 번만 평가한다.
