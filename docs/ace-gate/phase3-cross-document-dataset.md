# ACE-Gate Phase 3.1-pre — 복수 근거 평가 데이터 (xdoc v0.1 초안)

- 데이터 위치 (Git 제외 경로 `data/evaluation/ace-gate/cross_document/`):

  | 파일 | 내용 |
  |---|---|
  | `cross_document_v0.1.jsonl` | 40건 |
  | `build_v0_1.py` | 사례 정의와 빌더. 질문과 KB 원문이 들어 있어 Git 제외 경로에 둔다 |
  | `validation_v0.1.json` | 자동 검증 결과 |

- 검증기: `rag/evaluation/cross_document_dataset.py`
  - 테스트: `rag/tests/test_cross_document_dataset.py`. 가상 문서만 사용한다.
- **모든 라벨은 미검수 초안이다** (`review_status="pending_review"`, `annotation_source="claude_draft_phase3_1_pre"`).
- 이번 작업에서 Cross-document Coverage 알고리즘을 구현하거나 성능을 측정하지 않았다.

## 1. 왜 만들었나

- Phase 2 Coverage 초안에서는 `cross_document.needed=true`가 0건이었다. 그래서 복수 문서 충족 판단 정확도의 분모가 0이었다.
- Phase 2 코퍼스에서 정답 문서가 2개 이상인 Dev 질문은 대부분 중복 근거였다. 같은 답을 하는 FAQ가 여러 개 있는 경우로, 단일 문서로 충족된다.
- 이 데이터는 여러 문서를 결합해야 하는 상황, 결합하면 안 되는 상황, 충돌하는 상황을 의도적으로 구성한다.

## 2. 유형과 수량

| 유형 | 정의 | 기대 판정 | 실제 | 합성 | 계 |
|---|---|---|---:|---:|---:|
| A Compatible Complementary | 단일 문서로는 부족하지만 서로 호환되는 문서를 결합하면 답할 수 있다 | SUFFICIENT, 최소 집합 크기 ≥ 2 | 10 | 0 | 10 |
| B Incompatible | 필요한 정보 일부가 각 문서에 있지만 적용 대상이나 조건이 달라 결합할 수 없다 | INSUFFICIENT 7 / UNCERTAIN 3 | 6 | 4 | 10 |
| C Conflicting | 같은 정책과 적용 범위에서 양립할 수 없는 정보가 있다 | UNCERTAIN | 5 | 5 | 10 |
| D Single Sufficient | 여러 문서가 검색되었지만 하나로 충분하다 (대조군) | SUFFICIENT, 크기 1인 최소 집합 존재 | 10 | 0 | 10 |
| **계** | | SUFFICIENT 20, UNCERTAIN 13, INSUFFICIENT 7 | **31** | **9** | **40** |

- 실제 사례 비율은 31/40 = 77.5%, 합성 사례 비율은 9/40 = 22.5%다.
- 실제(`data_origin=real`): 근거 문서가 모두 공식 KB(`official_texts.jsonl`) 원문 그대로다. 근거 문서 82개.
- 합성(`data_origin=synthetic`): 근거 문서 중 하나 이상이 합성 문서다. 합성 문서 9개:
  - 실제 KB 문서의 값만 바꾼 반사실 5개 (C06–C10). `base_document_id`와 find/replace 편집 기록이 있다.
  - 가상 문서 4개 (B06 다른 브랜드, B07 미래 시점 정책, B08 다른 등급, B09 다른 주문 채널)
  - 합성 문서는 id가 `synthetic:`으로 시작하고 `never_index=true`다. ChromaDB에 적재하지 않는다.
- 질문 출처:
  - Dev 질문을 그대로 쓴 6건: A01, C01, D01, D02, D05, D09 (`derived_from_dev_id`로 기록)
  - 분석자가 작성한 34건
  - Test 95문항은 열지 않았다. 검증기도 Test 파일을 거부한다.
- B와 C에서 실제 사례가 각각 10건에 못 미친 이유:
  - KB 103개 문서를 모두 읽고 찾았지만, 실제로 결합이 불가능하거나 충돌이 명확한 조합이 B 6건, C 5건뿐이었다.
  - 나머지는 원문을 고치지 않고 별도의 반사실·가상 문서로 채웠다.
  - 기존 문서를 고쳐 실제 사례처럼 기록한 것은 없다.

## 3. 스키마 (`schema_version = ace-xdoc-0.1`, `dataset_version = xdoc-v0.1-draft`)

| 필드 | 설명 |
|---|---|
| `case_id` | `XD-{A,B,C,D}NN` |
| `case_type` | `A_compatible_complementary` / `B_incompatible` / `C_conflicting` / `D_single_sufficient` |
| `data_origin` | `real` / `synthetic` |
| `query`, `query_origin` | `dev` / `analyst_written` |
| `derived_from_dev_id` | Dev GT id 또는 null |
| `information_needs` | 이 사례에서 충족해야 할 정보 요구 (N1, N2…). 판정 단위이며, 게이트 입력이 아니다 |
| `evidence_documents` | 게이트에 주어질 근거 풀. 필드: `document_id`, `chunk_id`, `origin`, `text`, `content_sha256`<br>합성 문서는 추가로 `synthetic_kind`, `base_document_id`, `edits`, `never_index` |
| `evidence_pool_note` | 풀은 실제 Top-K가 아니라 구성한 것이다. 풀 밖의 KB 문서도 관련이 있을 수 있다 |
| `expected_sufficiency` | `SUFFICIENT` / `UNCERTAIN` / `INSUFFICIENT` (= `GateDecision`) |
| `expected_minimal_evidence_sets` | 단독으로 충분한 최소 문서 집합 목록. 여러 개를 허용한다. SUFFICIENT일 때만 채운다 |
| `expected_compatibility` | `compatible` / `incompatible` / `conflicting` / `scope_unknown` / `not_applicable` |
| `expected_conflicts` | `{need_id, document_ids, description}` |
| `supporting_spans` | `{need_id, document_id, text, start_offset, end_offset, role}`<br>role: `supports` / `partial` / `scope_mismatch` / `conflicts` |
| `annotation_reason`, `review_flags` | 판정 근거, 사람이 판단해야 할 쟁점 |
| `annotation_source`, `annotation_guideline`, `created_at`, `review_status` | 작성 정보와 검수 상태 |

## 4. 작성 규칙 (annotation rules, 2026-12-14 고정)

1. 근거 구간은 문서 원문의 정확한 부분 문자열이다. offset은 빌더가 원문에서 계산한다.
2. 최소 충분 집합은 다음을 모두 만족해야 한다:
   - 집합 안의 문서가 모든 정보 요구에 `supports` 근거를 가진다.
   - 어떤 문서를 빼도 충족되지 않는다.
   - 다른 최소 집합을 포함하지 않는다.
3. 사용자 전제를 반박하는 근거는 `supports`다 (예: A08).
4. 다른 대상, 조건, 시점에 한정된 근거는 `scope_mismatch`이고 CONFLICT가 아니다 (B 유형).
5. CONFLICT는 같은 대상과 범위에서 값이나 허용 여부가 다를 때만 쓴다. 기대 판정은 UNCERTAIN이다. 어느 쪽이 우선인지 명시한 문서가 풀에 없기 때문이다.
6. **동결 규칙**: Phase 3 알고리즘 결과를 보고 라벨을 바꾸지 않는다. 사람 검수로 바뀌는 경우에만 `dataset_version`을 올리고(v0.2), 변경 이유를 기록한다.
   - v0.1 파일 sha256은 `validation_v0.1.json`의 `inputs.dataset.sha256`에 기록되어 있다.

## 5. 자동 검증 결과 (`validation_v0.1.json`)

```
PYTHONPATH=. .venv-rag/bin/python -m rag.evaluation.cross_document_dataset \
  --dataset data/evaluation/ace-gate/cross_document/cross_document_v0.1.jsonl \
  --kb ../evoc-gt/data/evaluation/official_texts.jsonl --dev ../evoc-gt/data/evaluation/gt_v2_dev.jsonl \
  --cache data/evaluation/runs/20261130T164135Z-r3/dense-cache.jsonl \
  --report data/evaluation/ace-gate/cross_document/validation_v0.1.json
```

| 검증 항목 | 결과 |
|---|---|
| 필수 필드, enum 값, schema_version | 40/40 통과 |
| case_id 중복 | 없음 |
| 공식 문서 ID 참조, 원문 일치, sha256 | 82/82 일치 |
| 합성 문서 규칙 | 9/9 통과<br>id 접두어, `never_index`, 편집을 재적용하면 원문이 재현됨 (find는 원문에 정확히 1회) |
| 근거 구간이 원문의 해당 offset에 있음 | 전부 일치 |
| 최소 집합의 문서 ID 유효성과 최소성, 집합이 모든 요구를 `supports`로 덮는지 | 통과 |
| 유형 규칙 | 통과<br>A: 크기 ≥ 2 / D: 크기 1 존재 / B: SUFFICIENT 아님, `scope_mismatch` 근거 있음 / C: 충돌 문서마다 `conflicts` 근거 있음 |
| 실제·합성 구분과 문서 origin 일치 | 통과 |
| 유형별 수량 | 각 10건 |
| 라벨 상태 | 40/40 `pending_review` |
| Dev 파생 관계 | 6건 모두 Dev에 존재하고 질문 원문이 일치함 |
| **오류** | **0** |
| 경고 | 9건. 모두 공식 문서 9개에 `chunk_id`가 없다는 경고 |

- `chunk_id` 경고 9건: 해당 문서가 Dev 캐시 Top-10에 한 번도 나오지 않아 청크 id를 확인할 수 없었다. `document_id`와 원문 해시로는 식별된다.
- **이 검증은 구조와 참조 무결성만 확인한다.** 오류 0건은 의미적 정답이 검증되었다는 뜻이 아니다.

## 6. 사용자 검수 대기열 (우선순위 순)

기존 검토 파일을 재사용하고, 새 검수 파일은 만들지 않았다. 각 항목의 원본 위치를 함께 적는다.

| 순위 | 항목 | 건수 | 원본 | 필요한 결정 |
|---|---|---:|---|---|
| 1 | **Phase 2 CONFLICT 정의 변경 영향** | 셀 63개 / 28문항 | `labels/coverage_cells_dev.jsonl`<br>(CONFLICT + `applicability=scope_mismatch`) | 새 정의에 맞춰 채점할 때 MISSING으로 읽을지(변환 규칙), overlay로 갱신할지. 질문 단위 충족 판정은 바뀌지 않는다 |
| 2 | **KB 값 충돌** | 2건 + 신규 후보 3건 | Phase 2 보고서 7절-3, xdoc C01–C05 | 기존: VIP 승급 기준(C01=5ffe2513b1), 무료 피자 상한(C02≈164c549321)<br>신규: VIP 승급 쿠폰 유효기간(C03), 쿠폰 동시 사용(C04), 생일 쿠폰 세트 사용(C05)<br>KB 오류인지, 정책 개정 시점 차이인지 결정한다. 시점 차이면 B로 재분류 |
| 3 | GT 의심 사례 | 10건 | `labels/label_error_review_dev.jsonl` (전부 `pending_user_review`) | 승인한 건만 `gt_label_overlay_dev.jsonl`에 반영 |
| 4 | GT–Coverage 불일치 | 5건 | Phase 2 보고서 7절-2 | b929e1212b, cc34120659, 5ac76be3f1, e9589b0959, 06f01706d7 |
| 5 | xdoc `review_flags`가 있는 사례 | 14건 | `cross_document_v0.1.jsonl` | 아래 표 |
| 6 | xdoc 나머지 26건 | 26건 | 같은 파일 | 유형, 최소 집합, 기대 판정 확인 |
| 7 | 판정 기준 사례 | 6건 | Phase 2 보고서 7절-4 | 104c1e2362, ac66cac628, 8b0705c65e, 2177aa87c5, 513493f2e4, CF d4e8c6f391·6537db93c4 |
| 8 | Requirement / Coverage 표본 검수 | 20% 계층 표본 | `labels/requirements_dev.jsonl`, `labels/coverage_*` | Phase 3 착수 조건 2번. Requirement 라벨은 QRE-Lite 정답이 아니라 평가 참고 자료로 위상이 바뀐 점에 유의 |

### xdoc 검수 쟁점 (review_flags)

| 사례 | 쟁점 |
|---|---|
| A01 | 채널을 지정하지 않은 질문에서 온라인 포장 규정(faq:66)만으로 최소금액 요구를 충족한다고 볼지. '매장별 혜택'을 할인 여부의 답으로 볼지 |
| A09 | KB 표기 '치킨텐터'와 질문 '치킨텐더'를 같은 상품으로 볼지 |
| B01 | LG U+ 제휴가 종료된 것(시점 차이)인지 |
| B03 | 자사 온라인 FAQ의 최소금액 문장이 채널과 무관한 일반 규칙인지. 일반 규칙이면 SUFFICIENT |
| B04 | 스탬프 문서의 '회원'에 간편 로그인 회원이 포함되는지 |
| B05 | 정책 문서에서 VIP 항목에 있다는 배치만으로 'GOLD 미대상'을 SUFFICIENT로 볼지 |
| B10 | 치즈스틱이 판매 상품인지 KB로 확인할 수 없음 |
| C01, C02 | Phase 2 KB 충돌 결정과 연동 |
| C03 | '승급쿠폰'과 '쿠폰 꾸러미'가 같은 대상인지 |
| C04 | 2026-11 사용자 FAQ가 개정 정책인지 (개정이면 B) |
| C05 | '단품 피자 주문 시'가 세트 불가를 뜻하는 약한 충돌인지 |
| D02 | 두 안내 방법(매장 연락 / 나눠서 주문)을 충돌로 보지 않은 판단 |
| D09 | '1만원 당 1개'만으로 25,000원 → 2개라고 답해도 되는지 (절삭 추론) |

## 7. 한계

- 근거 풀은 구성한 것이며 실제 검색 Top-K가 아니다. 검색이 이 조합을 실제로 가져오는지는 별도 문제다. 평가할 때는 counterfactual처럼 실제 검색 기반 지표와 분리해 보고한다.
- 작성자 1인(분석자)의 초안이다. 평가자 간 일치도는 측정하지 않았다.
- 분석자 작성 질문 34건은 KB를 읽은 뒤에 썼으므로 KB 표현에 가깝다. 실제 고객 표현의 다양성은 Blind Test로 따로 보완해야 한다.
