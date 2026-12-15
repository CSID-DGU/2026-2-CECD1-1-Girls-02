/**
 * ACE-Gate 연구 집계 (공개 가능한 집계값만).
 * 출처: docs/ace-gate/phase4-part2-independent-evaluation.md §0·§4.3 (Test 95),
 *       docs/ace-gate/phase4-part1-group-cv-ablation.md §0·§5 (Dev Group CV).
 * GT, 평가 질문, KB 원문, 실험 응답은 포함하지 않는다.
 */
export const RESEARCH_SOURCE = "Phase 4 최종 보고서 (Part 1 Group CV, Part 2 Test 95)";

export const GOALS = { adoption: 0.85, frr: 0.15, far: 0.10, sevCallRate: 0.40 };

export const TEST_RESULTS = [
  { key: "a2", label: "기존 A2", adoption: 0.610, frr: 0.345, far: 0.167, sevCallRate: 0, counts: "36/59 · 19/55 · 6/36" },
  { key: "lite", label: "ACE-Gate Lite", adoption: 0.831, frr: 0.109, far: 0.083, sevCallRate: 0, counts: "49/59 · 6/55 · 3/36" },
  { key: "final", label: "최종 ACE-Gate", adoption: 0.831, frr: 0.109, far: 0.028, sevCallRate: 0.084, counts: "49/59 · 6/55 · 1/36", highlight: true },
  { key: "random", label: "같은 호출 건수 무작위", adoption: 0.834, frr: 0.105, far: 0.081, sevCallRate: 0.084, counts: "20회 × 10 seed 평균" },
  { key: "full", label: "Full SEV v2", adoption: 0.475, frr: 0.491, far: 0.0, sevCallRate: 1.0, counts: "28/59 · 27/55 · 0/36" },
];

export const DEV_RESULTS = [
  { key: "a2", label: "기존 A2", adoption: 0.596, frr: 0.391, far: 0.296, sevCallRate: 0 },
  { key: "lite", label: "ACE-Gate Lite", adoption: 0.769, frr: 0.214, far: 0.165, sevCallRate: 0 },
  { key: "final", label: "최종 ACE-Gate", adoption: 0.830, frr: 0.151, far: 0.091, sevCallRate: 0.209, highlight: true },
];

/** 그룹 단위 paired bootstrap 95% CI (뒤 − 앞). significant: CI가 0을 포함하지 않음 */
export const SIGNIFICANCE = [
  { scope: "Test", comparison: "A2 → 최종", metric: "Adoption", delta: "+0.220", ci: "[+0.081, +0.375]", significant: true },
  { scope: "Test", comparison: "A2 → 최종", metric: "FRR", delta: "−0.236", ci: "[−0.406, −0.087]", significant: true },
  { scope: "Test", comparison: "A2 → 최종", metric: "FAR", delta: "−0.139", ci: "[−0.282, 0.000]", significant: false },
  { scope: "Test", comparison: "무작위 → 최종", metric: "FAR", delta: "−0.054", ci: "[−0.138, +0.001]", significant: false },
  { scope: "Test", comparison: "Full SEV → 최종", metric: "Adoption", delta: "+0.356", ci: "[+0.229, +0.486]", significant: true },
  { scope: "Dev", comparison: "무작위 → P3@0.2", metric: "FAR", delta: "−0.061", ci: "[−0.114, −0.019]", significant: true },
];

export const LIMITATIONS = [
  "Test Adoption 0.831로 목표 0.85에 미달 (목표까지 2건 부족: 49/59, 필요 51/59).",
  "Test 95는 과거 실험에서 일부 참조된 이력이 있음 (v1 19건 제외 시 Adoption 0.792).",
  "독립 Blind 평가 미완료.",
  "Test FAR 개선은 관측되었으나 통계적 유의성 미확보 (답변 불가 36건, 오채택 6 → 1건).",
  "Phase 6 실제 답변 품질에 대한 사람 평가 미완료. Phase 6 자동 라우팅 결과는 답변 정확도가 아님.",
  "Phase 6 실서비스 실행에서 SEV가 관련 없는 근거를 SUFFICIENT로 인정한 의미적 오판정 사례 확인 (gt-66ecf82648).",
  "Phase 6 LLM Judge 결과는 잠정이며 확인된 실패를 놓쳐 연구 성과로 사용하지 않음.",
];
