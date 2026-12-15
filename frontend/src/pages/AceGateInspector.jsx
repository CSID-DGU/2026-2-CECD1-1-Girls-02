import { useRef, useState } from "react";
import { analyzeAceGate } from "../api";
import { ErrorBox } from "../components/Common";
import { DEV_RESULTS, GOALS, LIMITATIONS, RESEARCH_SOURCE, SIGNIFICANCE, TEST_RESULTS } from "../lib/aceGateResearch";
import "../ace-gate.css";

const TABS = [["live", "실시간 분석"], ["evidence", "근거 분석"], ["detail", "판정 상세"], ["research", "연구 결과"]];
const MAX_CHARS = 1000;

const DECISION = {
  SUFFICIENT: ["근거 충분", "answered"], UNCERTAIN: ["보류 (불확실)", "reviewing"], INSUFFICIENT: ["근거 부족", "escalated"],
  ADOPT: ["근거 채택", "answered"], REJECT: ["근거 거부", "escalated"],
};
const ROUTES = {
  OFFICIAL_ANSWER_POSSIBLE: ["공식 근거 답변 가능", "answered"],
  HANDOFF_EXPECTED: ["상담원 연결 예상", "escalated"],
  CLARIFY_EXPECTED: ["추가 정보 요청 예상", "reviewing"],
  VOC_FALLBACK_REVIEW: ["관리자 VOC Fallback 검토 가능", "reviewing"],
  GUARDRAIL_BLOCKED: ["기존 Guardrail 차단", "closed"],
  RETRIEVAL_FAILURE: ["공식 검색 장애", "escalated"],
  ACE_GATE_FAILURE: ["ACE-Gate Runtime 장애", "escalated"],
  A2_FALLBACK: ["A2_FALLBACK (ACE-Gate 미실행)", "reviewing"],
};
const STAGES = {
  guardrail: "Guardrail", retrieval: "Dense Retrieval", qre: "QRE-Lite", mv_sv1: "Multi-vector + SV1", ecm: "ECM", feg: "FEG-LR",
  p3: "P3 Verification Selector", sev: "SEV v2", fusion: "Decision Fusion", cdc: "CDC",
};
const STAGE_STATUS = { DONE: ["완료", "answered"], NOT_RUN: ["미실행", "closed"], SKIPPED: ["건너뜀", "received"], ERROR: ["오류", "escalated"], BLOCKED: ["차단", "reviewing"] };
const ERROR_KINDS = {
  FROZEN_NOT_INSTALLED: "동결 모델 미설치", IDF_MISSING: "IDF 파일 누락", SCHEMA_MISMATCH: "모델 또는 schema 불일치",
  FEATURE_FAILURE: "특징 계산 실패 (BGE-M3)", GATE_FAILURE: "ACE-Gate Runtime 장애", RETRIEVAL_FAILURE: "공식 검색 장애",
  SEV_SERVER_OFFLINE: "Ollama(SEV) 서버 오프라인", SEV_TIMEOUT: "SEV timeout", SEV_INVALID_OUTPUT: "SEV JSON 또는 enum 오류",
  SEV_QUOTE_VERIFICATION_FAILED: "SEV 인용 검증 실패", SEV_MODEL_MISMATCH: "SEV 모델 digest 불일치", SEV_BUSY: "SEV 동시 호출 한도 초과", SEV_FAILURE: "SEV 검증 실패",
};
const P3_REASONS = {
  uncertain: "FEG UNCERTAIN이므로 검증 대상으로 선정", sufficient_high_risk: "FEG SUFFICIENT이지만 위험 점수가 호출 임계값 이상이라 검증 대상으로 선정",
  sufficient_low_risk: "FEG SUFFICIENT이고 위험 점수가 낮아 검증하지 않음 (SKIP)", insufficient_skip: "FEG INSUFFICIENT이므로 검증하지 않음",
  no_official_evidence: "적격 공식 근거가 없어 검증하지 않음",
};
const ROLE_LABELS = { FEG_INPUT: "FEG 입력", P3_RISK_INPUT: "P3 위험 입력", ELIGIBILITY: "적격성", OBSERVATION: "관측용 (판정 미사용)" };

const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "N/A" : Number(v).toFixed(d));
const ms = (v) => (v === null || v === undefined ? "-" : v > 0 && v < 1 ? "<1 ms" : `${Math.round(v).toLocaleString("ko-KR")} ms`);
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const yesNo = (v, yes = "예", no = "아니오") => (v === null || v === undefined ? "N/A" : v ? yes : no);

/** chunk ID(해시)를 문서 ID + 짧은 해시로 표시한다. 전체 ID는 title로 확인할 수 있다. */
function Ids({ ids, result }) {
  if (!ids?.length) return "없음";
  const doc = Object.fromEntries((result?.evidence ?? []).map((e) => [e.chunk_id, e.document_id]));
  return <span className="ace-ids">{ids.map((id) => <code key={id} title={id}>{doc[id] ? `${doc[id]} · ${id.slice(0, 6)}` : id.length > 16 ? `${id.slice(0, 10)}…` : id}</code>)}</span>;
}

function Badge({ code, map, fallback }) {
  const [label, tone] = map[code] ?? [fallback ?? code ?? "N/A", "closed"];
  return <span className={`inquiry-status ${tone}`}>{label}</span>;
}

function Term({ children, tip }) {
  return <abbr className="ace-term" title={tip}>{children}</abbr>;
}

// ------------------------------------------------------------------ 실시간 분석
function LiveTab({ form, setForm, onSubmit, onReset, loading, error, result, adminToken, setAdminToken }) {
  const tooLong = form.question.length > MAX_CHARS;
  return <>
    <section className="panel ace-card">
      <form onSubmit={onSubmit} className="ace-form">
        <label className="form-field full">분석할 질문
          <textarea rows={3} value={form.question} maxLength={MAX_CHARS + 50} aria-invalid={tooLong}
            onChange={(e) => setForm({ ...form, question: e.target.value })} placeholder="예: 쿠폰을 전화 주문에 사용할 수 있나요?" disabled={loading} />
          <small className="field-count">{form.question.length}/{MAX_CHARS}</small>
        </label>
        <div className="ace-form-row">
          <label className="form-field">요청 유형
            <select value={form.requestType} onChange={(e) => setForm({ ...form, requestType: e.target.value })} disabled={loading}>
              <option value="CUSTOMER_CHAT">고객 문의</option><option value="AGENT_DRAFT">관리자 AI 초안</option>
            </select>
          </label>
          <label className="form-field">관리자 토큰
            <input type="password" autoComplete="off" value={adminToken} onChange={(e) => setAdminToken(e.target.value)} placeholder="X-Admin-Token" disabled={loading} />
          </label>
          <div className="ace-form-actions">
            <button type="button" className="secondary" onClick={onReset} disabled={loading}>초기화</button>
            <button type="submit" className="primary" disabled={loading || !form.question.trim() || tooLong}>{loading ? "분석 중..." : result ? "다시 분석하기" : "분석 실행"}</button>
          </div>
        </div>
        {tooLong && <p className="field-error">질문은 {MAX_CHARS}자 이하로 입력해 주세요.</p>}
        <p className="form-notice">질문과 토큰은 브라우저에 저장하지 않습니다. 분석은 공식 검색 1회, A2·ACE-Gate 판정, 필요한 경우에만 SEV 검증을 실행하며 답변 생성·VOC 검색·DB 저장은 하지 않습니다.</p>
      </form>
    </section>
    {loading && <section className="panel ace-card"><p className="mock-note" aria-live="polite">분석 중입니다. SEV 검증이 선택되면 응답까지 10~30초가 걸릴 수 있습니다. (서버가 단계별 진행 상태를 제공하지 않아 진행률은 표시하지 않습니다.)</p></section>}
    <ErrorBox error={error} />
    {!loading && !error && !result && <section className="panel empty-state"><span>i</span><h2>분석 전입니다</h2><p>질문을 입력하고 분석을 실행하면 A2와 ACE-Gate 판정을 같은 검색 결과로 비교합니다.</p></section>}
    {result && <LiveResult result={result} />}
  </>;
}

function LiveResult({ result }) {
  const { a2_result: a2, ace_gate_result: ace, guardrail, retrieval, comparison, expected_route: route, errors } = result;
  return <>
    <ErrorList errors={errors} />
    {guardrail?.blocked && <section className="panel ace-card ace-alert"><strong>기존 Guardrail 차단</strong><p>{guardrail.reason} ({guardrail.reason_code}) · 검색과 근거 판정은 실행하지 않았습니다.</p></section>}
    {retrieval && retrieval.status === "OK" && retrieval.hit_count === 0 && <section className="panel ace-card ace-alert"><strong>검색 결과 없음</strong><p>공식 검색이 근거를 반환하지 않았습니다.</p></section>}
    <div className="ace-compare">
      <section className="panel ace-card"><p className="eyebrow">BASELINE</p><h3>기존 A2</h3>
        {!a2 ? <p className="mock-note">실행되지 않았습니다.</p> : <dl className="ace-dl">
          <div><dt>판정</dt><dd><Badge code={a2.decision} map={DECISION} /></dd></div>
          <div><dt><Term tip="질문에서 추론한 카테고리와 문서 카테고리 일치 여부">카테고리 판정</Term></dt><dd>{a2.category_check} {a2.inferred_categories.length ? `(${a2.inferred_categories.join(", ")})` : "(추론 없음)"}</dd></div>
          <div><dt><Term tip="질문 핵심어와 문서의 겹침 여부">키워드 판정</Term></dt><dd>{a2.keyword_check}</dd></div>
          <div><dt>거부 사유</dt><dd>{a2.reason ?? "-"}</dd></div>
          <div><dt>채택 근거</dt><dd>{a2.adopted_count}건 {a2.adopted_ids.length ? <Ids ids={a2.adopted_ids} result={result} /> : ""}</dd></div>
          <div><dt>판정 시간</dt><dd>{ms(a2.latency_ms)}</dd></div>
        </dl>}
      </section>
      <section className="panel ace-card"><p className="eyebrow">FROZEN · {result.frozen_config_version ?? "-"}</p><h3>ACE-Gate</h3>
        {!ace ? <p className="mock-note">실행되지 않았습니다.</p> : ace.effective !== "ACE_GATE" ? <dl className="ace-dl">
          <div><dt>상태</dt><dd><Badge code="A2_FALLBACK" map={ROUTES} /></dd></div>
          <div><dt>원인</dt><dd>{ERROR_KINDS[ace.error_kind] ?? ace.error_kind} <code>{ace.error}</code></dd></div>
          <div><dt>설명</dt><dd>ACE-Gate 판정이 아닙니다. 서비스 설정(on_error=a2)에서는 기존 A2 판정이 대신 사용됩니다.</dd></div>
        </dl> : <dl className="ace-dl">
          <div><dt>FEG 초기 판정</dt><dd><Badge code={ace.feg_decision} map={DECISION} /></dd></div>
          <div><dt>최종 판정</dt><dd><Badge code={ace.final} map={DECISION} /> <small>({ace.source})</small></dd></div>
          <div><dt><Term tip="동결 FEG-LR 점수(최고 근거). 정답 확률이 아닙니다.">FEG 점수</Term></dt><dd>{fmt(result.feg?.top_score)}</dd></div>
          <div><dt>P3 호출</dt><dd>{yesNo(result.selector?.selected, "선정", "미선정")} · SEV {ace.sev_called ? `호출 (${ace.sev_status})` : "미호출"}</dd></div>
          <div><dt>SEV 결과</dt><dd>{ace.sev_called ? <Badge code={ace.sev_decision} map={DECISION} /> : "SKIP"}</dd></div>
          <div><dt>채택 근거</dt><dd>{ace.final_evidence_ids.length}건 {ace.final_evidence_ids.length ? <Ids ids={ace.final_evidence_ids} result={result} /> : ""}</dd></div>
          <div><dt>판정 시간</dt><dd>{ms(ace.latency_ms)}</dd></div>
        </dl>}
      </section>
    </div>
    {comparison && <section className={`panel ace-card ${comparison.same_adoption ? "" : "ace-diff"}`}>
      <strong>{comparison.same_adoption ? "두 시스템의 채택 여부가 같습니다." : `판정 차이: ${comparison.decided_at === "SEV" ? "SEV 검증 단계에서 최종 판정이 바뀌었습니다." : "FEG 판정 단계에서 차이가 발생했습니다."}`}</strong>
      <p className="mock-note">{comparison.same_evidence ? "채택 근거 ID도 같습니다." : "채택 근거 ID가 다릅니다."} {comparison.note} 판정 차이는 개선 여부를 뜻하지 않습니다.</p>
    </section>}
    <section className="panel ace-card"><h3>예상 대응 경로</h3>
      <div className="ace-compare">
        <RouteCard title="A2 기준" route={route.a2} /><RouteCard title="ACE-Gate 기준" route={route.ace_gate} />
      </div>
      <p className="mock-note">{route.note}</p>
    </section>
    <section className="panel ace-card"><h3>처리 시간</h3>
      <dl className="metric-list wide">{Object.entries(result.timings).map(([k, v]) => <div key={k}><dt>{k.replace(/_ms$/, "")}</dt><dd>{ms(v)}</dd></div>)}</dl>
    </section>
  </>;
}

function RouteCard({ title, route }) {
  return <div className="ace-route"><span>{title}</span><Badge code={route.code} map={ROUTES} />
    {route.fallback_route && <small>대체 경로: {ROUTES[route.fallback_route]?.[0] ?? route.fallback_route}</small>}
    {route.reason && <small>{route.reason}</small>}</div>;
}

function ErrorList({ errors }) {
  if (!errors?.length) return null;
  return <section className="panel ace-card ace-alert"><strong>장애 및 검증 실패</strong>
    <ul>{errors.map((e, i) => <li key={i}>{ERROR_KINDS[e.kind] ?? e.kind} <code>{e.detail}</code></li>)}</ul>
    <p>SEV 실패는 UNCERTAIN(보류)으로 처리되며 정상 SUFFICIENT로 표시하지 않습니다.</p></section>;
}

// ------------------------------------------------------------------ 근거 분석
function EvidenceTab({ result }) {
  const [open, setOpen] = useState(null);
  const rows = result.evidence ?? [];
  if (!rows.length) return <section className="panel empty-state"><span>i</span><h2>표시할 검색 근거가 없습니다</h2><p>{result.guardrail?.blocked ? "Guardrail 차단으로 검색을 실행하지 않았습니다." : result.retrieval?.status === "ERROR" ? "공식 검색 장애로 결과가 없습니다." : "공식 검색 결과가 비어 있습니다."}</p></section>;
  const quotes = (result.sev?.quotes ?? []).filter((q) => q.quote);
  const mark = (v) => (v === null || v === undefined ? "N/A" : v ? "✓ 채택" : "—");
  return <>
    <section className="panel ace-card"><h3>검색 근거 Top-{rows.length}</h3>
      <div className="ace-table-wrap"><table className="ace-table">
        <thead><tr><th>순위</th><th>문서</th><th>카테고리</th><th><Term tip="공식 검색이 반환한 점수">검색 점수</Term></th><th>Dense</th><th>MV</th><th>SV1</th><th>FEG</th><th>A2</th><th>FEG 채택</th><th>CDC</th><th>SEV 근거</th><th>최종</th><th /></tr></thead>
        <tbody>{rows.map((r) => <FragmentRow key={r.chunk_id} r={r} open={open === r.chunk_id} onToggle={() => setOpen(open === r.chunk_id ? null : r.chunk_id)} mark={mark} />)}</tbody>
      </table></div>
      <p className="mock-note">N/A는 해당 단계가 실행되지 않았거나 trace에 없는 값입니다. 0으로 대체하지 않습니다.</p>
    </section>
    <section className="panel ace-card"><h3>문서별 점수 비교</h3><ScoreChart rows={rows} />
      <p className="mock-note">Dense는 BGE-M3 dense cosine, MV는 multi-vector 정렬 점수, SV1은 IDF 가중 multi-vector 점수로 정의가 서로 다릅니다. 점수는 정답 확률이 아니며 점수의 크기만으로 근거 충분성을 확정하지 않습니다. 축 범위는 실제 점수 범위에서 계산했습니다.</p>
    </section>
    {quotes.length > 0 && <section className="panel ace-card"><h3>SEV가 인용한 근거 (원문 검증 통과분만)</h3>
      <ul className="ace-quotes">{quotes.map((q, i) => <li key={i}><Ids ids={[q.evidence_id]} result={result} /> <span className="inquiry-status answered">원문 일치 ({q.match})</span><p>{q.quote}</p></li>)}</ul></section>}
  </>;
}

function FragmentRow({ r, open, onToggle, mark }) {
  return <>
    <tr className={r.final_adopted ? "adopted" : ""}>
      <td>{r.rank}</td><td><code>{r.document_id || r.chunk_id}</code><div className="ace-title">{r.title ?? "-"}</div></td><td>{r.category ?? "-"}</td>
      <td>{fmt(r.retrieval_score)}</td><td>{fmt(r.dense)}</td><td>{fmt(r.mv)}</td><td>{fmt(r.sv1)}</td><td>{fmt(r.feg_score)}</td>
      <td>{r.a2_adopted ? "✓ 채택" : "거부"}</td><td>{mark(r.feg_accepted)}</td><td>{mark(r.cdc_selected)}</td><td>{mark(r.sev_supported)}</td><td><strong>{mark(r.final_adopted)}</strong></td>
      <td><button type="button" className="secondary ace-mini" onClick={onToggle} aria-expanded={open}>{open ? "접기" : "발췌"}</button></td>
    </tr>
    {open && <tr className="ace-excerpt"><td colSpan={14}><small>제한된 발췌 (최대 160자, 개인정보 마스킹)</small><p>{r.excerpt ?? "발췌 없음"}</p><small>chunk <code>{r.chunk_id}</code> · 공식 근거 적격: {yesNo(r.official_eligible)}</small></td></tr>}
  </>;
}

function ScoreChart({ rows }) {
  const keys = [["dense", "Dense"], ["mv", "MV"], ["sv1", "SV1"]];
  const values = rows.flatMap((r) => keys.map(([k]) => r[k])).filter((v) => typeof v === "number");
  if (!values.length) return <p className="mock-note">Multi-vector/SV1 점수가 계산되지 않았습니다 (ACE-Gate 미실행).</p>;
  const lo = Math.max(0, Math.floor(Math.min(...values) * 10) / 10);
  const hi = Math.min(1, Math.ceil(Math.max(...values) * 10) / 10 || 1);
  const pos = (v) => `${((v - lo) / Math.max(hi - lo, 0.01)) * 100}%`;
  return <div className="ace-chart">
    <div className="ace-axis"><span>{lo.toFixed(1)}</span><span>{((lo + hi) / 2).toFixed(2)}</span><span>{hi.toFixed(1)}</span></div>
    {rows.map((r) => <div className="ace-chart-row" key={r.chunk_id}>
      <div className="ace-chart-label"><code>{r.document_id || r.chunk_id}</code><span className={`inquiry-status ${r.final_adopted ? "answered" : "closed"}`}>{r.final_adopted ? "최종 채택" : r.final_adopted === null ? "N/A" : "미채택"}</span></div>
      <div className="ace-bars">{keys.map(([k, label]) => <div className="ace-bar-line" key={k}><span>{label}</span>
        <div className="ace-bar-track">{typeof r[k] === "number" ? <i className={`ace-bar ${k}`} style={{ width: pos(r[k]) }} /> : null}</div><em>{fmt(r[k])}</em></div>)}</div>
    </div>)}
  </div>;
}

// ------------------------------------------------------------------ 판정 상세
function DetailTab({ result }) {
  const { frozen, feg, selector, sev, fusion, cdc, qre, ecm, pipeline } = result;
  return <>
    <section className="panel ace-card"><h3>전체 파이프라인</h3>
      <ol className="ace-pipeline">{pipeline.map((s) => <li key={s.key}><strong>{STAGES[s.key] ?? s.key}</strong><Badge code={s.status} map={STAGE_STATUS} /><small>{s.ms !== null && s.ms !== undefined ? ms(s.ms) : ""}{s.note ? ` · ${s.note}` : ""}</small></li>)}
        <li><strong>최종 판정 · 예상 경로</strong><Badge code={result.expected_route.ace_gate.code} map={ROUTES} /></li></ol>
      <p className="mock-note">ECM은 Multi-vector 계산과 함께 측정되며, FEG·CDC·P3 위험 계산은 하나의 시간으로 기록됩니다. 실행되지 않은 단계는 완료로 표시하지 않습니다.</p>
    </section>
    {frozen && feg && <section className="panel ace-card"><h3>FEG Decision Boundary</h3><FegBoundary frozen={frozen} feg={feg} rows={result.evidence} />
      <p className="mock-note">임계값은 서버의 동결 설정({frozen.version}, sha {frozen.config_sha256})에서 받은 값입니다. 경계 규칙: {frozen.boundary_rule}. FEG 점수는 정답 확률이나 신뢰도 백분율이 아닙니다. 이 화면에서 임계값이나 가중치를 바꿀 수 없습니다.</p></section>}
    <div className="ace-compare">
      {selector && <section className="panel ace-card"><h3>P3 Verification Selector</h3>
        <dl className="ace-dl">
          <div><dt>FEG 초기 판정</dt><dd><Badge code={selector.feg_decision} map={DECISION} /></dd></div>
          <div><dt><Term tip="FEG SUFFICIENT가 관련 문서를 채택하지 못할 위험(동결 로지스틱 모델)">위험 점수 S-risk</Term></dt><dd>{fmt(selector.s_risk)} / 호출 임계값 {fmt(selector.t_call)}</dd></div>
          <div><dt>검증 대상 선정</dt><dd>{yesNo(selector.selected, "선정", "미선정")}</dd></div>
          <div><dt>실제 SEV 호출</dt><dd>{yesNo(selector.sev_called, "호출", "미호출")}</dd></div>
          <div><dt>사유</dt><dd>{P3_REASONS[selector.reason] ?? selector.reason}{selector.selected && !selector.sev_called ? " · 호출 대상이지만 서버 또는 실행 조건으로 검증하지 못함" : ""}</dd></div>
        </dl>
        <RiskBar value={selector.s_risk} threshold={selector.t_call} />
        <p className="mock-note">P3@0.2는 Dev에서 선정한 정책 설정이며, 모든 요청 집합에서 호출률이 20%가 된다는 뜻이 아닙니다 (Test 실측 8.4%).</p>
      </section>}
      {sev && <section className="panel ace-card"><h3>SEV Inspector</h3>
        {!sev.called ? <dl className="ace-dl"><div><dt>상태</dt><dd>{sev.required ? "호출 대상이었으나 실행되지 않음" : "미호출"}</dd></div>
          <div><dt>사유</dt><dd>{sev.required ? (ERROR_KINDS[sev.error_kind] ?? sev.error) : (P3_REASONS[sev.call_reason] ?? sev.call_reason)}</dd></div>
          {sev.required && <div><dt>처리</dt><dd>UNCERTAIN(보류)으로 처리, 정상 SUFFICIENT 아님</dd></div>}</dl>
          : <SevDetail sev={sev} result={result} />}
      </section>}
    </div>
    <div className="ace-compare">
      {fusion && <section className="panel ace-card"><h3>Decision Fusion</h3><dl className="ace-dl">
        <div><dt>FEG → SEV → 최종</dt><dd><Badge code={fusion.feg_decision} map={DECISION} /> → {fusion.sev_decision === "SKIP" ? "SKIP" : <Badge code={fusion.sev_decision} map={DECISION} />} → <Badge code={fusion.final} map={DECISION} /></dd></div>
        <div><dt>판정 변경</dt><dd>{fusion.changed ? `변경 (${fusion.direction === "UP" ? "상향" : "하향"})` : "변경 없음"}</dd></div>
        <div><dt>후보 → FEG 채택 → 최종</dt><dd>{fusion.initial_candidates} → {fusion.feg_accepted_count} → {fusion.final_count}건</dd></div>
        <div><dt>최종 근거</dt><dd><Ids ids={fusion.final_evidence_ids} result={result} /></dd></div>
        {fusion.notes.length > 0 && <div><dt>비고</dt><dd><code>{fusion.notes.join(", ")}</code></dd></div>}
      </dl><p className="mock-note">근거 수 감소를 품질 향상으로 판단하지 않습니다. 토큰 절감률은 실측 데이터가 없어 표시하지 않습니다.</p></section>}
      {cdc && <section className="panel ace-card"><h3>CDC (근거 선택·중복 제거)</h3><dl className="ace-dl">
        <div><dt>입력 (FEG 채택)</dt><dd><Ids ids={cdc.input_ids} result={result} /></dd></div>
        <div><dt>선택</dt><dd><Ids ids={cdc.selected_ids} result={result} /></dd></div>
        <div><dt>제거</dt><dd>{cdc.removed.length ? cdc.removed.map((r) => <span key={r.chunk_id}><Ids ids={[r.chunk_id]} result={result} /> ({r.reason}) </span>) : "없음"}</dd></div>
        <div><dt>취소</dt><dd>{yesNo(cdc.cancelled)}</dd></div>
      </dl></section>}
    </div>
    <div className="ace-compare">
      <section className="panel ace-card"><h3>QRE-Lite</h3>{!qre ? <p className="mock-note">실행되지 않았습니다.</p> : <dl className="ace-dl">
        <div><dt>질의 정규화</dt><dd>{qre.normalized_changed ? "정규화로 표기 변경됨" : "변경 없음"}</dd></div>
        <div><dt>수치 조건</dt><dd>{constraintText(qre.numeric)}</dd></div>
        <div><dt>날짜·기간 조건</dt><dd>{constraintText(qre.date_or_duration)}</dd></div>
        <div><dt>비교 연산</dt><dd>{constraintText(qre.comparison)}</dd></div>
        <div><dt>부정 표현</dt><dd>{qre.negation ? "감지" : "없음"}</dd></div>
      </dl>}<p className="mock-note">QRE-Lite는 명시적 표현만 추출하며 의미적 entity나 intent는 추출하지 않습니다.</p></section>
      <section className="panel ace-card"><h3>ECM 특징</h3>{!ecm ? <p className="mock-note">계산되지 않았습니다.</p> : <EcmTable ecm={ecm} />}</section>
    </div>
  </>;
}

const constraintText = (items) => (items?.length ? items.map((c) => [c.operator, c.value, c.unit].filter(Boolean).join(" ") || c.type).join(", ") : "없음");

function EcmTable({ ecm }) {
  const [idx, setIdx] = useState(0);
  const row = ecm.rows[idx];
  if (!row) return null;
  return <>
    <div className="chip-row">{ecm.rows.map((r, i) => <button type="button" key={r.chunk_id} className={`chip ${i === idx ? "selected" : ""}`} onClick={() => setIdx(i)}>{i + 1}</button>)}</div>
    <div className="ace-table-wrap"><table className="ace-table compact"><thead><tr><th>특징</th><th>용도</th><th>상태</th><th>값</th></tr></thead>
      <tbody>{row.features.map((f) => <tr key={f.name} className={f.role === "OBSERVATION" ? "muted" : ""}><td><code>{f.name}</code></td><td>{ROLE_LABELS[f.role] ?? f.role}</td><td>{f.status}</td><td>{f.value === null || f.value === undefined ? "N/A" : typeof f.value === "number" ? fmt(f.value, 4) : String(f.value)}</td></tr>)}</tbody></table></div>
    <p className="mock-note">FEG는 MV와 SV1만 사용합니다. Constraint-Lite·Answerability-Lite 특징은 일부가 P3 위험 입력이며 나머지는 관측용입니다.</p>
  </>;
}

function FegBoundary({ frozen, feg, rows }) {
  const scores = rows.filter((r) => typeof r.feg_score === "number");
  const top = feg.top_score;
  const max = Math.min(1, Math.max(frozen.t_high * 2, ...(scores.map((r) => r.feg_score * 1.15)), 0.3));
  const at = (v) => `${Math.min(100, (v / max) * 100)}%`;
  return <div className="ace-boundary">
    <div className="ace-zone-track">
      <div className="ace-zone insufficient" style={{ width: at(frozen.t_low) }}><span>INSUFFICIENT</span></div>
      <div className="ace-zone uncertain" style={{ width: `calc(${at(frozen.t_high)} - ${at(frozen.t_low)})` }}><span>UNCERTAIN</span></div>
      <div className="ace-zone sufficient"><span>SUFFICIENT</span></div>
      {scores.map((r) => <i key={r.chunk_id} className={`ace-marker ${r.feg_score === top ? "top" : ""}`} style={{ left: at(r.feg_score) }} title={`${r.document_id} ${fmt(r.feg_score)}`} />)}
    </div>
    <div className="ace-boundary-axis"><span>0</span><span style={{ left: at(frozen.t_low) }}>t_low {fmt(frozen.t_low)}</span><span style={{ left: at(frozen.t_high) }}>t_high {fmt(frozen.t_high)}</span><span>{max.toFixed(2)}</span></div>
    <p className="ace-boundary-note">최고 점수 {fmt(top)} → <Badge code={feg.decision} map={DECISION} /> · 표시: 근거별 FEG 점수 (굵은 표시가 최고 점수)</p>
  </div>;
}

function RiskBar({ value, threshold }) {
  if (typeof value !== "number") return null;
  return <div className="ace-risk"><div className="ace-bar-track"><i className="ace-bar risk" style={{ width: `${value * 100}%` }} /><b style={{ left: `${threshold * 100}%` }} title="t_call" /></div>
    <small>0 · S-risk {fmt(value)} · 호출 임계값 {fmt(threshold)} · 1</small></div>;
}

function SevDetail({ sev, result }) {
  return <>
    <dl className="ace-dl">
      <div><dt>모델 · 프롬프트</dt><dd><code>{sev.model}</code> · <code>{sev.prompt_version}</code></dd></div>
      <div><dt>검증 상태</dt><dd><span className={`inquiry-status ${sev.status === "OK" ? "answered" : "escalated"}`}>{sev.status}</span>{sev.error ? ` · ${ERROR_KINDS[sev.error_kind] ?? sev.error}` : ""}</dd></div>
      <div><dt>검증 판정</dt><dd><Badge code={sev.decision} map={DECISION} /> {sev.answer_mode ? <small>({sev.answer_mode})</small> : null}</dd></div>
      <div><dt>reason codes</dt><dd>{sev.reason_codes?.length ? sev.reason_codes.join(", ") : "-"}</dd></div>
      <div><dt>검증된 근거 ID</dt><dd><Ids ids={sev.supported_ids} result={result} /></dd></div>
      <div><dt>원문 인용 검증</dt><dd>{sev.quotes?.length ? sev.quotes.map((q, i) => <span key={i}><Ids ids={[q.evidence_id]} result={result} /> {q.verified ? "일치" : "불일치"} </span>) : "-"}</dd></div>
      <div><dt>적용 조건</dt><dd>{sev.applicable_conditions?.length ? sev.applicable_conditions.join(" / ") : "없음"}</dd></div>
      <div><dt>누락 정보</dt><dd>{sev.missing_information?.length ? sev.missing_information.join(" / ") : "없음"}</dd></div>
      <div><dt>처리 시간 · 시도</dt><dd>{ms(sev.latency_ms)} · {sev.attempts}회</dd></div>
    </dl>
    <p className="mock-note ace-warn">SEV SUFFICIENT는 모델의 검증 판정이며 정답을 보장하지 않습니다. Phase 6에서 관련 없는 근거를 SUFFICIENT로 인정한 의미적 오판정이 확인되었습니다. 적용 조건·누락 정보는 모델 출력(정책 아님)입니다.</p>
  </>;
}

// ------------------------------------------------------------------ 연구 결과
function ResearchTab() {
  const metrics = [["adoption", "Adoption", "≥", GOALS.adoption], ["frr", "FRR", "≤", GOALS.frr], ["far", "FAR", "≤", GOALS.far], ["sevCallRate", "SEV 호출률", "≤", GOALS.sevCallRate]];
  const met = (k, v) => (k === "adoption" ? v >= GOALS.adoption : v <= GOALS[k]);
  const final = TEST_RESULTS.find((r) => r.key === "final");
  return <>
    <section className="panel ace-card ace-alert info"><strong>연구 평가 집계입니다 (실시간 분석과 무관)</strong><p>출처: {RESEARCH_SOURCE}. 실시간 질문 분석 결과는 이 집계에 포함되지 않습니다.</p></section>
    <section className="panel ace-card"><h3>연구 목표 달성 현황 (Test 95, 최종 ACE-Gate)</h3>
      <section className="stat-grid ace-goals">{metrics.map(([k, label, op, goal]) => <div className="panel stat-card" key={k}><span>{label} (목표 {op} {pct(goal)})</span><strong>{pct(final[k])}</strong>
        <span className={`inquiry-status ${met(k, final[k]) ? "answered" : "escalated"}`}>{met(k, final[k]) ? "달성" : "미달"}</span></div>)}</section>
    </section>
    <ResultTable title="Test 95 결과" rows={TEST_RESULTS} metrics={metrics} />
    <ResultTable title="Dev Group CV 결과" rows={DEV_RESULTS} metrics={metrics} />
    <section className="panel ace-card"><h3>지표별 비교 (Test 95)</h3><ResearchBars rows={TEST_RESULTS} metrics={metrics} /></section>
    <section className="panel ace-card"><h3>핵심 연구 성과와 통계적 유의성</h3>
      <ul className="ace-findings">
        <li>정상 근거 채택률: A2 61.0% → 최종 83.1% (+22.0%p, 유의)</li>
        <li>정상 근거 오거부: A2 34.5% → 10.9% (−23.6%p, 유의)</li>
        <li>근거 부족 질문 오채택: A2 16.7% → 2.8% (6/36 → 1/36, 관측되었으나 유의성 미확보)</li>
        <li>LLM 호출: Full SEV 100% → 8.4% (91.6% 절감), Full SEV 대비 Adoption +35.6%p</li>
        <li>위험 기반 선택 검증: Dev에서 같은 호출 건수 무작위 대비 FAR −6.1%p (유의), Test에서는 개선 방향만 확인</li>
      </ul>
      <div className="ace-table-wrap"><table className="ace-table compact"><thead><tr><th>평가</th><th>비교</th><th>지표</th><th>Δ</th><th>95% CI</th><th>유의</th></tr></thead>
        <tbody>{SIGNIFICANCE.map((s, i) => <tr key={i}><td>{s.scope}</td><td>{s.comparison}</td><td>{s.metric}</td><td>{s.delta}</td><td>{s.ci}</td><td>{s.significant ? "유의" : "유의하지 않음"}</td></tr>)}</tbody></table></div>
      <p className="mock-note">질문 그룹 단위 paired bootstrap (B = 2000). CI가 0을 포함하거나 0에 닿으면 유의하다고 주장하지 않습니다.</p>
    </section>
    <section className="panel ace-card"><h3>연구 한계</h3><ul className="ace-findings">{LIMITATIONS.map((l) => <li key={l}>{l}</li>)}</ul></section>
  </>;
}

function ResultTable({ title, rows, metrics }) {
  return <section className="panel ace-card"><h3>{title}</h3><div className="ace-table-wrap"><table className="ace-table">
    <thead><tr><th>구성</th>{metrics.map(([k, l]) => <th key={k}>{l}</th>)}{rows[0].counts !== undefined && <th>건수 (채택·오거부·오채택)</th>}</tr></thead>
    <tbody>{rows.map((r) => <tr key={r.key} className={r.highlight ? "adopted" : ""}><td>{r.label}</td>{metrics.map(([k]) => <td key={k}>{r[k].toFixed(3)}</td>)}{r.counts !== undefined && <td>{r.counts}</td>}</tr>)}</tbody>
  </table></div></section>;
}

function ResearchBars({ rows, metrics }) {
  return <div className="ace-research-bars">{metrics.map(([k, label, op, goal]) => <div key={k} className="ace-research-metric"><strong>{label} <small>(목표 {op} {pct(goal)}, {k === "adoption" ? "높을수록 좋음" : "낮을수록 좋음"})</small></strong>
    {rows.map((r) => <div className="ace-bar-line" key={r.key}><span>{r.label}</span><div className="ace-bar-track"><i className={`ace-bar ${r.highlight ? "mv" : "dense"}`} style={{ width: `${r[k] * 100}%` }} /><b style={{ left: `${goal * 100}%` }} title="목표" /></div><em>{pct(r[k])}</em></div>)}
  </div>)}</div>;
}

// ------------------------------------------------------------------ 페이지
export default function AceGateInspector() {
  const [tab, setTab] = useState("live");
  const [form, setForm] = useState({ question: "", requestType: "CUSTOMER_CHAT" });
  const [adminToken, setAdminToken] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const seq = useRef(0);

  const submit = async (event) => {
    event.preventDefault();
    if (loading) return;
    const question = form.question.trim();
    if (!question || question.length > MAX_CHARS) return;
    const id = ++seq.current;
    setLoading(true); setError(null); setResult(null);
    try {
      const data = await analyzeAceGate({ question, requestType: form.requestType }, adminToken.trim());
      if (id === seq.current) setResult(data);
    } catch (caught) {
      if (id === seq.current) setError(describeError(caught));
    } finally {
      if (id === seq.current) setLoading(false);
    }
  };
  const reset = () => { seq.current += 1; setForm({ question: "", requestType: "CUSTOMER_CHAT" }); setResult(null); setError(null); setLoading(false); };
  const needsResult = tab === "evidence" || tab === "detail";

  return <main className="workspace ace-page">
    <div className="customer-page-heading"><div><p className="eyebrow">ADMIN · DECISION INSPECTOR</p><h1>ACE-Gate 분석</h1><p>AI의 공식 근거 검색, 근거 충분성 판정 및 선택적 의미 검증 과정을 분석합니다.</p></div>
      <span className="demo-badge inline">ACE-Gate Lite + sev-v2 + P3@0.2 + E0</span></div>
    <div className="chip-row ace-tabs" role="tablist">{TABS.map(([key, label]) => <button key={key} type="button" role="tab" aria-selected={tab === key} className={`chip ${tab === key ? "selected" : ""}`} onClick={() => setTab(key)}>{label}</button>)}</div>
    {tab === "live" && <LiveTab form={form} setForm={setForm} onSubmit={submit} onReset={reset} loading={loading} error={error} result={result} adminToken={adminToken} setAdminToken={setAdminToken} />}
    {needsResult && (loading ? <section className="panel ace-card"><p className="mock-note">분석이 진행 중입니다. 완료되면 같은 결과가 표시됩니다.</p></section>
      : !result ? <section className="panel empty-state"><span>i</span><h2>분석 결과가 없습니다</h2><p>실시간 분석 탭에서 질문을 먼저 분석해 주세요.</p><button type="button" className="primary" onClick={() => setTab("live")}>실시간 분석으로 이동</button></section>
        : tab === "evidence" ? <EvidenceTab result={result} /> : <DetailTab result={result} />)}
    {tab === "research" && <ResearchTab />}
  </main>;
}

function describeError(error) {
  const messages = {
    ADMIN_UNAUTHORIZED: "관리자 토큰을 입력해 주세요.", ADMIN_FORBIDDEN: "관리자 권한이 없습니다. 토큰을 확인해 주세요.",
    ACE_GATE_INSPECTOR_DISABLED: "서버에서 ACE-Gate 분석 기능이 비활성화되어 있습니다 (ACE_GATE_INSPECTOR_ENABLED).",
    ACE_GATE_ANALYSIS_BUSY: "다른 분석이 진행 중입니다. 잠시 후 다시 시도해 주세요.",
    INVALID_INPUT: "질문 형식이 올바르지 않습니다.", MISSING_PARAMETER: "질문을 입력해 주세요.",
  };
  return { message: messages[error.code] ?? error.message, code: error.code };
}
