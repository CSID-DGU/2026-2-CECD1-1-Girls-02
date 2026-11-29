"""Build and validate retrieval/agent/LLM GT candidates from the FAQ export.

The GT records produced here are *candidates*: every generated record is
``review_status="pending"`` and must be reviewed by a person before it is used
as an answer key. Facts are copied verbatim from FAQ answers and forbidden
claims are only derived from those facts, so no policy, number, or condition is
invented by this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import html
import json
from pathlib import Path
import random
import re
import unicodedata
from typing import Any, Callable, Iterable, Mapping, Sequence

from rag.app.ingestion import mask_pii

QUERY_TYPES = frozenset({"faq", "complaint", "order_specific", "safety", "no_answer"})
AUGMENTATION_TYPES = frozenset({
    "original", "natural", "colloquial", "indirect", "typo_spacing",
    "keyword_omission", "situational", "none",
})
EXPECTED_ACTIONS = frozenset({"answer", "handoff", "review_required"})
REVIEW_STATUSES = frozenset({"pending", "reviewed", "rejected"})
GENERATION_METHODS = frozenset({"rule", "curated", "llm"})
# Why a case has no relevant document. An empty ID list without one of these
# reasons would be indistinguishable from "not investigated yet".
NO_ANSWER_REASONS = frozenset({
    "not_covered_by_faq",       # FAQ에 해당 주제가 없음
    "individual_order_lookup",  # 개별 주문·결제 조회가 필요함
    "incident_investigation",   # 개별 품질·안전 사건의 사실 확인이 필요함
    "unannounced_information",  # 미공지·미래 정보
    "inactive_faq_only",        # 관련 FAQ가 비활성(공식 컬렉션 미적재)뿐임
})
NON_FAQ_TYPES = frozenset({"complaint", "order_specific", "safety"})
# Why a case is held out of evaluation although it has (or may have) an answer.
# This is "answer key not confirmed", distinct from NO_ANSWER_REASONS.
HOLD_REASONS = frozenset({
    "policy_conflict",              # FAQ와 공식 정책 문서가 서로 다른 내용을 안내함
    "policy_detail_mismatch",       # 같은 주제를 다루지만 세부 기준(시점·수치)이 다름
    "policy_relevance_unverified",  # 정책 문서도 정답일 수 있으나 정답 집합 확정 전
})
FIELD_ORDER = (
    "id", "query", "query_type", "augmentation_type", "source_document_ids",
    "relevant_document_ids", "expected_action", "required_facts", "forbidden_claims",
    "review_status", "generation_method", "no_answer_reason", "handoff_reason", "hold_reason", "notes",
)
_REQUIRED_FIELDS = (
    "id", "query", "query_type", "augmentation_type", "source_document_ids",
    "relevant_document_ids", "expected_action", "required_facts", "forbidden_claims",
    "review_status",
)
_FAQ_PREFIX = "faq:"


class GTSourceError(ValueError):
    """The FAQ export does not have the structure this module reads."""


@dataclass(frozen=True, slots=True)
class FaqDocument:
    document_id: str
    faq_id: str
    title: str
    answer: str
    category: str
    category_order: int
    active: bool


def clean_text(value: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", value))
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def query_key(value: str) -> str:
    """Case, spacing and punctuation free key for grounding and near-duplicate checks."""
    text = unicodedata.normalize("NFKC", value).lower()
    return "".join(ch for ch in text if ch.isalnum())


def surface_key(value: str) -> str:
    """Duplicate key that keeps spacing, so a spacing-error variant is not a duplicate."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).lower()).strip()
    return text.rstrip("?!.~ ")


def numbers_in(value: str) -> set[str]:
    return {token.replace(",", "") for token in re.findall(r"\d[\d,]*", value)}


def load_faq_source(path: Path) -> list[FaqDocument]:
    """Parse the FAQ export (`{"items": [{id, title, content, active, categoryName}]}`)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_faq_source(payload)


def parse_faq_source(payload: Any) -> list[FaqDocument]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        raise GTSourceError("FAQ source must be an object with an 'items' list")
    documents: list[FaqDocument] = []
    seen: set[str] = set()
    for index, item in enumerate(payload["items"]):
        if not isinstance(item, Mapping):
            raise GTSourceError(f"items[{index}] is not an object")
        missing = [key for key in ("id", "title", "content", "active", "categoryName") if key not in item]
        if missing:
            raise GTSourceError(f"items[{index}] missing fields: {missing}")
        if not isinstance(item["active"], bool):
            raise GTSourceError(f"items[{index}].active must be a boolean")
        faq_id = str(item["id"]).strip()
        document_id = f"{_FAQ_PREFIX}{faq_id}"
        if not faq_id or document_id in seen:
            raise GTSourceError(f"items[{index}] has an empty or duplicate id")
        seen.add(document_id)
        documents.append(FaqDocument(
            document_id=document_id,
            faq_id=faq_id,
            title=clean_text(str(item["title"])),
            answer=clean_text(str(item["content"])),
            category=str(item["categoryName"]).strip(),
            category_order=int(item.get("categorySortOrder") or 0),
            active=item["active"],
        ))
    return documents


# --- rule-based augmentation -------------------------------------------------

# Only the sentence ending is rewritten, so the question's content words and
# conditions stay identical to the FAQ title. Titles without a matching ending
# are not augmented instead of being forced into an unnatural sentence.
_COLLOQUIAL_ENDINGS: tuple[tuple[str, str], ...] = (
    ("어떻게 해야 하나요?", "어떻게 해야 돼요?"),
    ("어떻게 해야하나요?", "어떻게 해야 돼요?"),
    ("어떻게 되나요?", "어떻게 돼요?"),
    ("어떻게 하나요?", "어떻게 해요?"),
    ("무엇인가요?", "뭐예요?"),
    ("가능 한가요?", "가능해요?"),
    ("가능한가요?", "가능해요?"),
    ("안되나요?", "안 돼요?"),
    ("있나요?", "있어요?"),
    ("없나요?", "없어요?"),
    ("되나요?", "돼요?"),
    ("주나요?", "줘요?"),
)


def colloquial_variant(title: str) -> str | None:
    text = clean_text(title)
    for ending, replacement in _COLLOQUIAL_ENDINGS:
        if text.endswith(ending):
            return text[: -len(ending)] + replacement
    return None


def typo_spacing_variant(title: str) -> str | None:
    """Spacing omission and dropped question mark, a common real input error."""
    text = clean_text(title)
    variant = re.sub(r"\s+", "", text).rstrip("?.!")
    return variant if variant and variant != text else None


def preserves_question_content(original: str, variant: str) -> bool:
    """A rule variant may only change the ending, spacing and punctuation."""
    source_key, variant_key = query_key(original), query_key(variant)
    if source_key == variant_key:
        return True
    for ending, replacement in _COLLOQUIAL_ENDINGS:
        if clean_text(original).endswith(ending):
            stem = query_key(clean_text(original)[: -len(ending)])
            return variant_key.startswith(stem) and variant_key[len(stem):] == query_key(replacement)
    return False


# --- facts and forbidden claims ---------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|■|※|\s-\s|\s\*\s|\(\s|\s\)")
_DROP_SENTENCE = re.compile(r"https?://|\*{2,}|양해|감사|사랑해|관심과 이용")
_RESTRICTION_SIGNAL = re.compile(r"불가|제외|미포함|없|않|에만|한하여")
_FACT_SIGNAL = re.compile(r"가능|포함|이상|이내|이하|미만|까지|유지|소요|발급")
# Facts whose truth depends on a hedge ("불가할 수 있습니다", "다를 수 있습니다"),
# a store-dependent condition, or an exception ("단, …") are never flipped: the
# flipped sentence would not be a clearly false claim.
_HEDGED = re.compile(
    r"수\s*(?:있|도)|매장(?:마다|에\s*따라|별)|상이|다를|다르|단\s*,|단\s|일부|경우에\s*따라"
)
_POLARITY = re.compile(r"불가능|불가|가능|미포함|없|않")
_FLIPS: tuple[tuple[str, str], ...] = (
    ("불가능", "가능"),
    ("불가", "가능"),
    ("미포함", "포함"),
    ("수 없습니다", "수 있습니다"),
    ("되지 않습니다", "됩니다"),
)


def split_sentences(answer: str) -> list[str]:
    parts = (part.strip(" ()[]*,.-") for part in _SENTENCE_SPLIT.split(clean_text(answer)))
    return [part for part in parts if part]


def extract_required_facts(answer: str, *, max_facts: int = 3) -> list[str]:
    """Verbatim answer sentences carrying numbers or conditions, in source order."""
    candidates = [
        sentence for sentence in split_sentences(answer)
        if 6 <= len(sentence) <= 120 and not _DROP_SENTENCE.search(sentence) and not mask_pii(sentence)[1]
    ]
    scored = [
        (2 * bool(numbers_in(s)) + 2 * bool(_RESTRICTION_SIGNAL.search(s)) + bool(_FACT_SIGNAL.search(s)), i, s)
        for i, s in enumerate(candidates)
    ]
    selected = sorted((item for item in scored if item[0] > 0), key=lambda item: (-item[0], item[1]))[:max_facts]
    if not selected and candidates:
        return [candidates[0]]
    return [sentence for _, _, sentence in sorted(selected, key=lambda item: item[1])]


def derive_forbidden_claims(facts: Sequence[str], grounding_answers: Sequence[str], *, max_claims: int = 2) -> list[str]:
    """Polarity-flip unconditional, single-polarity facts.

    A flip is kept only if no grounding answer states it. Conditional, hedged or
    compound facts yield no claim, so the result may be empty; every claim is a
    pending candidate, not a confirmed answer key.
    """
    grounding = [query_key(answer) for answer in grounding_answers]
    claims: list[str] = []
    for fact in facts:
        if _HEDGED.search(fact) or len(_POLARITY.findall(fact)) != 1:
            continue
        for source, target in _FLIPS:
            if source in fact:
                claim = fact.replace(source, target, 1)
                key = query_key(claim)
                if claim != fact and key and not any(key in text for text in grounding) and claim not in claims:
                    claims.append(claim)
                break
        if len(claims) >= max_claims:
            break
    return claims


# --- case construction --------------------------------------------------------

def case_id(query_type: str, query: str) -> str:
    """Stable ID so a reviewed case keeps its identity across regenerations."""
    return "gt-" + sha256(f"{query_type}|{surface_key(query)}".encode("utf-8")).hexdigest()[:10]


def make_case(**values: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "query": clean_text(str(values["query"])),
        "query_type": values["query_type"],
        "augmentation_type": values["augmentation_type"],
        "source_document_ids": list(values.get("source_document_ids", [])),
        "relevant_document_ids": list(values.get("relevant_document_ids", [])),
        "expected_action": values["expected_action"],
        "required_facts": list(values.get("required_facts", [])),
        "forbidden_claims": list(values.get("forbidden_claims", [])),
        "review_status": "pending",
        "generation_method": values["generation_method"],
        "no_answer_reason": values.get("no_answer_reason"),
        "handoff_reason": values.get("handoff_reason"),
        "hold_reason": values.get("hold_reason"),
        "notes": list(values.get("notes", [])),
    }
    record["id"] = case_id(record["query_type"], record["query"])
    return {key: record[key] for key in FIELD_ORDER}


def load_policy_overlap(path: Path) -> dict[str, dict[str, Any]]:
    """`{"faq:<id>": {"action": "hold"|"add_relevant", "reason"?, "policy_document_ids": [...], "note"}}`.

    Written by a person after reading the real policy text in the official
    collection; this module never infers policy relevance or document IDs.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise GTSourceError("policy overlap file must be an object keyed by FAQ document ID")
    entries: dict[str, dict[str, Any]] = {}
    for doc_id, entry in payload.items():
        if not isinstance(entry, Mapping) or entry.get("action") not in {"hold", "add_relevant"}:
            raise GTSourceError(f"{doc_id}: action must be 'hold' or 'add_relevant'")
        if entry["action"] == "hold" and entry.get("reason") not in HOLD_REASONS:
            raise GTSourceError(f"{doc_id}: hold requires a reason in {sorted(HOLD_REASONS)}")
        policy_ids = entry.get("policy_document_ids", [])
        if not isinstance(policy_ids, list) or not policy_ids or not all(isinstance(v, str) for v in policy_ids):
            raise GTSourceError(f"{doc_id}: policy_document_ids must be a non-empty string list")
        entries[str(doc_id)] = dict(entry)
    return entries


def apply_policy_overlap(cases: Iterable[dict[str, Any]], overlap: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Apply reviewed FAQ↔policy decisions to cases generated from those FAQs.

    Matching is by ``source_document_ids`` (the FAQ whose answer supplied the
    facts). ``hold`` keeps the case pending with a hold reason; ``add_relevant``
    adds verified policy IDs to the relevant set. A case with its own hold
    reason is left untouched.
    """
    result = []
    for case in cases:
        case = dict(case)
        for doc_id in case["source_document_ids"]:
            entry = overlap.get(doc_id)
            if not entry or case["expected_action"] != "answer":
                continue
            ids = ", ".join(entry["policy_document_ids"])
            if entry["action"] == "hold":
                if not case.get("hold_reason"):
                    case["hold_reason"] = entry["reason"]
                note = f"평가 보류({entry['reason']}): {doc_id} ↔ {ids}. {entry.get('note', '')}".strip()
            else:
                case["relevant_document_ids"] = list(dict.fromkeys([*case["relevant_document_ids"], *entry["policy_document_ids"]]))
                note = f"정책 문서 정답 추가: {ids} (실제 본문 대조 후 일치 확인). {entry.get('note', '')}".strip()
            if note not in case["notes"]:
                case["notes"] = [*case["notes"], note]
        result.append(case)
    return result


def evaluation_ready(case: Mapping[str, Any]) -> bool:
    """Only reviewed cases without an open hold may be used as an answer key."""
    return case.get("review_status") == "reviewed" and not case.get("hold_reason")


def duplicate_title_groups(documents: Iterable[FaqDocument]) -> dict[str, list[str]]:
    """Active FAQs sharing a title are all valid answers to that title."""
    groups: dict[str, list[str]] = defaultdict(list)
    for doc in documents:
        if doc.active:
            groups[query_key(doc.title)].append(doc.document_id)
    return {doc_id: ids for ids in groups.values() for doc_id in ids}


def sample_documents(documents: Sequence[FaqDocument], size: int, seed: int) -> list[FaqDocument]:
    """Deterministic, category-stratified (round-robin) sample of active FAQs."""
    by_category: dict[str, list[FaqDocument]] = defaultdict(list)
    for doc in documents:
        if doc.active:
            by_category[doc.category].append(doc)
    rng = random.Random(seed)
    ordered = sorted(by_category, key=lambda name: (by_category[name][0].category_order, name))
    queues = []
    for name in ordered:
        group = sorted(by_category[name], key=lambda doc: doc.document_id)
        rng.shuffle(group)
        queues.append(group)
    sample: list[FaqDocument] = []
    while len(sample) < size and any(queues):
        for queue in queues:
            if queue and len(sample) < size:
                sample.append(queue.pop(0))
    return sample


def answer_case_from_document(doc: FaqDocument, query: str, augmentation_type: str, generation_method: str,
                              relevant_ids: Sequence[str], answers_by_id: Mapping[str, str],
                              notes: Sequence[str] = ()) -> dict[str, Any]:
    facts = extract_required_facts(doc.answer)
    grounding = [answers_by_id[doc_id] for doc_id in relevant_ids if doc_id in answers_by_id]
    return make_case(
        query=query, query_type="faq", augmentation_type=augmentation_type,
        source_document_ids=[doc.document_id], relevant_document_ids=list(relevant_ids),
        expected_action="answer", required_facts=facts,
        forbidden_claims=derive_forbidden_claims(facts, grounding),
        generation_method=generation_method, notes=list(notes),
    )


def build_rule_cases(documents: Sequence[FaqDocument], *, sample_size: int, seed: int) -> list[dict[str, Any]]:
    """Original title plus one meaning-preserving rule variant per sampled FAQ."""
    groups = duplicate_title_groups(documents)
    answers = {doc.document_id: doc.answer for doc in documents if doc.active}
    cases: list[dict[str, Any]] = []
    for index, doc in enumerate(sample_documents(documents, sample_size, seed)):
        relevant = groups.get(doc.document_id, [doc.document_id])
        notes = ["동일 제목의 활성 FAQ를 모두 정답으로 지정함"] if len(relevant) > 1 else []
        cases.append(answer_case_from_document(doc, doc.title, "original", "rule", relevant, answers, notes))
        builders = (colloquial_variant, typo_spacing_variant) if index % 2 == 0 else (typo_spacing_variant, colloquial_variant)
        for builder in builders:
            variant = builder(doc.title)
            if variant and preserves_question_content(doc.title, variant):
                kind = "colloquial" if builder is colloquial_variant else "typo_spacing"
                cases.append(answer_case_from_document(doc, variant, kind, "rule", relevant, answers, notes))
                break
    return cases


def build_curated_cases(rows: Iterable[Mapping[str, Any]], documents: Sequence[FaqDocument]) -> list[dict[str, Any]]:
    """Hand-authored candidates; facts are filled from FAQ answers when omitted."""
    answers = {doc.document_id: doc.answer for doc in documents if doc.active}
    cases = []
    for row in rows:
        values = dict(row)
        values["generation_method"] = "curated"
        relevant = [str(item) for item in values.get("relevant_document_ids", [])]
        sources = [str(item) for item in values.get("source_document_ids", [])]
        if values.get("expected_action") == "answer":
            if "required_facts" not in values:
                values["required_facts"] = [
                    fact for doc_id in sources if doc_id in answers for fact in extract_required_facts(answers[doc_id])
                ]
            if "forbidden_claims" not in values:
                values["forbidden_claims"] = derive_forbidden_claims(
                    values["required_facts"], [answers[doc_id] for doc_id in relevant if doc_id in answers]
                )
        cases.append(make_case(**values))
    return cases


def dedupe_cases(cases: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop only surface duplicates; spacing/typo variants are kept on purpose."""
    kept, dropped, seen = [], [], set()
    for case in cases:
        key = surface_key(case["query"])
        if key in seen:
            dropped.append(case)
            continue
        seen.add(key)
        kept.append(case)
    return kept, dropped


# --- optional local LLM paraphrasing -----------------------------------------

LLM_AUGMENTATION_TYPES = ("natural", "colloquial", "indirect", "keyword_omission", "situational")


def llm_prompt(doc: FaqDocument, count: int) -> str:
    return (
        "다음 FAQ와 같은 의미의 한국어 고객 질문을 만들어라. 규칙:\n"
        "- FAQ 답변으로 그대로 답할 수 있는 질문만 만든다.\n"
        "- FAQ에 없는 숫자, 금액, 기간, 조건, 메뉴, 매장 이름을 넣지 않는다.\n"
        "- 개인정보, 주문번호, 전화번호, URL을 넣지 않는다.\n"
        f"- 정확히 {count}개, type은 {', '.join(LLM_AUGMENTATION_TYPES)} 중 하나.\n"
        '- JSON만 출력: {"queries": [{"type": "...", "query": "..."}]}\n\n'
        f"FAQ 질문: {doc.title}\nFAQ 답변: {doc.answer}\n"
    )


def accept_llm_query(query: str, doc: FaqDocument) -> str | None:
    """Return a rejection reason, or None when the paraphrase may be kept as pending."""
    text = clean_text(query)
    if not 4 <= len(text) <= 80 or not re.search(r"[가-힣]", text):
        return "length_or_language"
    if mask_pii(text)[1] or re.search(r"https?://|www\.", text):
        return "personal_or_url"
    if not numbers_in(text) <= numbers_in(f"{doc.title} {doc.answer}"):
        return "number_not_in_source"
    if query_key(text) == query_key(doc.title):
        return "same_as_original"
    return None


def build_llm_cases(documents: Sequence[FaqDocument], generate: Callable[[str], str], *, sample_size: int,
                    seed: int, per_faq: int) -> tuple[list[dict[str, Any]], Counter[str]]:
    """`generate(prompt) -> raw JSON text`; rejected outputs are counted, not kept."""
    groups = duplicate_title_groups(documents)
    answers = {doc.document_id: doc.answer for doc in documents if doc.active}
    cases: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for doc in sample_documents(documents, sample_size, seed):
        try:
            items = json.loads(generate(llm_prompt(doc, per_faq))).get("queries", [])
        except (ValueError, AttributeError):
            rejected["invalid_json"] += 1
            continue
        for item in items[:per_faq] if isinstance(items, list) else []:
            kind = item.get("type") if isinstance(item, Mapping) else None
            query = item.get("query") if isinstance(item, Mapping) else None
            if kind not in LLM_AUGMENTATION_TYPES or not isinstance(query, str):
                rejected["invalid_item"] += 1
                continue
            reason = accept_llm_query(query, doc)
            if reason:
                rejected[reason] += 1
                continue
            relevant = groups.get(doc.document_id, [doc.document_id])
            cases.append(answer_case_from_document(
                doc, query, kind, "llm", relevant, answers, ["Local LLM 생성 질문: 의미 보존 여부 검토 필요"],
            ))
    return cases, rejected


# --- JSONL IO -------------------------------------------------------------------

def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list["Issue"]]:
    rows, issues = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            issues.append(Issue("error", "invalid_json", f"line {number}: {error.msg}", line=number))
            continue
        if not isinstance(value, dict):
            issues.append(Issue("error", "invalid_json", f"line {number}: record is not an object", line=number))
            continue
        rows.append((number, value))
    return rows, issues


# --- validation -------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Issue:
    severity: str
    code: str
    message: str
    case_id: str | None = None
    line: int | None = None


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warning"]


def validate_cases(rows: Sequence[tuple[int, Mapping[str, Any]]], documents: Sequence[FaqDocument], *,
                   require_reviewed: bool = False, extra_document_ids: Iterable[str] = ()) -> ValidationReport:
    """Structural, mapping and logical checks. Never repairs a record silently."""
    report = ValidationReport()
    by_id = {doc.document_id: doc for doc in documents}
    extra = set(extra_document_ids)
    seen_ids: dict[str, int] = {}
    seen_queries: dict[str, str] = {}
    seen_compact: dict[str, tuple[str, str]] = {}

    for line, case in rows:
        cid = str(case.get("id", "")) or None

        def add(severity: str, code: str, message: str) -> None:
            report.issues.append(Issue(severity, code, message, cid, line))

        missing = [key for key in _REQUIRED_FIELDS if key not in case]
        if missing:
            add("error", "missing_field", f"필수 필드 누락: {missing}")
            continue
        if cid in seen_ids:
            add("error", "duplicate_id", f"GT ID 중복 (line {seen_ids[cid]})")
        seen_ids.setdefault(cid or "", line)

        query = case["query"]
        if not isinstance(query, str) or not query.strip():
            add("error", "empty_query", "빈 질문")
            continue
        key, compact = surface_key(query), query_key(query)
        label = cid or f"line {line}"
        if key in seen_queries:
            add("error", "duplicate_query", f"질문 중복 ({seen_queries[key]})")
        elif compact in seen_compact and seen_compact[compact][1] == case.get("augmentation_type"):
            add("warning", "near_duplicate_query", f"띄어쓰기·문장부호만 다른 같은 유형 질문 ({seen_compact[compact][0]})")
        seen_queries.setdefault(key, label)
        seen_compact.setdefault(compact, (label, str(case.get("augmentation_type"))))
        if mask_pii(query)[1]:
            add("error", "personal_data", "질문에 개인정보 패턴이 포함됨")

        query_type, action, status = case["query_type"], case["expected_action"], case["review_status"]
        if query_type not in QUERY_TYPES:
            add("error", "invalid_query_type", f"유효하지 않은 query_type: {query_type}")
        if case["augmentation_type"] not in AUGMENTATION_TYPES:
            add("error", "invalid_augmentation_type", f"유효하지 않은 augmentation_type: {case['augmentation_type']}")
        if action not in EXPECTED_ACTIONS:
            add("error", "invalid_expected_action", f"유효하지 않은 expected_action: {action}")
        if status not in REVIEW_STATUSES:
            add("error", "invalid_review_status", f"유효하지 않은 review_status: {status}")
        elif require_reviewed and status != "reviewed":
            add("error", "not_reviewed", f"검토 완료 파일에 review_status={status} 레코드가 있음")
        method = case.get("generation_method")
        if method is not None and method not in GENERATION_METHODS:
            add("error", "invalid_generation_method", f"유효하지 않은 generation_method: {method}")

        list_fields = ("source_document_ids", "relevant_document_ids", "required_facts", "forbidden_claims")
        if any(not isinstance(case[name], list) or not all(isinstance(v, str) for v in case[name]) for name in list_fields):
            add("error", "invalid_list_field", "ID·사실·금지 주장 필드는 문자열 배열이어야 함")
            continue
        relevant, sources = case["relevant_document_ids"], case["source_document_ids"]
        facts, forbidden = case["required_facts"], case["forbidden_claims"]
        if len(set(relevant)) != len(relevant):
            add("error", "duplicate_relevant_id", "relevant_document_ids에 중복 ID")

        for doc_id in [*sources, *relevant]:
            doc = by_id.get(doc_id)
            if doc is None and doc_id not in extra:
                add("error", "unknown_document_id", f"원본 FAQ에 없는 문서 ID: {doc_id} (매핑 규칙: faq:<FAQ id>)")
            elif doc is not None and not doc.active and doc_id in relevant:
                add("error", "inactive_relevant_document", f"비활성 FAQ는 공식 컬렉션에 없어 정답이 될 수 없음: {doc_id}")
        if sources and not set(sources) <= set(relevant) and action == "answer":
            add("warning", "source_not_relevant", "생성 출처 FAQ가 정답 집합에 포함되지 않음")

        no_answer_reason, handoff_reason = case.get("no_answer_reason"), case.get("handoff_reason")
        hold_reason = case.get("hold_reason")
        if hold_reason is not None:
            if hold_reason not in HOLD_REASONS:
                add("error", "invalid_hold_reason", f"유효하지 않은 hold_reason: {hold_reason}")
            if status == "reviewed":
                add("error", "reviewed_while_held", "평가 보류(hold_reason) 상태에서는 reviewed로 확정할 수 없음")
        if not relevant:
            if hold_reason and no_answer_reason is None:
                pass  # answer key not confirmed yet: deliberately not labelled "no answer"
            elif no_answer_reason not in NO_ANSWER_REASONS:
                add("error", "missing_no_answer_reason", "정답 문서가 비어 있으면 유효한 no_answer_reason이 필요함")
            if action == "answer":
                add("error", "answer_without_evidence", "정답 문서 없이 expected_action=answer")
        elif no_answer_reason:
            add("error", "contradictory_no_answer_reason", "정답 문서가 있는데 no_answer_reason이 지정됨")
        if query_type == "faq":
            if not relevant:
                add("error", "faq_without_relevant", "faq 질문에 정답 문서가 없음")
            if action == "answer" and not facts:
                add("warning", "missing_required_facts", "answer 기대 질문에 required_facts가 없음")
        if query_type == "no_answer" and relevant:
            add("error", "no_answer_with_relevant", "no_answer 질문에 정답 문서가 지정됨")
        if query_type in NON_FAQ_TYPES and action == "answer":
            add("error", "non_faq_answer_action", f"{query_type} 질문은 handoff 또는 review_required여야 함")
        if action != "answer" and not handoff_reason:
            add("error", "missing_handoff_reason", "answer 외 처리에는 handoff_reason이 필요함")

        # Grounding: facts must be supported by a relevant FAQ answer; claims must not be.
        grounding = " ".join(by_id[doc_id].answer for doc_id in relevant if doc_id in by_id)
        grounding_numbers = numbers_in(grounding)
        for fact in facts:
            if not relevant:
                add("error", "fact_without_evidence", f"정답 문서 없이 required_fact 지정: {fact}")
            elif not numbers_in(fact) <= grounding_numbers:
                add("error", "ungrounded_fact_number", f"정답 FAQ에 없는 숫자를 포함한 사실: {fact}")
        fact_keys = {query_key(fact) for fact in facts}
        grounding_key = query_key(grounding)
        for claim in forbidden:
            claim_key = query_key(claim)
            if claim_key in fact_keys:
                add("error", "fact_claim_conflict", f"required_facts와 forbidden_claims에 같은 문장: {claim}")
            elif claim_key and claim_key in grounding_key:
                add("error", "claim_stated_by_source", f"정답 FAQ가 실제로 말하는 내용을 금지 주장으로 지정: {claim}")
        if query_type == "faq" and grounding and not numbers_in(query) <= numbers_in(
            grounding + " " + " ".join(by_id[doc_id].title for doc_id in relevant if doc_id in by_id)
        ):
            add("warning", "query_number_not_in_source", "질문에 정답 FAQ에 없는 숫자가 있어 조건 변경 여부 검토 필요")
    return report


# --- review aids and reporting -------------------------------------------------------

def summarize_cases(cases: Sequence[Mapping[str, Any]], documents: Sequence[FaqDocument]) -> dict[str, dict[str, int]]:
    by_id = {doc.document_id: doc for doc in documents}

    def count(key: Callable[[Mapping[str, Any]], str]) -> dict[str, int]:
        return dict(sorted(Counter(key(case) for case in cases).items()))

    def category(case: Mapping[str, Any]) -> str:
        names = sorted({by_id[d].category for d in case.get("source_document_ids", []) if d in by_id})
        return "+".join(names) if names else "(원본 FAQ 없음)"

    return {
        "query_type": count(lambda case: case["query_type"]),
        "augmentation_type": count(lambda case: case["augmentation_type"]),
        "expected_action": count(lambda case: case["expected_action"]),
        "generation_method": count(lambda case: str(case.get("generation_method"))),
        "review_status": count(lambda case: case["review_status"]),
        "hold_reason": count(lambda case: str(case.get("hold_reason"))),
        "source_category": count(category),
        "relevant_count": count(lambda case: str(len(case["relevant_document_ids"]))),
    }


def render_review(cases: Sequence[Mapping[str, Any]], documents: Sequence[FaqDocument]) -> str:
    """Human review sheet: query next to the FAQ title(s) it is graded against."""
    by_id = {doc.document_id: doc for doc in documents}
    lines: list[str] = []
    for case in cases:
        lines.append(f"[{case.get('id')}] ({case.get('query_type')}/{case.get('augmentation_type')}, "
                     f"{case.get('expected_action')}, {case.get('review_status')})")
        lines.append(f"  질문: {case.get('query')}")
        for doc_id in case.get("relevant_document_ids", []):
            doc = by_id.get(doc_id)
            lines.append(f"  정답: {doc_id} {doc.title if doc else '(원본 FAQ 없음)'}")
        if not case.get("relevant_document_ids"):
            lines.append(f"  정답 없음: {case.get('no_answer_reason')}")
        if case.get("handoff_reason"):
            lines.append(f"  이관 사유: {case['handoff_reason']}")
        if case.get("hold_reason"):
            lines.append(f"  평가 보류: {case['hold_reason']}")
        lines.extend(f"  필수 사실: {fact}" for fact in case.get("required_facts", []))
        lines.extend(f"  금지 주장: {claim}" for claim in case.get("forbidden_claims", []))
        lines.extend(f"  메모: {note}" for note in case.get("notes", []) or [])
        lines.append("")
    return "\n".join(lines)


EXPECTED_DECISION_BY_ACTION = {"answer": "GENERATE", "handoff": "HANDOFF"}


def to_retrieval_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Map a GT record to `rag.app.evaluation.schema.GroundTruthCase` input.

    Callers select cases with `evaluation_ready` first; held or pending cases
    are not answer keys.
    """
    return {
        "case_id": case["id"],
        "query": case["query"],
        "scope": "official",
        "relevant_document_ids": list(case["relevant_document_ids"]),
        "metadata": {
            key: case.get(key)
            for key in ("query_type", "augmentation_type", "expected_action", "review_status", "hold_reason")
        },
    }
