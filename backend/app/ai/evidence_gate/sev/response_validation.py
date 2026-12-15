"""Parse and validate an SEV model response.  Fail-safe: any doubt ends in UNCERTAIN, never SUFFICIENT.

Checks: JSON parse, required fields, enum values, evidence ids exist in the request, quotes occur in
the evidence text that was sent, SUFFICIENT has at least one valid quote, decision / answer_mode
consistency.  A quote that is found proves only that the text exists in the evidence; it does not
prove the evidence is sufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any
import unicodedata

from .contracts import CONSISTENT_MODES, REASON_CODES, AnswerMode, SevDecision, SevQuote, ValidationReport
from .prompt import BuiltPrompt

SEV_REQUIRED = ("decision", "answer_mode", "reason_codes", "missing_information", "applicable_conditions", "evidence", "reason")
SEV_V3_REQUIRED = tuple(k for k in SEV_REQUIRED if k != "reason")  # sev-v3 drops the free-text reason (output tokens)
A3_REQUIRED = ("sufficient", "evidence_chunk_ids")
MIN_QUOTE_CHARS = 2


@dataclass(frozen=True)
class Validated:
    decision: SevDecision
    answer_mode: AnswerMode
    model_decision: str | None
    reason_codes: tuple[str, ...]
    missing_information: tuple[str, ...]
    applicable_conditions: tuple[str, ...]
    quotes: tuple[SevQuote, ...]
    supported_ids: tuple[str, ...]
    reason: str
    report: ValidationReport
    downgraded: bool


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def find_quote(quote: str, text: str) -> str | None:
    if not quote or len(quote.strip()) < MIN_QUOTE_CHARS:
        return None
    if quote in text:
        return "exact"
    if _norm(quote) and _norm(quote) in _norm(text):
        return "whitespace_normalized"
    return None


def _strs(value: Any) -> tuple[tuple[str, ...], bool]:
    """List of strings (a bare string counts as one item).  Second value: was the shape acceptable."""
    if value is None:
        return (), True
    if isinstance(value, str):
        return ((value.strip(),) if value.strip() else ()), True
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return tuple(x.strip() for x in value if x.strip()), True
    return (), False


def parse_json(text: str) -> Any:
    """Strict JSON, or the single outermost ``{...}`` when the model wrapped it in prose / code fences."""
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    return json.loads(text[start:end + 1])


def _invalid(failures: list[str], parsed: bool, fields: bool, model_decision: str | None = None) -> Validated:
    rep = ValidationReport(json_parsed=parsed, required_fields_present=fields, enums_valid=False, evidence_ids_valid=False,
                           quotes_verified=None, sufficient_has_evidence=None, mode_consistent=False, failures=tuple(failures))
    return Validated(SevDecision.UNCERTAIN, AnswerMode.NONE, model_decision, (), (), (), (), (), "", rep, downgraded=False)


def validate_response(text: str, built: BuiltPrompt) -> Validated:
    try:
        obj = parse_json(text)
    except ValueError:
        return _invalid(["json_parse_failed"], parsed=False, fields=False)
    if not isinstance(obj, dict):
        return _invalid(["json_not_object"], parsed=True, fields=False)
    return _validate_a3(obj, built) if built.version == "a3-v1" else _validate_sev(obj, built)


def _validate_sev(obj: dict[str, Any], built: BuiltPrompt) -> Validated:
    required = SEV_V3_REQUIRED if built.version == "sev-v3" else SEV_REQUIRED
    missing = [k for k in required if k not in obj]
    raw_decision = obj.get("decision") if isinstance(obj.get("decision"), str) else None
    if missing:
        return _invalid([f"missing_field:{k}" for k in missing], parsed=True, fields=False, model_decision=raw_decision)
    failures, warnings = [], []
    try:
        decision = SevDecision(str(obj["decision"]).strip().upper())
        mode = AnswerMode(str(obj["answer_mode"]).strip().upper())
    except ValueError:
        return _invalid(["enum_invalid"], parsed=True, fields=True, model_decision=raw_decision)
    codes, ok_codes = _strs(obj["reason_codes"])
    miss, ok_miss = _strs(obj["missing_information"])
    conds, ok_conds = _strs(obj["applicable_conditions"])
    if not (ok_codes and ok_miss and ok_conds) or not isinstance(obj["evidence"], list):
        return _invalid(["field_type_invalid"], parsed=True, fields=True, model_decision=raw_decision)
    unknown_codes = [c for c in codes if c.upper() not in REASON_CODES]
    if unknown_codes:
        warnings.append(f"unknown_reason_codes:{len(unknown_codes)}")
    codes = tuple(c.upper() for c in codes)

    quotes, ids_ok, found_all = [], True, True
    for item in obj["evidence"]:
        if not isinstance(item, dict):
            ids_ok = False
            failures.append("evidence_item_not_object")
            continue
        alias = str(item.get("evidence_id", "")).strip()
        quote = item.get("quote") if isinstance(item.get("quote"), str) else ""
        eid = built.alias_to_id.get(alias)
        if eid is None and alias in built.sent_text:  # model echoed the real id instead of the alias
            eid = alias
        if eid is None:
            ids_ok = False
            quotes.append(_q(alias, quote, False, False, None))
            continue
        how = find_quote(quote, built.sent_text[eid])
        found_all &= how is not None
        quotes.append(_q(eid, quote, True, how is not None, how))
    if not ids_ok:
        failures.append("unknown_evidence_id")
    if not found_all:
        failures.append("quote_not_in_evidence")
    supported = tuple(dict.fromkeys(q.evidence_id for q in quotes if q.id_known and q.quote_found))
    sufficient_has = bool(supported) if decision is SevDecision.SUFFICIENT else None
    if decision is SevDecision.SUFFICIENT and not supported:
        failures.append("sufficient_without_verified_evidence")
    consistent = mode in CONSISTENT_MODES[decision]
    if not consistent:
        failures.append("decision_mode_inconsistent")
    if mode is AnswerMode.CONDITIONAL and not conds:
        warnings.append("conditional_without_conditions")

    final, final_mode, downgraded = decision, mode, False
    # Only a SUFFICIENT claim is made safer; INSUFFICIENT / UNCERTAIN are already conservative.
    if decision is SevDecision.SUFFICIENT and failures:
        final, final_mode, downgraded = SevDecision.UNCERTAIN, AnswerMode.NONE, True
    elif not consistent:
        final_mode = AnswerMode.NONE
    rep = ValidationReport(json_parsed=True, required_fields_present=True, enums_valid=True, evidence_ids_valid=ids_ok,
                           quotes_verified=found_all if quotes else None, sufficient_has_evidence=sufficient_has,
                           mode_consistent=consistent, failures=tuple(failures), warnings=tuple(warnings))
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else ""
    return Validated(final, final_mode, decision.value, codes, miss, conds, tuple(quotes),
                     supported if final is SevDecision.SUFFICIENT else (), reason, rep, downgraded)


def _validate_a3(obj: dict[str, Any], built: BuiltPrompt) -> Validated:
    """A3 output -> SEV contract.  A3 has no quotes and no UNCERTAIN: quote checks are not applicable."""
    missing = [k for k in A3_REQUIRED if k not in obj]
    if missing:
        return _invalid([f"missing_field:{k}" for k in missing], parsed=True, fields=False)
    if not isinstance(obj["sufficient"], bool) or not isinstance(obj["evidence_chunk_ids"], list):
        return _invalid(["field_type_invalid"], parsed=True, fields=True)
    ids = [str(x) for x in obj["evidence_chunk_ids"]]
    known = [i for i in ids if i in built.sent_text]
    failures = ["unknown_evidence_id"] if len(known) != len(ids) else []
    decision = SevDecision.SUFFICIENT if obj["sufficient"] else SevDecision.INSUFFICIENT
    if decision is SevDecision.SUFFICIENT and not known:
        failures.append("sufficient_without_verified_evidence")
    quotes = tuple(_q(i, "", i in built.sent_text, None, None) for i in ids)
    final, mode, downgraded = decision, (AnswerMode.DIRECT if obj["sufficient"] else AnswerMode.NONE), False
    if decision is SevDecision.SUFFICIENT and "sufficient_without_verified_evidence" in failures:
        final, mode, downgraded = SevDecision.UNCERTAIN, AnswerMode.NONE, True
    miss, _ = _strs(obj.get("missing_information"))
    rep = ValidationReport(json_parsed=True, required_fields_present=True, enums_valid=True, evidence_ids_valid=len(known) == len(ids),
                           quotes_verified=None, sufficient_has_evidence=bool(known) if obj["sufficient"] else None,
                           mode_consistent=True, failures=tuple(failures), warnings=("a3_prompt_has_no_quotes",))
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else ""
    return Validated(final, mode, decision.value, (), miss, (), quotes,
                     tuple(dict.fromkeys(known)) if final is SevDecision.SUFFICIENT else (), reason, rep, downgraded)


def _q(eid: str, quote: str, known: bool, found: bool | None, how: str | None) -> SevQuote:
    return SevQuote(evidence_id=eid, quote=quote, id_known=known, quote_found=found, match=how)
