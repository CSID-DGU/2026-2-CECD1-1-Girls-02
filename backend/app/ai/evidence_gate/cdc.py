"""CDC (Context / evidence selection) — Lite.

Starts from the rows FEG accepted (eligible, score >= t_low, retrieval order) and removes only
clear redundancy:

* a later chunk of the same document, unless it carries typed values or negation cues the kept
  chunk lacks (``adds_constraint_information``);
* a chunk whose text is contained in a kept chunk;
* a near duplicate (dense cosine >= ``near_duplicate``) **only** when both chunks have the same
  extracted constraint signature, so documents with different conditions or exceptions stay.

After removal FEG is re-run on the kept rows; if the decision changes the removals are cancelled.
This is redundancy removal, not a minimal sufficient evidence set.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .ecm import EvidenceRow
from .feg import FegResult, decide


@dataclass
class CdcResult:
    selected: list[str]
    removed: list[tuple[str, str]] = field(default_factory=list)
    kept_reasons: list[tuple[str, str]] = field(default_factory=list)
    cancelled: bool = False


def select_evidence(rows: Sequence[EvidenceRow], feg: FegResult, *, texts: Mapping[str, str],
                    signatures: Mapping[str, frozenset], similarity: Mapping[tuple[str, str], float] | None = None,
                    dedupe: bool = True, near_duplicate: float = 0.95) -> CdcResult:
    by_id = {r.evidence_id: r for r in rows}
    accepted = list(feg.accepted)
    if not dedupe:
        return CdcResult(accepted)
    kept: list[str] = []
    removed: list[tuple[str, str]] = []
    kept_reasons: list[tuple[str, str]] = []
    for e in accepted:
        reason = None
        for k in kept:
            same_doc = by_id[e].document_id == by_id[k].document_id
            adds = bool(signatures.get(e, frozenset()) - signatures.get(k, frozenset()))
            if same_doc and not adds:
                reason = f"same_document_as:{k}"
            elif texts.get(e, "").strip() and texts[e].strip() in texts.get(k, ""):
                reason = f"text_contained_in:{k}"
            elif (similarity is not None and similarity.get((k, e), similarity.get((e, k), 0.0)) >= near_duplicate
                  and signatures.get(e, frozenset()) == signatures.get(k, frozenset())):
                reason = f"near_duplicate_of:{k}"
            elif same_doc and adds:
                kept_reasons.append((e, f"adds_constraint_information_vs:{k}"))
            if reason:
                break
        if reason:
            removed.append((e, reason))
        else:
            kept.append(e)
    if removed:
        again = decide([by_id[e] for e in kept], feg.scores, feg.risks, feg.t_low, feg.t_high)
        if again.decision != feg.decision:
            return CdcResult(accepted, [], kept_reasons + [(e, f"removal_cancelled:{r}") for e, r in removed], cancelled=True)
    return CdcResult(kept, removed, kept_reasons)
