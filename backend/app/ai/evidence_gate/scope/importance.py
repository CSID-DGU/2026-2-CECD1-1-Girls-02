"""Query-token importance from KB IDF (no word lists, no morphology).

A token's category comes from Unicode properties of its surface form only:

* ``special``  tokenizer special tokens (``<s>``, ``</s>``, padding ...): weight 0.
* ``punct``    nothing left after removing the sentencepiece word marker ``▁``, or every character
               is punctuation, symbol, separator or control (Unicode P*, S*, Z*, C*): weight 0.
* ``content``  everything else, including digits and single-syllable subwords: weight = IDF.

Out-of-KB tokens (``in_kb=False``): ``oov_policy="formula"`` keeps the df = 0 IDF (the maximum),
``"exclude"`` gives them weight 0.  Either way they are reported, because a token the KB never
contains cannot be covered by any official chunk.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import unicodedata

from .idf import IdfTable

SENTENCEPIECE_MARK = "▁"


def token_category(token: str, is_special: bool) -> str:
    if is_special:
        return "special"
    surface = token.replace(SENTENCEPIECE_MARK, "")
    if not surface or all(unicodedata.category(ch)[0] in "PSZC" for ch in surface):
        return "punct"
    return "content"


@dataclass(frozen=True)
class TokenImportance:
    index: int
    token: str
    category: str
    idf: float | None
    in_kb: bool | None
    weight: float


def token_importance(token_ids: Sequence[int], tokens: Sequence[str], is_special: Sequence[bool], idf: IdfTable,
                     *, oov_policy: str = "formula") -> list[TokenImportance]:
    if oov_policy not in ("formula", "exclude"):
        raise ValueError("oov_policy must be 'formula' or 'exclude'")
    out = []
    for i, (tid, tok, sp) in enumerate(zip(token_ids, tokens, is_special, strict=True)):
        cat = token_category(tok, sp)
        if cat != "content":
            out.append(TokenImportance(i, tok, cat, None, None, 0.0))
            continue
        value, in_kb = idf.lookup(tid)
        weight = 0.0 if (not in_kb and oov_policy == "exclude") else value
        out.append(TokenImportance(i, tok, cat, value, in_kb, weight))
    return out


def top_important(importance: Sequence[TokenImportance], k: int) -> list[int]:
    """Indices of the k highest-weight tokens (ties: earlier token first); weight 0 never qualifies."""
    ranked = sorted((t for t in importance if t.weight > 0), key=lambda t: (-t.weight, t.index))
    return [t.index for t in ranked[:k]]
