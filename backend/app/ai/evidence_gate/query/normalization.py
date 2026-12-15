"""Minimal, meaning-preserving query normalization with an offset map.

Only these operations are applied, in order:

1. Unicode NFC (composes decomposed Hangul and accents; no NFKC, so full-width
   characters and compatibility forms are kept).
2. Removal of zero-width / invisible format characters and of control
   characters other than whitespace.
3. Every whitespace run (including tabs, newlines, NBSP, ideographic space)
   becomes one ASCII space; leading and trailing whitespace is dropped.

Nothing else changes: no case folding, no particle or ending removal, no
synonym replacement.  Negations, digits, punctuation and symbols are kept.

Every normalized character keeps the ``[start, end)`` range of the original
characters it came from, so spans found in the normalized text can be traced
back to the user's original input.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Zero-width and invisible format characters that carry no meaning in a query.
INVISIBLE_CHARS = frozenset(
    {
        "​",  # zero width space
        "‌",  # zero width non-joiner
        "‍",  # zero width joiner
        "⁠",  # word joiner
        "﻿",  # zero width no-break space / BOM
        "­",  # soft hyphen
        "‎",  # left-to-right mark
        "‏",  # right-to-left mark
    }
)


@dataclass(frozen=True)
class NormalizedText:
    text: str
    # For each character of ``text``: the [start, end) range in the original.
    origin: tuple[tuple[int, int], ...]
    actions: tuple[str, ...]

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalized ``[start, end)`` span to the original string."""
        if not 0 <= start <= end <= len(self.text):
            raise ValueError("span out of range")
        if start == end:
            anchor = self.origin[start][0] if start < len(self.origin) else (
                self.origin[-1][1] if self.origin else 0
            )
            return anchor, anchor
        return self.origin[start][0], self.origin[end - 1][1]


def _nfc_with_origin(text: str) -> tuple[str, list[tuple[int, int]]]:
    if unicodedata.is_normalized("NFC", text):
        return text, [(i, i + 1) for i in range(len(text))]
    # Split into segments that compose independently: a character starts a new
    # segment when NFC(buffer + c) == NFC(buffer) + NFC(c).
    out: list[str] = []
    origin: list[tuple[int, int]] = []
    seg_start = 0
    buffer = ""

    def flush(end: int) -> None:
        if buffer:
            composed = unicodedata.normalize("NFC", buffer)
            out.append(composed)
            origin.extend([(seg_start, end)] * len(composed))

    for i, ch in enumerate(text):
        if buffer:
            joined = unicodedata.normalize("NFC", buffer + ch)
            if joined == unicodedata.normalize("NFC", buffer) + unicodedata.normalize("NFC", ch):
                flush(i)
                buffer, seg_start = ch, i
            else:
                buffer += ch
        else:
            buffer, seg_start = ch, i
    flush(len(text))
    return "".join(out), origin


def normalize_query(text: str) -> NormalizedText:
    if not isinstance(text, str):
        raise TypeError("query must be str")
    actions: list[str] = []
    nfc, nfc_origin = _nfc_with_origin(text)
    if nfc != text:
        actions.append("unicode_nfc_applied")

    chars: list[str] = []
    origin: list[tuple[int, int]] = []
    removed_invisible = removed_control = collapsed = False
    pending_space: tuple[int, int] | None = None
    for ch, span in zip(nfc, nfc_origin):
        if ch in INVISIBLE_CHARS:
            removed_invisible = True
            continue
        if ch.isspace():
            if ch != " " or pending_space is not None:
                collapsed = True
            pending_space = span if pending_space is None else (pending_space[0], span[1])
            continue
        if unicodedata.category(ch) == "Cc":
            removed_control = True
            continue
        if pending_space is not None:
            if chars:
                chars.append(" ")
                origin.append(pending_space)
            else:
                collapsed = True  # leading whitespace dropped
            pending_space = None
        chars.append(ch)
        origin.append(span)
    if pending_space is not None and chars:
        collapsed = True  # trailing whitespace dropped
    elif pending_space is not None:
        collapsed = True

    if removed_invisible:
        actions.append("zero_width_removed")
    if removed_control:
        actions.append("control_char_removed")
    if collapsed:
        actions.append("whitespace_normalized")
    return NormalizedText("".join(chars), tuple(origin), tuple(actions))
