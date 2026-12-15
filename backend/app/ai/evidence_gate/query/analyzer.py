"""QRE-Lite entry point: preserve the query and attach explicit constraints.

QRE-Lite never rejects a question.  An empty or constraint-free query yields a
normal ``QueryAnalysis``; meaning is left to ECM's Semantic Matcher.
"""

from __future__ import annotations

from dataclasses import replace

from ..contracts import QueryAnalysis
from .constraints import extract_constraints
from .normalization import normalize_query


def analyze_query(query: str) -> QueryAnalysis:
    normalized = normalize_query(query)
    constraints, constraint_warnings = extract_constraints(normalized.text)
    mapped = []
    for c in constraints:
        o_start, o_end = normalized.to_original_span(c.start_offset, c.end_offset)
        mapped.append(replace(c, raw_text=query[o_start:o_end],
                              original_start_offset=o_start, original_end_offset=o_end))
    warnings = [f"normalization:{a}" for a in normalized.actions]
    if not normalized.text:
        warnings.append("empty_query")
    warnings.extend(constraint_warnings)
    return QueryAnalysis(
        original_query=query,
        normalized_query=normalized.text,
        explicit_constraints=tuple(mapped),
        warnings=tuple(warnings),
    )
