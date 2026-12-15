"""Baseline 2: BGE-M3 dense similarity (the retrieval signal itself), thresholded per chunk.

Shares the BGE-M3 instance with the multi-vector candidate.  ``relevance_score`` is the cosine of
normalised dense vectors; the retrieval cache stores ``1 / (1 + L2^2)`` of the same vectors, which is
monotonic in the cosine (``L2^2 = 2 - 2 cos``), so thresholds are equivalent.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from rag.evaluation.ace.matchers.base import MatcherOutput
from rag.evaluation.ace.matchers.multivector import BgeM3Encoder


def cache_score_from_cosine(cos: float) -> float:
    return 1.0 / (1.0 + (2.0 - 2.0 * cos))


class DenseMatcher:
    name = "bge-m3-dense"

    def __init__(self, encoder: BgeM3Encoder) -> None:
        self.encoder = encoder

    def load(self) -> dict[str, Any]:
        return self.encoder.load()

    def match_batch(self, query: str, chunks: Sequence[Mapping[str, Any]]) -> list[MatcherOutput]:
        t0 = perf_counter()
        q = self.encoder.query(query)["dense"]
        outs = []
        for chunk in chunks:
            cos = float(np.dot(q, self.encoder.doc(chunk)["dense"]))
            extra: dict[str, Any] = {"cache_equivalent_score": cache_score_from_cosine(cos)}
            if "score" in chunk:
                extra["cache_score"] = chunk["score"]
            outs.append(MatcherOutput(chunk["chunk_id"], self.name, relevance_score=cos, extra=extra))
        per = (perf_counter() - t0) * 1000 / max(len(chunks), 1)
        for o in outs:
            o.latency_ms = per
        return outs
