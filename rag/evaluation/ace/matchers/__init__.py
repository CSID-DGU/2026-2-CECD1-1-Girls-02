"""Semantic matcher candidates for the ECM benchmark. Models load lazily, only when a benchmark runs."""

from rag.evaluation.ace.matchers.base import MatcherOutput, SemanticMatcher

__all__ = ["MatcherOutput", "SemanticMatcher"]
