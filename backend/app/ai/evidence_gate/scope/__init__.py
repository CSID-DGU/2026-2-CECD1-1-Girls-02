"""Scope Validator signals (Phase 3.2a): KB IDF, token importance, coverage over an alignment."""

from .idf import IdfTable, build_idf, corpus_sha256, idf_value
from .importance import TokenImportance, token_category, token_importance, top_important
from .validator import AlignmentLike, ScopeConfig, assess

__all__ = ["AlignmentLike", "IdfTable", "ScopeConfig", "TokenImportance", "assess", "build_idf", "corpus_sha256",
           "idf_value", "token_category", "token_importance", "top_important"]
