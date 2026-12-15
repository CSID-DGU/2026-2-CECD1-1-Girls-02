"""Token IDF over the official KB (built offline, looked up at run time).

    IDF(t) = log((N + 1) / (df(t) + 1)) + 1

N is the number of official documents and df(t) the number of documents containing token id t
at least once.  Tokens come from the BGE-M3 tokenizer (the same ids the multi-vector alignment
reports), so no word list or morphological analysis is involved.

* Documents, not chunks: pairs with the same document_id are merged before counting, so a document
  split into overlapping chunks counts once.
* Special token ids (CLS, EOS, PAD ...) are never counted.
* A token absent from the KB gets the formula value for df = 0 (the maximum) and is reported as
  out of KB; how a caller weighs it is the importance module's policy.
* The table records tokenizer id/revision and a corpus hash; :meth:`IdfTable.check` reports a
  mismatch so a stale table is never used silently.  Rebuild when the KB or tokenizer changes.

IDF is a rarity estimate, not a statement that a token names the question's target.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

IDF_SCHEMA = "ace-idf-0.1"
FORMULA = "log((N + 1) / (df + 1)) + 1"


def idf_value(n_docs: int, df: int) -> float:
    return math.log((n_docs + 1) / (df + 1)) + 1.0


def corpus_sha256(documents: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for doc_id in sorted(documents):
        h.update(doc_id.encode("utf-8") + b"\0" + documents[doc_id].encode("utf-8") + b"\0")
    return h.hexdigest()


@dataclass(frozen=True)
class IdfTable:
    df: Mapping[int, int]
    document_count: int
    tokenizer_id: str
    tokenizer_revision: str | None
    corpus_sha256: str | None = None
    excluded_token_ids: frozenset[int] = frozenset()
    created_at: str | None = None
    _idf: dict[int, float] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.document_count <= 0:
            raise ValueError("IDF needs at least one document")
        self._idf.update({t: idf_value(self.document_count, d) for t, d in self.df.items()})

    @property
    def out_of_kb_idf(self) -> float:
        return idf_value(self.document_count, 0)

    def lookup(self, token_id: int) -> tuple[float, bool]:
        """(idf, in_kb).  Tokens never seen in the KB get the df = 0 value and ``in_kb=False``."""
        v = self._idf.get(token_id)
        return (v, True) if v is not None else (self.out_of_kb_idf, False)

    def check(self, *, tokenizer_id: str, tokenizer_revision: str | None, corpus: str | None = None) -> list[str]:
        problems = []
        if tokenizer_id != self.tokenizer_id:
            problems.append("idf_tokenizer_mismatch")
        if tokenizer_revision != self.tokenizer_revision:
            problems.append("idf_tokenizer_revision_mismatch")
        if corpus is not None and corpus != self.corpus_sha256:
            problems.append("idf_corpus_changed")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {"schema": IDF_SCHEMA, "formula": FORMULA, "document_count": self.document_count,
                "tokenizer_id": self.tokenizer_id, "tokenizer_revision": self.tokenizer_revision,
                "corpus_sha256": self.corpus_sha256, "created_at": self.created_at,
                "excluded_token_ids": sorted(self.excluded_token_ids),
                "df": {str(t): d for t, d in sorted(self.df.items())}}

    def save(self, path: Path) -> int:
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path.stat().st_size

    @classmethod
    def load(cls, path: Path) -> IdfTable:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("schema") != IDF_SCHEMA:
            raise ValueError(f"unsupported IDF schema {d.get('schema')!r}")
        return cls(df={int(t): int(v) for t, v in d["df"].items()}, document_count=d["document_count"],
                   tokenizer_id=d["tokenizer_id"], tokenizer_revision=d["tokenizer_revision"],
                   corpus_sha256=d.get("corpus_sha256"), excluded_token_ids=frozenset(d.get("excluded_token_ids", [])),
                   created_at=d.get("created_at"))


def build_idf(documents: Iterable[tuple[str, Iterable[int]]], *, tokenizer_id: str, tokenizer_revision: str | None,
              excluded_token_ids: Iterable[int] = (), corpus: str | None = None) -> IdfTable:
    """``documents``: (document_id, token ids) pairs; repeated document_ids are merged first."""
    excluded = frozenset(excluded_token_ids)
    per_doc: dict[str, set[int]] = {}
    for doc_id, ids in documents:
        per_doc.setdefault(doc_id, set()).update(t for t in ids if t not in excluded)
    df: dict[int, int] = {}
    for ids in per_doc.values():
        for t in ids:
            df[t] = df.get(t, 0) + 1
    return IdfTable(df=df, document_count=len(per_doc), tokenizer_id=tokenizer_id, tokenizer_revision=tokenizer_revision,
                    corpus_sha256=corpus, excluded_token_ids=excluded,
                    created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
