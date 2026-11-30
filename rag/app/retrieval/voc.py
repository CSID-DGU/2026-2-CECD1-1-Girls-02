"""Application wiring for approved, agent-only historical VOC case retrieval.

This mirrors ``official.py`` but targets the separate VOC collection.  It is
used only as a conditional fallback for agent-reviewed drafts; a chatbot
caller is rejected by ``SearchRequest`` itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .contracts import KnowledgeScope, Retriever, SearchRequest, SearchResponse
from .dense import ChromaDenseRetriever, Embedder
from .official import _looks_like_not_found

VOC_COLLECTION = "brand_a_voc_cases"


class VocSearchError(RuntimeError):
    """Base class for failures while preparing or executing VOC search."""


class VocConnectionError(VocSearchError):
    """The configured Chroma server could not be reached."""


class VocCollectionNotFoundError(VocSearchError):
    """The VOC collection has not been created yet."""


class VocSearchExecutionError(VocSearchError):
    """Embedding generation or the Chroma query failed."""


@dataclass(frozen=True, slots=True)
class VocSearchSettings:
    host: str = "localhost"
    port: int = 8001
    collection: str = VOC_COLLECTION


class VocCaseSearchService(Retriever):
    """Search only active, approved, agent-reference VOC cases from one collection."""

    def __init__(self, retriever: ChromaDenseRetriever, collection: Any) -> None:
        self._retriever = retriever
        self._collection = collection

    @classmethod
    def connect(
        cls,
        settings: VocSearchSettings,
        *,
        embedder: Embedder,
        client_factory: Callable[..., Any] | None = None,
    ) -> VocCaseSearchService:
        if client_factory is None:
            import chromadb  # type: ignore[import-not-found]

            client_factory = chromadb.HttpClient
        try:
            client = client_factory(host=settings.host, port=settings.port)
            client.heartbeat()
        except Exception as exc:
            raise VocConnectionError(f"Could not connect to Chroma at {settings.host}:{settings.port}") from exc
        try:
            collection = client.get_collection(name=settings.collection)
        except Exception as exc:
            if _looks_like_not_found(exc):
                raise VocCollectionNotFoundError(f"Chroma collection does not exist: {settings.collection}") from exc
            raise VocConnectionError(f"Could not access Chroma collection: {settings.collection}") from exc
        return cls(ChromaDenseRetriever(collection, embedder), collection)

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VocSearchExecutionError("VOC collection count failed") from exc

    def search(self, request: SearchRequest) -> SearchResponse:
        if request.filters.scope is not KnowledgeScope.VOC:
            raise ValueError("VOC search requires scope=voc")
        try:
            return self._retriever.search(request)
        except Exception as exc:
            raise VocSearchExecutionError("VOC dense retrieval failed") from exc
