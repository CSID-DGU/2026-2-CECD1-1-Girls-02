"""Composition root for the real RAG Agent dependencies.

The API layer owns when this factory is called.  Keeping construction here
lets FastAPI inject a fully configured graph without teaching route handlers
about Chroma, embeddings, or Ollama.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rag.app.retrieval.dense import BgeM3Embedder
from rag.app.retrieval.official import OfficialSearchSettings
from rag.app.retrieval.voc import VocCaseSearchService, VocSearchSettings

from app.ai.agent import build_rag_agent_graph
from app.ai.evidence_gate.runtime.service import AceGateRuntime, build_ace_gate_runtime
from app.ai.ollama import OllamaClient
from app.ai.orchestrator import DraftOrchestrator
from app.ai.retrieval_adapter import OfficialRetrievalAdapter
from app.ai.voc_fallback import VocFallbackSettings, VocReferenceSearch
from app.core.config import Settings


@dataclass(frozen=True)
class RagAgentRuntime:
    """Dependencies and compiled graph supplied to the application service."""

    search: OfficialRetrievalAdapter
    orchestrator: DraftOrchestrator
    graph: Any
    evidence_gate: AceGateRuntime | None = None
    embedder: Any = None                     # the shared BGE-M3 instance (reused by the admin Decision Inspector)

    def warmup(self) -> None:
        """Load the query embedder (and, unless ACE-Gate is OFF, its frozen model) before the first request."""
        self.search.warmup()
        if self.evidence_gate is not None:
            self.evidence_gate.warmup()


def build_rag_agent_runtime(settings: Settings) -> RagAgentRuntime:
    """Create the production graph from application configuration.

    This intentionally connects only when the inquiry service requests the
    runtime; app startup and the liveness endpoint stay available during a
    Chroma outage.
    """
    # One BGE-M3 instance serves both collections; the model loads lazily.
    embedder = BgeM3Embedder(model_name=settings.rag_embedding_model)
    search = OfficialRetrievalAdapter.connect(
        OfficialSearchSettings(
            host=settings.chroma_host,
            port=settings.chroma_port,
            collection=settings.chroma_official_collection,
            embedding_model=settings.rag_embedding_model,
        ),
        embedder=embedder,
    )
    voc_search = build_voc_reference_search(settings, embedder) if settings.rag_voc_fallback_enabled else None
    orchestrator = DraftOrchestrator(
        OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    )
    # ACE-Gate shares this embedder's BGE-M3 model; with the default OFF nothing is loaded.
    evidence_gate = build_ace_gate_runtime(settings, embedder)
    graph = build_rag_agent_graph(
        search=search,
        orchestrator=orchestrator,
        top_k=settings.rag_top_k,
        voc_search=voc_search,
        voc_settings=VocFallbackSettings(
            min_score=settings.rag_voc_min_score,
            max_references=settings.rag_voc_max_references,
            min_resolution_chars=settings.rag_voc_min_resolution_chars,
            collection=settings.chroma_voc_collection,
        ),
        evidence_gate=evidence_gate,
    )
    return RagAgentRuntime(search=search, orchestrator=orchestrator, graph=graph, evidence_gate=evidence_gate, embedder=embedder)


def build_voc_reference_search(settings: Settings, embedder: BgeM3Embedder) -> VocReferenceSearch:
    """Connect lazily: a missing VOC collection must not block official answers."""
    voc_settings = VocSearchSettings(
        host=settings.chroma_voc_host or settings.chroma_host,
        port=settings.chroma_voc_port or settings.chroma_port,
        collection=settings.chroma_voc_collection,
    )
    return VocReferenceSearch(lambda: VocCaseSearchService.connect(voc_settings, embedder=embedder))


@lru_cache
def get_rag_agent_runtime() -> RagAgentRuntime:
    """Lazily construct the runtime for FastAPI dependency injection."""
    from app.core.config import get_settings

    return build_rag_agent_runtime(get_settings())


@lru_cache
def get_ace_gate_inspector():
    """Admin-only Decision Inspector over the service runtime's search, embedder and orchestrator rules.

    The service keeps its own ``ace_gate_mode``.  When that mode is OFF, a separate frozen gate is built
    from a copy of the settings (never by changing the environment) and shares the same BGE-M3 instance.
    """
    from app.ai.evidence_gate.runtime.inspector import AceGateInspector
    from app.core.config import get_settings

    settings = get_settings()
    runtime = get_rag_agent_runtime()
    gate_runtime = runtime.evidence_gate
    if gate_runtime is None or gate_runtime.mode.value == "OFF":
        gate_runtime = build_ace_gate_runtime(settings.model_copy(update={"ace_gate_mode": "ACTIVE"}), runtime.embedder)
    return AceGateInspector(search=runtime.search, orchestrator=runtime.orchestrator, gate_runtime=gate_runtime,
                            top_k=settings.rag_top_k, voc_fallback_enabled=settings.rag_voc_fallback_enabled)
