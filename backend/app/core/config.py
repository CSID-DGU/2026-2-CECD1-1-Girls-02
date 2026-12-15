from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "eVOC API"
    app_env: str = "local"
    app_version: str = "0.1.0"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_official_collection: str = "brand_a_official_knowledge"
    rag_embedding_model: str = "BAAI/bge-m3"
    rag_top_k: int = 5
    rag_warmup_on_startup: bool = False
    # Official-first VOC fallback for agent-reviewed inquiry drafts only.
    # Host/port default to the official Chroma server when unset.
    rag_voc_fallback_enabled: bool = True
    chroma_voc_collection: str = "brand_a_voc_cases"
    chroma_voc_host: str | None = None
    chroma_voc_port: int | None = None
    # Provisional thresholds (26 seed cases); tune after full VOC ingestion and GT evaluation.
    rag_voc_min_score: float = 0.55
    rag_voc_max_references: int = 3
    rag_voc_min_resolution_chars: int = 20
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout_seconds: float = 20.0
    # ACE-Gate (Phase 5).  OFF keeps the A2 path unchanged; SHADOW logs a comparison; ACTIVE applies it.
    ace_gate_mode: str = "OFF"
    ace_gate_frozen_dir: str = str(REPOSITORY_ROOT / "backend/app/ai/evidence_gate/frozen/ace-gate-20261215-v1")
    ace_gate_idf_path: str | None = None          # KB-derived SV-1 IDF table, installed outside Git
    ace_gate_doc_cache_path: str | None = None    # optional precomputed multi-vector document cache (.npz)
    ace_gate_on_error: str = "a2"                 # gate init / feature failure: a2 (recorded A2_FALLBACK) or hold
    ace_gate_sev_base_url: str | None = None      # defaults to ollama_base_url
    ace_gate_sev_timeout_seconds: float = 30.0
    ace_gate_sev_max_concurrency: int = 1
    ace_gate_sev_queue_timeout_seconds: float = 5.0
    ace_gate_shadow_max_pending: int = 4
    ace_gate_shadow_sev_enabled: bool = True
    # Admin Decision Inspector (POST /api/v1/admin/ace-gate/analyze): off by default and, when on, it requires
    # the X-Admin-Token header to match this secret.  It never changes ace_gate_mode for customer/agent traffic.
    ace_gate_inspector_enabled: bool = False
    ace_gate_inspector_admin_token: str | None = None
    database_url: str | None = None
    default_brand_code: str = "brand_a"
    cors_origins: str = "http://localhost:5173"

    model_config = SettingsConfigDict(
        env_file=REPOSITORY_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
