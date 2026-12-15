"""SEV (Selective Evidence Verification): Local-LLM verification of official evidence.

Standalone: not imported by the A2 path, the Agent, FEG or the Lite modules.  It reuses
``app.ai.ollama.OllamaClient`` through :class:`OllamaSevAdapter` and keeps its own contracts.
"""

from .cache import SevCache, cache_key
from .client import LlmCall, LlmFailure, OllamaSevAdapter, SevLlmClient
from .config import SevConfig
from .contracts import (
    SEV_CONTRACT_VERSION,
    AnswerMode,
    EvidenceCandidate,
    SevDecision,
    SevQuote,
    SevRequest,
    SevResult,
    SevStatus,
    ValidationReport,
)
from .prompt import DEFAULT_PROMPT_VERSION, PROMPTS, BuiltPrompt, build_prompt
from .response_validation import validate_response
from .verifier import SelectiveEvidenceVerifier
from . import integration

__all__ = [
    "SEV_CONTRACT_VERSION", "AnswerMode", "BuiltPrompt", "DEFAULT_PROMPT_VERSION", "EvidenceCandidate", "LlmCall",
    "LlmFailure", "OllamaSevAdapter", "PROMPTS", "SelectiveEvidenceVerifier", "SevCache", "SevConfig", "SevDecision",
    "SevLlmClient", "SevQuote", "SevRequest", "SevResult", "SevStatus", "ValidationReport", "build_prompt", "cache_key",
    "validate_response", "integration",
]
