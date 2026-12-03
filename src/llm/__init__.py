"""LLM hypothesis-generation interfaces for evidence-grounded RCA."""

from .client import LLMClient, LLMCompletion, LLMUsage, OpenAIChatClient
from .hypothesis_generation import (
    PROMPT_VERSION,
    BoundedEvidenceContext,
    ContextTooLargeError,
    GenerationMetadata,
    HypothesisGenerationError,
    HypothesisGenerationResult,
    HypothesisGenerator,
    build_bounded_evidence_context,
    build_hypothesis_messages,
)
from .schemas import HypothesisResponse, RootCauseHypothesis

__all__ = [
    "BoundedEvidenceContext",
    "ContextTooLargeError",
    "GenerationMetadata",
    "HypothesisGenerationError",
    "HypothesisGenerationResult",
    "HypothesisGenerator",
    "HypothesisResponse",
    "LLMClient",
    "LLMCompletion",
    "LLMUsage",
    "OpenAIChatClient",
    "PROMPT_VERSION",
    "RootCauseHypothesis",
    "build_bounded_evidence_context",
    "build_hypothesis_messages",
]
