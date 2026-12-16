"""Local Ollama LLM integration for Project 4 Phase 4."""

from llm.ollama_client import (
    LLMServiceError,
    LLMTimeoutError,
    MalformedLLMOutputError,
    ModelUnavailableError,
    OllamaClient,
    OllamaConfig,
    OllamaUnavailableError,
)
from llm.prompts import (
    build_analysis_messages,
    build_classification_messages,
    build_drafting_messages,
)
from llm.structured_output import generate_structured_output

__all__ = [
    "LLMServiceError",
    "LLMTimeoutError",
    "MalformedLLMOutputError",
    "ModelUnavailableError",
    "OllamaClient",
    "OllamaConfig",
    "OllamaUnavailableError",
    "build_analysis_messages",
    "build_classification_messages",
    "build_drafting_messages",
    "generate_structured_output",
]
