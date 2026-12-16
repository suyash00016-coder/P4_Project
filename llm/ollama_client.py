"""Local Ollama client wrapper with environment configuration and error handling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx
import ollama

DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_NUM_CTX = 4096
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 120.0


class LLMServiceError(Exception):
    """Base error raised for local LLM integration failures."""


class OllamaUnavailableError(LLMServiceError):
    """Raised when the local Ollama service cannot be reached."""


class ModelUnavailableError(LLMServiceError):
    """Raised when the configured local Ollama model is missing or cannot load."""


class LLMTimeoutError(LLMServiceError):
    """Raised when a local LLM inference call exceeds its timeout."""


class MalformedLLMOutputError(LLMServiceError):
    """Raised when the LLM fails to return valid structured output within retry limits."""


@dataclass(frozen=True)
class OllamaConfig:
    """Configuration for sequential local Ollama inference."""

    model: str = DEFAULT_OLLAMA_MODEL
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    timeout_seconds: float = DEFAULT_OLLAMA_TIMEOUT_SECONDS
    temperature: float = 0.1
    repeat_penalty: float = 1.1
    num_predict: int = 512

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("OLLAMA_MODEL must be a non-empty local model name.")
        if self.model.strip().lower().endswith(":cloud"):
            raise ValueError("Cloud models are prohibited; configure a local Ollama model.")
        if self.num_ctx < 512:
            raise ValueError("OLLAMA_NUM_CTX must be at least 512.")
        if self.timeout_seconds <= 0:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be positive.")

    @classmethod
    def from_env(cls) -> OllamaConfig:
        """Load Ollama configuration from environment variables with safe local defaults."""
        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()
        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX)))
        timeout_seconds = float(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", str(DEFAULT_OLLAMA_TIMEOUT_SECONDS))
        )
        return cls(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            timeout_seconds=timeout_seconds,
        )


class OllamaClient:
    """Thin wrapper around the official Ollama Python client for JSON chat calls."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or OllamaConfig.from_env()
        self._client = client or ollama.Client(
            host=self.config.base_url,
            timeout=self.config.timeout_seconds,
        )

    def chat_json(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> str:
        """Execute a single sequential chat request expecting JSON matching json_schema."""
        options = {
            "num_ctx": self.config.num_ctx,
            "temperature": self.config.temperature,
            "repeat_penalty": self.config.repeat_penalty,
            "num_predict": self.config.num_predict,
        }
        try:
            response = self._client.chat(
                model=self.config.model,
                messages=messages,
                format=json_schema,
                options=options,
                stream=False,
            )
        except ollama.ResponseError as exc:
            status = getattr(exc, "status_code", None)
            err_text = str(getattr(exc, "error", str(exc))).lower()
            if status == 404 or "not found" in err_text or "try pulling" in err_text:
                raise ModelUnavailableError(
                    f"Configured local Ollama model '{self.config.model}' is not available."
                ) from exc
            raise LLMServiceError(
                f"Ollama returned an error response (status={status})."
            ) from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LLMTimeoutError(
                f"Local Ollama inference timed out after {self.config.timeout_seconds:.0f}s."
            ) from exc
        except (ConnectionError, OSError, httpx.ConnectError) as exc:
            raise OllamaUnavailableError(
                f"Local Ollama service is unavailable at {self.config.base_url}."
            ) from exc
        except Exception as exc:
            raise LLMServiceError(
                f"Unexpected local LLM client failure ({type(exc).__name__})."
            ) from exc

        content = _extract_message_content(response)
        if not content or not content.strip():
            raise MalformedLLMOutputError("Local LLM returned an empty response.")
        return content


def _extract_message_content(response: Any) -> str:
    """Extract assistant content from either an ollama ChatResponse or dict."""
    if isinstance(response, dict):
        message = response.get("message") or {}
        if isinstance(message, dict):
            return str(message.get("content") or "")
        return str(getattr(message, "content", "") or "")
    message_obj = getattr(response, "message", None)
    if message_obj is None:
        return ""
    if isinstance(message_obj, dict):
        return str(message_obj.get("content") or "")
    return str(getattr(message_obj, "content", "") or "")
