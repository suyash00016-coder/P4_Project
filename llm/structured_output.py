"""Structured output parsing and single-retry enforcement for Ollama responses."""

from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from llm.ollama_client import MalformedLLMOutputError, OllamaClient

T = TypeVar("T", bound=BaseModel)


def generate_structured_output(
    client: OllamaClient,
    messages: list[dict[str, str]],
    response_model: type[T],
    max_retries: int = 1,
) -> tuple[T, int]:
    """Call Ollama and validate output against response_model with bounded retries.

    Connectivity, missing-model, and timeout errors propagate immediately.
    Malformed JSON or Pydantic validation failures trigger at most `max_retries`
    controlled correction attempts before raising `MalformedLLMOutputError`.
    """
    if max_retries < 0 or max_retries > 1:
        raise ValueError("max_retries must be 0 or 1 to avoid unbounded LLM retries.")

    schema = response_model.model_json_schema()
    conversation = [dict(msg) for msg in messages]
    last_error = "Unknown validation error"

    for attempt in range(1, max_retries + 2):
        raw_text = client.chat_json(messages=conversation, json_schema=schema)
        try:
            parsed = _parse_json_payload(raw_text, response_model)
            return parsed, attempt
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt > max_retries:
                break
            conversation.append({"role": "assistant", "content": raw_text})
            conversation.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON output did not match the required schema. "
                        "Return ONLY valid JSON conforming strictly to the schema with no markdown fences."
                    ),
                }
            )

    raise MalformedLLMOutputError(
        f"Model output failed {response_model.__name__} validation after "
        f"{max_retries + 1} attempt(s): {last_error}"
    )


def _parse_json_payload(raw_text: str, response_model: type[T]) -> T:
    """Strip optional markdown code fences and validate JSON against Pydantic model."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Validate strict JSON syntax first so trailing prose is rejected explicitly.
    data = json.loads(cleaned)
    return response_model.model_validate(data)
