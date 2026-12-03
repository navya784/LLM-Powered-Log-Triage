"""Provider-neutral LLM client contracts and an optional OpenAI adapter."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class LLMUsage:
    """Usage reported by a provider; unknown values remain None."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("prompt_tokens", self.prompt_tokens),
            ("completion_tokens", self.completion_tokens),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")


@dataclass(frozen=True)
class LLMCompletion:
    """Normalized completion response independent of provider SDK types."""

    content: str
    model: str
    usage: LLMUsage = LLMUsage()

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.usage, LLMUsage):
            raise TypeError("usage must be an LLMUsage instance")


class LLMClient(Protocol):
    """Minimal synchronous interface consumed by the hypothesis generator."""

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_format: Mapping[str, Any],
        temperature: float = 0.0,
    ) -> LLMCompletion:
        """Return one completion or raise a provider-specific exception."""


class OpenAIChatClient:
    """Small OpenAI Chat Completions adapter.

    The OpenAI SDK is imported only when this adapter is instantiated, so the
    schema/generator tests can run offline with a fake client.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 1200,
        client: Any | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must not be blank")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a finite positive number")
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer")

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if client is None:
            if not resolved_key:
                raise ValueError("Set OPENAI_API_KEY or pass api_key to use OpenAIChatClient")
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on optional installation
                raise RuntimeError("Install the 'openai' package to use OpenAIChatClient") from exc
            client = OpenAI(api_key=resolved_key, timeout=timeout_seconds)

        self.model = model.strip()
        self.max_output_tokens = max_output_tokens
        self._client = client

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_format: Mapping[str, Any],
        temperature: float = 0.0,
    ) -> LLMCompletion:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[dict(message) for message in messages],
            temperature=temperature,
            max_completion_tokens=self.max_output_tokens,
            response_format=dict(response_format),
        )
        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("LLM provider returned no completion choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM provider returned an empty or non-text response")

        usage_obj = getattr(response, "usage", None)
        prompt_tokens = getattr(usage_obj, "prompt_tokens", None)
        completion_tokens = getattr(usage_obj, "completion_tokens", None)
        return LLMCompletion(
            content=content,
            model=str(getattr(response, "model", None) or self.model),
            usage=LLMUsage(
                prompt_tokens=(
                    prompt_tokens
                    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
                    and prompt_tokens >= 0
                    else None
                ),
                completion_tokens=(
                    completion_tokens
                    if isinstance(completion_tokens, int)
                    and not isinstance(completion_tokens, bool)
                    and completion_tokens >= 0
                    else None
                ),
            ),
        )
