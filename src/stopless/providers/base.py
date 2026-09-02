"""The provider interface: one method, ``complete``.

Per SHARED-FOUNDATION D2 the base case is *any* OpenAI-compatible ``/v1/chat/completions``
endpoint, which covers Ollama, vLLM, LM Studio, llama.cpp's server, OpenRouter, Together,
Groq, DeepSeek and OpenAI itself with one adapter and no code change — provider selection
is a URL, not a plugin.

``repeat_index`` is part of the signature because it is part of the cache key. Without it,
repeat 2 of an item would be served the cached response from repeat 1 and every repeat
would be identical, which would silently turn a stochastic run into a fake deterministic
one and shrink every confidence interval to nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from stopless.types import ModelDescriptor

__all__ = ["Completion", "Provider", "ProviderError"]


class ProviderError(RuntimeError):
    """The provider could not produce a completion."""


@dataclass(frozen=True)
class Completion:
    """One model response, plus whatever accounting the provider gave us."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: dict[str, Any] | None = None


class Provider(Protocol):
    @property
    def name(self) -> str:
        """Provider identifier written into the ModelDescriptor."""

    def descriptor(self) -> ModelDescriptor:
        """Everything needed to re-run this configuration."""

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        """Answer one prompt."""
