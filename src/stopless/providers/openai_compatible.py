"""One adapter for every OpenAI-compatible ``/chat/completions`` endpoint.

Ollama, vLLM, LM Studio, llama.cpp's server, OpenRouter, Together, Groq, DeepSeek and
OpenAI all speak this shape, so provider selection is a ``--base-url``, never a code change
(SHARED-FOUNDATION D2). A contributor with Ollama and no credit card can run everything.

Implemented on ``urllib`` from the standard library rather than ``httpx`` or ``requests``,
because ``uvx stopless`` should not pull a dependency tree to POST one JSON body.

**The API key is never logged, never written to a results file, and never included in a
cache key or an error message.** Only its presence is recorded. See ``SECURITY.md``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from stopless.providers.base import Completion, ProviderError
from stopless.types import ModelDescriptor, utc_now

__all__ = ["API_KEY_ENV_VARS", "OpenAICompatibleProvider"]

#: Checked in order. The first one set wins.
API_KEY_ENV_VARS = ("STOPLESS_API_KEY", "OPENAI_API_KEY")

_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def resolve_api_key(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    for name in API_KEY_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None


@dataclass
class OpenAICompatibleProvider:
    """POST a single-turn chat completion and return the first choice's content."""

    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int | None = None
    timeout: float = 120.0
    max_retries: int = 3
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "openai-compatible"

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        params.update(self.extra_params)
        return params

    def descriptor(self) -> ModelDescriptor:
        return ModelDescriptor(
            provider="openai-compatible",
            base_url=self.base_url,
            model=self.model,
            params=self.params(),
            observed_at=utc_now(),
        )

    def _body(self, prompt: str, system: str | None) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        for key, value in self.params().items():
            if value is not None:
                body[key] = value
        return body

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        payload = json.dumps(self._body(prompt, system)).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        key = resolve_api_key(self.api_key)
        if key:
            headers["Authorization"] = f"Bearer {key}"

        last_error = ""
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                self.endpoint, data=payload, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    document = json.loads(response.read().decode("utf-8"))
                return _parse_completion(document)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in _RETRYABLE_STATUS or attempt == self.max_retries:
                    raise ProviderError(f"{self.endpoint} returned {last_error}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = str(exc.reason if isinstance(exc, urllib.error.URLError) else exc)
                if attempt == self.max_retries:
                    raise ProviderError(
                        f"could not reach {self.endpoint} after {attempt + 1} attempts: {last_error}"
                    ) from exc
            time.sleep(min(2.0**attempt, 8.0))

        raise ProviderError(f"{self.endpoint} failed: {last_error}")


def _parse_completion(document: dict[str, Any]) -> Completion:
    choices = document.get("choices") or []
    if not choices:
        raise ProviderError(f"response contained no choices: {json.dumps(document)[:300]}")
    message = choices[0].get("message") or {}
    text = message.get("content")
    if text is None:
        text = choices[0].get("text", "")
    usage = document.get("usage") or {}
    return Completion(
        text=str(text),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        raw=None,
    )
