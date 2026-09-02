"""Providers answer prompts. Selection is configuration, never a code change."""

from __future__ import annotations

from stopless.providers.base import Completion, Provider, ProviderError
from stopless.providers.cassette import (
    CassetteMiss,
    CassetteProvider,
    RecordingProvider,
    fingerprint,
    write_cassette,
)
from stopless.providers.mock import IGNORE_WORDS, NEGATION_MARKERS, MockProvider
from stopless.providers.openai_compatible import (
    API_KEY_ENV_VARS,
    OpenAICompatibleProvider,
    resolve_api_key,
)

__all__ = [
    "API_KEY_ENV_VARS",
    "IGNORE_WORDS",
    "NEGATION_MARKERS",
    "CassetteMiss",
    "CassetteProvider",
    "Completion",
    "MockProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "RecordingProvider",
    "fingerprint",
    "resolve_api_key",
    "write_cassette",
]
