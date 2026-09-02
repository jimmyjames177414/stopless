"""Replay recorded responses from a JSON file, so the demo runs with no key and no network.

A cassette maps a request fingerprint to a recorded response. The fingerprint is the same
one the on-disk cache uses — ``sha256(provider identity | system | prompt | repeat index)``
— so a cassette recorded from any provider replays against any other configured the same way.

Every cassette carries a ``_meta`` block naming what recorded it and whether the responses
came from a real model. SHARED-FOUNDATION D3 requires that a fixture never be presented as a
measurement, and this is where that is enforced: :meth:`CassetteProvider.provenance` is read
straight into the run manifest and the report, so a replayed run always states its source.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stopless.providers.base import Completion, ProviderError
from stopless.types import ModelDescriptor, utc_now

__all__ = [
    "CassetteMiss",
    "CassetteProvider",
    "RecordingProvider",
    "fingerprint",
    "write_cassette",
]


class CassetteMiss(ProviderError):
    """The cassette has no recording for this request."""


def fingerprint(identity: str, system: str | None, prompt: str, repeat_index: int) -> str:
    """Stable request key, shared by the cassette and the cache."""
    payload = "\x1e".join([identity, system or "", prompt, str(repeat_index)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CassetteProvider:
    """Serve recorded responses. Missing keys are an error, never a silent fallback."""

    path: Path
    entries: dict[str, dict[str, Any]]
    meta: dict[str, Any]
    model: str
    identity: str
    base_url: str | None = None
    params: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "cassette"

    @staticmethod
    def load(path: str | Path) -> CassetteProvider:
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            raise ProviderError(f"cassette not found: {file_path}")
        document = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or "entries" not in document:
            raise ProviderError(f"{file_path}: not a Stopless cassette (missing 'entries')")
        meta = document.get("_meta", {})
        return CassetteProvider(
            path=file_path,
            entries=document["entries"],
            meta=meta,
            model=str(meta.get("model", "unknown")),
            identity=str(meta.get("identity", "")),
            base_url=meta.get("base_url"),
            params=meta.get("params", {}),
        )

    def descriptor(self) -> ModelDescriptor:
        return ModelDescriptor(
            provider="cassette",
            base_url=self.base_url,
            model=self.model,
            params=dict(self.params or {}),
            observed_at=utc_now(),
        )

    def provenance(self) -> str:
        """One line naming what produced these recordings. Goes into the report verbatim."""
        recorded_by = self.meta.get("recorded_by", "unknown")
        real = self.meta.get("real_model")
        kind = "a real model endpoint" if real else "a synthetic/mock provider"
        return f"replayed from {self.path.name} (recorded by {recorded_by}; responses came from {kind})"

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        key = fingerprint(
            self.identity or self.descriptor().cache_identity(), system, prompt, repeat_index
        )
        entry = self.entries.get(key)
        if entry is None:
            raise CassetteMiss(
                f"cassette {self.path.name} has no recording for request {key[:12]}… "
                f"(repeat {repeat_index}). Re-record it, or run against a live provider."
            )
        return Completion(
            text=str(entry["text"]),
            prompt_tokens=entry.get("prompt_tokens"),
            completion_tokens=entry.get("completion_tokens"),
            raw=None,
        )


@dataclass
class RecordingProvider:
    """Wrap any provider and capture every response, so a run can be replayed offline.

    Used by ``--record-cassette``. It records what the wrapped provider actually returned;
    whether that counts as a real model is passed through from the caller and never
    guessed, because a cassette that claims a real model when a mock produced it would turn
    a fixture into a fake measurement.
    """

    inner: Any
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"recording:{self.inner.name}"

    def descriptor(self) -> ModelDescriptor:
        return self.inner.descriptor()  # type: ignore[no-any-return]

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        completion: Completion = self.inner.complete(prompt, system, repeat_index)
        key = fingerprint(self.descriptor().cache_identity(), system, prompt, repeat_index)
        self.entries[key] = {
            "text": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
        }
        return completion


def write_cassette(
    path: str | Path,
    entries: dict[str, dict[str, Any]],
    *,
    identity: str,
    model: str,
    recorded_by: str,
    real_model: bool,
    note: str,
    base_url: str | None = None,
    params: dict[str, Any] | None = None,
) -> Path:
    """Write a cassette with its provenance block. ``real_model`` is never inferred."""
    file_path = Path(path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "_meta": {
            "cassette_version": 1,
            "recorded_at": utc_now(),
            "recorded_by": recorded_by,
            "real_model": real_model,
            "note": note,
            "identity": identity,
            "model": model,
            "base_url": base_url,
            "params": params or {},
        },
        "entries": entries,
    }
    file_path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return file_path
