"""Content-addressed response cache (SHARED-FOUNDATION D5).

Key: ``sha256(provider identity | system | prompt | repeat index)``. The repeat index is in
there deliberately. Leave it out and every repeat of an item hits the same entry, all
repeats come back identical, the run *looks* deterministic, and every confidence interval
collapses to zero width. That is a silent, plausible, completely wrong result — the worst
kind — so the key includes it and ``tests/test_cache.py`` pins the behaviour.

Layout: one JSON file per key under ``<cache-dir>/<first two hex chars>/<key>.json``, so a
large run does not produce a single directory with a million entries.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from stopless.providers.base import Completion
from stopless.providers.cassette import fingerprint

__all__ = ["ResponseCache", "default_cache_dir"]


def default_cache_dir() -> Path:
    """``$XDG_CACHE_HOME/stopless`` or ``~/.cache/stopless``."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "stopless"


@dataclass
class ResponseCache:
    """A read-through cache. ``enabled=False`` makes every method a no-op."""

    directory: Path = field(default_factory=default_cache_dir)
    enabled: bool = True
    hits: int = 0
    misses: int = 0

    def key(self, identity: str, system: str | None, prompt: str, repeat_index: int) -> str:
        return fingerprint(identity, system, prompt, repeat_index)

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A truncated cache entry is a miss, not a crash. Re-fetching is always safe.
            self.misses += 1
            return None
        self.hits += 1
        return Completion(
            text=str(document.get("text", "")),
            prompt_tokens=document.get("prompt_tokens"),
            completion_tokens=document.get("completion_tokens"),
            raw=None,
        )

    def put(self, key: str, completion: Completion) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {
            "text": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
        }
        # Write via a temporary file in the same directory so a crash mid-write cannot
        # leave a half-written entry that later reads as a valid response.
        handle, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(document, stream)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}
