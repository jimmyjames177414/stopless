"""Load and validate the task corpus.

One JSON object per line::

    {"id": "qa.0001", "prompt": "...", "expected": "no"}

``id`` must be unique — it is the unit the statistics resample, so a duplicate id silently
destroys the pairing. ``meta`` is an optional free-form object carried through to the
report, useful for slicing results later (``{"meta": {"has_negation": true}}``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Corpus", "CorpusError", "Item", "load_corpus"]


class CorpusError(ValueError):
    """The corpus file is malformed. The message always names the line number."""


@dataclass(frozen=True)
class Item:
    """One task: a prompt and the answer a correct model would give."""

    id: str
    prompt: str
    expected: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Corpus:
    """A validated set of items plus the provenance the manifest needs."""

    items: tuple[Item, ...]
    path: Path
    sha256: str

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Item]:
        return iter(self.items)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.items)

    def head(self, limit: int | None) -> Corpus:
        """First ``limit`` items, keeping provenance. ``None`` means all of them."""
        if limit is None or limit >= len(self.items):
            return self
        if limit <= 0:
            raise CorpusError("--items must be >= 1")
        return Corpus(items=self.items[:limit], path=self.path, sha256=self.sha256)

    def to_dataset_record(self) -> dict[str, Any]:
        return {
            "name": self.path.name,
            "sha256": self.sha256,
            "n_items": len(self.items),
            "source": self._shareable_source(),
        }

    def _shareable_source(self) -> str:
        """The path below the working directory, else the bare file name.

        Results are meant to be committed, and an absolute path publishes the name of the
        account that made them. The sha256 is what identifies the corpus.
        """
        try:
            return self.path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return self.path.name


def load_corpus(path: str | Path) -> Corpus:
    """Read a JSONL corpus, failing loudly and specifically on anything malformed."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise CorpusError(f"corpus file not found: {file_path}")

    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    items: list[Item] = []
    seen: set[str] = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("//"):
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CorpusError(f"{file_path}:{line_number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(record, dict):
            raise CorpusError(f"{file_path}:{line_number}: each line must be a JSON object")

        for key in ("id", "prompt", "expected"):
            if key not in record:
                raise CorpusError(f"{file_path}:{line_number}: missing required key {key!r}")

        item_id = str(record["id"]).strip()
        prompt = str(record["prompt"])
        expected = str(record["expected"])
        if not item_id:
            raise CorpusError(f"{file_path}:{line_number}: 'id' must not be empty")
        if not prompt.strip():
            raise CorpusError(f"{file_path}:{line_number}: 'prompt' must not be empty")
        if item_id in seen:
            raise CorpusError(
                f"{file_path}:{line_number}: duplicate id {item_id!r}. Ids are the unit the "
                f"statistics resample, so duplicates break the paired design."
            )
        seen.add(item_id)

        meta = record.get("meta", {})
        if not isinstance(meta, dict):
            raise CorpusError(f"{file_path}:{line_number}: 'meta' must be an object if present")

        items.append(Item(id=item_id, prompt=prompt, expected=expected, meta=meta))

    if not items:
        raise CorpusError(f"{file_path}: no items found")
    return Corpus(items=tuple(items), path=file_path, sha256=digest)
