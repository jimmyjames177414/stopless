"""Spans, elements, and the protocol every selector implements.

A **selector** finds spans in a piece of text. An **element** is one addressable thing
Stopless can ablate — it maps 1:1 onto a CXS ``Intervention``. ``lexical:not`` is an
element; so is ``structural:line[3]``. The runner never sees anything else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = ["Element", "NoopElement", "Span", "merge_spans", "truncate_label"]

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, order=True)
class Span:
    """A half-open ``[start, end)`` slice of the text an ablation will remove."""

    start: int
    end: int
    text: str
    label: str = ""

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid span [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        return self.end - self.start

    def display(self) -> str:
        return self.label or _WHITESPACE.sub(" ", self.text).strip()


@runtime_checkable
class Element(Protocol):
    """One ablatable element. Becomes exactly one CXS ``Intervention``."""

    @property
    def id(self) -> str:
        """Stable identifier, e.g. ``lexical:not`` or ``structural:line[3]``."""

    @property
    def selector_type(self) -> str:
        """CXS ``selector.type``: ``lexical``, ``lexical_class``, ``structural``, ``noop``."""

    @property
    def selector_value(self) -> str:
        """CXS ``selector.value``."""

    @property
    def description(self) -> str:
        """Human-readable description, written into the intervention record."""

    @property
    def implementation(self) -> str:
        """Versioned implementation tag, e.g. ``stopless.selectors.lexical:v1``."""

    def spans(self, text: str) -> list[Span]:
        """Every span this element covers in ``text``. Empty means "not present here"."""


@dataclass(frozen=True)
class NoopElement:
    """The control arm. Finds nothing, removes nothing, and is mandatory in every run."""

    @property
    def id(self) -> str:
        return "noop"

    @property
    def selector_type(self) -> str:
        return "noop"

    @property
    def selector_value(self) -> str:
        return "control"

    @property
    def description(self) -> str:
        return "Control arm: the prompt is passed through unchanged."

    @property
    def implementation(self) -> str:
        return "stopless.selectors.base:noop:v1"

    def spans(self, text: str) -> list[Span]:
        return []


def merge_spans(spans: list[Span], text: str) -> list[Span]:
    """Sort spans and merge overlaps, re-slicing merged text from ``text``.

    Two entries in the same lexical class can match overlapping text (``no`` inside a
    hand-written ``no one`` phrase entry, say). Removing overlapping spans naively would
    slice the string twice and corrupt it, so overlaps are merged before any deletion.
    The merged text is re-read from the source rather than concatenated, so the recorded
    span text always matches what is actually removed.
    """
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, -s.end))
    merged: list[Span] = [ordered[0]]
    for span in ordered[1:]:
        last = merged[-1]
        if span.start < last.end:
            if span.end > last.end:
                merged[-1] = Span(
                    start=last.start,
                    end=span.end,
                    text=text[last.start : span.end],
                    label=last.display(),
                )
            continue
        merged.append(span)
    return merged


def truncate_label(text: str, width: int = 46) -> str:
    """One-line, length-capped display form for a multi-line structural element."""
    flat = _WHITESPACE.sub(" ", text).strip()
    if len(flat) <= width:
        return flat
    return flat[: width - 1].rstrip() + "…"
