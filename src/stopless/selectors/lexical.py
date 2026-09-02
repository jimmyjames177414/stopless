"""``lexical:<word>`` — match a specific word or phrase, every occurrence.

Matching rules, all of which have a test in ``tests/test_selectors.py``:

* **Case-insensitive.** ``Not`` and ``not`` are the same element. Sentence-initial
  capitalisation is restored afterwards by the repair pass in :mod:`stopless.ablate`.
* **Word boundaries.** ``lexical:not`` does *not* match inside ``nothing`` or ``don't``.
  Contracted negation is a member of the ``negation`` lexical class as its own pattern,
  which is where it belongs — it is a suffix, not the word ``not``.
* **Contraction terms.** A term that is itself a contraction suffix (``n't``, ``'ve``,
  ``'s``) drops the *left* boundary, because its left neighbour is a word character by
  definition. The rule is mechanical: a boundary assertion is only added on a side whose
  outermost character is a word character.
* **Phrases.** Whitespace inside a term matches any run of whitespace, so
  ``lexical:as far as I know`` still matches across a line break.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from stopless.selectors.base import Span

__all__ = ["LexicalElement", "PatternSpec", "compile_regex", "compile_term"]

_WORD_CHAR = re.compile(r"\w")
_CONTRACTION_SUFFIX = re.compile(r"^n?['’]\w+$", re.IGNORECASE)


def compile_term(term: str) -> re.Pattern[str]:
    """Compile a literal word or phrase into a boundary-aware, case-insensitive pattern."""
    stripped = term.strip()
    if not stripped:
        raise ValueError("lexical term must not be empty")

    parts = [re.escape(p) for p in stripped.split()]
    body = r"\s+".join(parts)

    left = ""
    right = ""
    if _WORD_CHAR.match(stripped[0]) and not _CONTRACTION_SUFFIX.match(stripped):
        left = r"(?<!\w)"
    if _WORD_CHAR.match(stripped[-1]):
        right = r"(?!\w)"
    return re.compile(left + body + right, re.IGNORECASE)


def compile_regex(pattern: str) -> re.Pattern[str]:
    """Compile a contributor-supplied regex from a lexical-class YAML file."""
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:  # pragma: no cover - exercised via the class loader test
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc


@dataclass(frozen=True)
class PatternSpec:
    """One matcher inside a lexical class: either a literal term or a raw regex."""

    label: str
    pattern: re.Pattern[str]
    description: str = ""

    @staticmethod
    def from_term(term: str, description: str = "") -> PatternSpec:
        return PatternSpec(label=term.strip(), pattern=compile_term(term), description=description)

    @staticmethod
    def from_regex(label: str, pattern: str, description: str = "") -> PatternSpec:
        return PatternSpec(label=label, pattern=compile_regex(pattern), description=description)

    def find(self, text: str) -> list[Span]:
        return [
            Span(start=m.start(), end=m.end(), text=m.group(0), label=self.label)
            for m in self.pattern.finditer(text)
            if m.end() > m.start()
        ]


@dataclass(frozen=True)
class LexicalElement:
    """Ablate every occurrence of one word or phrase."""

    term: str
    _spec: PatternSpec = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_spec", PatternSpec.from_term(self.term))

    @property
    def id(self) -> str:
        return f"lexical:{self.term.strip().lower()}"

    @property
    def selector_type(self) -> str:
        return "lexical"

    @property
    def selector_value(self) -> str:
        return self.term.strip().lower()

    @property
    def description(self) -> str:
        return f"Delete every occurrence of the word or phrase {self.term.strip()!r}."

    @property
    def implementation(self) -> str:
        return "stopless.selectors.lexical:v1"

    def spans(self, text: str) -> list[Span]:
        return self._spec.find(text)
