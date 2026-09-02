"""``class:<name>`` — lexical classes, loaded from ``data/lexical_classes/*.yaml``.

The word lists are **data, not code**, and they live outside ``src/`` deliberately. Adding
a class, adding a word, or adding a language should be a one-file pull request from someone
who knows the linguistics and does not want to read Python. See ``CONTRIBUTING.md``.

File format::

    name: negation
    description: Words that reverse or cancel the polarity of a claim.
    notes: |
      Optional free text explaining judgement calls.
    words:
      - not
      - never
    patterns:
      - label: "n't"
        regex: "n['’]t"
        description: Contracted negation suffix, as in "don't".

``words`` entries are matched literally with word boundaries. ``patterns`` entries are raw
regexes for things a literal cannot express — a suffix, an inflection family, a curly
apostrophe variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from stopless.resources import lexical_class_dir
from stopless.selectors.base import Span, merge_spans
from stopless.selectors.lexical import LexicalElement, PatternSpec

__all__ = [
    "LexicalClass",
    "LexicalClassElement",
    "PatternElement",
    "available_classes",
    "load_all_classes",
    "load_class",
]


class LexicalClassError(ValueError):
    """A lexical-class YAML file is malformed. The message names the file and the key."""


@dataclass(frozen=True)
class LexicalClass:
    """One loaded class: its members and where they came from."""

    name: str
    description: str
    specs: tuple[PatternSpec, ...]
    word_terms: tuple[str, ...]
    regex_specs: tuple[PatternSpec, ...]
    source: Path
    notes: str = ""

    def find(self, text: str) -> list[Span]:
        found: list[Span] = []
        for spec in self.specs:
            found.extend(spec.find(text))
        return merge_spans(found, text)


def _require(mapping: dict[str, Any], key: str, kind: type, path: Path) -> Any:
    if key not in mapping:
        raise LexicalClassError(f"{path}: missing required key {key!r}")
    value = mapping[key]
    if not isinstance(value, kind):
        raise LexicalClassError(
            f"{path}: key {key!r} must be {kind.__name__}, got {type(value).__name__}"
        )
    return value


def _parse(document: object, path: Path) -> LexicalClass:
    if not isinstance(document, dict):
        raise LexicalClassError(f"{path}: top level must be a mapping")

    name = str(_require(document, "name", str, path)).strip()
    description = str(_require(document, "description", str, path)).strip()
    notes = str(document.get("notes", "") or "").strip()

    raw_words = document.get("words", []) or []
    if not isinstance(raw_words, list):
        raise LexicalClassError(f"{path}: 'words' must be a list")
    raw_patterns = document.get("patterns", []) or []
    if not isinstance(raw_patterns, list):
        raise LexicalClassError(f"{path}: 'patterns' must be a list")
    if not raw_words and not raw_patterns:
        raise LexicalClassError(f"{path}: a class needs at least one word or pattern")

    specs: list[PatternSpec] = []
    words: list[str] = []
    for entry in raw_words:
        if isinstance(entry, bool):
            # YAML 1.1 turns bare no/yes/on/off/y/n into booleans, and "no" is a negation
            # word this project cares about a lot. Without this message a contributor gets
            # "must be a non-empty string" for a line that plainly contains a string.
            raise LexicalClassError(
                f"{path}: YAML parsed a bare word as the boolean {entry!r}. Quote it: "
                f"use '\"no\"' rather than 'no'. The same applies to yes, on, off, y and n."
            )
        if not isinstance(entry, str) or not entry.strip():
            raise LexicalClassError(f"{path}: every 'words' entry must be a non-empty string")
        term = entry.strip()
        if term.lower() in {w.lower() for w in words}:
            raise LexicalClassError(f"{path}: duplicate word {term!r}")
        words.append(term)
        specs.append(PatternSpec.from_term(term))

    regex_specs: list[PatternSpec] = []
    for entry in raw_patterns:
        if not isinstance(entry, dict):
            raise LexicalClassError(f"{path}: every 'patterns' entry must be a mapping")
        label = str(_require(entry, "label", str, path)).strip()
        regex = str(_require(entry, "regex", str, path))
        pattern_description = str(entry.get("description", "") or "").strip()
        taken = {s.label.lower() for s in regex_specs} | {w.lower() for w in words}
        if label.lower() in taken:
            raise LexicalClassError(f"{path}: duplicate member label {label!r}")
        spec = PatternSpec.from_regex(label, regex, pattern_description)
        regex_specs.append(spec)
        specs.append(spec)

    return LexicalClass(
        name=name,
        description=description,
        specs=tuple(specs),
        word_terms=tuple(words),
        regex_specs=tuple(regex_specs),
        source=path,
        notes=notes,
    )


def available_classes(directory: Path | None = None) -> list[str]:
    """Names of every class YAML on disk, sorted."""
    root = directory or lexical_class_dir()
    return sorted(p.stem for p in root.glob("*.yaml"))


def load_class(name: str, directory: Path | None = None) -> LexicalClass:
    """Load one class by name, raising a message that names the available ones."""
    root = directory or lexical_class_dir()
    path = root / f"{name}.yaml"
    if not path.is_file():
        options = ", ".join(available_classes(root)) or "(none found)"
        raise LexicalClassError(f"unknown lexical class {name!r}. Available: {options}")
    loaded = _parse(yaml.safe_load(path.read_text(encoding="utf-8")), path)
    if loaded.name != name:
        raise LexicalClassError(f"{path}: 'name' is {loaded.name!r} but the file is {name!r}.yaml")
    return loaded


def load_all_classes(directory: Path | None = None) -> dict[str, LexicalClass]:
    root = directory or lexical_class_dir()
    return {name: load_class(name, root) for name in available_classes(root)}


@dataclass(frozen=True)
class LexicalClassElement:
    """Ablate an entire class at once — every negation marker, say, in one intervention."""

    lexical_class: LexicalClass

    @property
    def id(self) -> str:
        return f"class:{self.lexical_class.name}"

    @property
    def selector_type(self) -> str:
        return "lexical_class"

    @property
    def selector_value(self) -> str:
        return self.lexical_class.name

    @property
    def description(self) -> str:
        members = len(self.lexical_class.specs)
        return (
            f"Delete every member of the {self.lexical_class.name!r} lexical class "
            f"({members} matchers): {self.lexical_class.description}"
        )

    @property
    def implementation(self) -> str:
        return "stopless.selectors.lexclass:v1"

    def spans(self, text: str) -> list[Span]:
        return self.lexical_class.find(text)


@dataclass(frozen=True)
class PatternElement:
    """Ablate one regex member of a class (a contraction suffix, an inflection family)."""

    spec: PatternSpec
    class_name: str

    @property
    def id(self) -> str:
        return f"pattern:{self.spec.label}"

    @property
    def selector_type(self) -> str:
        return "lexical_pattern"

    @property
    def selector_value(self) -> str:
        return self.spec.label

    @property
    def description(self) -> str:
        detail = self.spec.description or f"member of the {self.class_name!r} class"
        return f"Delete every match of the {self.spec.label!r} pattern ({detail})."

    @property
    def implementation(self) -> str:
        return "stopless.selectors.lexclass:pattern:v1"

    def spans(self, text: str) -> list[Span]:
        return self.spec.find(text)


def class_member_elements(lexical_class: LexicalClass) -> list[LexicalElement | PatternElement]:
    """Explode a class into one element per member, which is what ``--classes`` does.

    Measuring ``negation`` as a single blob tells you the class matters; it does not tell
    you that ``not`` carries almost all of it. The per-member expansion is what produces
    an anti-stopword finding, so it is the default.
    """
    elements: list[LexicalElement | PatternElement] = [
        LexicalElement(term) for term in lexical_class.word_terms
    ]
    elements.extend(PatternElement(spec, lexical_class.name) for spec in lexical_class.regex_specs)
    return elements
