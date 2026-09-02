"""Selectors decide *what* gets ablated. See ``docs/selectors.md``."""

from __future__ import annotations

import re

from stopless.selectors.base import Element, NoopElement, Span, merge_spans, truncate_label
from stopless.selectors.lexclass import (
    LexicalClass,
    LexicalClassElement,
    LexicalClassError,
    PatternElement,
    available_classes,
    class_member_elements,
    load_all_classes,
    load_class,
)
from stopless.selectors.lexical import LexicalElement, PatternSpec
from stopless.selectors.structural import (
    STRUCTURAL_UNITS,
    StructuralElement,
    find_structural_spans,
)

__all__ = [
    "STRUCTURAL_UNITS",
    "Element",
    "LexicalClass",
    "LexicalClassElement",
    "LexicalClassError",
    "LexicalElement",
    "NoopElement",
    "PatternElement",
    "PatternSpec",
    "Span",
    "StructuralElement",
    "available_classes",
    "class_member_elements",
    "expand_structural_elements",
    "find_structural_spans",
    "load_all_classes",
    "load_class",
    "merge_spans",
    "parse_element_spec",
    "truncate_label",
]

_STRUCTURAL_SPEC = re.compile(r"^structural:(?P<unit>[a-z]+)\[(?P<index>\d+)\]$")


def parse_element_spec(spec: str) -> Element:
    """Turn a CLI/report string such as ``lexical:not`` back into an element.

    Round-tripping matters: a ``signal-map.json`` records element ids, and re-running a
    subset of a previous run should not require re-deriving them by hand.
    """
    text = spec.strip()
    if text == "noop":
        return NoopElement()

    structural = _STRUCTURAL_SPEC.match(text)
    if structural:
        return StructuralElement(structural["unit"], int(structural["index"]))

    if text.startswith("lexical:"):
        return LexicalElement(text[len("lexical:") :])
    if text.startswith("class:"):
        return LexicalClassElement(load_class(text[len("class:") :]))
    if text.startswith("pattern:"):
        label = text[len("pattern:") :]
        for lexical_class in load_all_classes().values():
            for candidate in lexical_class.regex_specs:
                if candidate.label == label:
                    return PatternElement(candidate, lexical_class.name)
        raise ValueError(f"no bundled lexical class defines the pattern {label!r}")

    raise ValueError(
        f"cannot parse element spec {spec!r}. Expected one of: noop, lexical:<word>, "
        f"class:<name>, pattern:<label>, structural:<unit>[<index>]"
    )


def expand_structural_elements(unit: str, text: str) -> list[StructuralElement]:
    """One element per occurrence of ``unit`` in ``text``, labelled with its content."""
    return [
        StructuralElement(unit=unit, index=index, label=span.display())
        for index, span in enumerate(find_structural_spans(unit, text))
    ]
