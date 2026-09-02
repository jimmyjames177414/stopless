"""``structural:<unit>`` — ablate by document structure rather than by vocabulary.

Seven units ship in v0.1: ``sentence``, ``paragraph``, ``line``, ``bullet``, ``heading``,
``section``, ``example`` and ``constraint``. Each one finds a list of spans in document
order; element ``structural:line[3]`` is the fourth of them.

**These are heuristics, and they are regexes, not a parser.** Sentence splitting handles a
short list of abbreviations and nothing more; ``example`` recognises fenced code blocks and
``e.g.``-style lead-ins; ``constraint`` recognises normative modals. They are good enough
for markdown instruction files, which is what they exist for, and they will mis-split
prose that a real parser would get right. ``docs/selectors.md`` says so too.

Index stability matters. For ``stopless instructions`` the ablated document is the *same*
file for every task in the suite, so ``structural:line[3]`` means one specific line and
aggregating across the suite is meaningful. For ``stopless analyze`` the document is a
different prompt for every item, so ``structural:sentence[1]`` means "whatever the second
sentence of this item happens to be" — the CLI warns about that, and it is documented as a
limitation rather than silently averaged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from stopless.selectors.base import Span, truncate_label

__all__ = ["STRUCTURAL_UNITS", "StructuralElement", "find_structural_spans"]

STRUCTURAL_UNITS = (
    "sentence",
    "paragraph",
    "line",
    "bullet",
    "heading",
    "section",
    "example",
    "constraint",
)

# Sentence-final punctuation followed by closing quotes/brackets and then whitespace.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'’)\]]*\s+")

# Abbreviations that end in a period but do not end a sentence. Deliberately short.
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "cf.",
    "approx.",
    "fig.",
    "no.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "st.",
)

_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+\S")
_HEADING = re.compile(r"^(#{1,6})\s+\S")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_EXAMPLE_LEAD = re.compile(
    r"^\s*(?:[-*+•]\s*|\d+[.)]\s*)?(?:e\.g\.|eg:|for example\b|example[s]?\s*:|such as\b)",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"(?<!\w)(?:must(?:\s+not)?|never|always|shall(?:\s+not)?|do\s+not|don['’]t|"
    r"required|require[sd]?\b|mandatory|prohibited|forbidden|only\s+if|no\s+exceptions?)(?!\w)",
    re.IGNORECASE,
)


def _line_spans(text: str) -> list[tuple[int, int, str]]:
    """Every line as ``(start, end_including_newline, content_without_newline)``."""
    spans: list[tuple[int, int, str]] = []
    position = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        spans.append((position, position + len(line), content))
        position += len(line)
    return spans


def _span(text: str, start: int, end: int) -> Span:
    raw = text[start:end]
    return Span(start=start, end=end, text=raw, label=truncate_label(raw))


def _sentences(text: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        head = text[start : match.start()]
        lowered = head.rstrip().lower()
        if any(lowered.endswith(abbrev) for abbrev in _ABBREVIATIONS):
            continue
        if not head.strip():
            start = match.end()
            continue
        spans.append(_span(text, start, match.end()))
        start = match.end()
    if text[start:].strip():
        spans.append(_span(text, start, len(text)))
    return spans


def _paragraphs(text: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for match in re.finditer(r"\n[ \t]*\n+", text):
        if text[start : match.start()].strip():
            spans.append(_span(text, start, match.end()))
        start = match.end()
    if text[start:].strip():
        spans.append(_span(text, start, len(text)))
    return spans


def _lines(text: str) -> list[Span]:
    return [_span(text, start, end) for start, end, content in _line_spans(text) if content.strip()]


def _bullets(text: str) -> list[Span]:
    return [
        _span(text, start, end)
        for start, end, content in _line_spans(text)
        if _BULLET.match(content)
    ]


def _headings(text: str) -> list[Span]:
    return [
        _span(text, start, end)
        for start, end, content in _line_spans(text)
        if _HEADING.match(content)
    ]


def _sections(text: str) -> list[Span]:
    """A heading plus everything up to the next heading of the same or a higher level.

    Content before the first heading is not a section and is never returned; deleting a
    document's preamble is a ``paragraph`` or ``line`` question, not a ``section`` one.
    """
    lines = _line_spans(text)
    headings: list[tuple[int, int, int]] = []  # (line index, level, start offset)
    for index, (start, _end, content) in enumerate(lines):
        match = _HEADING.match(content)
        if match:
            headings.append((index, len(match.group(1)), start))

    spans: list[Span] = []
    for position, (line_index, level, start) in enumerate(headings):
        end = len(text)
        for next_index, next_level, next_start in headings[position + 1 :]:
            if next_index > line_index and next_level <= level:
                end = next_start
                break
        spans.append(_span(text, start, end))
    return spans


def _examples(text: str) -> list[Span]:
    spans: list[Span] = []
    lines = _line_spans(text)
    index = 0
    while index < len(lines):
        start, end, content = lines[index]
        if _FENCE.match(content):
            block_end = end
            cursor = index + 1
            while cursor < len(lines):
                _c_start, c_end, c_content = lines[cursor]
                block_end = c_end
                if _FENCE.match(c_content):
                    break
                cursor += 1
            spans.append(_span(text, start, block_end))
            index = cursor + 1
            continue
        if _EXAMPLE_LEAD.match(content):
            spans.append(_span(text, start, end))
        index += 1
    return spans


def _constraints(text: str) -> list[Span]:
    return [
        _span(text, start, end)
        for start, end, content in _line_spans(text)
        if content.strip() and _CONSTRAINT.search(content)
    ]


_FINDERS = {
    "sentence": _sentences,
    "paragraph": _paragraphs,
    "line": _lines,
    "bullet": _bullets,
    "heading": _headings,
    "section": _sections,
    "example": _examples,
    "constraint": _constraints,
}


def find_structural_spans(unit: str, text: str) -> list[Span]:
    """All spans of ``unit`` in ``text``, in document order."""
    try:
        finder = _FINDERS[unit]
    except KeyError:
        raise ValueError(
            f"unknown structural unit {unit!r}. Available: {', '.join(STRUCTURAL_UNITS)}"
        ) from None
    return finder(text)


@dataclass(frozen=True)
class StructuralElement:
    """The ``index``-th ``unit`` of the document. Empty spans if the document has fewer."""

    unit: str
    index: int
    label: str = ""

    def __post_init__(self) -> None:
        if self.unit not in _FINDERS:
            raise ValueError(
                f"unknown structural unit {self.unit!r}. Available: {', '.join(STRUCTURAL_UNITS)}"
            )
        if self.index < 0:
            raise ValueError("structural index must be >= 0")

    @property
    def id(self) -> str:
        return f"structural:{self.unit}[{self.index}]"

    @property
    def selector_type(self) -> str:
        return "structural"

    @property
    def selector_value(self) -> str:
        return f"{self.unit}[{self.index}]"

    @property
    def description(self) -> str:
        if self.label:
            return f"Delete {self.unit} #{self.index}: {self.label!r}"
        return f"Delete {self.unit} #{self.index} of the document."

    @property
    def implementation(self) -> str:
        return "stopless.selectors.structural:v1"

    def spans(self, text: str) -> list[Span]:
        found = find_structural_spans(self.unit, text)
        if self.index >= len(found):
            return []
        return [found[self.index]]
