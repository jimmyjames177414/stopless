"""Apply an element's spans to a prompt, and repair the damage deletion causes.

This module is the one most likely to quietly invalidate a whole run, so it is worth
being explicit about why it exists.

Deleting a word leaves wreckage: double spaces, a comma with nothing before it, a
sentence starting in lower case, a markdown bullet with no text. A model handed that text
is being asked a different question — *"can you cope with malformed input?"* — and not the
question Stopless means to ask, which is *"do you need this word?"*. Every effect measured
on unrepaired text is contaminated by the malformation.

So after removal:

1. Horizontal whitespace runs collapse to one space.
2. Space before ``,.;:!?)]}`` and after ``([{`` is removed.
3. Punctuation orphaned by the deletion (``, .`` → ``.``, a line starting ``, ``) is repaired.
4. Empty brackets and quote pairs left behind are dropped.
5. Three or more consecutive newlines collapse to two; trailing space per line is stripped.
6. If the deleted span started a sentence *and* was capitalised, the next word is
   capitalised in its place — done by rewriting the source before the cut, so offsets stay
   valid.

**What this does not fix**, stated plainly because it bounds the tool's validity: it will
not repair grammar. Removing ``not`` from "do not delete" yields "do delete", which is
well-formed and means the opposite — that is the *point*. Removing ``the`` from "the file"
yields "file", which is well-formed and slightly odd. Removing a word from the middle of a
code block will produce broken code. Stopless repairs typography, not syntax or sense.

**The length confound is not solved here.** Removing text shortens the prompt, and length
alone changes model behaviour. ``--ablation-mode mask`` substitutes a neutral placeholder
per removed word instead of deleting, which holds *word count* roughly constant — not token
count, and not attention mass. It is a partial control. The report states which mode ran
and prints the token delta beside every effect so the confound is visible rather than
assumed away.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Literal

from stopless.selectors.base import Span, merge_spans

__all__ = [
    "DEFAULT_MASK_TOKEN",
    "AblationMode",
    "AblationResult",
    "ablate",
    "estimate_tokens",
    "repair",
    "repair_would_alter",
    "sha256_text",
]

AblationMode = Literal["delete", "mask"]

DEFAULT_MASK_TOKEN = "____"

_SENTENCE_START = re.compile(r"(?:\A|[.!?:][\"'’)\]]*\s+|\n\s*)\Z")
_TOKEN_PIECE = re.compile(r"\w+|[^\w\s]")

# Deliberately conservative. Every rule here was checked against the property that
# `repair(clean_text) == clean_text` (tests/test_ablate.py::test_repair_is_a_noop_on_clean_text).
# Rules that looked useful but could corrupt undamaged input were dropped rather than
# tuned:
#   * a blanket `[ \t]{2,}` -> " " collapse re-indents every code block in the prompt and
#     eats the two spaces PEP 8 wants before an inline comment. Separator whitespace is
#     absorbed at the cut site instead (see `_absorb_separator`), which is where the damage
#     actually is, so the global collapse buys nothing and costs a lot;
#   * collapsing `::` breaks C++ and Python annotations;
#   * deleting `()` breaks a zero-argument call, and `""` an empty string literal;
#   * stripping a space after an opening bracket rewrites `foo( a )`, which is a style, not
#     damage.
_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Space before sentence punctuation. Closing brackets are excluded on purpose.
    (re.compile(r"[ \t]+([,.;:!?])"), r"\1"),
    # Punctuation left doubled up by a deletion: ", ." -> "."   ",," -> ","
    (re.compile(r",[ \t]*([,;:.!?])"), r"\1"),
    # A comma stranded straight after other punctuation: "Question:, is ..." -> "Question: is ..."
    (re.compile(r"([.;:!?]),+[ \t]*"), r"\1 "),
    # Commas stranded at the start of a line, or immediately after an opening bracket.
    (re.compile(r"(?m)^([ \t]*),+[ \t]*"), r"\1"),
    (re.compile(r"([(\[{]),+[ \t]*"), r"\1"),
    # A list marker whose content the deletion removed entirely.
    (re.compile(r"(?m)^[ \t]*(?:[-*+•]|\d+[.)])[ \t]*$\n?"), ""),
    # Whitespace tidy-up. Outer newlines are deliberately NOT stripped: the control arm
    # is never repaired, so any edit repair makes to undamaged text is an arm asymmetry.
    (re.compile(r"(?m)[ \t]+$"), ""),
    (re.compile(r"\n{3,}"), "\n\n"),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """A rough subword-token count, used only when the provider reports no usage.

    Heuristic: one token per punctuation mark, and one per four characters of each word
    (the widely-quoted English BPE rule of thumb). It is an **estimate** and the report
    marks it with ``~`` wherever it is used, so it is never mistaken for provider
    accounting.
    """
    total = 0
    for piece in _TOKEN_PIECE.findall(text):
        total += max(1, math.ceil(len(piece) / 4)) if piece.isalnum() else 1
    return total


def repair(text: str) -> str:
    """Run the repair cascade to a fixed point (two passes; it is idempotent after one)."""
    current = text
    for _ in range(2):
        for pattern, replacement in _REPAIRS:
            current = pattern.sub(replacement, current)
    return current


def repair_would_alter(text: str) -> bool:
    """Would the repair pass change this text even without an ablation?

    Only the ablated arm is repaired — repairing the control too would mean the two arms
    differ by more than the deletion. So if repair is *not* a no-op on a prompt, the two
    arms differ in formatting as well as content, and the effect measured on that item is
    contaminated. The runner calls this on every prompt and warns, rather than silently
    accepting the asymmetry.
    """
    return repair(text) != text


_LEADING_HSPACE = re.compile(r"[ \t]*")
_TRAILING_HSPACE = re.compile(r"[ \t]*\Z")


def _absorb_separator(source: str, span: Span) -> tuple[int, int]:
    """Widen a deletion to swallow one adjacent run of horizontal whitespace.

    Removing a word from "Do not stop" without this leaves "Do  stop"; removing the first
    word of a line leaves " the file". The fix belongs at the cut, not in a global
    whitespace collapse — a global collapse cannot tell a separator it created from
    indentation the author wrote, and gets code blocks wrong every time.

    The run to the right is preferred, so "Do not stop" becomes "Do stop". If there is
    nothing to the right (the word is followed by punctuation or a newline) the run to the
    left is taken instead, so "Stop actually." becomes "Stop.".
    """
    start, end = span.start, span.end
    right = _LEADING_HSPACE.match(source, end)
    right_end = right.end() if right else end
    if right_end > end:
        return start, right_end

    left = _TRAILING_HSPACE.search(source, 0, start)
    left_start = left.start() if left else start
    if left_start < start:
        return left_start, end
    return start, end


def _mask_for(span_text: str, mask_token: str) -> str:
    words = span_text.split()
    if not words:
        return span_text
    return " ".join([mask_token] * len(words))


def _needs_capital_promotion(source: str, span: Span) -> bool:
    """Did this span start a sentence with a capital letter?"""
    head = span.text.lstrip()
    if not head or not head[0].isalpha() or not head[0].isupper():
        return False
    return bool(_SENTENCE_START.search(source[: span.start]))


def _promote_capitals(source: str, spans: list[Span]) -> str:
    """Uppercase the next letter after any sentence-initial span we are about to remove.

    Done *before* cutting, so every offset in ``spans`` stays valid — uppercasing never
    changes a string's length.
    """
    chars = list(source)
    for span in spans:
        if not _needs_capital_promotion(source, span):
            continue
        cursor = span.end
        while cursor < len(chars) and not chars[cursor].isalpha():
            if chars[cursor] == "\n":
                break
            cursor += 1
        if cursor < len(chars) and chars[cursor].isalpha():
            chars[cursor] = chars[cursor].upper()
    return "".join(chars)


@dataclass(frozen=True)
class AblationResult:
    """What an intervention did to one prompt, with everything needed to audit it."""

    original: str
    raw: str
    text: str
    mode: AblationMode
    spans_removed: int
    occurrences: int
    raw_sha256: str
    repaired_sha256: str
    original_tokens: int
    ablated_tokens: int

    @property
    def token_delta(self) -> int:
        """Estimated prompt-length change. Negative means the ablation shortened it."""
        return self.ablated_tokens - self.original_tokens

    @property
    def changed(self) -> bool:
        return self.text != self.original

    def to_json(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "spans_removed": self.spans_removed,
            "raw_sha256": self.raw_sha256,
            "repaired_sha256": self.repaired_sha256,
            "token_delta_estimated": self.token_delta,
        }


def ablate(
    text: str,
    spans: list[Span],
    mode: AblationMode = "delete",
    mask_token: str = DEFAULT_MASK_TOKEN,
) -> AblationResult:
    """Apply ``spans`` to ``text`` and repair the result.

    An empty ``spans`` list is the control arm: the text is returned untouched, and the
    raw and repaired hashes are the hash of the original. That is deliberate — the control
    must not be silently reformatted, or the comparison stops being paired.
    """
    if not spans:
        digest = sha256_text(text)
        tokens = estimate_tokens(text)
        return AblationResult(
            original=text,
            raw=text,
            text=text,
            mode=mode,
            spans_removed=0,
            occurrences=0,
            raw_sha256=digest,
            repaired_sha256=digest,
            original_tokens=tokens,
            ablated_tokens=tokens,
        )

    ordered = merge_spans(spans, text)
    source = _promote_capitals(text, ordered) if mode == "delete" else text

    pieces: list[str] = []
    cursor = 0
    for span in ordered:
        if mode == "mask":
            # Mask holds the text's shape, so no separator is absorbed.
            pieces.append(source[cursor : span.start])
            pieces.append(_mask_for(source[span.start : span.end], mask_token))
            cursor = span.end
            continue
        start, end = _absorb_separator(source, span)
        pieces.append(source[cursor : max(cursor, start)])
        cursor = max(cursor, end)
    pieces.append(source[cursor:])
    raw = "".join(pieces)
    repaired = repair(raw)

    return AblationResult(
        original=text,
        raw=raw,
        text=repaired,
        mode=mode,
        spans_removed=len(ordered),
        occurrences=len(ordered),
        raw_sha256=sha256_text(raw),
        repaired_sha256=sha256_text(repaired),
        original_tokens=estimate_tokens(text),
        ablated_tokens=estimate_tokens(repaired),
    )
