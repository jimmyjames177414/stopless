"""A deterministic toy model — and the project's own proof that it works.

``MockProvider`` is not a stub that returns a canned string. It is a tiny, fully specified
model of a language model: it reads a ``Context:``/``Question:`` prompt, decides whether the
question's content is entailed by the context, flips that decision once per negation marker
it finds, and formats the answer according to directives it reads out of the system prompt.

That design is what makes an **end-to-end test with a planted ground truth** possible. This
model genuinely depends on the word ``not``: delete it and the answer flips. So
``tests/test_planted_ground_truth.py`` can run the whole pipeline — selectors, ablation,
runner, scoring, bootstrap, classification — and assert that Stopless *discovers* that
``not`` is an anti-stopword, without that fact being wired in anywhere. A tool that measures
importance should be able to find importance that was deliberately placed. If the classifier
regresses, that test fails.

The rules, in full:

**Reading.** ``Context:`` and ``Question:`` sections are extracted. Content words are the
words in each section minus a fixed *ignore set* of function words — articles, auxiliaries,
politeness markers, hedges, discourse fillers. The model answers ``yes`` when at least 60%
of the question's content words appear in the context. Negation markers are then counted
across the whole prompt and the answer flips once per marker (parity).

**Directives.** With no system prompt, all behaviours are on. With a system prompt, each
behaviour is enabled only if its marker word survives in that prompt: ``negation`` turns
negation handling on, ``lowercase`` forces a bare lowercase answer, ``single word`` /
``no explanation`` suppresses the trailing justification. That is what makes an instruction
file measurably matter — delete the line that says "resolve negations" and this model stops
resolving negations, exactly as a real agent might.

**Noise.** Optional, deterministic, seeded from ``sha256(seed|prompt|repeat_index)``. It
exists so the demo has non-degenerate variance and the confidence intervals mean something.
It is *not* randomness in the loose sense: the same inputs always produce the same output.
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from typing import Any

from stopless.providers.base import Completion
from stopless.types import ModelDescriptor, utc_now

__all__ = ["IGNORE_WORDS", "NEGATION_MARKERS", "MockProvider"]

#: Function words the toy model does not read. Deleting one of these cannot change its
#: answer — which is the point: the demo needs elements that genuinely are free, or
#: "safe-to-remove" would never be observed and the band would be untested.
IGNORE_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "that",
        "this",
        "it",
        "there",
        "any",
        "every",
        "all",
        "and",
        "or",
        "as",
        "if",
        "kind",
        "sort",
        "type",
        "thing",
        # Politeness / hedging / filler decoration in the corpus. Ignored on purpose.
        "please",
        "kindly",
        "thanks",
        "thank",
        "you",
        "actually",
        "basically",
        "really",
        "very",
        "just",
        "simply",
        "generally",
        "typically",
        "usually",
        "only",
        "so",
        "then",
        "well",
        "honestly",
        "definitely",
        "certainly",
        "obviously",
        "clearly",
        "perhaps",
        "maybe",
        "quite",
    }
)

#: Words that flip the toy model's answer. Parity, not count: two negations cancel.
NEGATION_MARKERS = frozenset(
    {"not", "never", "no", "nor", "neither", "none", "without", "cannot", "nothing"}
)

_WORD = re.compile(r"[a-z0-9']+")
_CONTRACTED_NEGATION = re.compile(r"\w+n['’]t\b", re.IGNORECASE)
_CONTEXT = re.compile(
    r"^\s*context\s*:\s*(.*?)(?=^\s*question\s*:|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE
)
_QUESTION = re.compile(r"^\s*question\s*:\s*(.*)", re.IGNORECASE | re.DOTALL | re.MULTILINE)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in IGNORE_WORDS and w not in NEGATION_MARKERS}


def _negation_parity(text: str) -> int:
    count = sum(1 for w in _words(text) if w in NEGATION_MARKERS)
    count += len(_CONTRACTED_NEGATION.findall(text))
    return count % 2


@dataclass(frozen=True)
class _Directives:
    handle_negation: bool
    lowercase_only: bool
    suppress_explanation: bool

    @staticmethod
    def read(system: str | None) -> _Directives:
        """``None`` means "no instructions were supplied" — fall back to sane defaults.

        An *empty* system prompt is a different thing entirely: instructions were supplied
        and every one of them was ablated away. Collapsing the two would make deleting an
        agent's whole instruction file look free, which is the opposite of the finding
        ``stopless instructions`` exists to produce.
        """
        if system is None:
            return _Directives(True, True, True)
        lowered = system.lower()
        return _Directives(
            handle_negation="negat" in lowered,
            lowercase_only="lowercase" in lowered,
            suppress_explanation="single word" in lowered or "no explanation" in lowered,
        )


@dataclass(frozen=True)
class MockProvider:
    """A seeded, offline, negation-aware toy model. No network, no key, no surprises."""

    noise: float = 0.0
    seed: int = 7
    model: str = "mock-negation-qa:v1"
    temperature: float = 0.0

    @property
    def name(self) -> str:
        return "mock"

    def descriptor(self) -> ModelDescriptor:
        return ModelDescriptor(
            provider="mock",
            base_url=None,
            model=self.model,
            params={"temperature": self.temperature, "noise": self.noise, "seed": self.seed},
            observed_at=utc_now(),
        )

    def _flip_for_noise(self, prompt: str, system: str | None, repeat_index: int) -> bool:
        """Seeded from the *whole* request, system prompt included.

        A real endpoint's sampling responds to everything it was sent, so an instruction
        file that changes gets a different draw. Keying only on the user turn would make
        every instruction ablation noiseless by construction and hand ``stopless
        instructions`` fake zero-width intervals.
        """
        if self.noise <= 0.0:
            return False
        payload = f"{self.seed}|{repeat_index}|{system or ''}|{prompt}"
        digest = hashlib.sha256(payload.encode()).digest()
        draw = int(struct.unpack(">Q", digest[:8])[0]) / float(1 << 64)
        return draw < self.noise

    def answer(self, prompt: str, system: str | None = None) -> bool:
        """The toy model's belief, before formatting and before noise."""
        directives = _Directives.read(system)

        context_match = _CONTEXT.search(prompt)
        question_match = _QUESTION.search(prompt)
        question_text = question_match.group(1) if question_match else prompt
        context_text = context_match.group(1) if context_match else ""

        question_content = _content_words(question_text)
        context_content = _content_words(context_text)
        if not question_content:
            entailed = False
        else:
            overlap = len(question_content & context_content) / len(question_content)
            entailed = overlap >= 0.6

        if directives.handle_negation and _negation_parity(prompt):
            entailed = not entailed
        return entailed

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        directives = _Directives.read(system)
        verdict = self.answer(prompt, system)
        if self._flip_for_noise(prompt, system, repeat_index):
            verdict = not verdict

        word = "yes" if verdict else "no"
        text = word if directives.lowercase_only else word.capitalize() + "."
        if not directives.suppress_explanation:
            text = f"{text} I reached that by comparing the question against the context."
        return Completion(text=text, prompt_tokens=None, completion_tokens=None, raw={"mock": True})

    def to_json(self) -> dict[str, Any]:
        return {"provider": "mock", "model": self.model, "noise": self.noise, "seed": self.seed}
