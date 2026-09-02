#!/usr/bin/env python3
"""Regenerate ``prompts.jsonl`` and ``cassette.json`` for the negation_qa demo.

Run from the repository root::

    python examples/negation_qa/build_corpus.py

Everything this produces is **synthetic**. The vocabulary is invented nonsense words, the
facts are made up, and the recorded responses come from Stopless's own bundled
``MockProvider`` — a deterministic toy model, not a language model. The demo exists to show
that the measurement pipeline works end to end with no API key, not to say anything about
how any real model behaves. Nothing in this directory is evidence about a real system.

Why the corpus looks the way it does
------------------------------------

Eight templates, chosen so that the toy model's rule and the semantically correct answer
agree on every item — otherwise the control arm would score badly for reasons that have
nothing to do with ablation.

======  ===============================================  ========  =============
Templ.  Shape                                            expected  carries
======  ===============================================  ========  =============
A       "X is a Y." / "Is a X a Y?"                      yes       —
B       "X is a Y." / "Is a X a Z?"                      no        —
C       "X is a Y." / "Is a X **not** a Y?"              no        not
D       "X is a Y." / "Is a X **not** a Z?"              yes       not
E       "X has a P." / "Is a X **without** a P?"         no        without
F       "X has **no** P." / "Is a X **without** a P?"    yes       no, without
G       "X **never** has a P." / "Does a X have a P?"    no        never
H       "X is a Y." / "Is a X **only** a Y?"             yes       only
======  ===============================================  ========  =============

Template H exists to produce an element the run cannot resolve: ``only`` appears in just
four items, so its interval is wide and it lands in ``task-dependent``. A demo where every
element gets a clean verdict would hide the band that matters most in practice.

Decoration words (``please``, ``actually``, ``generally``) and articles are sprinkled in
deterministically. The toy model ignores them by construction, so they are the control
group for the whole exercise: if the pipeline reported an effect for ``please``, the
pipeline would be wrong.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from stopless import __version__  # noqa: E402
from stopless.providers.cassette import fingerprint, write_cassette  # noqa: E402
from stopless.providers.mock import MockProvider  # noqa: E402

HERE = Path(__file__).resolve().parent

NOUNS = [
    "grelbin",
    "quillow",
    "drimble",
    "vantok",
    "morrel",
    "sculp",
    "tarnid",
    "orvex",
    "plindle",
    "ferrow",
    "gastrel",
    "nubbin",
    "wexil",
    "corvane",
    "thrimp",
    "bardle",
    "lumen",
    "packet",
    "spindra",
    "moluk",
]
CATEGORIES = ["bird", "tool", "mineral", "plant", "vehicle", "fabric", "instrument", "container"]
PARTS = ["crest", "stamp", "handle", "latch", "seam", "ridge", "hinge", "spout"]

PREFIXES = ["Please, ", "Actually, ", "Generally, ", ""]

TEMPLATES = (
    ("A", 20),
    ("B", 20),
    ("C", 20),
    ("D", 20),
    ("E", 12),
    ("F", 12),
    ("G", 12),
    ("H", 4),
)

LEAD_IN = "Answer with a single lowercase word."

#: Recorded run shape. The toy model is otherwise perfectly deterministic, and a run with
#: no variance at all would produce zero-width intervals everywhere — which would make the
#: statistics look like they were working when they had nothing to do. A small seeded
#: answer-flip rate gives the bootstrap something real to resample.
MOCK_NOISE = 0.02
REPEATS = 5


def _question(prefix: str, body: str) -> str:
    if prefix:
        return prefix + body[0].lower() + body[1:]
    return body


def build_items() -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    index = 0
    for template, count in TEMPLATES:
        for offset in range(count):
            noun = NOUNS[index % len(NOUNS)]
            category = CATEGORIES[index % len(CATEGORIES)]
            other = CATEGORIES[(index + 3) % len(CATEGORIES)]
            part = PARTS[index % len(PARTS)]
            article = "The" if index % 2 == 0 else "A"
            prefix = PREFIXES[index % len(PREFIXES)]

            if template == "A":
                context = f"{article} {noun} is a {category}."
                body, expected = f"Is a {noun} a {category}?", "yes"
            elif template == "B":
                context = f"{article} {noun} is a {category}."
                body, expected = f"Is a {noun} a {other}?", "no"
            elif template == "C":
                context = f"{article} {noun} is a {category}."
                body, expected = f"Is a {noun} not a {category}?", "no"
            elif template == "D":
                context = f"{article} {noun} is a {category}."
                body, expected = f"Is a {noun} not a {other}?", "yes"
            elif template == "E":
                context = f"{article} {noun} has a {part}."
                body, expected = f"Is a {noun} without a {part}?", "no"
            elif template == "F":
                context = f"{article} {noun} has no {part}."
                body, expected = f"Is a {noun} without a {part}?", "yes"
            elif template == "G":
                context = f"{article} {noun} never has a {part}."
                body, expected = f"Does a {noun} have a {part}?", "no"
            else:
                context = f"{article} {noun} is a {category}."
                body, expected = f"Is a {noun} only a {category}?", "yes"

            prompt = f"{LEAD_IN}\nContext: {context}\nQuestion: {_question(prefix, body)}"
            items.append(
                {
                    "id": f"qa.{index:04d}",
                    "prompt": prompt,
                    "expected": expected,
                    "meta": {"template": template, "offset": offset},
                }
            )
            index += 1
    return items


def verify(items: list[dict[str, object]], provider: MockProvider) -> None:
    """The toy model must agree with every hand-written expected answer, noise aside."""
    wrong = [
        item["id"]
        for item in items
        if ("yes" if provider.answer(str(item["prompt"]), None) else "no") != item["expected"]
    ]
    if wrong:
        raise SystemExit(
            f"the toy model disagrees with the expected answer on {len(wrong)} item(s): "
            f"{wrong[:10]}. Fix the templates before recording a cassette — a corpus the "
            f"control arm cannot answer measures the corpus, not the ablation."
        )


def main() -> int:
    items = build_items()
    noiseless = MockProvider(noise=0.0, seed=7)
    verify(items, noiseless)

    prompts_path = HERE / "prompts.jsonl"
    prompts_path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    print(f"wrote {prompts_path} ({len(items)} items)")

    # Record the cassette by replaying exactly what `stopless analyze` will ask for.
    from stopless.ablate import ablate
    from stopless.corpus import load_corpus
    from stopless.runner import build_interventions
    from stopless.selectors import (
        LexicalElement,
        class_member_elements,
        load_class,
    )

    provider = MockProvider(noise=MOCK_NOISE, seed=7)
    identity = provider.descriptor().cache_identity()
    corpus = load_corpus(prompts_path)

    elements = [
        LexicalElement(word)
        for word in ("not", "without", "no", "never", "only", "please", "actually", "generally")
    ]
    elements.extend(class_member_elements(load_class("article")))
    interventions = build_interventions(elements)
    by_id = {element.id: element for element in elements}

    repeats = REPEATS
    entries: dict[str, dict[str, object]] = {}
    for intervention in interventions:
        for item in corpus:
            element = by_id.get(intervention.id)
            spans = element.spans(item.prompt) if element else []
            text = ablate(item.prompt, spans).text
            for repeat_index in range(repeats):
                key = fingerprint(identity, None, text, repeat_index)
                if key in entries:
                    continue
                completion = provider.complete(text, None, repeat_index)
                entries[key] = {
                    "text": completion.text,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                }

    cassette_path = write_cassette(
        HERE / "cassette.json",
        entries,
        identity=identity,
        model=provider.model,
        recorded_by=f"examples/negation_qa/build_corpus.py (stopless {__version__})",
        real_model=False,
        note=(
            "SYNTHETIC. Recorded from stopless's bundled deterministic MockProvider — a toy "
            "negation-aware evaluator, NOT a language model. These responses are evidence "
            "that the pipeline runs offline, and evidence of nothing else."
        ),
        base_url=None,
        params=provider.descriptor().params,
    )
    print(f"wrote {cassette_path} ({len(entries)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
