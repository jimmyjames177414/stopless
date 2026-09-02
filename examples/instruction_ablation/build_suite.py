#!/usr/bin/env python3
"""Regenerate ``tasks.jsonl`` and ``cassette.json`` for the instruction-ablation demo.

Run from the repository root::

    python examples/instruction_ablation/build_suite.py

Everything here is **synthetic**: invented vocabulary, an invented instruction file, and
responses recorded from Stopless's bundled deterministic ``MockProvider`` — a toy model,
not a language model. It demonstrates that the measurement runs offline. It is not evidence
about any real agent.

Why this demo is the interesting one
------------------------------------

Every CLAUDE.md / AGENTS.md tool we found is heuristic: it counts lines, spots duplication,
suggests progressive disclosure. One explicitly targets *zero information loss* — the
opposite of asking whether the information did anything. Nobody deletes a line, re-runs the
agent against a task suite, and scores the result.

That is all this is. The instruction file becomes the system prompt, each line, bullet,
heading and section becomes an intervention, and the same runner and the same statistics
that measure a word measure a line.

For the demo to mean anything the toy model has to actually *read* its instructions, so it
does: three of the lines in ``AGENTS.example.md`` change its behaviour and the rest do not.

* "Reply with a single word and nothing else."  → suppresses a trailing justification
* "Write the answer in lowercase."              → without it, answers come back "Yes."
* "If the question contains a negation, ..."    → without it, negation is ignored entirely

Under an ``exact_match`` scorer against lowercase ``yes``/``no``, deleting either formatting
line breaks every answer, and deleting the negation line breaks exactly the negated half of
the suite. The tone section does nothing at all. A tool that works finds that; a tool that
does not, does not.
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
]
CATEGORIES = ["bird", "tool", "mineral", "plant", "vehicle", "fabric", "instrument", "container"]

MOCK_NOISE = 0.02
REPEATS = 5
UNITS = "line,bullet,heading,section"


def build_items() -> list[dict[str, object]]:
    """40 items: 20 plain, 20 negated, so a lost negation rule costs exactly half."""
    items: list[dict[str, object]] = []
    for index in range(40):
        noun = NOUNS[index % len(NOUNS)]
        category = CATEGORIES[index % len(CATEGORIES)]
        other = CATEGORIES[(index + 3) % len(CATEGORIES)]
        negated = index >= 20
        true_case = index % 2 == 0

        target = category if true_case else other
        if negated:
            body = f"Is a {noun} not a {target}?"
            expected = "no" if true_case else "yes"
        else:
            body = f"Is a {noun} a {target}?"
            expected = "yes" if true_case else "no"

        items.append(
            {
                "id": f"task.{index:04d}",
                "prompt": f"Context: A {noun} is a {category}.\nQuestion: {body}",
                "expected": expected,
                "meta": {"negated": negated},
            }
        )
    return items


def main() -> int:
    from stopless.ablate import ablate
    from stopless.corpus import load_corpus
    from stopless.runner import build_interventions
    from stopless.selectors import expand_structural_elements

    instruction_path = HERE / "AGENTS.example.md"
    instruction_text = instruction_path.read_text(encoding="utf-8")

    items = build_items()
    noiseless = MockProvider(noise=0.0, seed=7)
    wrong = [
        item["id"]
        for item in items
        if ("yes" if noiseless.answer(str(item["prompt"]), instruction_text) else "no")
        != item["expected"]
    ]
    if wrong:
        raise SystemExit(
            f"the toy model disagrees with the expected answer on {len(wrong)} item(s): "
            f"{wrong[:10]}. Fix the suite before recording — a control arm that cannot answer "
            f"the questions measures the suite, not the instructions."
        )

    tasks_path = HERE / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    print(f"wrote {tasks_path} ({len(items)} items)")

    corpus = load_corpus(tasks_path)
    elements = []
    for unit in UNITS.split(","):
        elements.extend(expand_structural_elements(unit, instruction_text))

    # Mirror the CLI's span-level dedupe, so the cassette records exactly the arms the demo
    # command will ask for and no more.
    seen: set[tuple[tuple[int, int], ...]] = set()
    deduped = []
    for element in elements:
        signature = tuple((s.start, s.end) for s in element.spans(instruction_text))
        if signature and signature in seen:
            continue
        seen.add(signature)
        deduped.append(element)

    provider = MockProvider(noise=MOCK_NOISE, seed=7)
    identity = provider.descriptor().cache_identity()
    interventions = build_interventions(deduped)
    by_id = {element.id: element for element in deduped}

    entries: dict[str, dict[str, object]] = {}
    for intervention in interventions:
        element = by_id.get(intervention.id)
        spans = element.spans(instruction_text) if element else []
        system = ablate(instruction_text, spans).text
        for item in corpus:
            for repeat_index in range(REPEATS):
                key = fingerprint(identity, system, item.prompt, repeat_index)
                if key in entries:
                    continue
                completion = provider.complete(item.prompt, system, repeat_index)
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
        recorded_by=f"examples/instruction_ablation/build_suite.py (stopless {__version__})",
        real_model=False,
        note=(
            "SYNTHETIC. Recorded from stopless's bundled deterministic MockProvider — a toy "
            "instruction-following evaluator, NOT a language model. Evidence that the "
            "pipeline runs offline, and evidence of nothing else."
        ),
        base_url=None,
        params=provider.descriptor().params,
    )
    print(f"wrote {cassette_path} ({len(entries)} entries, {len(deduped)} elements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
