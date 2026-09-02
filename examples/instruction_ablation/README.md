# instruction_ablation — ablating an agent instruction file

```bash
stopless instructions examples/instruction_ablation/AGENTS.example.md \
  --suite examples/instruction_ablation/tasks.jsonl \
  --cassette examples/instruction_ablation/cassette.json \
  --repeats 5
```

No API key. No network. The output is in the [project README](../../README.md), and
[docs/instruction-files.md](../../docs/instruction-files.md) explains how to read it.

## ⚠️ Everything here is synthetic

- **`AGENTS.example.md`** — an invented instruction file for a made-up yes/no answering task.
- **`tasks.jsonl`** — 40 invented items, 20 of them negated.
- **`cassette.json`** — 3 800 recorded responses from Stopless's bundled `MockProvider`,
  **a deterministic toy model, not a language model** (`"real_model": false`).

## Why this demo exists

Per [NOVELTY.md](../../NOVELTY.md), this is the most defensible feature in the repository.
Every `CLAUDE.md` / `AGENTS.md` optimiser we found is heuristic — line counts, duplicate
detection, progressive disclosure — and one explicitly targets *zero information loss*, the
opposite of measuring whether the information did anything. **Nobody deletes an instruction,
re-runs the agent on a task suite, and scores it.**

For the demo to mean anything, the toy model has to actually *read* its instructions. It does.
Three lines in `AGENTS.example.md` change its behaviour and the rest do not:

| Line | What it controls | Cost of deleting it |
|---|---|---|
| `- Reply with a single word and nothing else.` | suppresses a trailing justification | −97pp |
| `- Write the answer in lowercase.` | without it, answers come back `Yes.` | −97pp |
| `- If the question contains a negation, resolve it before answering.` | without it, negation is ignored entirely | −47.5pp |

Under an `exact_match` scorer against lowercase `yes`/`no`, deleting either formatting line
breaks every answer, and deleting the negation line breaks exactly the negated half of the
suite — which is why its effect is almost exactly half. The `## Tone` section does nothing at
all.

That is a checkable ground truth: a tool that works finds it, and a tool that does not, does
not.

## Regenerating it

```bash
python examples/instruction_ablation/build_suite.py
```

The script verifies the toy model answers every item correctly under the *unablated*
instruction file before recording anything, and refuses to write a cassette otherwise.

## Things worth noticing in the output

- **`section[0]` is the H1**, so its section is the whole file. Deleting everything costs 97
  points, which bounds what the file is worth in total.
- **`section[1]` (`## Output format`) costs the same as the two bullets inside it** — the rest
  of the section is packaging.
- **The token delta is on every row.** `section[1]` buys 97 points for 47 tokens;
  `section[0]` buys the same 97 for 177.
- **`line[2]` (`## Output format`, the heading alone) shows no detectable cost**, while the
  section it names costs everything. Note the run does not *certify* the heading as free — at
  40 items it lands in `task-dependent`, like every other inert line here.
- **Everything in `## Tone` is `task-dependent` at 40 items** — not proven worthless, but not
  earning its place either. The run tells you to widen it rather than letting you conclude
  either way.

## Doing this to your own instruction file

The two things that decide whether the run tells you anything:

1. **The scorer must be sensitive to what the instructions control.** A rule about lowercase
   output is genuinely free under a case-insensitive scorer.
2. **The suite must exercise the instructions.** A negation rule is unmeasurable on a suite
   with no negation in it.

Start with `--units section` to find where the value is, then drill in with `--units line`.
And always `--dry-run` first: every arm changes the system prompt, so nothing is reusable and
the grid is `lines × items × repeats`.
