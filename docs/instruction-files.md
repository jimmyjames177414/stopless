# Ablating an agent instruction file

```bash
stopless instructions AGENTS.md --suite tasks.jsonl \
  --model qwen3:8b --base-url http://localhost:11434/v1 \
  --units line,bullet,heading,section --repeats 5 --out results/
```

You have a 400-line `CLAUDE.md` and no idea which lines earn their tokens. Every tool that
offers to help is **heuristic**: it counts lines, spots duplication, suggests progressive
disclosure. One popular one explicitly targets *zero information loss* — the exact opposite of
asking whether the information did anything.

Stopless deletes a line, re-runs the agent against a real task suite, and scores the result.
That is the whole idea, and it is nearly free to build because it reuses the structural
selectors and the same runner that ablate words.

## How it differs from `analyze`

| | `analyze` | `instructions` |
|---|---|---|
| What is ablated | each item's prompt | the instruction file, used as the system prompt |
| Per-item variation | the ablated text differs per item | the ablated text is the *same* for every item |
| Element identity | `structural:line[3]` means a different line per item | `structural:line[3]` means one specific line |
| Default elements | none — you pass `--words` / `--classes` | every line, bullet, heading and section |

That second row is why the feature works. Because the ablated document is shared across the
suite, aggregating `structural:line[3]` over 40 tasks is measuring one thing 40 times.

## What the suite needs to be

A JSONL file of tasks the agent should get right:

```json
{"id": "task.0001", "prompt": "…the user's actual request…", "expected": "…"}
```

Two things decide whether the run tells you anything:

**The scorer has to be sensitive to what the instructions control.** If a line says "answer in
lowercase" and your scorer is case-insensitive `contains`, deleting that line will correctly
measure as free — because for your scorer it *is* free. Use `exact_match` when format matters,
`json_field` when structure matters, `script` when correctness is complicated.

**The suite has to exercise the instructions.** A rule about handling negation is unmeasurable
on a suite with no negation in it, and will come back `low-information` for a reason that has
nothing to do with the rule's value. Build the suite from tasks the file was written to
handle.

## Reading the output

From the bundled synthetic demo (`examples/instruction_ablation/`, a toy model — see the
example's README):

```
MUST KEEP
  line[3] '- Reply with a single word and nothing…'       -97.0pp  [-99.0, -94.5]         ~-13    40
  line[4] '- Write the answer in lowercase.'              -97.0pp  [-99.0, -94.5]         ~-11    40
  section[0] '# Agent instructions: closed-question a…'   -97.0pp  [-99.0, -94.5]        ~-177    40
  section[1] '## Output format - Reply with a single…'    -97.0pp  [-99.0, -94.5]         ~-47    40
  line[8] '- If the question contains a negation,…'       -47.5pp  [-63.0, -31.5]         ~-20    40
```

- **`section[0]` is the H1**, so its section is the whole file. Deleting everything costs 97
  points, which **bounds what the file is worth in total** — a useful sanity anchor. If your
  whole-file effect is small, the file is not doing much.
- **`section[1]` costs the same as the two bullets inside it**, so the section's value is
  entirely those two lines and the rest of it is packaging.
- **The token delta is on every row.** `section[1]` buys its 97 points for 47 tokens;
  `section[0]` buys the same 97 points for 177. That is the trade the whole exercise is for.
- **Everything in the `## Tone` section landed in `task-dependent`** at this N — not proven
  worthless, but not earning its place either.

## Cost

The grid is `lines × items × repeats`, and unlike word ablation almost nothing is reusable:
every arm changes the system prompt, so no item can reuse the control response. A 40-line file
against a 50-item suite at 5 repeats is 10 250 calls including the control.

Always dry-run first:

```bash
stopless instructions AGENTS.md --suite tasks.jsonl --model qwen3:8b --dry-run
```

Ways to make it affordable:

- **`--units section` first**, then drill into the sections that mattered with
  `--units line`. Sections are far fewer and tell you where to look.
- **`--items N`** to prototype on a slice of the suite.
- **A local model.** Ollama makes the whole thing free, and deletability is a property of the
  model, so measure the model you actually ship.
- **The cache.** Re-running with a different scorer costs nothing — outcomes are stored
  separately from trials precisely so a run can be re-scored.

## Honest caveats specific to this mode

- **A line's measured value depends on every other line.** Deleting the negation rule matters
  only because the file has no other rule covering negation. These are single-element effects
  and the file is not a sum of them.
- **Deleting a line shortens the system prompt**, and length changes behaviour. The token delta
  is printed for exactly this reason. `--ablation-mode mask` partly controls for it.
- **`section` and `line` overlap.** They are deduplicated when their spans are identical, but a
  section's effect and its constituent lines' effects are not independent tests, and Holm
  treats them as if they were — which is conservative, not wrong, but worth knowing.
- **A result is about one model.** A line that a small local model needs may be redundant for a
  larger one. That is a genuinely interesting question and Stopless v0.1 will not answer it for
  you: cross-model comparison is on the `help-wanted` list.
