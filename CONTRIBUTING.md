# Contributing to Stopless

Thanks for looking. This project is small and the bar for a useful contribution is low —
the single most valuable thing you can add is a **word list**, and that is a one-file change
in YAML.

## The easiest useful contribution: a lexical class

`data/lexical_classes/*.yaml` are plain data. They live outside `src/` deliberately: adding
a class, a word, or a language should never require reading Python.

```yaml
name: causal
description: Words that assert a causal relation between two claims.
notes: |
  Optional. Explain any judgement calls — which words you left out and why is the most
  useful thing in a class file.
words:
  - because
  - therefore
  - hence
  - as a result
patterns:
  - label: "'cause"
    regex: "['’]cause"
    description: Informal contraction of "because".
```

Rules:

- The `name` must match the filename.
- `words` entries match literally, case-insensitively, with word boundaries. Whitespace
  inside an entry matches any run of whitespace, so `as a result` matches across a line break.
- `patterns` entries are raw regexes, for things a literal cannot express: a suffix, an
  inflection family, a typographic apostrophe variant.
- **Quote anything YAML might read as a boolean.** `no`, `yes`, `on`, `off`, `y` and `n` all
  parse as booleans in YAML 1.1. `"no"` is a negation word this project cares about a great
  deal, so it must be quoted. You will get an error naming the fix if you forget.
- Duplicates within a class are rejected. Across classes they are fine — `only` is a scope
  word and `just` is a filler word, and keeping them apart is the point.

Then add a line to `tests/test_selectors.py::TestLexicalClasses` if your class has an
interesting edge case, and you are done.

### Adding a language

Same shape. Name the file `<class>_<lang>.yaml` (`negation_de.yaml`) and say in `notes`
which variety you are describing. Non-English classes are wanted and none ship yet.

### Adding a reference stopword list

Wanted, with conditions, because the `anti-stopword` band is an intersection with these
files and their contents change results. See `data/reference_stopwords/README.md`. You need
a redistribution-compatible licence, a named upstream source, and a **reproducible fetch
command in that README**, so the next person does not have to trust a transcription.

## Other good first issues

- Improve punctuation repair for a specific edge case in `src/stopless/ablate.py`. Add the
  case to `tests/test_ablate.py` first — and check it against
  `test_repair_is_a_noop_on_clean_text`, which is the property any new rule must not break.
- Add a scorer in `src/stopless/scorers/`. Version it (`mything:v1`).
- Improve a structural selector's heuristic in `src/stopless/selectors/structural.py`.

## Larger things we want help with

Tracked as `help-wanted`:

- **An LLM-judge scorer**, with the confound controls it needs. This is not a small job: the
  judge is itself sensitive to the words being ablated, so a naive judged ablation measures
  the judge and the subject at the same time. It needs its own control arm and a design
  argument, which is why v0.1 does not ship one.
- **Automatic element discovery** — n-gram mining to propose elements rather than requiring
  them to be declared.
- **Interaction effects.** Removing `not` and `without` together is not the sum of their
  separate effects, and v0.1 does not measure that.
- **Cross-model consistency reports.** "Word W is safe on model A but not on model B" is the
  entire meaning of *model-specific* stopwords and nobody has published it.

## Development

```bash
git clone https://github.com/jimmyjames177414/stopless && cd stopless
uv venv && uv pip install -e ".[dev]"

uv run pytest -m "not live"          # the whole suite, no API key, no network
uv run ruff check . && uv run ruff format .
uv run mypy --strict src/
```

CI runs exactly those four commands on Python 3.10–3.13 with **no secrets configured at
all**. If a test needs a live endpoint, mark it `@pytest.mark.live` and it will be
deselected by default.

### House rules

**No test may require an API key or a network connection.** Use `MockProvider` (deterministic,
seeded, offline) or a cassette.

**Never present a synthetic fixture as a measurement.** Every cassette carries a `_meta`
block with a `real_model` flag, and the report prints its provenance verbatim. If you record
a cassette from a mock, `real_model` is `false`. This is the rule the whole project's
credibility rests on.

**No invented numbers, anywhere.** Every number in a README or a doc must be reproducible by
a command in that same file, or explicitly labelled synthetic or illustrative.

**Statistics changes need a hand-computable test.** `tests/test_stats.py` checks against
worked examples — Holm on a four-value case, the exact permutation p-value for n=3, the a
priori MDE arithmetic spelled out line by line. A statistics bug produces a plausible number
that is wrong, which is worse than an obviously broken one, so please do not add a test that
asserts the implementation agrees with itself.

**A band is never assigned from a point estimate.** If you touch `src/stopless/classify.py`,
`tests/test_classify.py::TestNeverFromAPointEstimate` is not negotiable.

`mypy --strict` and `ruff` must pass. `RUF001`–`RUF003` are disabled on purpose: the
statistics docstrings use real mathematical typography, and ASCII-ising `−`, `·`, `α` and `√`
would make the methodology harder to read.

## Reporting a result you got from a real model

Very welcome, and please include the `signal-map.json`. It records the model, the corpus
hash, the scorer, N, repeats, the ablation mode, the reference stopword list, and the
caveats — everything needed to know what the number means. A screenshot of the terminal map
without it is not enough to act on.

## Code of conduct

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
