# Selectors

A **selector** finds spans of text. An **element** is one addressable thing Stopless can
ablate, and maps one-to-one onto a CXS `Intervention`. Three kinds ship in v0.1.

## `lexical:<word>` — one word or phrase, every occurrence

```bash
stopless analyze prompts.jsonl --words "not,without,as far as I know"
```

- **Case-insensitive.** `Not` at the start of a sentence and `not` mid-sentence are the same
  element. Deleting a sentence-initial capitalised word promotes the next word's capital.
- **Word boundaries.** `lexical:not` does not match inside `nothing`, `knotted` or `don't`.
- **Contraction suffixes.** A term that is itself a suffix (`n't`, `'ve`, `'s`) drops the
  *left* boundary, because its left neighbour is a word character by definition. The rule is
  mechanical: a boundary assertion is added only on a side whose outermost character is a
  word character.
- **Phrases.** Whitespace inside a term matches any run of whitespace, so
  `as far as I know` still matches across a line break.
- **Literal.** `c++` matches `c++`; regex metacharacters are escaped.

## `class:<name>` — a lexical class

Eight classes ship in `data/lexical_classes/`: `negation`, `exception`, `hedging`,
`politeness`, `filler`, `temporal`, `modal`, `article`.

```bash
stopless analyze prompts.jsonl --classes negation,filler
```

**`--classes` expands a class into one element per member.** Measuring `negation` as a single
blob tells you the class matters; it does not tell you that `not` carries almost all of it,
and an anti-stopword finding is a statement about a *word*. Add `--class-aggregate` to also
measure the whole class as one intervention — the "what does removing all negation cost me?"
question.

The class files are **data, not code**, and live outside `src/` deliberately. See
`CONTRIBUTING.md` for the format; adding a class or a language is a one-file change.

Some members are regexes rather than literals, which is how `negation` covers the `n't`
suffix (both straight and typographic apostrophes). Those become `pattern:<label>` elements.

### Why `only` is in `exception` and `just` is in `filler`

"Just check the logs" and "only check the logs" are different instructions. Splitting them
across classes is the point: `exception` collects scope and exclusivity markers, the words
that carve a hole in a rule, and `filler` collects discourse particles. Conflating them would
hide the effect the project exists to surface.

## `structural:<unit>[<index>]` — by document structure

Eight units: `sentence`, `paragraph`, `line`, `bullet`, `heading`, `section`, `example`,
`constraint`. Element `structural:line[3]` is the fourth line in document order.

```bash
stopless instructions AGENTS.md --suite tasks.jsonl --units line,bullet,heading,section
```

| Unit | What it matches |
|---|---|
| `line` | every non-blank line, including its trailing newline |
| `bullet` | lines beginning `-`, `*`, `+`, `•`, `1.` or `1)` |
| `heading` | markdown ATX headings, `#` to `######`, the heading line alone |
| `section` | a heading **plus everything up to the next heading of the same or higher level** |
| `paragraph` | blocks separated by blank lines |
| `sentence` | split on `.!?` followed by whitespace, with a short abbreviation list |
| `example` | fenced code blocks, and lines beginning `e.g.` / `For example` / `Example:` |
| `constraint` | lines containing a normative modal: must, never, always, shall, do not, required, mandatory, prohibited, only if |

**These are heuristics, and they are regexes, not a parser.** Sentence splitting knows about
a dozen abbreviations and nothing more. `example` and `constraint` are keyword matches. They
are good enough for markdown instruction files, which is what they exist for, and they will
mis-split prose a real parser would handle.

### Index stability matters

For `stopless instructions` the ablated document is the *same file* for every task in the
suite, so `structural:line[3]` means one specific line and aggregating across the suite is
meaningful. The report prints the line's text next to its index.

For `stopless analyze` the document is a different prompt for every item, so
`structural:sentence[1]` means "whatever the second sentence of this item happens to be".
That only aggregates meaningfully across a corpus with a shared layout, and the runner emits
a warning saying so rather than averaging it silently.

### Overlapping units are deduplicated

`--units line,bullet,heading` produces three names for the same deletion whenever a line is a
bullet or a heading. `stopless instructions` drops elements whose spans on the target document
are identical, keeping the first in unit order. Measuring the same deletion twice does not
make it truer; it inflates the multiplicity correction and clutters the table.

## Raw element specs

Anything in a report can be fed back in:

```bash
stopless analyze prompts.jsonl --elements "lexical:not,class:negation,structural:sentence[0]"
```

Round-tripping matters because `signal-map.json` records element ids, and re-running a subset
of a previous run should not mean re-deriving them by hand.

## What is not here

- **No automatic discovery.** v0.1 ablates elements you declare. N-gram mining to *propose*
  elements is on the `help-wanted` list.
- **No syntactic selectors** — no "every prepositional phrase", no dependency-tree units.
  That needs a parser and a parser dependency, and neither has earned its place yet.
- **No `removable: false` marking.** CXS's `ContextUnit` supports pinning a unit that must
  never be deleted (the user's actual question, say). Stopless v0.1 ablates spans rather than
  addressing a unit tree, so nothing consumes it. The schema is vendored anyway.
