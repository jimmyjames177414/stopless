# Documentation

Start with the [project README](../README.md) — it has a working example in the first
screenful.

| Page | What it covers |
|---|---|
| [selectors.md](selectors.md) | What can be ablated: words, lexical classes, structural units. Their matching rules and their heuristics' limits. |
| [ablation.md](ablation.md) | How deletion damage is repaired, why the control arm is never repaired, and why the length confound is reported rather than solved. |
| [statistics.md](statistics.md) | The seven binding reporting rules, the bootstrap, the permutation test, Holm, and both minimum detectable effects. |
| [classification.md](classification.md) | The six bands, why they come from the interval, and the rule-of-three guard on degenerate intervals. |
| [instruction-files.md](instruction-files.md) | `stopless instructions` — ablating a `CLAUDE.md` / `AGENTS.md` against a task suite. |
| [../schemas/README.md](../schemas/README.md) | CXS v0.1 conformance and the two Stopless extension fields. |
| [../data/reference_stopwords/README.md](../data/reference_stopwords/README.md) | Where the bundled stopword list came from, and how to verify it yourself. |
| [../NOVELTY.md](../NOVELTY.md) | Prior art, what is genuinely new, and the claims this project must not make. |

The two `examples/` directories each have their own README and ship the script that generated
their data.

## Reading order for someone evaluating the project

1. **[../NOVELTY.md](../NOVELTY.md)** — what is new here and what is not. It names the prior
   art that does the same thing and says where it got there first.
2. **[classification.md](classification.md)** — the interval-not-point-estimate rule is the
   one design decision the tool stands or falls on.
3. **[statistics.md](statistics.md) § What is not modelled** — the parts that are not covered.
4. **[../README.md](../README.md) § Honest limitations.**
