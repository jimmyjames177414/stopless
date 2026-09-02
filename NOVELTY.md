# NOVELTY.md — Stopless

Novelty gate completed 2026-09-02, before any code was written. Every claim below is sourced.
Where prior art beat us to something, this document says so plainly.

---

## 1. Problem

Classical NLP answered "which words don't matter?" with a fixed, hand-made, model-agnostic
stopword list. Modern LLM practice inherited the *instinct* — trim the filler, shorten the
prompt — without ever measuring it. Nobody knows, for a given model and task, which parts of a
prompt can actually be deleted. Worse, the classical lists delete `not`, `without`, `unless`,
`except` and `only` — plausibly the highest-leverage tokens in the whole prompt.

## 2. Existing closest projects

### Prompt compression — measures importance by *proxy*
- **LLMLingua / LongLLMLingua** ([arXiv:2310.05736](https://arxiv.org/abs/2310.05736)) and
  **LLMLingua-2** ([arXiv:2403.12968](https://arxiv.org/abs/2403.12968)), Microsoft. Importance
  from small-LM perplexity, information entropy, or a GPT-4-distilled token classifier.
- **Selective Context** — self-information.
- Goal in every case: **a cheaper working prompt**, not a measurement of behaviour.

### Attribution — does use real ablation
- **ContextCite** ([arXiv:2409.00729](https://arxiv.org/abs/2409.00729), MIT, NeurIPS 2024).
  Random context ablations plus a linear surrogate model: *"if a part of the context actually led
  to a particular generated response, then removing it should substantially affect this
  response."* **This is the closest prior art and it must be cited prominently.**
- **TokenSHAP**, **AttriBoT** — token/word-level attribution scored against model output or
  generation probability.

### Classical stopwords
- NLTK, spaCy, scikit-learn, [stopwords-iso](https://github.com/stopwords-iso/stopwords-iso).
  Fixed lists, no model, no task, no measurement.

### Function-word sensitivity findings
- **LLM-Microscope** ([arXiv:2502.15007](https://arxiv.org/abs/2502.15007)) — removes
  punctuation, stopwords and articles; reports the effect on MMLU and BABILong.
- **Syntactic Framing Fragility** ([arXiv:2601.09724](https://arxiv.org/abs/2601.09724)) —
  quantifies negation fragility, proposes a CI/CD metric, but for *decision consistency under
  rephrasing*, not deletion safety.

### Agent instruction-file tooling
- CLAUDE.md / AGENTS.md optimizers found are **heuristic**: line counts, duplicate detection,
  progressive disclosure. One explicitly targets *zero information loss* — the opposite of
  measuring whether the information did anything.

## 3. Exact overlap

- **Ablation as a technique for prompt importance is not new.** ContextCite does it properly and
  first.
- **Removing stopwords/articles/punctuation and measuring** has been published (LLM-Microscope).
- **Negation fragility in LLMs** is an established finding, not our discovery.
- **Trimming prompts for cost** is a crowded, mature space (LLMLingua family).

## 4. Exact differentiation

Each of the following was searched for specifically and not found:

1. **Word- and phrase-level ablation scored against a real task metric.** Everything that ablates
   at word granularity (ContextCite, TokenSHAP, AttriBoT) scores against *model output or
   generation probability*. Everything that scores against a *real task metric* ablates whole
   components. **Nothing does both.** This is the core claim.
2. **A durable, reusable per-element artifact.** Every attribution tool found is per-query: run
   it, get an explanation, throw it away. Nothing emits a persisted, version-controllable,
   diffable "for model M on task T, these elements are safe to delete" list.
3. **Cross-model deletability comparison.** LLMLingua scores with a *proxy* LM, not the served
   model. No published side-by-side of "word W is safe on model A but not model B" — which is
   the entire meaning of *model-specific* stopwords.
4. **Scope-and-exception words as a measured class.** `not` is well studied. `unless`, `except`,
   `only`, `without`, `before` as a class, with measured deletion effects: not found.
5. **The anti-stopword as an operational guard**, not just a finding: warning you that you are
   about to delete a token this model is disproportionately sensitive to.
6. **Ablation applied to agent instruction files.** Nobody deletes a line from a CLAUDE.md,
   re-runs the agent on a task suite, and scores it. Every existing tool is heuristic.
7. **The term "anti-stopword" appears unclaimed in the LLM space.**

## 5. Why someone would use this instead

- You want to know what your prompt actually needs, for *your* model, measured — not guessed.
- You have a 400-line CLAUDE.md and no idea which lines earn their tokens.
- You want a reusable artifact you can commit and diff across model releases, not a one-off
  explanation.
- You want to be warned before deleting something that looks like filler and isn't.

## 6. Research questions this makes askable

1. How much do classical stopword lists and measured LLM element importance actually disagree?
2. Is the disagreement concentrated in negation and exception words, as hypothesised?
3. Does deletability transfer across models, or is it genuinely model-specific?
4. Do bigger models become *more* or *less* sensitive to function-word deletion?
5. What fraction of a typical production system prompt is measurably inert?
6. Does an element's importance depend more on the model or on the task?

## 7. Claims we MUST NOT make

| Forbidden claim | Why it is false | Source |
|---|---|---|
| "First to measure prompt token importance" | LLMLingua family, ContextCite, TokenSHAP | arXiv:2310.05736, 2409.00729 |
| "First to use ablation to find what matters in context" | ContextCite | arXiv:2409.00729 |
| "First to show stopword removal affects LLMs" | LLM-Microscope | arXiv:2502.15007 |
| "We discovered that LLMs are sensitive to negation" | Long-established | arXiv:2601.09724 |
| "This compresses your prompts better than LLMLingua" | Different objective; we do not benchmark compression | — |
| "My stopword list is widely cited / influential / the standard" | Only ONE academic citation is verified. Overstating it is exactly the kind of unearned claim this document exists to prevent | see below |

Also banned: "first ever", "revolutionary", "solves prompt engineering".

### On the author's stopword history — verified, and bounded

This is real and it is the project's framing. Verified 2026-09-02 via the GitHub API:

- Gist [`sebleier/554280`](https://gist.github.com/sebleier/554280), *"NLTK's list of english
  stopwords"*, created 2010-08-27 — **78 comments, 64 forks**.
- Comment **3126707** by `jimmyjames177414`, **2020-01-03**, **11,017 characters**, opening
  *"I took everyone's beautiful work and compiled a complete list of English stopwords"* —
  [permalink](https://gist.github.com/sebleier/554280?permalink_comment_id=3126707).
- Cited in *Sentiment Analysis of Crypto Coin on Twitter Data Using Text Mining Method with
  K-Means Clustering*, ResearchGate, 2024-04-30, as `[10] Jimmyjames177414, "Complete list of…"`.

**Permitted:** "I compiled one of the most-copied English stopword lists on GitHub, and it has
been cited in published research." Always with the permalink.

**Not permitted:** a citation count, "widely cited", "influential", "the standard list", or
calling it a repo/library rather than a comment on a widely-forked gist.

The framing is deliberately self-implicating: the person who published a big list of words to
throw away is now measuring whether throwing them away was ever a good idea. That is a stronger
and more honest hook than any novelty claim.

## 8. Recommendation

**GO.**

The differentiation is narrower than the original brief assumed — ContextCite already does real
ablation, and it must lead the prior-art section rather than be buried. But the surviving
white space is real and specific: **task-metric-scored, word-level, corpus-aggregated, reusable,
and applied to agent instruction files.**

**Two competitive risks, both material:**
1. First-party tooling on the CLAUDE.md surface is moving. If a vendor ships an *empirical*
   rightsizing feature, differentiator #6 narrows sharply.
2. Two independent 0-star prompt-ablation repos appeared in **August 2026**. Convergent
   independent arrival means the idea's time has come — and that the window is not wide.
