# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Results no longer hold the path of your home folder.** `signal-map.json`, `report.json`
  and `report.md` wrote the full path of the stopword list, also of the bundled one, and
  `manifest.json` the full path of a corpus given by absolute path. They now hold the file
  name, or the path below the folder you ran in. A home folder inside a `--script-command`
  is written as `~`. So is one in a model's answer in `trials.jsonl` and `outcomes.jsonl`: there
  the file differs from what the model said in that one place. **Look through the result files
  you already committed:** `signal-map.json`, `report.json`, `report.md` and `manifest.json`.
- **The bundled NLTK list is NLTK's own list now: 198 words, not 179.** The 19 that were
  missing are contractions such as `i'm` and `they've`. An element that is one of them can now
  be an `anti-stopword`; no other finding changes.
- **The terminal map names the findings that are not significant.** A word could stand under
  ANTI-STOPWORDS on five notes while its corrected p-value was 0.50, and only `report.md`
  said so. The bands themselves are unchanged.
- **The observed MDE of an element whose items all gave the same difference is `n/a`**, not
  0.0pp, and such elements no longer pull down the median MDE.
- A word class whose every word is on the reference list no longer stands under "not on the
  reference stopword list". It can be an `anti-stopword` like any word on the list.
- A run answered from the cache says "prompt tokens 0 (nothing was sent)" instead of naming
  the provider as the source of that zero.
- "1 repeats" is "1 repeat".
- On Windows a `--script-command` with a path in it, such as `C:\tools\python.exe`, runs. Its
  backslashes were taken away, and the command was not found.
- Piped output on Windows no longer stops with "'charmap' codec can't encode character".

## [0.1.0] - 2026-09-02

First release. Pre-1.0: the CLI surface and the `signal-map.json` shape may change.

### Added

- **`stopless analyze`**: ablate declared elements from a prompt corpus and measure the
  effect on a real task metric, against a mandatory `noop` control arm.
- **`stopless instructions`**: ablate an agent instruction file (`CLAUDE.md`, `AGENTS.md`, a
  system prompt) by line, bullet, heading and section against a task suite.
- **`stopless power`**: minimum detectable effect for a proposed design, before any money is
  spent.
- **`stopless report`**: re-render a finished run without calling anything.
- **Selectors**: `lexical:<word>` (phrases and contraction suffixes included), `class:<name>`
  expanded to its members, and eight structural units (`sentence`, `paragraph`, `line`,
  `bullet`, `heading`, `section`, `example`, `constraint`).
- **Lexical classes as data**: eight YAML files under `data/lexical_classes/`, deliberately
  outside `src/` so contributing a class or a language is a one-file change.
- **Ablation damage repair**: whitespace, orphaned punctuation, sentence-initial capital
  promotion, plus `--ablation-mode delete|mask` and a token delta printed beside every effect.
- **Statistics** per CXS v0.1: paired differences by item, 95% percentile bootstrap
  resampling *items*, sign-flip permutation p-values (exact by enumeration up to 16 items),
  Holm multiplicity correction, and an observed MDE so null results are interpretable.
- **Six interval-aware bands**, including `anti-stopword` = `must-keep` ∩ a named reference
  stopword list. A band is never assigned from a point estimate, enforced by the type system
  and by test.
- **Providers**: any OpenAI-compatible `/v1/chat/completions` endpoint, a deterministic
  offline `MockProvider`, and cassette record/replay.
- **Cost control**: content-addressed response cache, `--dry-run` with an exact call count,
  `--max-calls` hard stop. Token totals count only requests actually sent, so they share a
  denominator with the call count; `--dry-run` separately reports what a cold run would send.
- **CXS v0.1 output**: `manifest.json`, `interventions.json`, `trials.jsonl`,
  `outcomes.jsonl`, `report.json`, `report.md`, plus `signal-map.json`, the durable,
  committable artifact, which carries its own caveats.
- **Scorers**: `exact_match`, `contains`, `numeric_tolerance`, `json_field`, `regex`, `script`.
- Two offline demos with the scripts that generate them, and 348 tests that run with no API
  key and no network.

### Deliberately not included

Documented as gaps rather than shipped as stubs (SHARED-FOUNDATION D10). An LLM-judge scorer,
automatic n-gram element discovery, interaction effects between elements, cross-model
consistency reports, and local HuggingFace model support without an HTTP server.

### Notes

- The bundled NLTK stopword list was transcribed by hand rather than downloaded. See
  `data/reference_stopwords/README.md` for a one-line command to verify it.
- Both demo corpora and both cassettes are synthetic, recorded from a deterministic toy
  model. They demonstrate that the pipeline runs; they say nothing about any real model.

[Unreleased]: https://github.com/jimmyjames177414/stopless/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jimmyjames177414/stopless/releases/tag/v0.1.0
