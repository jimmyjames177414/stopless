# Ablation and the damage it causes

Deleting a word leaves wreckage. Double spaces, a comma with nothing before it, a sentence
starting in lower case, a bullet with no text. A model handed that text is being asked a
different question — *"can you cope with malformed input?"* — and not the one Stopless means
to ask, which is *"do you need this word?"*

Every effect measured on unrepaired text is contaminated by the malformation. So repair is
not cosmetic; it is what makes the measurement mean what it says.

## What happens to a deletion

1. **The span is widened to swallow one adjacent run of horizontal whitespace.** Preferring
   the right side, so `Do not stop` → `Do stop`; falling back to the left when the word is
   followed by punctuation or a newline, so `Stop actually.` → `Stop.`

   This is done at the cut, not by a global whitespace collapse, because a global collapse
   cannot tell a separator it created from indentation the author wrote — and gets code blocks
   wrong every time.

2. **Sentence-initial capitals are promoted.** If the deleted span started a sentence *and*
   was capitalised, the next word takes the capital: `Actually the file is here.` →
   `The file is here.` This is done by rewriting the source *before* the cut, so every offset
   stays valid; uppercasing never changes a string's length.

3. **The repair cascade runs.** Space before sentence punctuation; punctuation left doubled up
   (`, .` → `.`); commas stranded at a line start or after other punctuation
   (`Question:, is …` → `Question: is …`); a list marker whose content is now gone; trailing
   whitespace per line; three or more consecutive newlines collapsed to two.

4. **Both hashes are recorded.** `raw_sha256` before repair, `repaired_sha256` after, in every
   trial's `ablation` record, so what was actually sent is auditable.

## What repair deliberately does not do

**It does not fix grammar or sense.** Removing `not` from "do not delete" yields "do delete",
which is well-formed and means the opposite. That is the *point*, and repairing it would
destroy the measurement.

**It does not touch anything it did not have to.** Rules that looked useful but could corrupt
undamaged input were dropped rather than tuned:

| Tempting rule | Why it was dropped |
|---|---|
| collapse every `[ \t]{2,}` | re-indents code blocks; eats the two spaces PEP 8 wants before an inline comment |
| collapse `::` → `:` | breaks C++ and Python annotations |
| delete empty `()` | breaks a zero-argument call |
| delete empty `""` | breaks an empty string literal |
| strip a space after `(` | `foo( a )` is a style, not damage |

The governing property is that **`repair(clean_text) == clean_text`**, checked by
`tests/test_ablate.py::test_repair_is_a_noop_on_clean_text` over prose, markdown, Python and
C++ samples.

That property matters because **only the ablated arm is repaired.** The control arm is passed
through byte-identical — repairing it too would mean the two arms differ by more than the
deletion. So if repair is *not* a no-op on a prompt, the arms differ in layout as well as
content, and the effect on that item is contaminated. `repair_would_alter()` detects exactly
that, and the runner emits a warning naming the item instead of silently accepting it.

## The length confound, which is not solved

Removing text shortens the prompt, and length alone changes model behaviour. Some part of any
measured effect is attributable to the prompt simply being shorter.

`--ablation-mode mask` substitutes a neutral placeholder (`____` by default, one per removed
word) instead of deleting:

```bash
stopless analyze prompts.jsonl --ablation-mode mask --mask-token "____"
```

This holds **word count** constant. It does not hold token count constant — one mask token
stands in for a word however long that word was — and it certainly does not hold attention
mass constant. It is a partial control, and calling it anything more would be dishonest.

What Stopless does instead of claiming a fix:

- the report prints a **token delta beside every effect**, so the confound is visible rather
  than assumed away;
- the delta is marked `~` when it comes from the built-in estimator rather than provider
  usage accounting, so a guess is never mistaken for a measurement;
- the ablation mode is recorded in `manifest.json`, `report.json` and `signal-map.json`, so a
  published result always says which one produced it.

**Reading a mask-mode run against a delete-mode run of the same corpus is the closest v0.1
gets to isolating the length effect**, and even that conflates "the words are gone" with "the
words are replaced by something meaningless".

## Token estimation

When a provider reports no usage (the mock and cassette providers do not), token counts come
from a heuristic: one token per punctuation mark, one per four characters of each word. It is
an estimate, it is marked `~` everywhere it appears, and `manifest.json` records
`totals.tokens_source: "estimated"`.

Where the provider does report usage, the real numbers are used and the source says
`provider_usage`.

**Token totals count only what was actually sent.** They share a denominator with
`model_calls`, so a run whose cache served everything reports `0 model calls` and `0 prompt
tokens` rather than a call count of zero beside a six-figure token figure. Arms that reused
the control response, and requests served from cache, cost nothing and are counted as
nothing.

`stopless --dry-run` answers the other question — what a *cold* run would send. It counts
**distinct** requests, because two arms that produce identical prompt text are paid for once
when the cache is on. Passing `--no-cache` re-sends those, so an uncached run legitimately
makes more calls than the dry run predicted.
