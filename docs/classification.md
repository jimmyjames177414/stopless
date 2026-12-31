# Classification: the six bands

A band is assigned from the **confidence interval**, never the point estimate. This page is
the reasoning behind that; `src/stopless/classify.py` is the implementation and
`tests/test_classify.py` is the enforcement.

## The cascade

Evaluated in order. It is a total function: every interval gets exactly one band.

| # | Rule | Band |
|---|---|---|
| 1 | interval entirely below −3pp | `must-keep`, or `anti-stopword` if the element is on the reference stopword list |
| 2 | interval entirely above +3pp | `removal-helps` |
| 3 | interval entirely inside ±1pp | `safe-to-remove` |
| 4 | interval entirely inside ±3pp | `low-information` |
| 5 | anything else | `task-dependent` |

Thresholds are `--safe-pp` (default 1.0) and `--material-pp` (default 3.0). `--wide-pp`
(default 6.0) only chooses the wording of the advice printed under a `task-dependent`
result, "widen the run" versus "the sign is not settled", and never assigns a band.

## Why the interval and not the point estimate

An element measured at −18pp with an interval of `[-40, +4]` has a decisive-looking midpoint
and an underpowered measurement behind it. Calling it `must-keep` would be an assertion the
data does not support. Calling it `task-dependent` and telling the user to widen the run is
the honest answer.

The reverse is just as important. An element measured at −0.1pp with an interval of
`[-9, +8.8]` looks free and is not; it is unmeasured.

Two elements with **identical point estimates** can therefore get different bands, and that
is the entire idea:

```python
classify(estimate(point=0.0, ci=[-0.4, +0.4]))  # safe-to-remove
classify(estimate(point=0.0, ci=[-12.0, +12.0]))  # task-dependent
```

### How it is enforced

Structurally, not by convention. `classify()` accepts a `stats.EffectEstimate` and nothing
else, and that type cannot be constructed without both interval bounds:

```python
classify(-18.4)  # TypeError
EffectEstimate(point_pp=-18.4)  # TypeError: missing ci_low_pp, ci_high_pp
```

`tests/test_classify.py::TestNeverFromAPointEstimate` covers both the structural rejection and
the behavioural one. Rewriting the classifier to band on the midpoint fails twelve tests,
including the end-to-end planted-ground-truth test.

## Degenerate intervals and the rule of three

A percentile bootstrap over four items that all scored identically returns `[0.0, 0.0]`. Read
literally, that is a zero-width interval inside ±1pp, and the element would be certified
`safe-to-remove` on four observations, the exact overconfidence this module exists to
prevent.

**A zero-width interval does not mean zero uncertainty. It means the resample had nothing to
vary.**

So when the interval is degenerate, the band is decided from the **rule of three** instead:
with no observed variation in *n* observations, the 95% upper bound on the underlying rate is
about `3/n`, i.e. `300/n` percentage points (Hanley & Lippman-Hand, JAMA 1983). The widened
bound is clamped to ±100pp, beyond which an effect on a `[0, 1]` scorer has no meaning.

Consequences worth knowing:

| n, all identical | rule-of-three bound | band for a zero effect |
|---|---|---|
| 4 | ±75pp | `task-dependent` |
| 30 | ±10pp | `task-dependent` |
| 100 | ±3pp | `task-dependent` (3.0 is not < 3.0) |
| 101 | ±2.97pp | `low-information` |
| 300 | ±1pp | `safe-to-remove` |

**Certifying an element as `safe-to-remove` from an all-zero sample needs roughly 300 items.**
That is the true price of a ±1pp claim, and `stopless power` will tell you before you spend
anything. A strong finding survives the widening untouched: twelve items all scoring −100pp
become `[-100, -75]`, still comfortably `must-keep`.

Rows decided this way are marked `†` in the terminal map and in `report.md`. Their observed
MDE reads `n/a`, because there is no spread to compute one from.

## A band is not a significance test

The band comes from the interval, and on a handful of items an interval can clear −3pp while
the p-value, corrected for the number of elements, does not get below 0.05. Five items can
never do better than a raw p of 0.0625, however bad the answers. The band stays, and the
terminal map names every such element with its corrected p-value under the table.

## `anti-stopword`

Not a separate measurement. It is `must-keep` **intersected with a named reference stopword
list**, and that intersection is the whole thesis of the project written as code: *the words
classical stopword lists throw away first are often the ones that matter most.*

Which means it depends entirely on **which list**. The bundled `en_nltk` (198 words) contains
`not`, `no`, `nor`, `only`, `before`, `after`, `until` and `while`. It does **not** contain
`without`, `unless`, `except`, `never`, `neither` or `cannot`, so those can only ever reach
`must-keep`, however badly their removal hurts, from an identical measurement. Larger lists
(scikit-learn's 318-word set, stopwords-iso) do contain them.

The list's name and size are printed in the terminal map, in `report.md` and in
`signal-map.json`, and `--stopword-list <name-or-path>` swaps it. A published Stopless result
always says which list produced its anti-stopwords, because without that the band is not
interpretable.

A whole class (`--class-aggregate`, or `class:<name>`) counts as on the list only when every one
of its members is.

Being on the list never *creates* an effect: a stopword whose removal costs nothing is
`safe-to-remove`, not an anti-stopword.

## `removal-helps`: the sixth band

The project plan specified five bands. A sixth was added, because with five the cascade is not
a total function: an interval of `[+3.5, +5.0]` matches none of them.

It also happens to be the most actionable thing `stopless instructions` can tell you: a line
in your instruction file that is not merely inert but is actively costing you accuracy. Treat
a single `removal-helps` result with suspicion (check the scorer before believing it), but a
consistent one across repeats is a finding.

## Choosing thresholds

The defaults suit a task scored 0–100% where a 3pp regression would matter to you. Two cases
argue for changing them:

- **A high-stakes task**: `--safe-pp 0.25 --material-pp 1.0` makes both certification and
  condemnation stricter. Expect far more `task-dependent`, and size the run accordingly.
- **A noisy or subjective task**: raising `--material-pp` avoids condemning elements whose
  effect is inside the task's own reproducibility.

Do not tune thresholds after seeing the results. That is choosing the answer.
