# Statistics

Every number Stopless prints comes through `src/stopless/stats.py`. This page says what each
one means and, more usefully, what it does not.

The rules are binding, not stylistic. They come from CXS v0.1 § *Statistical reporting
rules*, and they exist because a deletion-effect number without them is not a finding.

## Sign convention

**Effect = `ablated − control`, in percentage points.** Negative means removal hurt.

That reads the way people speak, "removing `not` cost 18 points", and it matches the bands,
where `must-keep` is a confidence interval entirely below −3pp.

## 1. There is always a control arm

`build_interventions()` puts a `noop` arm first and nothing can remove it, including passing
a `NoopElement` yourself. An effect size without a control is not reportable, so it is not
constructible.

The control is the unmodified prompt. It is never passed through the repair pass, because
repairing it would mean the two arms differ by more than the deletion. If a prompt is
formatted such that repair *would* alter it, the runner warns; see `docs/ablation.md`.

## 2. Every effect has an interval

95% percentile bootstrap, 10 000 resamples by default, **resampling items**.

Resampling items rather than trials is the load-bearing choice. Five repeats of one item are
five measurements of the same thing, not five independent observations. Resampling trials
would shrink every interval by roughly √repeats, purely by counting the same item several
times.

```python
bootstrap_ci(differences, resamples=10_000, alpha=0.05, seed=7)
```

Seeded, so a run is reproducible. `tests/test_stats.py` checks the interval against draws
from a known normal and confirms it recovers the true mean with roughly the right width.

### Degenerate intervals

If every paired difference is identical, the bootstrap returns a zero-width interval. That is
honest, since the resample genuinely had nothing to vary, but it must not be read as certainty.
See `docs/classification.md`.

## 3. Pairing is by item

Both arms run the same items, and the statistic is the mean per-item difference. Items
present in only one arm are **dropped, not imputed**. Filling a missing arm with a zero would
pull every effect towards "no effect", a bias that always favours the reassuring answer.

### Scope: which items count

Measuring "the effect of removing `not`" across items that never contained `not` dilutes the
effect in proportion to how rare the word is. A word decisive in 10% of a corpus would report
a tenth of its real effect and get called `low-information`.

So `--scope affected` (the default) pairs only over items where the element actually occurs,
and the reported `n` is that count. `--scope all` keeps the whole corpus, which is the right
choice when the question is "what does this rule cost me across everything I send?", and in
that mode, items where the ablation changed nothing contribute a difference of exactly zero
by construction. The report states which mode ran.

## 4. N is always stated

`n_items` and `repeats` appear next to every number, in the terminal map, in `report.md` and
in `signal-map.json`. `n_items` is the number of *paired observations that entered the
statistic*, which under the default scope is the number of items containing the element, not
the corpus size.

## 5. There is a minimum detectable effect

Two of them, and they answer different questions.

**Observed MDE**, reported after a run, from the spread that was actually seen:

```
MDE = (z(1 − α/2) + z(power)) · sd(differences) / √n
```

This is what makes a null interpretable. "We measured no effect" and "we could not have seen
one" look identical without it.

**A priori MDE**, from `stopless power`, before spending anything. It needs a model, and every
power calculation is only as good as its assumptions, so here they are:

- per-item scores are Bernoulli with mean `baseline`, variance `p(1−p)`;
- `repeats` independent repeats per arm reduce that variance by `1/repeats`;
- the two arms are correlated within an item by `rho`, since the same item tends to be easy or hard
  in both, giving `Var(difference) = 2·p(1−p)·(1−rho)/repeats`;
- the test is two-sided at `alpha` with the stated `power`.

`rho = 0.5` is a deliberately middling default. **Raising it shrinks the MDE, so it is the
assumption to be sceptical of**, and the output prints it. The observed MDE does not depend
on it at all.

Worked example, pinned in `tests/test_stats.py`: `p=0.8, rho=0.5, repeats=5, n=200` gives

```
Var(diff) = 2 × 0.8 × 0.2 × 0.5 / 5      = 0.032
sd        = √0.032                        = 0.178885438
se        = sd / √200                     = 0.012649111
z sum     = 1.959963985 + 0.841621234     = 2.801585218
MDE       = se × z sum                    = 0.0354376 → 3.54pp
```

The MDE falls with √n, so halving the detectable effect costs four times the run.

## 6. Multiplicity is corrected

p-values come from a **two-sided sign-flip permutation test** on the paired differences.
Under the null "the ablation changed nothing", the sign of each per-item difference is
arbitrary, so the reference distribution is the mean under every combination of sign flips.

For up to 16 items every combination is enumerated and the p-value is **exact**. Above that
it is Monte Carlo with the standard `(1 + k) / (1 + B)` correction, so a p-value is never
reported as exactly zero.

With more than one element under test, Holm-adjusted p-values are reported **alongside** the
raw ones, and the report says which is which. Holm rather than Bonferroni because it is
uniformly more powerful and needs no extra assumptions; Holm rather than Benjamini–Hochberg
because controlling the family-wise error rate is the right target when a single false
"safe to remove" is the expensive mistake.

Note that the elements in a run share one control arm, so their errors are correlated. Holm
is valid under arbitrary dependence, which is another reason to prefer it here.

## 7. Intervals are never rounded away

`-18.4pp [-24.1, -12.9]`, never `-18.4pp`. `EffectEstimate.format_ci()` is the only formatter,
and there is no code path that prints a point estimate on its own.

## What is not modelled

- **No variance component for the model itself.** Repeats capture sampling noise at fixed
  temperature. They do not capture provider-side drift between the day you ran the control and
  the day you ran the treatment. Run both in one session.
- **No correction for the corpus being a sample of some population of prompts.** The interval
  covers uncertainty from *these* items; generalising past them is your judgement, not the
  statistic's.
- **No sequential-testing correction.** Running the same analysis repeatedly while adding
  items and stopping when it looks significant will inflate your error rate. Size the run with
  `stopless power` first.

## Reference

Methodology follows Miller, *Adding Error Bars to Evals: A Statistical Approach to Language
Model Evaluations*, [arXiv:2411.00640](https://arxiv.org/abs/2411.00640). Cited, not claimed.

The rule-of-three bound used for degenerate intervals is Hanley & Lippman-Hand, *If nothing
goes wrong, is everything all right?*, JAMA 1983.
