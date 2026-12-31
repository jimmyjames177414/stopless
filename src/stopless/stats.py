"""Paired statistics for ablation effects.

Binding rules come from CONTEXT-SPEC-v0.1 § *Statistical reporting rules*, and they exist
because a deletion-effect number without them is not a finding, it is a vibe:

1. Always report against a control arm. Effect is ``score(ablated) − score(control)``.
2. Always report an interval — bootstrap percentile CI, resampling **items**, because items
   are the independent unit. Resampling trials would treat five repeats of one item as five
   independent observations and shrink the interval by a factor it has not earned.
3. Paired by item. Both arms run on the same items; the statistic is the per-item difference.
4. State N — both ``n_items`` and ``repeats``, next to every number.
5. Report the minimum detectable effect, so "no effect" and "underpowered" are distinguishable.
6. Holm-adjust when several elements are tested at once, and say which p-value is which.
7. Never round a CI away.

**Sign convention.** Effects are reported as ``ablated − control``, so a negative number
means removal hurt. That reads the way people speak ("removing ``not`` cost 18 points") and
it matches the classification bands, where ``must-keep`` is a CI entirely below −3pp.

Methodology reference, cited and not claimed: Miller, *Adding Error Bars to Evals: A
Statistical Approach to Language Model Evaluations*, arXiv:2411.00640.

No numpy or scipy. ``statistics.NormalDist`` covers the normal quantiles, and the bootstrap
is ``random.choices`` in a loop, which is C-speed and fast enough for 10 000 resamples over
a few hundred items.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from dataclasses import dataclass

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_POWER",
    "DEFAULT_RESAMPLES",
    "EXACT_PERMUTATION_LIMIT",
    "EffectEstimate",
    "a_priori_mde",
    "bootstrap_ci",
    "holm_adjust",
    "mean",
    "observed_mde",
    "paired_differences",
    "permutation_p_value",
    "z_score",
]

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
DEFAULT_RESAMPLES = 10_000

#: Below this many items the sign-flip permutation test is enumerated exhaustively, which
#: makes the p-value exact rather than Monte Carlo. 2**16 = 65 536 sign patterns.
EXACT_PERMUTATION_LIMIT = 16


class StatsError(ValueError):
    """A statistic was requested that the data cannot support."""


def mean(values: list[float]) -> float:
    if not values:
        raise StatsError("mean of an empty sample")
    return math.fsum(values) / len(values)


def z_score(probability: float) -> float:
    """Inverse standard normal CDF."""
    if not 0.0 < probability < 1.0:
        raise StatsError(f"z_score needs 0 < p < 1, got {probability}")
    return statistics.NormalDist().inv_cdf(probability)


def paired_differences(
    control: dict[str, float], ablated: dict[str, float], item_ids: list[str] | None = None
) -> list[float]:
    """Per-item ``ablated − control``, over items present in both arms.

    Missing items are dropped rather than imputed. An item that failed in one arm and not
    the other is not a paired observation, and filling it with a zero would pull every
    effect towards "no effect" — a bias that always favours the reassuring answer.
    """
    ids = item_ids if item_ids is not None else sorted(set(control) & set(ablated))
    differences: list[float] = []
    for item_id in ids:
        if item_id in control and item_id in ablated:
            differences.append(ablated[item_id] - control[item_id])
    return differences


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile, matching numpy's default method."""
    if not sorted_values:
        raise StatsError("percentile of an empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_ci(
    differences: list[float],
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 7,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean paired difference, **resampling items**."""
    if not differences:
        raise StatsError("bootstrap needs at least one paired difference")
    if len(differences) == 1:
        only = differences[0]
        return (only, only)

    rng = random.Random(seed)
    n = len(differences)
    means: list[float] = []
    for _ in range(resamples):
        sample = rng.choices(differences, k=n)
        means.append(math.fsum(sample) / n)
    means.sort()
    return (_percentile(means, alpha / 2), _percentile(means, 1 - alpha / 2))


def permutation_p_value(
    differences: list[float],
    permutations: int = DEFAULT_RESAMPLES,
    seed: int = 7,
) -> float:
    """Two-sided sign-flip permutation test on the paired differences.

    Under the null "the ablation changed nothing", the sign of each per-item difference is
    arbitrary, so the reference distribution is the mean under every combination of sign
    flips. For up to :data:`EXACT_PERMUTATION_LIMIT` items every combination is enumerated
    and the p-value is exact; above that it is Monte Carlo with the standard ``(1 + k) /
    (1 + B)`` correction, which keeps the p-value from ever being reported as zero.
    """
    if not differences:
        raise StatsError("permutation test needs at least one paired difference")

    observed = abs(math.fsum(differences) / len(differences))
    n = len(differences)

    if n <= EXACT_PERMUTATION_LIMIT:
        extreme = 0
        total = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            total += 1
            candidate = abs(math.fsum(s * d for s, d in zip(signs, differences, strict=True)) / n)
            if candidate >= observed - 1e-12:
                extreme += 1
        return extreme / total

    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        candidate = abs(math.fsum(d if rng.random() < 0.5 else -d for d in differences) / n)
        if candidate >= observed - 1e-12:
            extreme += 1
    return (1 + extreme) / (1 + permutations)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjustment, returned in the input order.

    Holm rather than Bonferroni because it is uniformly more powerful and needs no extra
    assumptions, and rather than Benjamini–Hochberg because controlling the family-wise
    error rate is the right target when a single false "safe to remove" is the expensive
    mistake.
    """
    if not p_values:
        return []
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * p_values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def observed_mde(
    differences: list[float],
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
) -> float:
    """Smallest effect this run could have detected, from the *observed* spread.

    ``(z_{1-α/2} + z_{power}) · sd(differences) / √n``. Reported next to every null result,
    because "we measured no effect" and "we could not have seen one" look identical without it.

    Infinite when every item gave the same difference: the formula would say zero there, and
    a handful of identical answers cannot detect an arbitrarily small effect.
    """
    n = len(differences)
    # The tolerance is for the last bit of a float: 1.0 - 0.8 and 0.6 - 0.4 are one difference.
    if n < 2 or max(differences) - min(differences) < 1e-9:
        return float("inf")
    spread = statistics.stdev(differences)
    return (z_score(1 - alpha / 2) + z_score(power)) * spread / math.sqrt(n)


def a_priori_mde(
    n_items: int,
    repeats: int = 1,
    baseline: float = 0.8,
    rho: float = 0.5,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
) -> float:
    """Minimum detectable effect *before* the run, from an assumed model. Used by ``stopless power``.

    Model, stated because every power calculation is only as good as its assumptions:

    * per-item scores are Bernoulli with mean ``baseline``, variance ``p(1−p)``;
    * ``repeats`` independent repeats per item per arm reduce that variance by ``1/repeats``;
    * the two arms are correlated within an item by ``rho`` — the same item tends to be easy
      or hard in both arms — giving ``Var(difference) = 2·p(1−p)·(1−rho)/repeats``;
    * the test is two-sided at ``alpha`` with the stated ``power``.

    ``rho = 0.5`` is a deliberately middling default. Raising it shrinks the MDE, so it is
    the assumption to be sceptical of; the report prints it next to the number.
    """
    if n_items < 2:
        raise StatsError("power analysis needs at least 2 items")
    if repeats < 1:
        raise StatsError("repeats must be >= 1")
    if not 0.0 < baseline < 1.0:
        raise StatsError("baseline accuracy must be strictly between 0 and 1")
    if not 0.0 <= rho < 1.0:
        raise StatsError("rho must be in [0, 1)")

    variance = 2.0 * baseline * (1.0 - baseline) * (1.0 - rho) / repeats
    standard_error = math.sqrt(variance) / math.sqrt(n_items)
    return (z_score(1 - alpha / 2) + z_score(power)) * standard_error


@dataclass(frozen=True)
class EffectEstimate:
    """A measured effect **with** its interval. There is no constructor without one.

    This type exists to make it structurally impossible to classify an element from a point
    estimate: :func:`stopless.classify.classify` takes one of these and nothing else, and
    ``ci_low_pp`` / ``ci_high_pp`` are required positional fields. Every number is in
    **percentage points**.
    """

    point_pp: float
    ci_low_pp: float
    ci_high_pp: float
    n_items: int
    repeats: int
    p_value: float | None = None
    p_holm: float | None = None
    mde_pp: float | None = None

    def __post_init__(self) -> None:
        for name in ("point_pp", "ci_low_pp", "ci_high_pp"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise StatsError(f"{name} must be finite, got {value!r}")
        if self.ci_low_pp > self.ci_high_pp:
            raise StatsError(f"interval is inverted: [{self.ci_low_pp}, {self.ci_high_pp}]")
        if self.n_items < 1:
            raise StatsError("n_items must be >= 1")
        if self.repeats < 1:
            raise StatsError("repeats must be >= 1")

    @property
    def ci_width_pp(self) -> float:
        return self.ci_high_pp - self.ci_low_pp

    @property
    def straddles_zero(self) -> bool:
        return self.ci_low_pp <= 0.0 <= self.ci_high_pp

    def format_ci(self, places: int = 1) -> str:
        """``[-24.1, -12.9]`` — never rounded away to a bare point estimate."""
        return f"[{self.ci_low_pp:+.{places}f}, {self.ci_high_pp:+.{places}f}]"
