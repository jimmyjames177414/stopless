"""Turn a measured effect into a band — from the **interval**, never the point estimate.

This is the subtle part of the whole tool, so the rule is enforced by the type system as
well as by documentation: :func:`classify` accepts a :class:`~stopless.stats.EffectEstimate`
and nothing else, and that type cannot be constructed without both interval bounds. Passing
a bare number raises ``TypeError``. ``tests/test_classify.py`` asserts that, and also asserts
the behaviour that matters more: an element whose point estimate is −18pp but whose interval
runs from −40pp to +4pp is **not** ``must-keep``. It is underpowered, and saying so is the
honest answer.

The bands
---------

============================ ==================================================
``safe-to-remove``           interval lies entirely within ±1pp
``low-information``          interval lies entirely within ±3pp, but is wider than ±1pp
``must-keep``                interval lies entirely below −3pp — removal measurably hurts
``anti-stopword``            ``must-keep`` **and** the element is on the reference stopword list
``removal-helps``            interval lies entirely above +3pp — removal measurably helped
``task-dependent``           anything else: the interval spans a range that includes both
                             "matters" and "does not matter", so the run cannot say
============================ ==================================================

``removal-helps`` is a sixth band, added to the five in the plan. Without it the cascade is
not a total function — an interval of [+3.5, +5.0] matches none of the five — and a
classifier that silently mislabels a real outcome is worse than one extra name. It is also
the most actionable result ``stopless instructions`` can produce: a line in your instruction
file that is not merely inert but is actively costing you accuracy.

``anti-stopword`` is where the project's thesis lives as code. It is not a separate
measurement — it is ``must-keep`` intersected with a classical stopword list. The claim
"the words stopword lists throw away first are often the ones that matter most" is exactly
that intersection being non-empty.

Degenerate intervals
--------------------

A percentile bootstrap over four items that all scored identically returns ``[0.0, 0.0]``.
Taken at face value that is a zero-width interval inside ±1pp, and the element would be
certified ``safe-to-remove`` on four observations — the exact overconfidence this module
exists to prevent. A zero-width interval does not mean zero uncertainty; it means the
resample had nothing to vary.

So when the interval is degenerate, the band is decided from the **rule of three** instead:
with no observed variation in ``n`` observations, the 95% upper bound on the underlying
rate is about ``3/n``, i.e. ``300/n`` percentage points (Hanley & Lippman-Hand, *If nothing
goes wrong, is everything all right?*, JAMA 1983). Four items therefore buy a ±75pp bound
and land in ``task-dependent``; certifying ±1pp from an all-zero sample needs roughly 300
items, which is the true answer and not a discouraging one — it is what ``stopless power``
is for. The widened bound is clamped to ±100pp, beyond which an effect on a ``[0, 1]``
scorer has no meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from stopless.stats import EffectEstimate

__all__ = [
    "BAND_HEADINGS",
    "BAND_ORDER",
    "Band",
    "Classification",
    "Thresholds",
    "classify",
    "effective_interval",
]

#: Interval widths at or below this are treated as degenerate (in percentage points).
DEGENERATE_WIDTH_PP = 1e-9

#: Numerator of the rule-of-three bound, expressed in percentage points.
RULE_OF_THREE_PP = 300.0

Band = Literal[
    "safe-to-remove",
    "low-information",
    "task-dependent",
    "must-keep",
    "anti-stopword",
    "removal-helps",
]

#: Display order: the things you can delete first, the things that will bite you last.
BAND_ORDER: tuple[Band, ...] = (
    "anti-stopword",
    "must-keep",
    "removal-helps",
    "task-dependent",
    "low-information",
    "safe-to-remove",
)

BAND_HEADINGS: dict[Band, str] = {
    "anti-stopword": "ANTI-STOPWORDS  (on the reference stopword list, but removal hurts)",
    "must-keep": "MUST KEEP  (removal hurts; not on the reference stopword list)",
    "removal-helps": "REMOVAL HELPED  (the model did better without it)",
    "task-dependent": "UNDERPOWERED / TASK-DEPENDENT  (widen the run before believing anything)",
    "low-information": "LOW INFORMATION  (small effect, bounded)",
    "safe-to-remove": "SAFE TO REMOVE  (no effect worth the tokens)",
}


@dataclass(frozen=True)
class Thresholds:
    """Band boundaries in percentage points. Defaults come from the plan.

    ``safe_pp`` is what counts as indistinguishable from zero; ``material_pp`` is what
    counts as an effect worth acting on; ``wide_pp`` is only used to phrase the advice
    printed under a ``task-dependent`` result, not to assign the band.
    """

    safe_pp: float = 1.0
    material_pp: float = 3.0
    wide_pp: float = 6.0

    def __post_init__(self) -> None:
        if not 0 < self.safe_pp <= self.material_pp:
            raise ValueError("thresholds must satisfy 0 < safe_pp <= material_pp")
        if self.wide_pp <= 0:
            raise ValueError("wide_pp must be positive")


@dataclass(frozen=True)
class Classification:
    """A band plus the reason it was chosen, so a report never asserts without explaining."""

    band: Band
    reason: str
    on_reference_list: bool
    thresholds: Thresholds
    degenerate_interval: bool = False

    @property
    def is_anti_stopword(self) -> bool:
        return self.band == "anti-stopword"


def effective_interval(estimate: EffectEstimate) -> tuple[float, float, bool]:
    """The interval the band is decided from: the bootstrap CI, widened if degenerate.

    Returns ``(low_pp, high_pp, was_degenerate)``. See the module docstring for why a
    zero-width bootstrap interval must not be read as zero uncertainty.
    """
    low, high = estimate.ci_low_pp, estimate.ci_high_pp
    if high - low > DEGENERATE_WIDTH_PP:
        return low, high, False
    slack = RULE_OF_THREE_PP / estimate.n_items
    return max(-100.0, low - slack), min(100.0, high + slack), True


def classify(
    estimate: EffectEstimate,
    *,
    on_reference_list: bool = False,
    thresholds: Thresholds | None = None,
) -> Classification:
    """Assign a band from the confidence interval.

    Raises ``TypeError`` if handed anything other than an :class:`EffectEstimate` — which
    is the guard that stops a point estimate ever reaching this function.
    """
    if not isinstance(estimate, EffectEstimate):
        raise TypeError(
            "classify() requires an EffectEstimate carrying a confidence interval; "
            f"got {type(estimate).__name__}. A band is never assigned from a point estimate."
        )
    limits = thresholds or Thresholds()
    low, high, degenerate = effective_interval(estimate)
    shown = (
        f"[{low:+.1f}, {high:+.1f}] (bootstrap interval was zero-width on "
        f"{estimate.n_items} items, widened by the rule of three)"
        if degenerate
        else estimate.format_ci()
    )

    if high < -limits.material_pp:
        band: Band = "anti-stopword" if on_reference_list else "must-keep"
        reason = (
            f"the whole interval {shown} lies below -{limits.material_pp:g}pp, "
            f"so removal costs accuracy"
        )
        if on_reference_list:
            reason += "; the element is on the reference stopword list"
        return Classification(band, reason, on_reference_list, limits, degenerate)

    if low > limits.material_pp:
        return Classification(
            "removal-helps",
            f"the whole interval {shown} lies above +{limits.material_pp:g}pp, "
            f"so the model scored better without it",
            on_reference_list,
            limits,
            degenerate,
        )

    if -limits.safe_pp <= low and high <= limits.safe_pp:
        return Classification(
            "safe-to-remove",
            f"the whole interval {shown} sits inside ±{limits.safe_pp:g}pp",
            on_reference_list,
            limits,
            degenerate,
        )

    if low > -limits.material_pp and high < limits.material_pp:
        return Classification(
            "low-information",
            f"the whole interval {shown} sits inside ±{limits.material_pp:g}pp "
            f"but is wider than ±{limits.safe_pp:g}pp",
            on_reference_list,
            limits,
            degenerate,
        )

    advice = (
        "widen the run (--items / --repeats)"
        if (high - low) > limits.wide_pp
        else "the effect is real-sized but its sign is not settled"
    )
    return Classification(
        "task-dependent",
        f"the interval {shown} spans both 'matters' and 'does not matter': {advice}",
        on_reference_list,
        limits,
        degenerate,
    )
