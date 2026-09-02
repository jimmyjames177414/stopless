"""Band assignment tests.

The load-bearing assertion in this file is not that every band can be produced. It is that
a band can **never** be produced from a point estimate — structurally (the function will not
accept a bare number) and behaviourally (a large midpoint inside a wide interval does not
get a verdict).
"""

from __future__ import annotations

import pytest

from stopless.classify import (
    BAND_HEADINGS,
    BAND_ORDER,
    Classification,
    Thresholds,
    classify,
    effective_interval,
)
from stopless.stats import EffectEstimate


def estimate(
    low: float, high: float, n_items: int = 200, point: float | None = None
) -> EffectEstimate:
    return EffectEstimate(
        point_pp=(low + high) / 2 if point is None else point,
        ci_low_pp=low,
        ci_high_pp=high,
        n_items=n_items,
        repeats=5,
    )


class TestNeverFromAPointEstimate:
    """Plan section 14.3: no band is ever assigned from a point estimate, enforced by test."""

    def test_a_bare_float_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="never assigned from a point estimate"):
            classify(-18.4)  # type: ignore[arg-type]

    def test_a_dict_is_rejected(self) -> None:
        with pytest.raises(TypeError):
            classify({"point_pp": -18.4, "ci_low_pp": -24.0, "ci_high_pp": -13.0})  # type: ignore[arg-type]

    def test_a_large_midpoint_inside_a_wide_interval_is_not_must_keep(self) -> None:
        """Point estimate -18pp looks decisive. The interval says the run cannot tell."""
        assert classify(estimate(-40.0, 4.0, point=-18.0)).band == "task-dependent"

    def test_a_near_zero_midpoint_inside_a_wide_interval_is_not_safe(self) -> None:
        """Point estimate -0.1pp looks free. It is not: the interval spans +/-9pp."""
        assert classify(estimate(-9.0, 8.8, point=-0.1)).band == "task-dependent"

    def test_identical_midpoints_can_get_different_bands(self) -> None:
        """Same effect, different precision, different verdict. This is the whole idea."""
        tight = classify(estimate(-0.4, 0.4, point=0.0))
        loose = classify(estimate(-12.0, 12.0, point=0.0))
        assert tight.band == "safe-to-remove"
        assert loose.band == "task-dependent"


class TestBands:
    def test_safe_to_remove(self) -> None:
        result = classify(estimate(-0.6, 0.9))
        assert result.band == "safe-to-remove"
        assert "inside ±1pp" in result.reason

    def test_safe_to_remove_at_the_exact_boundary(self) -> None:
        assert classify(estimate(-1.0, 1.0)).band == "safe-to-remove"

    def test_just_outside_safe_is_low_information(self) -> None:
        assert classify(estimate(-1.01, 1.0)).band == "low-information"

    def test_low_information(self) -> None:
        assert classify(estimate(-2.9, 2.9)).band == "low-information"

    def test_must_keep(self) -> None:
        result = classify(estimate(-24.1, -12.9))
        assert result.band == "must-keep"
        assert not result.is_anti_stopword

    def test_anti_stopword_is_must_keep_intersected_with_the_reference_list(self) -> None:
        interval = estimate(-24.1, -12.9)
        assert classify(interval, on_reference_list=False).band == "must-keep"
        result = classify(interval, on_reference_list=True)
        assert result.band == "anti-stopword"
        assert result.is_anti_stopword
        assert "reference stopword list" in result.reason

    def test_being_on_the_stopword_list_does_not_create_an_effect(self) -> None:
        """A stopword whose removal costs nothing is safe-to-remove, not an anti-stopword."""
        assert classify(estimate(-0.2, 0.5), on_reference_list=True).band == "safe-to-remove"

    def test_removal_helps(self) -> None:
        result = classify(estimate(4.0, 9.0))
        assert result.band == "removal-helps"
        assert "better without it" in result.reason

    def test_task_dependent_when_wide_and_straddling_zero(self) -> None:
        result = classify(estimate(-8.0, 6.0))
        assert result.band == "task-dependent"
        assert "widen the run" in result.reason

    def test_task_dependent_when_narrow_but_unsettled_in_sign(self) -> None:
        """[-4.0, +1.0] is only 5pp wide, so the advice is about sign, not sample size."""
        result = classify(estimate(-4.0, 1.0))
        assert result.band == "task-dependent"
        assert "sign is not settled" in result.reason

    def test_every_band_is_reachable_and_has_a_heading(self) -> None:
        produced = {
            classify(estimate(-0.5, 0.5)).band,
            classify(estimate(-2.5, 2.5)).band,
            classify(estimate(-8.0, 6.0)).band,
            classify(estimate(-20.0, -10.0)).band,
            classify(estimate(-20.0, -10.0), on_reference_list=True).band,
            classify(estimate(5.0, 10.0)).band,
        }
        assert produced == set(BAND_ORDER)
        assert all(band in BAND_HEADINGS for band in BAND_ORDER)


class TestDegenerateIntervals:
    """A zero-width bootstrap interval means no variation, not no uncertainty."""

    def test_four_identical_items_do_not_certify_safety(self) -> None:
        result = classify(estimate(0.0, 0.0, n_items=4))
        assert result.band == "task-dependent"
        assert result.degenerate_interval
        assert "rule of three" in result.reason

    def test_enough_identical_items_do_certify_safety(self) -> None:
        """300/n <= 1pp needs n >= 300. That is the honest price of a +/-1pp claim."""
        assert classify(estimate(0.0, 0.0, n_items=300)).band == "safe-to-remove"
        assert classify(estimate(0.0, 0.0, n_items=299)).band == "low-information"

    def test_a_strong_degenerate_finding_survives_the_widening(self) -> None:
        """Twelve items all scoring -100pp stay must-keep: -100 - 25 is still well below -3."""
        result = classify(estimate(-100.0, -100.0, n_items=12), on_reference_list=True)
        assert result.band == "anti-stopword"
        assert result.degenerate_interval

    def test_widened_bounds_are_clamped_to_plus_minus_100(self) -> None:
        low, high, degenerate = effective_interval(estimate(-100.0, -100.0, n_items=4))
        assert degenerate
        assert low == -100.0
        assert high == -25.0

    def test_a_normal_interval_is_left_alone(self) -> None:
        low, high, degenerate = effective_interval(estimate(-5.0, 2.0))
        assert (low, high, degenerate) == (-5.0, 2.0, False)


class TestThresholds:
    def test_custom_thresholds_change_the_verdict(self) -> None:
        interval = estimate(-2.0, -1.5)
        assert classify(interval).band == "low-information"
        strict = Thresholds(safe_pp=0.5, material_pp=1.0)
        assert classify(interval, thresholds=strict).band == "must-keep"

    def test_rejects_incoherent_thresholds(self) -> None:
        with pytest.raises(ValueError):
            Thresholds(safe_pp=5.0, material_pp=1.0)
        with pytest.raises(ValueError):
            Thresholds(safe_pp=0.0)
        with pytest.raises(ValueError):
            Thresholds(wide_pp=0.0)

    def test_classification_carries_its_thresholds(self) -> None:
        result = classify(estimate(-0.2, 0.2))
        assert isinstance(result, Classification)
        assert result.thresholds.safe_pp == 1.0
