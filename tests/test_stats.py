"""Statistics tests — the highest-value file in the suite.

Every number Stopless reports comes through here. A selector bug produces obviously wrong
spans; a statistics bug produces a plausible number that is wrong, which is worse, so these
tests check against hand-computable cases and known distributions rather than against the
implementation's own output.
"""

from __future__ import annotations

import math
import random
import statistics

import pytest

from stopless.stats import (
    EffectEstimate,
    StatsError,
    a_priori_mde,
    bootstrap_ci,
    holm_adjust,
    mean,
    observed_mde,
    paired_differences,
    permutation_p_value,
    z_score,
)


class TestZScore:
    def test_known_quantiles(self) -> None:
        assert z_score(0.975) == pytest.approx(1.959963985, abs=1e-9)
        assert z_score(0.80) == pytest.approx(0.841621234, abs=1e-9)
        assert z_score(0.5) == pytest.approx(0.0, abs=1e-12)

    def test_rejects_out_of_range(self) -> None:
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(StatsError):
                z_score(bad)


class TestPairedDifferences:
    def test_difference_is_ablated_minus_control(self) -> None:
        control = {"a": 1.0, "b": 1.0}
        ablated = {"a": 0.0, "b": 1.0}
        assert paired_differences(control, ablated) == [-1.0, 0.0]

    def test_unmatched_items_are_dropped_not_imputed(self) -> None:
        """Filling a missing arm with zero biases every effect towards 'no effect'.

        That bias always favours the reassuring answer, which is exactly the direction a
        tool like this must not lean.
        """
        control = {"a": 1.0, "b": 1.0, "c": 1.0}
        ablated = {"a": 0.0}
        assert paired_differences(control, ablated) == [-1.0]

    def test_respects_explicit_item_order(self) -> None:
        control = {"a": 1.0, "b": 0.0}
        ablated = {"a": 0.0, "b": 1.0}
        assert paired_differences(control, ablated, ["b", "a"]) == [1.0, -1.0]


class TestBootstrapCI:
    def test_recovers_a_known_normal_mean(self) -> None:
        """Draws from N(0.10, 0.05): the CI must contain 0.10 and be about +/-1.96*se wide."""
        rng = random.Random(1234)
        sample = [rng.gauss(0.10, 0.05) for _ in range(200)]
        low, high = bootstrap_ci(sample, resamples=4000, seed=99)

        assert low < 0.10 < high
        expected_half_width = 1.96 * statistics.stdev(sample) / math.sqrt(len(sample))
        assert (high - low) / 2 == pytest.approx(expected_half_width, rel=0.15)

    def test_is_seeded_and_reproducible(self) -> None:
        sample = [0.1, -0.2, 0.3, 0.0, -0.1] * 10
        assert bootstrap_ci(sample, 500, seed=3) == bootstrap_ci(sample, 500, seed=3)
        assert bootstrap_ci(sample, 500, seed=3) != bootstrap_ci(sample, 500, seed=4)

    def test_identical_observations_give_a_degenerate_interval(self) -> None:
        """This is the trap that classify() guards against; the CI itself is honest."""
        assert bootstrap_ci([-1.0] * 8, resamples=200) == (-1.0, -1.0)

    def test_single_observation_returns_the_point(self) -> None:
        assert bootstrap_ci([0.42]) == (0.42, 0.42)

    def test_empty_sample_is_an_error(self) -> None:
        with pytest.raises(StatsError):
            bootstrap_ci([])

    def test_narrower_with_more_items(self) -> None:
        rng = random.Random(7)
        small = [rng.gauss(0.0, 0.2) for _ in range(30)]
        large = [rng.gauss(0.0, 0.2) for _ in range(600)]
        small_lo, small_hi = bootstrap_ci(small, 2000, seed=5)
        large_lo, large_hi = bootstrap_ci(large, 2000, seed=5)
        assert (large_hi - large_lo) < (small_hi - small_lo)


class TestPermutationPValue:
    def test_exact_enumeration_matches_hand_computation(self) -> None:
        """n=3, all differences +1.

        There are 2**3 = 8 sign patterns. |mean| reaches 1 only for all-plus and all-minus,
        so the exact two-sided p-value is 2/8 = 0.25.
        """
        assert permutation_p_value([1.0, 1.0, 1.0]) == pytest.approx(0.25)

    def test_exact_enumeration_n_equals_one(self) -> None:
        """Two sign patterns, both extreme: p = 2/2 = 1.0. One item proves nothing."""
        assert permutation_p_value([0.5]) == pytest.approx(1.0)

    def test_all_zero_differences_give_p_of_one(self) -> None:
        assert permutation_p_value([0.0] * 5) == pytest.approx(1.0)

    def test_large_consistent_effect_is_significant(self) -> None:
        assert permutation_p_value([-1.0] * 12) < 0.001

    def test_monte_carlo_above_the_exact_limit_is_never_zero(self) -> None:
        """The (1 + k) / (1 + B) correction stops a p-value being reported as exactly 0."""
        p_value = permutation_p_value([-1.0] * 40, permutations=200, seed=11)
        assert 0.0 < p_value <= 1.0
        assert p_value == pytest.approx(1 / 201)

    def test_empty_sample_is_an_error(self) -> None:
        with pytest.raises(StatsError):
            permutation_p_value([])


class TestHolm:
    def test_worked_example(self) -> None:
        """m=4, p = [0.01, 0.02, 0.03, 0.04].

        Step-down multipliers are 4, 3, 2, 1 applied in ascending order, with a running
        maximum to keep the sequence monotone:
            0.01*4 = 0.04
            0.02*3 = 0.06
            0.03*2 = 0.06  -> held at 0.06 by monotonicity
            0.04*1 = 0.04  -> held at 0.06 by monotonicity
        """
        assert holm_adjust([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.06, 0.06, 0.06])

    def test_returns_results_in_input_order(self) -> None:
        """Input is unsorted; the adjustment must come back aligned to the input, not sorted.

        m=2. The smaller p (0.01) is ranked first and multiplied by 2 -> 0.02. The larger
        (0.04) is multiplied by 1 -> 0.04, and the running maximum leaves it at 0.04. So the
        answer for input ``[0.04, 0.01]`` is ``[0.04, 0.02]`` and not ``[0.02, 0.04]``.
        """
        assert holm_adjust([0.04, 0.01]) == pytest.approx([0.04, 0.02])

    def test_clamped_at_one(self) -> None:
        assert all(value <= 1.0 for value in holm_adjust([0.5, 0.6, 0.7]))

    def test_single_p_value_is_unchanged(self) -> None:
        assert holm_adjust([0.03]) == pytest.approx([0.03])

    def test_empty(self) -> None:
        assert holm_adjust([]) == []

    def test_never_smaller_than_the_raw_value(self) -> None:
        raw = [0.001, 0.02, 0.2, 0.5]
        assert all(a >= r for a, r in zip(holm_adjust(raw), raw, strict=True))


class TestMDE:
    def test_a_priori_matches_hand_computation(self) -> None:
        """p=0.8, rho=0.5, repeats=5, n=200, alpha=0.05, power=0.8.

        Var(diff) = 2 * 0.8 * 0.2 * (1 - 0.5) / 5 = 0.032
        sd        = sqrt(0.032)                    = 0.17888543819998318
        se        = sd / sqrt(200)                 = 0.012649110640673518
        z sum     = 1.9599639845400545 + 0.8416212335729143 = 2.801585218112969
        MDE       = se * z sum                     = 0.03543756...
        """
        assert a_priori_mde(200, repeats=5, baseline=0.8, rho=0.5) == pytest.approx(
            0.0354375, abs=1e-6
        )

    def test_monotonic_in_items(self) -> None:
        values = [a_priori_mde(n, repeats=3) for n in (20, 50, 100, 400, 1000)]
        assert values == sorted(values, reverse=True)

    def test_monotonic_in_repeats(self) -> None:
        values = [a_priori_mde(200, repeats=r) for r in (1, 2, 5, 10)]
        assert values == sorted(values, reverse=True)

    def test_quadrupling_items_halves_the_mde(self) -> None:
        assert a_priori_mde(800, repeats=3) == pytest.approx(
            a_priori_mde(200, repeats=3) / 2, rel=1e-9
        )

    def test_higher_rho_shrinks_the_mde(self) -> None:
        """The assumption to be sceptical of, pinned so it cannot drift silently."""
        assert a_priori_mde(200, rho=0.8) < a_priori_mde(200, rho=0.2)

    def test_rejects_impossible_inputs(self) -> None:
        with pytest.raises(StatsError):
            a_priori_mde(1)
        with pytest.raises(StatsError):
            a_priori_mde(100, repeats=0)
        with pytest.raises(StatsError):
            a_priori_mde(100, baseline=1.0)
        with pytest.raises(StatsError):
            a_priori_mde(100, rho=1.0)

    def test_observed_mde_from_the_sample_spread(self) -> None:
        sample = [0.2, -0.2] * 50
        expected = (z_score(0.975) + z_score(0.8)) * statistics.stdev(sample) / math.sqrt(100)
        assert observed_mde(sample) == pytest.approx(expected)

    def test_identical_differences_do_not_mean_an_mde_of_zero(self) -> None:
        assert observed_mde([-1.0] * 5) == math.inf
        assert observed_mde([1.0 - 0.8, 0.6 - 0.4]) == math.inf

    def test_observed_mde_needs_two_observations(self) -> None:
        assert observed_mde([0.5]) == math.inf


class TestEffectEstimate:
    def test_requires_both_interval_bounds(self) -> None:
        with pytest.raises(TypeError):
            EffectEstimate(point_pp=-18.4)  # type: ignore[call-arg]

    def test_rejects_an_inverted_interval(self) -> None:
        with pytest.raises(StatsError):
            EffectEstimate(point_pp=0.0, ci_low_pp=5.0, ci_high_pp=-5.0, n_items=10, repeats=3)

    def test_rejects_non_finite_bounds(self) -> None:
        with pytest.raises(StatsError):
            EffectEstimate(point_pp=0.0, ci_low_pp=-math.inf, ci_high_pp=1.0, n_items=10, repeats=3)

    def test_rejects_empty_n(self) -> None:
        with pytest.raises(StatsError):
            EffectEstimate(point_pp=0.0, ci_low_pp=-1.0, ci_high_pp=1.0, n_items=0, repeats=3)

    def test_format_never_rounds_the_interval_away(self) -> None:
        estimate = EffectEstimate(
            point_pp=-18.4, ci_low_pp=-24.14, ci_high_pp=-12.86, n_items=200, repeats=5
        )
        assert estimate.format_ci() == "[-24.1, -12.9]"
        assert estimate.ci_width_pp == pytest.approx(11.28)
        assert not estimate.straddles_zero


def test_mean_of_empty_sample_is_an_error() -> None:
    with pytest.raises(StatsError):
        mean([])
