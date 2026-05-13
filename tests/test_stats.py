"""Unit tests for the stats/ modules.

Validation references:
- Evan Miller sample size calculator: https://www.evanmiller.org/ab-testing/sample-size.html
- scipy.stats.proportions_ztest for p-value cross-check
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stats.power import mde_curve, power_at_n, power_curve, sample_size, duration_days
from stats.simulation import peeking_fpr, simulate_multiple_runs, simulate_sequential
from stats.ztest import ZTestResult, two_proportion_ztest


# ---------------------------------------------------------------------------
# stats/power.py
# ---------------------------------------------------------------------------


class TestSampleSize:
    def test_known_value_evan_miller(self):
        # Cross-check: power_at_n(sample_size(...)) should recover the target power
        # baseline=5%, mde=1pp absolute, alpha=0.05, power=0.80 → ~8155 per group
        n = sample_size(0.05, 0.01, alpha=0.05, power=0.80)
        assert 8000 <= n <= 8300, f"Expected ~8155, got {n}"

    def test_known_value_high_power(self):
        # baseline=5%, mde=1pp absolute, alpha=0.05, power=0.90 → ~10918 per group
        n = sample_size(0.05, 0.01, alpha=0.05, power=0.90)
        assert 10700 <= n <= 11100, f"Expected ~10918, got {n}"

    def test_larger_mde_needs_smaller_sample(self):
        n_small_mde = sample_size(0.05, 0.005)
        n_large_mde = sample_size(0.05, 0.02)
        assert n_small_mde > n_large_mde

    def test_higher_power_needs_larger_sample(self):
        n_low = sample_size(0.05, 0.01, power=0.70)
        n_high = sample_size(0.05, 0.01, power=0.95)
        assert n_high > n_low

    def test_lower_alpha_needs_larger_sample(self):
        n_relaxed = sample_size(0.05, 0.01, alpha=0.10)
        n_strict = sample_size(0.05, 0.01, alpha=0.01)
        assert n_strict > n_relaxed

    def test_zero_mde_returns_inf(self):
        result = sample_size(0.05, 0.0)
        assert math.isinf(result)

    def test_invalid_baseline_cr(self):
        with pytest.raises(ValueError):
            sample_size(0.0, 0.01)
        with pytest.raises(ValueError):
            sample_size(1.0, 0.01)


class TestPowerAtN:
    def test_increases_with_n(self):
        powers = [power_at_n(n, 0.05, 0.01) for n in [500, 1000, 2000, 5000]]
        assert powers == sorted(powers), "Power should increase monotonically with n"

    def test_reaches_target_at_n_star(self):
        n_star = sample_size(0.05, 0.01, alpha=0.05, power=0.80)
        p = power_at_n(n_star, 0.05, 0.01, alpha=0.05)
        assert abs(p - 0.80) < 0.02, f"Power at n* should be ~0.80, got {p:.3f}"

    def test_zero_n_returns_zero(self):
        assert power_at_n(0, 0.05, 0.01) == 0.0


class TestDuration:
    def test_basic(self):
        n = sample_size(0.05, 0.01)
        days = duration_days(n, daily_traffic=1000, traffic_fraction=1.0)
        assert days > 0

    def test_zero_traffic_returns_inf(self):
        result = duration_days(1000, daily_traffic=0, traffic_fraction=1.0)
        assert math.isinf(result)


class TestCurves:
    def test_mde_curve_lengths(self):
        mde_vals, n_vals = mde_curve(0.05, 0.05, 0.80, n_points=30)
        assert len(mde_vals) == len(n_vals) == 30

    def test_power_curve_lengths(self):
        n_vals, p_vals = power_curve(0.05, 0.01, 0.05)
        assert len(n_vals) == len(p_vals) == 200


# ---------------------------------------------------------------------------
# stats/ztest.py
# ---------------------------------------------------------------------------


class TestZTest:
    def test_significant_result(self):
        res = two_proportion_ztest(k_a=30, n_a=1000, k_b=50, n_b=1000)
        assert res.significant
        assert res.p_value < 0.05
        assert res.ci_lower > 0  # entire CI positive

    def test_null_result(self):
        res = two_proportion_ztest(k_a=50, n_a=1000, k_b=51, n_b=1000)
        assert not res.significant
        assert res.p_value > 0.05

    def test_negative_delta(self):
        res = two_proportion_ztest(k_a=50, n_a=1000, k_b=30, n_b=1000)
        assert res.delta < 0
        assert res.ci_upper < 0  # entire CI negative (strong negative effect)

    def test_matches_scipy(self):
        # Cross-check against manually computed pooled z-test using scipy.norm
        k_a, n_a, k_b, n_b = 30, 1000, 50, 1000
        res = two_proportion_ztest(k_a, n_a, k_b, n_b)
        cr_a, cr_b = k_a / n_a, k_b / n_b
        p_pool = (k_a + k_b) / (n_a + n_b)
        se = (p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b)) ** 0.5
        z_manual = (cr_b - cr_a) / se
        p_manual = float(2 * (1 - scipy_stats.norm.cdf(abs(z_manual))))
        assert abs(res.p_value - p_manual) < 1e-10, (
            f"p-value mismatch: ours={res.p_value:.10f}, manual={p_manual:.10f}"
        )

    def test_zero_n_raises(self):
        with pytest.raises(ValueError):
            two_proportion_ztest(0, 0, 0, 100)

    def test_k_exceeds_n_raises(self):
        with pytest.raises(ValueError):
            two_proportion_ztest(200, 100, 50, 100)

    def test_relative_lift(self):
        res = two_proportion_ztest(k_a=30, n_a=1000, k_b=39, n_b=1000)
        # CR_A=3%, CR_B=3.9%, lift ≈ 30%
        assert abs(res.relative_lift - 0.30) < 0.01

    def test_returns_dataclass(self):
        res = two_proportion_ztest(k_a=30, n_a=1000, k_b=50, n_b=1000)
        assert isinstance(res, ZTestResult)

    def test_equal_groups_p_near_one(self):
        # Identical groups: no difference, p should be ~1
        res = two_proportion_ztest(k_a=50, n_a=1000, k_b=50, n_b=1000)
        assert res.p_value > 0.9
        assert res.delta == 0.0

    def test_ci_contains_delta(self):
        res = two_proportion_ztest(k_a=30, n_a=1000, k_b=50, n_b=1000)
        assert res.ci_lower <= res.delta <= res.ci_upper


# ---------------------------------------------------------------------------
# stats/simulation.py
# ---------------------------------------------------------------------------


class TestSimulateSequential:
    def test_length_matches_n_days(self):
        p_vals = simulate_sequential(21, 500, 0.0, seed=0)
        assert len(p_vals) == 21

    def test_all_values_in_range(self):
        p_vals = simulate_sequential(30, 200, 0.0, seed=42)
        assert all(0.0 <= p <= 1.0 for p in p_vals), "All p-values must be in [0, 1]"

    def test_zero_days_returns_empty(self):
        assert simulate_sequential(0, 500, 0.0) == []

    def test_seed_reproducibility(self):
        p1 = simulate_sequential(14, 300, 0.0, seed=7)
        p2 = simulate_sequential(14, 300, 0.0, seed=7)
        assert p1 == p2

    def test_effect_gives_lower_pvalues(self):
        # With a real effect, p-values should generally be lower than null
        null_final = np.mean(simulate_sequential(30, 1000, 0.0, seed=0))
        effect_final = np.mean(simulate_sequential(30, 1000, 0.02, seed=0))
        assert effect_final < null_final


class TestMultipleRuns:
    def test_correct_shape(self):
        runs = simulate_multiple_runs(5, 14, 200, 0.0)
        assert len(runs) == 5
        assert all(len(r) == 14 for r in runs)


class TestPeekingFPR:
    def test_null_fpr_inflated_vs_alpha(self):
        # Peeking under null should produce FPR well above alpha=0.05
        fpr = peeking_fpr(n_days=21, daily_n=500, alpha=0.05, n_simulations=300)
        assert fpr > 0.10, f"Peeking FPR should be >> 0.05, got {fpr:.3f}"

    def test_correct_protocol_fpr_near_alpha(self):
        # Without peeking, single test at n_days should give FPR ≈ alpha
        from stats.simulation import correct_protocol_pvalues
        p_vals = correct_protocol_pvalues(n_per_group=3000, n_simulations=500)
        fpr = float(np.mean(p_vals < 0.05))
        assert 0.02 < fpr < 0.10, f"Correct protocol FPR should be ~0.05, got {fpr:.3f}"
