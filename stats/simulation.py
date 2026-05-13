from __future__ import annotations

import numpy as np

from .ztest import two_proportion_ztest


def simulate_sequential(
    n_days: int,
    daily_n: int,
    true_effect: float,
    alpha: float = 0.05,
    seed: int | None = None,
) -> list[float]:
    """Simulate a sequential A/B test, computing a cumulative z-test each day.

    Args:
        n_days: Number of days to run the test.
        daily_n: Number of users per group per day.
        true_effect: True absolute lift on CR (0.0 = null hypothesis).
        alpha: Significance level (not used for stopping — test always runs full duration).
        seed: RNG seed for reproducibility.

    Returns:
        List of cumulative p-values, one per day.
    """
    if n_days <= 0:
        return []

    rng = np.random.default_rng(seed)
    cr_a = 0.03
    cr_b = min(cr_a + true_effect, 0.999)
    k_a = k_b = n_a = n_b = 0
    p_values: list[float] = []

    for _ in range(n_days):
        k_a += int(rng.binomial(daily_n, cr_a))
        k_b += int(rng.binomial(daily_n, cr_b))
        n_a += daily_n
        n_b += daily_n

        if k_a > 0 and k_b > 0 and n_a >= 2 and n_b >= 2:
            res = two_proportion_ztest(k_a, n_a, k_b, n_b, alpha)
            p_values.append(res.p_value)
        else:
            p_values.append(1.0)

    return p_values


def simulate_multiple_runs(
    n_runs: int,
    n_days: int,
    daily_n: int,
    true_effect: float,
    alpha: float = 0.05,
) -> list[list[float]]:
    """Run simulate_sequential n_runs times with sequential seeds.

    Args:
        n_runs: Number of independent simulations.
        n_days: Days per simulation.
        daily_n: Users per group per day.
        true_effect: True absolute lift (0 = null).
        alpha: Significance level.

    Returns:
        List of n_runs p-value sequences.
    """
    return [
        simulate_sequential(n_days, daily_n, true_effect, alpha, seed=i)
        for i in range(n_runs)
    ]


def peeking_fpr(
    n_days: int,
    daily_n: int,
    alpha: float = 0.05,
    n_simulations: int = 1000,
) -> float:
    """False positive rate when peeking daily under the null hypothesis.

    A "false positive" occurs if p < alpha on ANY day during the test.

    Args:
        n_days: Test duration in days.
        daily_n: Users per group per day.
        alpha: Significance threshold.
        n_simulations: Number of Monte Carlo runs.

    Returns:
        Fraction of simulations with at least one false positive.
    """
    false_positives = sum(
        1
        for i in range(n_simulations)
        if any(p < alpha for p in simulate_sequential(n_days, daily_n, 0.0, alpha, seed=i))
    )
    return false_positives / n_simulations


def peeking_fpr_by_day(
    n_days: int,
    daily_n: int,
    alpha: float = 0.05,
    n_simulations: int = 1000,
) -> np.ndarray:
    """Cumulative FPR by day: fraction stopped on or before day d.

    Returns:
        Array of length n_days with cumulative false positive rates.
    """
    stopped = np.zeros(n_days)
    for i in range(n_simulations):
        p_vals = simulate_sequential(n_days, daily_n, 0.0, alpha, seed=i)
        for day, p in enumerate(p_vals):
            if p < alpha:
                stopped[day] += 1
                break  # count only first crossing
    return np.cumsum(stopped) / n_simulations


def correct_protocol_pvalues(
    n_per_group: int,
    alpha: float = 0.05,
    n_simulations: int = 1000,
) -> np.ndarray:
    """p-values from tests run to planned n (no peeking), null hypothesis.

    Returns:
        Array of n_simulations p-values (should be uniform on [0,1]).
    """
    rng = np.random.default_rng(0)
    cr = 0.03
    p_values = np.empty(n_simulations)
    for i in range(n_simulations):
        k_a = int(rng.binomial(n_per_group, cr))
        k_b = int(rng.binomial(n_per_group, cr))
        res = two_proportion_ztest(k_a, n_per_group, k_b, n_per_group, alpha)
        p_values[i] = res.p_value
    return p_values


def peeking_final_pvalues(
    n_per_group: int,
    daily_n: int,
    alpha: float = 0.05,
    n_simulations: int = 1000,
) -> np.ndarray:
    """p-values when stopping early on significance, null hypothesis.

    Returns p at the day of stopping (or last day), showing spike near 0.
    """
    n_days = max(1, 2 * n_per_group // daily_n)
    p_finals = np.empty(n_simulations)
    for i in range(n_simulations):
        p_vals = simulate_sequential(n_days, daily_n, 0.0, alpha, seed=i)
        stopped = next((p for p in p_vals if p < alpha), p_vals[-1] if p_vals else 1.0)
        p_finals[i] = stopped
    return p_finals
