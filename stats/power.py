from __future__ import annotations

import math

import numpy as np
from scipy import stats


def sample_size(
    baseline_cr: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Sample size per group using the Fleiss formula for two proportions.

    Args:
        baseline_cr: Current conversion rate (0–1).
        mde: Minimum detectable effect, absolute (e.g. 0.01 for +1pp).
        alpha: Significance level.
        power: Desired statistical power (1 - beta).

    Returns:
        Sample size per group (ceiling integer).

    Raises:
        ValueError: If parameters are out of valid range.
    """
    if not (0 < baseline_cr < 1):
        raise ValueError(f"baseline_cr must be in (0, 1), got {baseline_cr}")
    if mde == 0:
        return math.inf  # type: ignore[return-value]
    p1 = baseline_cr
    p2 = min(baseline_cr + mde, 0.999)
    if p1 == p2:
        raise ValueError("baseline_cr + mde must differ from baseline_cr")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = (z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2
    return int(math.ceil(n))


def power_at_n(
    n: int,
    baseline_cr: float,
    mde: float,
    alpha: float = 0.05,
) -> float:
    """Statistical power for a given sample size per group.

    Args:
        n: Sample size per group.
        baseline_cr: Current conversion rate (0–1).
        mde: Minimum detectable effect, absolute.
        alpha: Significance level.

    Returns:
        Power value in [0, 1].
    """
    if n <= 0:
        return 0.0
    p1 = baseline_cr
    p2 = min(baseline_cr + mde, 0.999)
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    if se == 0:
        return 0.0
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z = (p2 - p1) / se - z_alpha
    return float(stats.norm.cdf(z))


def duration_days(
    n_per_group: int,
    daily_traffic: int,
    traffic_fraction: float,
) -> int | float:
    """Days needed to reach 2 × n_per_group users.

    Returns:
        Integer days, or float('inf') if effective daily traffic is zero.
    """
    effective_daily = daily_traffic * traffic_fraction
    if effective_daily < 1:
        return float("inf")
    return int(math.ceil(2 * n_per_group / effective_daily))


def mde_curve(
    baseline_cr: float,
    alpha: float,
    power: float,
    n_points: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """(mde_array, n_array) pairs for the trade-off curve.

    Args:
        baseline_cr: Current conversion rate (0–1).
        alpha: Significance level.
        power: Desired power.
        n_points: Number of MDE grid points.

    Returns:
        Tuple of arrays (mde_values, sample_sizes_per_group).
    """
    mde_values = np.linspace(0.001, min(0.05, 1 - baseline_cr - 0.001), n_points)
    n_values = np.array([sample_size(baseline_cr, float(m), alpha, power) for m in mde_values])
    return mde_values, n_values


def power_curve(
    baseline_cr: float,
    mde: float,
    alpha: float,
    n_max_multiplier: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(n_array, power_array) pairs for the S-shaped power curve.

    Args:
        baseline_cr: Current conversion rate (0–1).
        mde: Minimum detectable effect, absolute.
        alpha: Significance level.
        n_max_multiplier: Upper bound = n_target × multiplier.

    Returns:
        Tuple of arrays (sample_sizes, power_values).
    """
    n_target = sample_size(baseline_cr, mde, alpha)
    if math.isinf(n_target):
        n_target = 100_000
    n_values = np.linspace(50, int(n_target * n_max_multiplier), 200)
    power_values = np.array([power_at_n(int(n), baseline_cr, mde, alpha) for n in n_values])
    return n_values, power_values
