from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ZTestResult:
    """Full result of a two-proportion z-test."""

    cr_a: float
    cr_b: float
    delta: float          # absolute difference CR_B - CR_A
    relative_lift: float  # delta / cr_a (or 0 if cr_a == 0)
    z: float
    p_value: float
    ci_lower: float       # 95% CI lower bound on delta (unpooled SE)
    ci_upper: float       # 95% CI upper bound on delta
    se_pool: float
    se_unpooled: float
    significant: bool
    alpha: float
    n_a: int = 0
    n_b: int = 0


def two_proportion_ztest(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    alpha: float = 0.05,
) -> ZTestResult:
    """Two-proportion z-test (two-sided).

    Args:
        k_a: Conversions in group A.
        n_a: Total visitors in group A.
        k_b: Conversions in group B.
        n_b: Total visitors in group B.
        alpha: Significance level.

    Returns:
        ZTestResult with all computed statistics.

    Raises:
        ValueError: If n_a or n_b is zero, or if k > n.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError(f"Sample sizes must be positive, got n_a={n_a}, n_b={n_b}")
    if k_a > n_a:
        raise ValueError(f"Conversions k_a={k_a} cannot exceed n_a={n_a}")
    if k_b > n_b:
        raise ValueError(f"Conversions k_b={k_b} cannot exceed n_b={n_b}")

    cr_a = k_a / n_a
    cr_b = k_b / n_b
    delta = cr_b - cr_a

    p_pool = (k_a + k_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    se_unpooled = math.sqrt(cr_a * (1 - cr_a) / n_a + cr_b * (1 - cr_b) / n_b)

    if se_pool == 0:
        z, p_value = 0.0, 1.0
    else:
        z = delta / se_pool
        p_value = float(2 * (1 - stats.norm.cdf(abs(z))))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = delta - z_crit * se_unpooled
    ci_upper = delta + z_crit * se_unpooled

    return ZTestResult(
        cr_a=cr_a,
        cr_b=cr_b,
        delta=delta,
        relative_lift=(delta / cr_a) if cr_a > 0 else 0.0,
        z=z,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        se_pool=se_pool,
        se_unpooled=se_unpooled,
        significant=(p_value < alpha),
        alpha=alpha,
        n_a=n_a,
        n_b=n_b,
    )
