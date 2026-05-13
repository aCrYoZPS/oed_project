from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats

from stats.power import mde_curve, power_curve, sample_size, duration_days
from stats.simulation import (
    correct_protocol_pvalues,
    peeking_final_pvalues,
)
from stats.ztest import ZTestResult
from viz.theme import COLORS, LAYOUT_DEFAULTS


def _base_layout(**kwargs) -> dict:
    layout = {**LAYOUT_DEFAULTS}
    layout.update(kwargs)
    return layout


def _axis(**kwargs) -> dict:
    """Dark-theme axis defaults merged with per-chart overrides."""
    base = dict(
        gridcolor=COLORS["grid"],
        linecolor=COLORS["grid"],
        tickcolor=COLORS["text_dim"],
        tickfont=dict(color=COLORS["text_dim"]),
        title_font=dict(color=COLORS["text"]),
        zerolinecolor=COLORS["grid"],
    )
    base.update(kwargs)
    return base


def chart_tradeoff_curve(
    baseline_cr: float,
    mde_selected: float,
    alpha: float,
    power_levels: tuple[float, ...] = (0.70, 0.80, 0.90),
) -> go.Figure:
    """Viz 1: Hyperbolic trade-off between MDE and required sample size.

    Three power level curves; vertical line at current MDE selection.
    """
    fig = go.Figure()
    styles = {0.70: dict(dash="dot", width=1.5), 0.80: dict(dash="solid", width=3), 0.90: dict(dash="dot", width=1.5)}

    for pw in power_levels:
        mde_vals, n_vals = mde_curve(baseline_cr, alpha, pw, n_points=60)
        fig.add_trace(go.Scatter(
            x=mde_vals * 100,
            y=n_vals,
            mode="lines",
            name=f"Мощность {int(pw*100)}%",
            line=dict(color=COLORS["primary"] if pw == 0.80 else COLORS["secondary"], **styles[pw]),
            hovertemplate="MDE = %{x:.2f}%<br>n на группу = %{y:,.0f}<extra></extra>",
        ))

    n_at_selected = sample_size(baseline_cr, mde_selected, alpha, 0.80)
    if not math.isinf(n_at_selected):
        fig.add_vline(
            x=mde_selected * 100,
            line_dash="dash",
            line_color=COLORS["warning"],
            annotation_text=f"n = {n_at_selected:,}",
            annotation_position="top right",
        )

    fig.update_layout(
        **_base_layout(title="Размер выборки vs MDE"),
        xaxis=_axis(title="MDE (пп)", ticksuffix="%"),
        yaxis=_axis(title="n на группу (лог)", type="log"),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 2 — Power curve (S-curve)
# ---------------------------------------------------------------------------


def chart_power_curve(
    baseline_cr: float,
    mde: float,
    alpha: float,
    power_threshold: float,
) -> go.Figure:
    """Viz 2: S-shaped power vs sample size curve with shaded regions."""
    n_vals, power_vals = power_curve(baseline_cr, mde, alpha)
    n_target = sample_size(baseline_cr, mde, alpha, power_threshold)
    if math.isinf(n_target):
        n_target = int(n_vals[-1])

    # Split into underpowered / powered regions
    mask = n_vals <= n_target
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=n_vals[mask], y=power_vals[mask],
        fill="tozeroy", fillcolor="rgba(240,82,82,0.25)",
        line=dict(color=COLORS["danger"], width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=n_vals[~mask], y=power_vals[~mask],
        fill="tozeroy", fillcolor="rgba(52,211,153,0.25)",
        line=dict(color=COLORS["success"], width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=n_vals, y=power_vals,
        mode="lines",
        name="Мощность",
        line=dict(color=COLORS["primary"], width=2.5),
        hovertemplate="n = %{x:,.0f}<br>Мощность = %{y:.1%}<extra></extra>",
    ))

    fig.add_hline(
        y=power_threshold,
        line_dash="dash", line_color=COLORS["danger"],
        annotation_text=f"{power_threshold:.0%}",
        annotation_position="right",
    )
    if not math.isinf(n_target):
        fig.add_vline(
            x=n_target, line_dash="dash", line_color=COLORS["warning"],
            annotation_text=f"n* = {n_target:,}",
            annotation_position="top left",
        )

    fig.update_layout(
        **_base_layout(title="Мощность vs размер выборки"),
        xaxis=_axis(title="n на группу"),
        yaxis=_axis(title="Мощность", tickformat=".0%", range=[0, 1.05]),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 3 — Timeline bar chart
# ---------------------------------------------------------------------------


def chart_timeline(
    n_per_group: int,
    daily_traffic: int,
    traffic_fraction: float,
) -> go.Figure:
    """Viz 3: Test duration under pessimistic / base / optimistic traffic."""
    today = date.today()
    scenarios = [
        ("Пессимист (−30%)", 0.70),
        ("Базовый", 1.00),
        ("Оптимист (+30%)", 1.30),
    ]
    days_list, colors, labels = [], [], []
    for label, mult in scenarios:
        d = duration_days(n_per_group, int(daily_traffic * mult), traffic_fraction)
        if math.isinf(d):
            d = 999
        days_list.append(d)
        if d <= 7:
            colors.append(COLORS["success"])
        elif d <= 28:
            colors.append(COLORS["warning"])
        else:
            colors.append(COLORS["danger"])
        end_date = today + timedelta(days=int(d))
        labels.append(f"{int(d)} дн. ({end_date.strftime('%d.%m')})")

    fig = go.Figure(go.Bar(
        x=days_list,
        y=[s[0] for s in scenarios],
        orientation="h",
        marker_color=colors,
        text=labels,
        textposition="outside",
        hovertemplate="%{y}: %{x} дней<extra></extra>",
    ))
    fig.add_vline(x=14, line_dash="dot", line_color=COLORS["secondary"],
                  annotation_text="2 недели", annotation_position="top right")

    max_days = max(days_list)
    fig.update_layout(
        **_base_layout(title="Длительность теста"),
        xaxis=_axis(title="Дней", range=[0, max_days * 1.25]),
        yaxis=_axis(title=""),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 4 — Z-distribution with p-value visualization
# ---------------------------------------------------------------------------


def chart_z_distribution(result: ZTestResult) -> go.Figure:
    """Viz 4: Null distribution, rejection zones, observed z-statistic."""
    se = result.se_pool if result.se_pool > 0 else 0.001
    z_crit = scipy_stats.norm.ppf(1 - result.alpha / 2)

    x = np.linspace(-4, 4, 400)
    y = scipy_stats.norm.pdf(x)

    fig = go.Figure()

    # Full null distribution
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color=COLORS["secondary"], width=2),
        name="H₀ распределение",
        hoverinfo="skip",
    ))

    # Alpha rejection zones (both tails)
    mask_right = x >= z_crit
    mask_left = x <= -z_crit
    for mask, name in [(mask_right, "Зона отвержения H₀"), (mask_left, None)]:
        fig.add_trace(go.Scatter(
            x=np.concatenate([[x[mask][0]], x[mask], [x[mask][-1]]]),
            y=np.concatenate([[0], y[mask], [0]]),
            fill="toself", fillcolor=COLORS["type_i"],
            line=dict(width=0), name=name,
            showlegend=(name is not None),
            hoverinfo="skip",
        ))

    # p-value area (beyond observed |z|)
    z_obs = abs(result.z)
    if z_obs > 0:
        mask_pv_r = x >= z_obs
        mask_pv_l = x <= -z_obs
        for mask in [mask_pv_r, mask_pv_l]:
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=np.concatenate([[x[mask][0]], x[mask], [x[mask][-1]]]),
                    y=np.concatenate([[0], y[mask], [0]]),
                    fill="toself", fillcolor="rgba(243,156,18,0.4)",
                    line=dict(width=0), name="p-value", showlegend=False,
                    hoverinfo="skip",
                ))

    # Observed z-statistic line
    z_plot = max(min(result.z, 4.0), -4.0)
    fig.add_vline(
        x=z_plot, line_dash="solid", line_color=COLORS["primary"],
        annotation_text=f"z = {result.z:.2f}<br>p = {result.p_value:.4f}",
        annotation_position="top right" if z_plot > 0 else "top left",
    )

    fig.update_layout(
        **_base_layout(title="Нулевое распределение и p-value"),
        xaxis=_axis(title="z-статистика"),
        yaxis=_axis(title="Плотность вероятности"),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 5 — Confidence interval (dot-and-whisker)
# ---------------------------------------------------------------------------


def chart_ci(result: ZTestResult) -> go.Figure:
    """Viz 5: 95% confidence interval on the effect (delta), dot-and-whisker."""
    ci_overlaps_zero = result.ci_lower <= 0 <= result.ci_upper
    point_color = COLORS["secondary"] if ci_overlaps_zero else COLORS["success"]

    fig = go.Figure()

    # Whisker line
    fig.add_trace(go.Scatter(
        x=[result.ci_lower * 100, result.ci_upper * 100],
        y=[0, 0],
        mode="lines",
        line=dict(color=point_color, width=2.5),
        showlegend=False, hoverinfo="skip",
    ))
    # CI endpoints
    fig.add_trace(go.Scatter(
        x=[result.ci_lower * 100, result.ci_upper * 100],
        y=[0, 0],
        mode="markers",
        marker=dict(color=point_color, size=10, symbol="line-ew", line_width=2.5),
        showlegend=False,
        hovertemplate="%{x:.3f}%<extra></extra>",
    ))
    # Point estimate
    fig.add_trace(go.Scatter(
        x=[result.delta * 100], y=[0],
        mode="markers",
        marker=dict(color=point_color, size=14),
        name=f"Δ = {result.delta*100:+.3f}%",
        hovertemplate="Δ = %{x:.3f}%<extra></extra>",
    ))

    fig.add_vline(x=0, line_dash="dot", line_color=COLORS["secondary"],
                  annotation_text="нет эффекта", annotation_position="top right")

    margin = max(abs(result.ci_lower), abs(result.ci_upper)) * 100 * 1.4
    fig.update_layout(
        **_base_layout(title="95% доверительный интервал эффекта"),
        xaxis=_axis(title="Разница конверсий (пп)", ticksuffix="%", range=[-margin, margin]),
        yaxis=_axis(showticklabels=False, range=[-1, 1]),
        height=250,
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 6 — Bar chart with error bars
# ---------------------------------------------------------------------------


def chart_conversion_bars(result: ZTestResult) -> go.Figure:
    """Viz 6: CR_A and CR_B bars with 95% CI error bars and delta annotation."""
    bar_color = COLORS["success"] if result.significant else COLORS["danger"]
    z_crit = scipy_stats.norm.ppf(1 - result.alpha / 2)
    # Proper 95% CI half-widths using individual sample sizes
    err_a = z_crit * math.sqrt(result.cr_a * (1 - result.cr_a) / result.n_a) if result.n_a > 0 else 0.0
    err_b = z_crit * math.sqrt(result.cr_b * (1 - result.cr_b) / result.n_b) if result.n_b > 0 else 0.0

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Группа A", "Группа B"],
        y=[result.cr_a * 100, result.cr_b * 100],
        marker_color=[COLORS["secondary"], bar_color],
        error_y=dict(
            type="data",
            array=[err_a * 100, err_b * 100],
            visible=True,
            color=COLORS["secondary"],
        ),
        text=[f"{result.cr_a*100:.2f}%", f"{result.cr_b*100:.2f}%"],
        textposition="outside",
        hovertemplate="%{x}: %{y:.3f}%<extra></extra>",
    ))

    # Delta annotation
    y_max = max(result.cr_a, result.cr_b) * 100
    fig.add_annotation(
        x="Группа B", y=y_max * 1.12,
        text=f"{result.delta*100:+.3f}%",
        showarrow=False, font=dict(size=13, color=bar_color, family="Inter"),
    )

    y_min = min(result.cr_a, result.cr_b) * 100
    fig.update_layout(
        **_base_layout(title="Конверсия групп A и B"),
        yaxis=_axis(
            title="Конверсия (%)",
            ticksuffix="%",
            range=[max(0, y_min - y_min * 0.15), y_max * 1.25],
        ),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 7 — Sequential p-value plot
# ---------------------------------------------------------------------------


def chart_sequential_pvalue(
    all_runs: list[list[float]],
    alpha: float,
    highlight_idx: int = 0,
) -> go.Figure:
    """Viz 7: Daily p-value curves. Multiple runs shown as semi-transparent."""
    fig = go.Figure()
    n_days = len(all_runs[0]) if all_runs else 0
    days = list(range(1, n_days + 1))

    if len(all_runs) > 1:
        for i, run in enumerate(all_runs):
            if i == highlight_idx:
                continue
            fig.add_trace(go.Scatter(
                x=days, y=run,
                mode="lines",
                line=dict(color="rgba(170,170,170,0.25)", width=1),
                showlegend=False, hoverinfo="skip",
            ))

    # Highlighted run
    if all_runs:
        run = all_runs[highlight_idx]
        # Flag days where p < alpha
        flag_days = [d for d, p in zip(days, run) if p < alpha]
        flag_pvals = [run[d - 1] for d in flag_days]

        fig.add_trace(go.Scatter(
            x=days, y=run,
            mode="lines",
            line=dict(color=COLORS["primary"], width=2.5),
            name="p-value",
            hovertemplate="День %{x}<br>p = %{y:.4f}<extra></extra>",
        ))
        if flag_days:
            fig.add_trace(go.Scatter(
                x=flag_days, y=flag_pvals,
                mode="markers",
                marker=dict(color=COLORS["danger"], size=9, symbol="triangle-up"),
                name=f"🚩 p < {alpha} ({len(flag_days)} дн.)",
                hovertemplate="День %{x}: p = %{y:.4f}<extra></extra>",
            ))

    fig.add_hline(y=alpha, line_dash="dash", line_color=COLORS["danger"],
                  annotation_text=f"α = {alpha}", annotation_position="right")

    fig.update_layout(
        **_base_layout(title="p-value по дням теста"),
        xaxis=_axis(title="День теста"),
        yaxis=_axis(title="p-value", type="log", autorange="reversed"),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 8 — False positive accumulation (FWER)
# ---------------------------------------------------------------------------


def chart_fpr_accumulation(alpha: float = 0.05, max_tests: int = 20) -> go.Figure:
    """Viz 8: Family-wise error rate vs number of simultaneous tests."""
    m = np.arange(1, max_tests + 1)
    fpr_uncorrected = 1 - (1 - alpha) ** m
    fpr_bonferroni = np.full_like(m, alpha, dtype=float)

    fig = go.Figure()

    # Shaded risk zone between curves
    fig.add_trace(go.Scatter(
        x=np.concatenate([m, m[::-1]]),
        y=np.concatenate([fpr_uncorrected, fpr_bonferroni[::-1]]),
        fill="toself", fillcolor="rgba(240,82,82,0.20)",
        line=dict(width=0), name="Зона риска", showlegend=True, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=m, y=fpr_uncorrected, mode="lines",
        line=dict(color=COLORS["danger"], width=2.5),
        name="Без поправки",
        hovertemplate="m = %{x}<br>FPR = %{y:.1%}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=m, y=fpr_bonferroni, mode="lines",
        line=dict(color=COLORS["success"], width=2.5, dash="dash"),
        name="Поправка Бонферрони",
        hovertemplate="m = %{x}<br>FPR = %{y:.1%}<extra></extra>",
    ))

    fig.update_layout(
        **_base_layout(title="Вероятность ложного срабатывания vs число тестов"),
        xaxis=_axis(title="Число одновременных тестов/метрик"),
        yaxis=_axis(title="P(хотя бы один false positive)", tickformat=".0%", range=[0, 1.05]),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 9 — Type I / Type II error diagram
# ---------------------------------------------------------------------------


def chart_error_types(
    baseline_cr: float,
    mde: float,
    n: int,
    alpha: float = 0.05,
) -> go.Figure:
    """Viz 9: Two overlapping normals showing alpha, beta, and power zones."""
    p1 = baseline_cr
    p2 = min(baseline_cr + mde, 0.999)
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    if se == 0:
        se = 0.001
    z_crit = scipy_stats.norm.ppf(1 - alpha / 2)
    crit_val = z_crit * se  # critical value in raw delta units

    # Range: centre on midpoint of H0 and H1
    delta = p2 - p1
    x = np.linspace(-4 * se, delta + 4 * se, 500)
    h0_pdf = scipy_stats.norm.pdf(x, 0, se)
    h1_pdf = scipy_stats.norm.pdf(x, delta, se)

    fig = go.Figure()

    def _fill_region(x_arr, y_arr, color, name):
        fig.add_trace(go.Scatter(
            x=np.concatenate([[x_arr[0]], x_arr, [x_arr[-1]]]),
            y=np.concatenate([[0], y_arr, [0]]),
            fill="toself", fillcolor=color,
            line=dict(width=0), name=name, hoverinfo="skip",
        ))

    # True negative: H0 to the left of crit_val
    mask_tn = x <= crit_val
    _fill_region(x[mask_tn], h0_pdf[mask_tn], COLORS["tn_fill"], "Верно: H₀ принята")
    # Type I error (alpha): H0 to the right of crit_val
    mask_alpha = x >= crit_val
    _fill_region(x[mask_alpha], h0_pdf[mask_alpha], COLORS["type_i"], f"Ошибка I рода (α)")
    # Type II error (beta): H1 to the left of crit_val
    mask_beta = x <= crit_val
    _fill_region(x[mask_beta], h1_pdf[mask_beta], COLORS["type_ii"], f"Ошибка II рода (β)")
    # Power: H1 to the right of crit_val
    mask_power = x >= crit_val
    _fill_region(x[mask_power], h1_pdf[mask_power], COLORS["power_fill"], "Мощность (1−β)")

    # Distribution outlines
    fig.add_trace(go.Scatter(x=x, y=h0_pdf, mode="lines",
                             line=dict(color=COLORS["secondary"], width=2),
                             name="H₀: нет эффекта", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=h1_pdf, mode="lines",
                             line=dict(color=COLORS["primary"], width=2),
                             name="H₁: есть эффект (MDE)", hoverinfo="skip"))

    # Critical value line
    fig.add_vline(x=crit_val, line_dash="dash", line_color=COLORS["warning"],
                  annotation_text=f"Критическая область", annotation_position="top right")

    # Annotation box
    beta_val = scipy_stats.norm.cdf(crit_val, delta, se)
    power_val = 1 - beta_val
    alpha_val = 1 - scipy_stats.norm.cdf(crit_val, 0, se)
    fig.add_annotation(
        x=0.02, y=0.97, xref="paper", yref="paper", showarrow=False,
        align="left",
        text=(f"<b>α</b> = {alpha_val:.1%}<br>"
              f"<b>β</b> = {beta_val:.1%}<br>"
              f"<b>Мощность</b> = {power_val:.1%}"),
        bgcolor=COLORS["background"], bordercolor=COLORS["grid"], borderwidth=1,
        font=dict(size=12, color=COLORS["text"]),
    )

    fig.update_layout(
        **_base_layout(title="Ошибки I и II рода"),
        xaxis=_axis(title="Разница конверсий"),
        yaxis=_axis(title="Плотность вероятности"),
    )
    return fig


# ---------------------------------------------------------------------------
# Chart 10 — Stopping rule comparison
# ---------------------------------------------------------------------------


def chart_stopping_comparison(
    n_per_group: int = 1000,
    daily_n: int = 100,
    alpha: float = 0.05,
    n_simulations: int = 500,
) -> go.Figure:
    """Viz 10: P-value histograms — correct protocol vs peeking."""
    p_correct = correct_protocol_pvalues(n_per_group, alpha, n_simulations)
    p_peeking = peeking_final_pvalues(n_per_group, daily_n, alpha, n_simulations)

    fpr_correct = float(np.mean(p_correct < alpha))
    fpr_peeking = float(np.mean(p_peeking < alpha))

    fig = make_subplots(
        cols=2,
        subplot_titles=[
            f"Правильный протокол<br><b>FPR = {fpr_correct:.0%}</b>",
            f"Пикинг (ранняя остановка)<br><b style='color:{COLORS['danger']}'>FPR = {fpr_peeking:.0%}</b>",
        ],
    )

    bins = np.linspace(0, 1, 21)
    for col, (pvals, color) in enumerate(
        [(p_correct, COLORS["success"]), (p_peeking, COLORS["danger"])], start=1
    ):
        counts, edges = np.histogram(pvals, bins=bins)
        fig.add_trace(
            go.Bar(
                x=(edges[:-1] + edges[1:]) / 2,
                y=counts,
                marker_color=color,
                name=["Правильный", "Пикинг"][col - 1],
                hovertemplate="p ∈ [%{x:.2f}]<br>Кол-во: %{y}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )

    fig.add_hline(
        y=n_simulations / 20,
        line_dash="dot", line_color=COLORS["secondary"],
        annotation_text="Ожидаемое (равномерное)",
    )

    fig.update_layout(
        **_base_layout(title="Распределение p-value: правильный протокол vs пикинг"),
        showlegend=False,
    )
    fig.update_xaxes(**_axis(title="p-value"))
    fig.update_yaxes(**_axis(title="Число симуляций"))
    return fig
