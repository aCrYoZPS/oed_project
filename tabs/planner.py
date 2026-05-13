from __future__ import annotations

import math

import streamlit as st

from stats.power import sample_size, duration_days
from viz.charts import chart_tradeoff_curve, chart_power_curve, chart_timeline

_PRESETS = {
    "🏠 Лендинг (низкая CR)": dict(baseline_cr=1.0, mde=0.3, daily_traffic=500),
    "📧 Email рассылка": dict(baseline_cr=20.0, mde=2.0, daily_traffic=5000),
    "🖱️ Кнопка в приложении": dict(baseline_cr=5.0, mde=1.0, daily_traffic=1000),
}


def render() -> None:
    st.header("📐 Планировщик A/B теста")
    st.caption("Рассчитайте нужный размер выборки и длительность теста перед запуском.")

    st.write("**Быстрые сценарии:**")
    preset_cols = st.columns(len(_PRESETS))
    for col, (label, vals) in zip(preset_cols, _PRESETS.items()):
        if col.button(label, use_container_width=True):
            for k, v in vals.items():
                st.session_state[k] = v
            st.rerun()

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        baseline_cr_pct = st.slider(
            "Baseline CR — текущая конверсия (%)",
            min_value=0.1, max_value=30.0, step=0.1,
            key="baseline_cr",
            help="Текущая конверсия вашего сайта/продукта (например, 3% = 0.03).",
        )
        mde_pct = st.slider(
            "MDE — минимальный детектируемый эффект (пп)",
            min_value=0.1, max_value=10.0, step=0.1,
            key="mde",
            help="Наименьший эффект, который важно не пропустить. MDE = 1пп означает рост с 3% до 4%.",
        )
        alpha = st.selectbox(
            "Уровень значимости (α)",
            options=[0.01, 0.05, 0.10],
            index=1,
            key="alpha",
            help="α = 0.05 — готовы ошибиться в 1 из 20 тестов (ложная тревога).",
        )
    with c2:
        power = st.selectbox(
            "Статистическая мощность (1−β)",
            options=[0.70, 0.80, 0.90, 0.95],
            index=1,
            key="power",
            help="Мощность 0.80 — в 1 из 5 тестов реальный эффект останется незамеченным.",
        )
        daily_traffic = st.number_input(
            "Дневной трафик (пользователей/день)",
            min_value=100, max_value=1_000_000, step=100,
            key="daily_traffic",
            help="Общее число уникальных пользователей в день на всём сайте/приложении.",
        )
        traffic_fraction = st.slider(
            "Доля трафика на тест",
            min_value=0.10, max_value=1.00, step=0.05,
            key="traffic_fraction",
            format="%.0f%%",
            help="Какую долю трафика направить в тест. Остаток видит контрол.",
        )

    baseline_cr = baseline_cr_pct / 100
    mde = mde_pct / 100

    if baseline_cr + mde >= 1.0:
        st.warning("⚠️ Baseline CR + MDE ≥ 100%. Уменьшите один из параметров.")
        return

    n = sample_size(baseline_cr, mde, alpha, power)
    days = duration_days(n, int(daily_traffic), traffic_fraction)
    relative_mde = mde / baseline_cr * 100

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("n на группу", f"{n:,}")
    m2.metric("n всего", f"{2 * n:,}")
    m3.metric("Длительность теста", "∞ дн." if math.isinf(days) else f"{days} дн.")
    m4.metric("Относительный MDE", f"{relative_mde:.1f}%")

    st.divider()
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.plotly_chart(
            chart_tradeoff_curve(baseline_cr, mde, alpha),
            use_container_width=True,
        )
    with ch2:
        st.plotly_chart(
            chart_power_curve(baseline_cr, mde, alpha, power),
            use_container_width=True,
        )
    with ch3:
        if math.isinf(days):
            st.warning("Недостаточно трафика для расчёта таймлайна.")
        else:
            st.plotly_chart(
                chart_timeline(n, int(daily_traffic), traffic_fraction),
                use_container_width=True,
            )
