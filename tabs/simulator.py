from __future__ import annotations

import streamlit as st

from stats.simulation import simulate_multiple_runs
from stats.power import sample_size
from viz.charts import (
    chart_fpr_accumulation,
    chart_error_types,
    chart_sequential_pvalue,
    chart_stopping_comparison,
)


def render() -> None:
    st.header("🎲 P-hacking Simulator")
    st.caption(
        "Наглядно покажем, что происходит при нарушении протокола: "
        "пикинг промежуточных результатов и тестирование множества метрик."
    )

    st.subheader("Секция A: Симулятор пикинга")
    st.markdown(
        "Посмотрите, как p-value меняется день за днём при **отсутствии реального эффекта**. "
        "Красные флаги 🚩 — дни, когда тест показал бы «победу» при преждевременной остановке."
    )

    ctrl_col, chart_col = st.columns([1, 2])
    with ctrl_col:
        has_effect = st.toggle(
            "Реальный эффект есть",
            key="sim_has_effect",
            help="Включите, чтобы увидеть, как ведёт себя p-value при настоящем эффекте.",
        )
        sim_alpha = st.selectbox("Уровень значимости α", [0.01, 0.05, 0.10],
                                 index=1, key="sim_alpha")
        sim_n_days = st.selectbox("Длительность теста (дней)", [14, 21, 30],
                                  index=1, key="sim_n_days")
        sim_daily_n = st.selectbox("Дневной трафик на группу", [100, 500, 1000],
                                   index=1, key="sim_daily_n")

        true_effect = 0.005 if has_effect else 0.0
        st.markdown("---")
        run1, run100 = st.columns(2)
        if run1.button("▶ 1 симуляция", use_container_width=True):
            st.session_state.sim_runs = simulate_multiple_runs(
                1, sim_n_days, sim_daily_n, true_effect
            )
        if run100.button("▶ 100 симуляций", use_container_width=True):
            with st.spinner("Симуляция 100 прогонов…"):
                st.session_state.sim_runs = simulate_multiple_runs(
                    100, sim_n_days, sim_daily_n, true_effect
                )

    with chart_col:
        runs = st.session_state.get("sim_runs")
        if runs:
            n_runs = len(runs)
            fp_count = sum(1 for r in runs if any(p < sim_alpha for p in r))
            fp_pct = fp_count / n_runs * 100
            st.info(
                f"Ложных срабатываний: **{fp_count} из {n_runs}** симуляций "
                f"(**{fp_pct:.1f}%**) — при нулевом эффекте ожидалось бы ~{sim_alpha*100:.0f}%"
                if not has_effect
                else f"Тест с реальным эффектом: правильных срабатываний **{fp_count} из {n_runs}** "
                f"(**{fp_pct:.1f}%** = мощность)"
            )
            st.plotly_chart(
                chart_sequential_pvalue(runs, sim_alpha),
                use_container_width=True,
            )
        else:
            st.info("Нажмите «▶ 1 симуляция» или «▶ 100 симуляций», чтобы запустить.")

    st.divider()
    st.subheader("Секция B: Накопление false positive при множественных тестах")
    st.markdown(
        "Что происходит, когда вы тестируете несколько метрик одновременно "
        "без поправки на множественные сравнения?"
    )

    n_metrics = st.slider(
        "Число одновременных метрик/тестов",
        min_value=1, max_value=20, step=1,
        key="sim_n_metrics",
    )
    fpr_at_m = round((1 - (1 - sim_alpha) ** n_metrics) * 100, 1)
    st.warning(
        f"При **{n_metrics}** одновременных тестах без поправки: "
        f"**{fpr_at_m}%** шанс хотя бы одного ложного «победителя» (α = {sim_alpha})"
    )

    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(
            chart_fpr_accumulation(alpha=sim_alpha, max_tests=20),
            use_container_width=True,
        )
    with b2:
        baseline_cr = st.session_state.get("baseline_cr", 3.0) / 100
        mde = st.session_state.get("mde", 1.0) / 100
        n = sample_size(baseline_cr, mde, sim_alpha)
        st.plotly_chart(
            chart_error_types(baseline_cr, mde, n, sim_alpha),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Секция C: Правильный протокол vs Пикинг")
    st.markdown(
        "Одинаковые данные, одинаковый α = {:.0f}%. "
        "Единственное различие — **когда смотреть на результат**.".format(sim_alpha * 100)
    )

    baseline_cr_c = st.session_state.get("baseline_cr", 3.0) / 100
    mde_c = st.session_state.get("mde", 1.0) / 100
    n_c = sample_size(baseline_cr_c, mde_c, sim_alpha)
    daily_n_c = st.session_state.get("sim_daily_n", 500)

    if st.button("🔄 Пересчитать сравнение протоколов (500 симуляций)"):
        with st.spinner("Симуляция…"):
            fig10 = chart_stopping_comparison(
                n_per_group=min(n_c, 2000),
                daily_n=daily_n_c,
                alpha=sim_alpha,
                n_simulations=500,
            )
            st.plotly_chart(fig10, use_container_width=True)
    else:
        st.info("Нажмите кнопку выше, чтобы запустить сравнение протоколов.")
