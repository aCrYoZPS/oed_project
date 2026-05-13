from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

from stats.ztest import ZTestResult, two_proportion_ztest
from viz.charts import chart_ci, chart_conversion_bars, chart_z_distribution


_EXAMPLES = [
    dict(n_a=1200, k_a=36, n_b=1200, k_b=58),   # significant
    dict(n_a=800,  k_a=24, n_b=800,  k_b=26),   # not significant
    dict(n_a=5000, k_a=250, n_b=5000, k_b=210),  # negative effect
    dict(n_a=300,  k_a=60,  n_b=300,  k_b=75),   # borderline
]


def _random_example() -> dict:
    rng = np.random.default_rng()
    return _EXAMPLES[int(rng.integers(len(_EXAMPLES)))]


def _export_pdf(result: ZTestResult, figs: list) -> bytes:
    """Build a minimal PDF report with numeric results and 3 chart images."""
    try:
        from fpdf import FPDF
        import plotly.io as pio
    except ImportError:
        raise RuntimeError("Установите fpdf2 и kaleido: pip install fpdf2 kaleido")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "A/B Test Analysis Report", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.ln(4)

    rows = [
        ("CR группы A", f"{result.cr_a*100:.3f}%"),
        ("CR группы B", f"{result.cr_b*100:.3f}%"),
        ("Абсолютная разница (Δ)", f"{result.delta*100:+.3f} пп"),
        ("Относительный прирост", f"{result.relative_lift*100:+.1f}%"),
        ("z-статистика", f"{result.z:.4f}"),
        ("p-value", f"{result.p_value:.6f}"),
        ("95% CI нижняя", f"{result.ci_lower*100:.3f}%"),
        ("95% CI верхняя", f"{result.ci_upper*100:.3f}%"),
        ("Результат", "✓ Значим" if result.significant else "✗ Незначим"),
    ]
    for label, value in rows:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(70, 7, label + ":", ln=False)
        pdf.set_font("Helvetica", size=11)
        pdf.cell(0, 7, value, ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Визуализации", ln=True)
    pdf.ln(2)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, fig in enumerate(figs, start=1):
            img_path = Path(tmpdir) / f"chart_{i}.png"
            img_bytes = pio.to_image(fig, format="png", width=900, height=380, scale=1.5)
            img_path.write_bytes(img_bytes)
            pdf.image(str(img_path), x=10, w=190)
            pdf.ln(4)

    return bytes(pdf.output())


def render() -> None:
    st.header("📊 Анализатор результатов")
    st.caption("Введите результаты завершённого теста и получите статистический вывод.")

    if st.button("🎲 Подставить случайный пример"):
        ex = _random_example()
        for k, v in ex.items():
            st.session_state[k] = v
        st.rerun()

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Группа A (контроль)")
        n_a = st.number_input("Посетителей (N_A)", min_value=1, max_value=10_000_000,
                              step=1, key="n_a")
        k_a = st.number_input("Конверсий (k_A)", min_value=0, max_value=int(n_a),
                              step=1, key="k_a")
        st.metric("CR_A", f"{k_a / n_a * 100:.3f}%" if n_a > 0 else "—")

    with col_b:
        st.subheader("Группа B (вариант)")
        n_b = st.number_input("Посетителей (N_B)", min_value=1, max_value=10_000_000,
                              step=1, key="n_b")
        k_b = st.number_input("Конверсий (k_B)", min_value=0, max_value=int(n_b),
                              step=1, key="k_b")
        st.metric("CR_B", f"{k_b / n_b * 100:.3f}%" if n_b > 0 else "—")

    n_a, k_a, n_b, k_b = int(n_a), int(k_a), int(n_b), int(k_b)
    if k_a > n_a:
        st.warning("⚠️ k_A не может превышать N_A.")
        return
    if k_b > n_b:
        st.warning("⚠️ k_B не может превышать N_B.")
        return

    alpha = st.session_state.get("alpha", 0.05)

    try:
        result = two_proportion_ztest(k_a, n_a, k_b, n_b, alpha)
    except ValueError as exc:
        st.error(f"Ошибка расчёта: {exc}")
        return

    st.divider()
    if result.significant:
        st.success(
            f"✅ **Результат статистически значим** (p = {result.p_value:.4f})\n\n"
            f"Версия B {'лучше' if result.delta > 0 else 'хуже'} на "
            f"**{result.delta*100:+.3f} пп** "
            f"({result.relative_lift*100:+.1f}% относительно A) · "
            f"95% CI: [{result.ci_lower*100:.3f}%, {result.ci_upper*100:.3f}%]"
        )
    else:
        st.error(
            f"❌ **Результат статистически незначим** (p = {result.p_value:.4f})\n\n"
            f"Наблюдаемая разница: {result.delta*100:+.3f} пп · "
            f"95% CI: [{result.ci_lower*100:.3f}%, {result.ci_upper*100:.3f}%]\n\n"
            f"Недостаточно данных для статистического вывода."
        )

    st.divider()
    fig4 = chart_z_distribution(result)
    fig5 = chart_ci(result)
    fig6 = chart_conversion_bars(result)

    ch1, ch2 = st.columns([3, 2])
    with ch1:
        st.plotly_chart(fig4, use_container_width=True)
    with ch2:
        st.plotly_chart(fig5, use_container_width=True)

    st.plotly_chart(fig6, use_container_width=True)

    st.divider()
    if st.button("📥 Скачать отчёт (PDF)"):
        try:
            pdf_bytes = _export_pdf(result, [fig4, fig5, fig6])
            st.download_button(
                label="💾 Сохранить PDF",
                data=pdf_bytes,
                file_name="ab_test_report.pdf",
                mime="application/pdf",
            )
        except RuntimeError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Ошибка при генерации PDF: {exc}")
