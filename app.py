import streamlit as st

# Central session state defaults — imported by tabs to ensure init on first load
DEFAULTS: dict = {
    # Planner tab
    "baseline_cr": 3.0,      # percent (0.1 – 30)
    "mde": 1.0,               # percent (0.1 – 10)
    "alpha": 0.05,
    "power": 0.80,
    "daily_traffic": 1000,
    "traffic_fraction": 1.0,
    # Analyzer tab
    "n_a": 1000, "k_a": 30,
    "n_b": 1000, "k_b": 39,
    # Simulator tab
    "sim_has_effect": False,
    "sim_alpha": 0.05,
    "sim_n_days": 21,
    "sim_daily_n": 500,
    "sim_runs": None,
    "sim_n_metrics": 5,
}


def init_state() -> None:
    for key, val in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="A/B Test Simulator",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    init_state()

    from tabs import planner, analyzer, simulator  # noqa: PLC0415 — lazy import after page config

    tab1, tab2, tab3 = st.tabs(["📐 Планировщик", "📊 Анализатор", "🎲 P-hacking"])
    with tab1:
        planner.render()
    with tab2:
        analyzer.render()
    with tab3:
        simulator.render()


if __name__ == "__main__":
    main()
