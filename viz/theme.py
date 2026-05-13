"""Shared color palette and Plotly layout defaults — dark theme."""
from __future__ import annotations

# Streamlit dark mode background: #0E1117
# Streamlit secondary background:  #1A1D27
_BG = "#0E1117"
_BG2 = "#1A1D27"
_GRID = "#2A2D3A"
_TEXT = "#FAFAFA"
_TEXT_DIM = "#AAAAAA"

COLORS: dict[str, str] = {
    "primary": "#5B9CF6",      # blue — group B / significant
    "secondary": "#888888",    # grey — group A / null
    "danger": "#F05252",       # red — rejection zone / FPR
    "warning": "#F6A52B",      # orange — p-value area / borderline
    "success": "#34D399",      # green — significant result / short test
    "alpha_line": "#F05252",
    "ci_overlap": "#888888",
    "type_i": "rgba(240,82,82,0.45)",      # alpha region — brighter on dark
    "type_ii": "rgba(246,165,43,0.40)",    # beta region
    "power_fill": "rgba(52,211,153,0.35)",
    "tn_fill": "rgba(136,136,136,0.18)",
    "background": _BG,
    "grid": _GRID,
    "text": _TEXT,
    "text_dim": _TEXT_DIM,
}

LAYOUT_DEFAULTS: dict = dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color=_TEXT),
    plot_bgcolor=_BG,
    paper_bgcolor=_BG,
    margin=dict(l=55, r=30, t=50, b=45),
    hoverlabel=dict(bgcolor=_BG2, font_size=13, font_color=_TEXT, bordercolor=_GRID),
    legend=dict(bgcolor=_BG2, bordercolor=_GRID, borderwidth=1, font=dict(color=_TEXT)),
)
