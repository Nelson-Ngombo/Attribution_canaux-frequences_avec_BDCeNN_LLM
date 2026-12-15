"""
Aspect des graphiques de la page Résultats : fond sombre par défaut, à la manière
d'un écran d'instrument, ou clair, avec ou sans quadrillage. Les figures exportées restent toujours claires.
"""

import plotly.graph_objects as go
import streamlit as st

THEME_KEY = "plot_theme"
GRID_KEY = "plot_grid"
THEMES = {"dark": "Sombre", "light": "Clair"}

SCREEN, PLOT = "#0b1512", "#0e1c18"
GRID, FRAME, TEXT = "#24493c", "#3d6b5a", "#c4dfd4"

# Teintes de l'interface claire -> équivalents lisibles sur fond sombre
_DARK_COLORS = {
    "#1f4e7d": "#7df0b2",   # CCI-only
    "#0b7a6d": "#ffc233",   # CCI+ACI
    "#257de0": "#5aa9ff",   # BD-CeNN
    "#6a4ce2": "#b39bff",   # Random
    "#f2a600": "#ffc233",   # Greedy
    "#00b894": "#2ee6b8",   # DSATUR
    "#94a3b8": "#6f8a80",   # méthodes de comparaison
}


def is_dark() -> bool:
    return st.session_state.get(THEME_KEY, "dark") == "dark"


def has_grid() -> bool:
    return st.session_state.get(GRID_KEY, True)


def theme_selector():
    """Choix du fond, conservé d'une page à l'autre."""
    if THEME_KEY not in st.session_state:
        st.session_state[THEME_KEY] = "dark"
    st.radio("Fond", options=list(THEMES), format_func=THEMES.get,
             horizontal=True, key=THEME_KEY)


def grid_selector():
    """Quadrillage affiché ou non, conservé d'une page à l'autre."""
    if GRID_KEY not in st.session_state:
        st.session_state[GRID_KEY] = True
    st.checkbox("Quadrillage", key=GRID_KEY)


def _dark(color):
    if isinstance(color, (list, tuple)):
        return [_dark(item) for item in color]
    return _DARK_COLORS.get(str(color).lower(), color)


def themed(figure: go.Figure) -> go.Figure:
    """Applique le fond et le quadrillage choisis à une figure de chart_factory."""
    if not has_grid():
        figure.update_xaxes(showgrid=False)
        figure.update_yaxes(showgrid=False)
    if not is_dark():
        return figure
    for trace in figure.data:
        if trace.type == "bar":
            trace.marker.color = _dark(trace.marker.color)
            trace.textfont.color = TEXT
        elif trace.type in ("scatter", "scatterpolar") and trace.line.color:
            trace.line.color = _dark(trace.line.color)
    figure.update_layout(
        paper_bgcolor=SCREEN, plot_bgcolor=PLOT, font_color=TEXT, title_font_color=TEXT,
        legend=dict(font_color=TEXT, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PLOT, font_color=TEXT),
    )
    axis = dict(gridcolor=GRID, linecolor=FRAME, zerolinecolor=GRID, tickfont_color=TEXT,
                title_font_color=TEXT)
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    figure.update_polars(bgcolor=PLOT, radialaxis=dict(gridcolor=GRID, tickfont_color=TEXT),
                         angularaxis=dict(gridcolor=GRID, tickfont_color=TEXT))
    figure.update_annotations(font_color=TEXT, bgcolor=SCREEN)
    return figure
