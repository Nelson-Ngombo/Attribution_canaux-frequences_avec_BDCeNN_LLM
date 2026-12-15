"""
Reusable UI components for the BD-CeNN dashboard.
Ensures visual consistency across all tabs by unifying layout patterns.
Exposes theme-level styling blocks alongside structural components.
"""

from typing import Optional
import streamlit as st

from dashboard.formatting import format_number
# Réexporté : les onglets importent tous leurs composants depuis ce module
from dashboard.theme import group, page_panel, value_table  # noqa: F401


def kpi_row(kpis: list):
    """
    Grandeurs principales sur une ligne, séparées par des filets.

    Args:
        kpis (list): dictionnaires {"label": str, "value": str}.
    """
    st.html('<div class="figures">' + "".join(
        f'<div><div class="name">{kpi["label"]}</div><div class="value">{kpi["value"]}</div></div>'
        for kpi in kpis) + '</div>')


def info_banner(message: str, kind: str = "info"):
    """
    Renders an alert box styled to match the central palette.

    Args:
        message (str): Descriptive text.
        kind (str): Semantic style category ('info' | 'success' | 'warning' | 'error').
    """
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def empty_state(title: str, description: str):
    """Zone encore vide : constat, puis action attendue de l'utilisateur."""
    st.html(f'<div class="empty-state"><div class="empty-title">{title}</div>'
            f'<div class="empty-text">{description}</div></div>')


def mode_selector(session_key: str = "current_view_mode",
                  available_modes: Optional[list] = None,
                  label: str = "Régime") -> str:
    """
    Renders a unified radio selector to toggle between CCI and CCI+ACI evaluations.

    Args:
        session_key (str): Target state key inside session_state.
        available_modes (list, optional): Options allowed ('cci' and/or 'cci_aci').
        label (str): Text label.

    Returns:
        str: Selected interference mode identifier.
    """
    if available_modes is None:
        available_modes = ["cci", "cci_aci"]

    current = st.session_state.get(session_key, available_modes[0])
    if current not in available_modes:
        current = available_modes[0]

    mode = st.radio(
        label,
        options=available_modes,
        format_func=lambda m: "CCI-only" if m == "cci" else "CCI+ACI",
        horizontal=True,
        index=available_modes.index(current),
        key=f"radio_{session_key}",
    )
    st.session_state[session_key] = mode
    return mode


def solver_selector(available_solvers: list,
                     session_key: str = "current_view_solver",
                     label: str = "Méthode",
                     default: str = "BD-CeNN") -> str:
    """
    Renders a standardized solver selection dropdown, prioritizing the BD-CeNN solver.

    Args:
        available_solvers (list): Solvers currently calculated and available.
        session_key (str): Target state key inside session_state.
        label (str): Text label.
        default (str): Initial preferred selection.

    Returns:
        str: Selected solver identifier.
    """
    if not available_solvers:
        return None
    if default not in available_solvers:
        default = available_solvers[0]

    current = st.session_state.get(session_key, default)
    if current not in available_solvers:
        current = default

    solver = st.selectbox(
        label,
        options=available_solvers,
        index=available_solvers.index(current),
        key=f"select_{session_key}",
    )
    st.session_state[session_key] = solver
    return solver


def render_error_box(error_type: str, message: str, traceback_text: Optional[str] = None):
    """
    Renders a styled error block with an optional traceback details drop-down.
    """
    st.error(f"**{error_type}** : {message}")
    if traceback_text:
        with st.expander("Détails techniques"):
            st.code(traceback_text, language="python")


def render_network_summary(topology):
    """Caractéristiques du réseau généré, sur une ligne."""
    if topology is not None:
        st.caption(f"{topology.N} cellules, {topology.n_edges} liens d'interférence, "
                   f"densité {format_number(topology.density, 2)}.")


def topology_fingerprint(topology) -> str:
    """Empreinte complète d'une topologie, utilisée dans les clés des graphiques."""
    return (f"{topology.scenario_name or 'CUSTOM'}_N{topology.N}_K{topology.K}"
            f"_A{int(topology.area)}_T{int(topology.threshold)}_s{topology.seed}")