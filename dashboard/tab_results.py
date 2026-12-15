"""
Page Résultats : vue d'ensemble, animation, convergence et comparaison.
Seule la vue choisie est calculée.
"""

import streamlit as st

from dashboard import session_manager as sm
from dashboard import simulation
from dashboard import tab_graph, tab_replay, tab_convergence, tab_comparison
from dashboard.components import empty_state, page_panel

VIEWS = {
    "Vue d'ensemble": tab_graph.render,
    "Animation": tab_replay.render,
    "Convergence": tab_convergence.render,
    "Comparaison": tab_comparison.render,
}


def render():
    """Point d'entrée de la page."""
    if sm.get("experiment_record") is None:
        with page_panel("Résultats"):
            empty_state("Aucun résultat", "Cliquez sur « Lancer la simulation », en haut à droite.")
        return
    if not simulation.results_are_current():
        st.warning("Les paramètres ont changé. Ces résultats sont ceux de la simulation précédente.")

    views = st.tabs(list(VIEWS), key="result_views", on_change="rerun")
    for view, render_view in zip(views, VIEWS.values()):
        if view.open:
            with view:
                render_view()
