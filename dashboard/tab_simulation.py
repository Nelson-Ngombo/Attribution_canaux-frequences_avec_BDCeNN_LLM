"""
Page Régimes et solveur : régimes évalués, réglages du BD-CeNN, lancement et dernier résultat.
"""

import streamlit as st

import config
from dashboard import session_manager as sm
from dashboard import simulation
from dashboard.chart_factory import MODE_LABELS
from dashboard.components import group, empty_state, value_table
from dashboard.formatting import format_cost, format_ms


def _render_modes():
    """Régimes d'interférence à évaluer."""
    for key, state_key, label, text in (
        ("chk_cci", "run_mode_cci", "CCI-only",
         "Pénalise deux cellules voisines placées sur le même canal."),
        ("chk_aci", "run_mode_cci_aci", "CCI+ACI",
         "Ajoute la pénalité des canaux proches, pondérée par la matrice M."),
    ):
        if key not in st.session_state:
            st.session_state[key] = sm.get(state_key, True)
        sm.set_value(state_key, st.checkbox(label, key=key))
        st.caption(text)
    if not simulation.requested_modes():
        st.warning("Choisissez au moins un régime.")


def _render_solver_settings():
    """Réglages du BD-CeNN ; les valeurs par défaut sont celles des campagnes."""
    for key, state_key, default in (
        ("slider_restarts", "num_restarts", config.NUM_RESTARTS),
        ("slider_max_iter", "max_iter", config.MAX_SWEEPS_BD),
    ):
        if key not in st.session_state:
            st.session_state[key] = sm.get(state_key, default)
    restarts = st.slider("Restarts R", 1, 30, key="slider_restarts",
                         help="Départs aléatoires indépendants. Le meilleur est retenu ; "
                              "le temps de calcul augmente avec R.")
    sweeps = st.slider("Sweeps maximaux S", 10, 200, step=10, key="slider_max_iter",
                       help="Nombre maximal de balayages du réseau par restart.")
    if restarts != sm.get("num_restarts") or sweeps != sm.get("max_iter"):
        sm.set_value("num_restarts", restarts)
        sm.set_value("max_iter", sweeps)
        sm.refresh_runner()
    if (restarts, sweeps) != (config.NUM_RESTARTS, config.MAX_SWEEPS_BD):
        st.caption(f"Les campagnes utilisent R = {config.NUM_RESTARTS} et "
                   f"S = {config.MAX_SWEEPS_BD}.")


def _render_last_run():
    """Résultat principal de la dernière simulation."""
    record = sm.get("experiment_record")
    if record is None:
        empty_state("Aucune simulation lancée",
                    "Le BD-CeNN, DSATUR, Greedy et Random seront exécutés sur le même réseau.")
        return
    if not simulation.results_are_current():
        st.warning("Les paramètres ont changé depuis cette simulation.")
    rows = []
    for mode, result in record.solver_results.get("BD-CeNN", {}).items():
        costs = {name: modes[mode].cost for name, modes in record.metrics.items() if mode in modes}
        best = min(costs.values())
        leaders = [name for name, cost in costs.items() if abs(cost - best) < 1e-9]
        rows.append((MODE_LABELS[mode], format_cost(result.cost),
                     f"{format_cost(best)} ({', '.join(leaders)})",
                     format_ms(result.wall_time_seconds)))
    value_table(rows, header=("Régime", "Coût du BD-CeNN", "Meilleur des quatre", "Temps du BD-CeNN"),
                wide=True)
    if st.button("Voir les résultats", key="btn_goto_results"):
        simulation.go_to("results")


def render():
    """Point d'entrée de la page."""
    col_left, col_right = st.columns([1, 1.1], gap="medium")
    with col_left:
        with group("Régimes d'interférence", "regimes"), st.container(key="modes"):
            _render_modes()
        st.space("xsmall")
        with group("Réglages du BD-CeNN", "solver"):
            _render_solver_settings()
    with col_right, group("Dernière simulation", "last_run"):
        _render_last_run()
