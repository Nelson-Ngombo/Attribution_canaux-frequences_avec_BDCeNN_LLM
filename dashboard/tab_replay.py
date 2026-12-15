"""
Vue Animation : l'optimisation du BD-CeNN rejouée changement par changement.
"""

import json

import streamlit as st

from dashboard import session_manager as sm
from dashboard.branding import ASSETS_DIR
from dashboard.chart_factory import MODE_LABELS
from dashboard.components import group, mode_selector
from dashboard.graph_renderer import channel_color
from dashboard.plot_theme import grid_selector, has_grid, is_dark, theme_selector
from dashboard.replay import build_replay

HEIGHT = 500


def render():
    """Point d'entrée de la vue."""
    record = sm.get("experiment_record")
    results = record.solver_results["BD-CeNN"]

    with st.container(horizontal=True, vertical_alignment="center", gap="large",
                      key="replay_settings"):
        mode = mode_selector(session_key="graph_view_mode", available_modes=list(results))
        theme_selector()
        grid_selector()

    replay = build_replay(record.topology, results[mode])
    options = {
        "dark": is_dark(), "grid": has_grid(), "height": HEIGHT,
        "palette": [channel_color(c, is_dark()) for c in range(replay["channels"])],
    }
    page = ((ASSETS_DIR / "replay.html").read_text(encoding="utf-8")
            .replace("__DATA__", json.dumps(replay)).replace("__OPTIONS__", json.dumps(options)))
    with group(f"Optimisation par le BD-CeNN, régime {MODE_LABELS[mode]}", "replay"):
        st.iframe(page, height=HEIGHT + 6)
        detail = ("Chaque étape est un changement de canal réellement décidé par le solveur, "
                  "reconstitué et vérifié avec l'historique de la simulation."
                  if replay["exact"] else
                  "Les changements sont regroupés par sweep, leur ordre exact n'étant pas disponible.")
        st.caption("Meilleur restart de la simulation",
                   help=f"{detail} La vitesse de lecture est sans rapport avec le temps de calcul.")
