#main.py
"""
Tableau de bord BD-CeNN, point d'entrée.

Launch command:
    streamlit run main.py

Automatically performs on startup:
    1. Generation of topologies if missing (one-shot)
    2. Rendering of the selected page
"""

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.branding import APP_AUTHOR, APP_NAME, APP_TAGLINE, PAGE_ICON

# ---------------------------------------------------------------------------
# Page configuration (MUST be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME}, {APP_TAGLINE.lower()}",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state=236,
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": f"**{APP_NAME}**\n\n{APP_TAGLINE}\n\nAuteur : {APP_AUTHOR}",
    },
)


# Une page par étape. Une seule est exécutée à la fois : ses figures sont toujours
# tracées dans une zone visible, à la bonne largeur.
def _page_network():
    from dashboard import tab_config
    application_page("Réseau", tab_config.render, next_page="solvers")


def _page_solvers():
    from dashboard import tab_simulation
    application_page("Régimes et solveur", tab_simulation.render, next_page="results")


def _page_results():
    from dashboard import tab_results
    # Les vues de cette page portent leurs propres languettes
    application_page("", tab_results.render, next_page="report")


def _page_report():
    from dashboard import tab_llm_report
    application_page("Rapport LLM", tab_llm_report.render, next_page="export")


def _page_export():
    from dashboard import tab_export
    application_page("Export", tab_export.render)


def _page_campaigns():
    from dashboard import simulation, tab_experiments
    from dashboard.components import page_panel
    # Le suivi d'une campagne relance la page avant sa fin : bandeau et barre d'état d'abord
    simulation.open_app_bar()
    simulation.render_status_bar()
    with page_panel("Campagnes E1 à E10"):
        tab_experiments.render()


def application_page(title: str, render_body, next_page: str = None):
    """Bandeau, contenu de la page, lien vers l'étape suivante et barre d'état."""
    from dashboard import simulation
    from dashboard.components import page_panel
    # Commandes ajoutées en dernier : elles reflètent ainsi les réglages saisis dans la page
    app_bar = simulation.open_app_bar()
    messages = st.container(key="messages")
    with page_panel(title) if title else st.container():
        render_body()
        if next_page:
            page = st.session_state[simulation.PAGES_KEY][next_page]
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.page_link(page, label=f"Étape suivante : {page.title}")
    action = simulation.render_commands(app_bar)
    simulation.render_status_bar()
    with messages:
        simulation.run_action(action)


def _build_navigation():
    """Menu de la barre latérale."""
    from dashboard import simulation
    pages = {
        "network": st.Page(_page_network, title="Réseau", url_path="reseau", default=True),
        "solvers": st.Page(_page_solvers, title="Régimes et solveur", url_path="solveur"),
        "results": st.Page(_page_results, title="Résultats", url_path="resultats"),
        "report": st.Page(_page_report, title="Rapport LLM", url_path="rapport"),
        "export": st.Page(_page_export, title="Export", url_path="export"),
        "campaigns": st.Page(_page_campaigns, title="Campagnes E1 à E10", url_path="campagnes"),
    }
    st.session_state[simulation.PAGES_KEY] = pages
    return st.navigation({
        "Simulation": [pages[k] for k in ("network", "solvers", "results", "report", "export")],
        "Mémoire": [pages["campaigns"]],
    }, expanded=True)


# ---------------------------------------------------------------------------
# Global error boundary
# ---------------------------------------------------------------------------
def _run_dashboard():
    from dashboard.model_icon import active_model_label
    from dashboard.theme import (apply_theme, render_model_selector_icons, render_sidebar_line,
                                 render_sidebar_llm_params, render_sidebar_footer)
    apply_theme()

    from dashboard import session_manager as sm
    sm.initialize_state()
    sm.keep_widget_state()

    # Bootstrap (only topology generation is automatic)
    from dashboard.bootstrap import render_bootstrap_ui
    render_bootstrap_ui()

    page = _build_navigation()

    # ---------- Sidebar ----------
    with st.sidebar:
        # Les topologies des campagnes ne sont signalées que si elles manquent
        if not st.session_state.get("bootstrap_topo_ok", False):
            render_sidebar_line("Topologies des campagnes absentes.", attention=True)
            if st.button("Régénérer les topologies", use_container_width=True, key="btn_regen_topo"):
                from dashboard.bootstrap import generate_topologies
                with st.spinner("Génération des topologies"):
                    ok, msg = generate_topologies()
                if ok:
                    st.session_state["bootstrap_topo_ok"] = True
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        # Sélecteur de modèle : Claude (Messages API) et Gemini (generateContent)
        try:
            from llm_assistant import (get_model_catalog, get_active_model,
                                       set_active_model, is_model_locked)
            catalog = get_model_catalog()
            model_ids = [entry["id"] for entry in catalog]
            model_labels = {entry["id"]: entry["label"] for entry in catalog}
            current_model = get_active_model()
            model_locked = is_model_locked()
            def _on_model_change():
                chosen = st.session_state["llm_model_selector"]
                if not set_active_model(chosen):
                    st.session_state["llm_model_selector"] = get_active_model()

            # Le widget suit toujours le modèle réellement actif (rechargement, refus du verrou)
            if st.session_state.get("llm_model_selector") != current_model:
                st.session_state["llm_model_selector"] = current_model

            st.selectbox(
                "Modèle LLM",
                options=model_ids,
                format_func=lambda model_id: model_labels.get(model_id, model_id),
                key="llm_model_selector",
                disabled=model_locked,
                on_change=_on_model_change,
                help="Utilisé par le rapport LLM et par l'expérience E10.",
            )
            render_model_selector_icons(model_ids, current_model)
            if model_locked:
                st.caption(
                    f"{active_model_label()} reste gelé jusqu'à la fin "
                    "de la campagne."
                )

                # Rétablit le menu dès la fin de la campagne, quel que soit l'onglet actif
                @st.fragment(run_every=2.0)
                def _watch_model_lock():
                    if not is_model_locked():
                        st.rerun()

                _watch_model_lock()
        except Exception as e:
            st.caption(f"Sélecteur de modèle indisponible ({type(e).__name__}).")

        # Carte LLM et paramètres : sondage isolé dans un fragment, sans réexécution globale
        try:
            from llm_assistant import (
                is_llm_available, get_initialization_error,
                get_llm_inference_params,
            )

            llm_pending = not is_llm_available() and not get_initialization_error()

            @st.fragment(run_every=2.0 if llm_pending else None)
            def _render_llm_sidebar_block():
                if is_llm_available():
                    render_sidebar_line("Modèle connecté.")
                elif not get_initialization_error():
                    render_sidebar_line("Connexion au modèle en cours. Les simulations sont "
                                        "déjà utilisables.")
                else:
                    render_sidebar_line("Modèle indisponible.", attention=True)
                    with st.expander("Détail de l'erreur"):
                        st.caption(get_initialization_error())

                with st.expander("Paramètres du modèle"):
                    render_sidebar_llm_params(get_llm_inference_params())

                # Fin de l'initialisation : une seule réexécution globale arrête le sondage
                if llm_pending and (is_llm_available() or get_initialization_error()):
                    st.rerun()

            _render_llm_sidebar_block()
        except Exception as e:
            render_sidebar_line(f"Modèle indisponible ({type(e).__name__}).", attention=True)

        import config
        render_sidebar_footer(author=APP_AUTHOR, code_version=config.CODE_VERSION)

    page.run()


# ---------------------------------------------------------------------------
# Entry point with catch-all exception handler
# ---------------------------------------------------------------------------
try:
    _run_dashboard()
except Exception as e:
    import traceback
    st.error(f"L'application s'est arrêtée. {type(e).__name__} : {e}")
    with st.expander("Détails techniques"):
        st.code(traceback.format_exc(), language="python")
    st.info("Rechargez la page. Si l'erreur persiste, arrêtez Streamlit (Ctrl+C) puis relancez "
            "`streamlit run main.py`.")
