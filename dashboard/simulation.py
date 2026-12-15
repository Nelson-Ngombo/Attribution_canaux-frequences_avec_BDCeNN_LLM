"""
Simulation interactive : paramètres demandés, génération du réseau, exécution
des quatre méthodes, bandeau et barre d'état de l'application.
"""

import base64

import streamlit as st

import config
from scenarios import get_scenario
from experiment_runner import build_topology
from dashboard import session_manager as sm
from dashboard import toast
from dashboard import campaign_manager as cm
from dashboard.branding import APP_NAME, APP_TAGLINE, LOGO_SYMBOL
from dashboard.formatting import format_cost
from dashboard.interactive_save import save_interactive_run
from dashboard.model_icon import with_icon_html

# Pages de l'application, enregistrées par main.py à chaque exécution
PAGES_KEY = "_pages"

# Source du réseau choisie dans la page Réseau
SOURCE_KEY = "network_source"
SOURCE_PRESET, SOURCE_MANUAL, SOURCE_TEXT = "preset", "manual", "text"


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

def go_to(page: str):
    """Ouvre une page de l'application et interrompt l'exécution en cours."""
    st.switch_page(st.session_state[PAGES_KEY][page])


# ---------------------------------------------------------------------------
# Paramètres demandés et état courant
# ---------------------------------------------------------------------------

def description_is_pending() -> bool:
    """Vrai si la source est une description dont les valeurs ne sont pas validées."""
    return sm.get(SOURCE_KEY) == SOURCE_TEXT and not sm.get("nl_validated")


def requested_network():
    """(scénario, N, K, côté, seuil, graine) saisis ; None si une description est en attente."""
    if description_is_pending():
        return None
    if sm.get(SOURCE_KEY, SOURCE_PRESET) != SOURCE_PRESET:
        return ("CUSTOM", sm.get("custom_N"), sm.get("custom_K"), sm.get("custom_area"),
                sm.get("custom_threshold"), sm.get("custom_seed"))
    name = sm.get("selected_scenario")
    params = get_scenario(name)
    return (name, params["N"], params["K"], params["area"], params["threshold"],
            sm.get("custom_seed"))


def requested_modes() -> list:
    modes = []
    if sm.get("run_mode_cci"):
        modes.append("cci")
    if sm.get("run_mode_cci_aci"):
        modes.append("cci_aci")
    return modes


def network_is_current() -> bool:
    """Vrai si le réseau généré correspond aux paramètres saisis."""
    topology = sm.get("topology")
    requested = requested_network()
    if topology is None or requested is None:
        return False
    active = (topology.scenario_name or "CUSTOM", topology.N, topology.K,
              topology.area, topology.threshold, topology.seed)
    return requested[0] == active[0] and all(
        float(a) == float(b) for a, b in zip(requested[1:], active[1:]))


def results_are_current() -> bool:
    """Vrai si les résultats affichés proviennent des paramètres saisis."""
    record = sm.get("experiment_record")
    if record is None or not network_is_current():
        return False
    bd_modes = record.solver_results.get("BD-CeNN", {})
    if set(bd_modes) != set(requested_modes()):
        return False
    meta = (next(iter(bd_modes.values())).metadata if bd_modes else None) or {}
    return (meta.get("num_restarts", sm.get("num_restarts")) == sm.get("num_restarts")
            and meta.get("max_sweeps", sm.get("max_iter")) == sm.get("max_iter"))


def campaign_is_running() -> bool:
    campaign = cm.get_current_campaign()
    return campaign is not None and campaign.is_running()


def current_state() -> tuple:
    """(phrase d'état de l'en-tête, vrai si une action est attendue)."""
    if campaign_is_running():
        return "Campagne en cours, lancement suspendu.", True
    if description_is_pending():
        return "Description à analyser, puis à valider.", True
    if sm.get("topology") is None:
        return "Réseau non généré.", False
    if not network_is_current():
        return "Paramètres modifiés depuis la génération du réseau.", True
    record = sm.get("experiment_record")
    if record is None:
        return "Réseau généré, aucune simulation lancée.", False
    if not results_are_current():
        return "Paramètres modifiés depuis la dernière simulation.", True
    costs = " et ".join(f"{format_cost(result.cost)} en {config.INTERFERENCE_MODE_LABELS[mode]}"
                        for mode, result in record.solver_results.get("BD-CeNN", {}).items())
    return f"Simulation à jour. Coût du BD-CeNN : {costs}.", False


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def generate_network() -> bool:
    """Génère le réseau demandé et efface les résultats devenus obsolètes."""
    name, n, k, area, threshold, seed = requested_network()
    try:
        topology = build_topology(n, k, area, threshold, seed, scenario_name=name)
    except Exception as e:
        toast.error(f"Réseau non généré. {type(e).__name__} : {e}")
        return False
    sm.set_value("topology", topology)
    sm.reset_experiment_state()
    return True


def run_simulation() -> bool:
    """Exécute les quatre méthodes sur le réseau courant et sauvegarde le résultat."""
    topology = sm.get("topology")
    runner = sm.get("runner")
    modes = requested_modes()
    if topology is None or runner is None:
        toast.error("Simulation impossible : aucun réseau ou aucun solveur disponible.")
        return False
    if not modes:
        toast.warning("Choisissez au moins un régime d'interférence.")
        return False

    sm.set_value("experiment_running", True)
    progress = st.progress(0.0, text="Préparation de la simulation")
    labels = config.INTERFERENCE_MODE_LABELS
    total = len(modes)

    def on_progress(message: str, ratio: float):
        step = min(total - 1, int(ratio * total))
        progress.progress(min(1.0, max(0.0, ratio)),
                          text=f"Simulation en cours, régime {labels[modes[step]]}")

    try:
        record = runner.run_single(topology, modes=modes, progress_callback=on_progress)
        # Rapport LLM et PDF de la simulation précédente effacés avec ses résultats
        sm.reset_experiment_state()
        sm.set_value("experiment_record", record)
    except Exception as e:
        import traceback
        sm.set_value("last_error_message", str(e))
        st.error(f"La simulation a échoué. {type(e).__name__} : {e}")
        with st.expander("Détails techniques"):
            st.code(traceback.format_exc(), language="python")
        return False
    finally:
        progress.empty()
        sm.set_value("experiment_running", False)

    saved = save_interactive_run(record, save_figures=True)
    n_files = sum(len(saved.get(kind, [])) for kind in ("json", "csv", "figures"))
    if saved.get("error"):
        toast.warning(f"Simulation terminée, sauvegarde partielle : {saved['error']}")
    else:
        toast.success(f"Simulation terminée, {n_files} fichiers enregistrés dans outputs/")
    return True


def launch():
    """Lancement complet : réseau généré si besoin, simulation, puis résultats."""
    if not requested_modes():
        toast.warning("Choisissez au moins un régime d'interférence.")
        return
    if not network_is_current() and not generate_network():
        return
    if run_simulation():
        go_to("results")


def launch_blocked_reason() -> str:
    """Raison du blocage du lancement, ou chaîne vide."""
    if campaign_is_running():
        return ("Une campagne est en cours. La simulation interactive reprendra ensuite, "
                "pour ne fausser ni les tirages ni les temps mesurés.")
    if description_is_pending():
        return "Analysez la description, puis validez les valeurs proposées."
    if not requested_modes():
        return "Choisissez au moins un régime dans la page Régimes et solveur."
    return ""


# ---------------------------------------------------------------------------
# Bandeau et barre d'état
# ---------------------------------------------------------------------------

@st.cache_data
def _brand_html() -> str:
    symbol = base64.b64encode(LOGO_SYMBOL.read_bytes()).decode("ascii")
    return (f'<div class="brand"><img class="brand-symbol" alt="" '
            f'src="data:image/svg+xml;base64,{symbol}">'
            f'<div><div class="brand-name">{APP_NAME}</div>'
            f'<div class="brand-tagline">{APP_TAGLINE}</div></div></div>')


def open_app_bar():
    """Bandeau portant le nom du logiciel. Les commandes y sont ajoutées ensuite."""
    bar = st.container(key="app_bar").container(horizontal=True, vertical_alignment="center",
                                                wrap=False)
    bar.html(_brand_html(), width="stretch")
    return bar


def render_commands(bar):
    """Commandes du bandeau. Renvoie "save", "generate", "launch" ou None."""
    with bar:
        reason = launch_blocked_reason()
        can_generate = not (campaign_is_running() or description_is_pending()
                            or network_is_current())
        # Seule icône du bandeau avec le triangle de lancement : la disquette
        save = st.button("Enregistrer", width="content", icon=":material/save:", key="btn_save_bar",
                         disabled=sm.get("experiment_record") is None,
                         help="Écrit les fichiers de la simulation dans results/dashboard_runs/.")
        generate = st.button("Générer le réseau", width="content", key="btn_generate_bar",
                             disabled=not can_generate)
        run = st.button("Lancer la simulation", type="primary", width="content",
                        key="btn_launch_bar", disabled=bool(reason), help=reason or None)
    return "launch" if run else "generate" if generate else "save" if save else None


def run_action(action):
    """Exécute la commande du bandeau ; ses messages s'affichent en tête de page."""
    if action == "generate" and generate_network():
        st.rerun()
    if action == "save":
        from dashboard.tab_export import save_to_disk
        save_to_disk(sm.get("experiment_record"))
    if action == "launch":
        launch()
    if campaign_is_running():
        _watch_campaign()


def render_status_bar():
    """État et paramètres courants, en bas de la fenêtre."""
    from llm_assistant import get_active_model, get_model_catalog
    state, attention = current_state()
    cells = [f'<span class="state{" attention" if attention else ""}">{state}</span>']
    requested = requested_network()
    if requested is not None:
        name, n, k, _, _, seed = requested
        cells += [f"<span>{'Réseau personnalisé' if name == 'CUSTOM' else f'Scénario {name}'}</span>",
                  f"<span>{n} cellules, {k} canaux</span>", f"<span>Graine {seed}</span>"]
    modes = [config.INTERFERENCE_MODE_LABELS[mode] for mode in requested_modes()]
    cells.append(f"<span>{' et '.join(modes) or 'Aucun régime'}</span>")
    active = get_active_model()
    label = next((m["label"] for m in get_model_catalog() if m["id"] == active), active)
    cells += [f'<span class="optional">{with_icon_html(active, label)}</span>',
              f'<span class="optional">Version {config.CODE_VERSION}</span>']
    st.html(f'<div class="status-bar" role="status">{"".join(cells)}</div>')


@st.fragment(run_every=3.0)
def _watch_campaign():
    """Rend le lancement disponible dès que la campagne se termine."""
    if not campaign_is_running():
        st.rerun()
