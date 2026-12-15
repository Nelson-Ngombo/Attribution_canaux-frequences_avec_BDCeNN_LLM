"""
Campaign workspace: interactive runner for experiments E1 to E10.

Allows the user to:
    - Browse experiment cards with full metadata
    - Select one, multiple, or all experiments via checkboxes
    - Launch a serial campaign in the background
    - Monitor progress live with logs and status
    - Cancel the campaign
    - View outputs directory and completion summary

All experiments preserve their original 30-seed reproducibility.
Runs are serial (never parallel) to avoid np.random.seed contamination.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

import config
from dashboard.formatting import format_number
from dashboard.theme import group
from dashboard import toast
from dashboard.experiment_wrappers import (
    list_experiments,
    get_experiment_metadata,
    list_e10_cases,
)
from dashboard import campaign_manager as cm


# Largeurs communes à l'en-tête et aux lignes du tableau des expériences
_ROW_WIDTHS = [0.35, 0.6, 3.7, 1.6, 2.5, 1.35]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{format_number(seconds, 1)} s"
    minutes = int(seconds // 60)
    remainder = int(seconds % 60)
    return f"{minutes} min {remainder:02d} s"


def _get_state_badge(state: str) -> str:
    mapping = {
        "idle": ("En attente", "gray"),
        "running": ("En cours", "blue"),
        "done": ("Terminée", "green"),
        "aborted": ("Annulée", "orange"),
        "failed": ("Échouée", "red"),
    }
    label, kind = mapping.get(state, (state, "gray"))
    return f":{kind}[**{label}**]"


def _initialize_selection_state():
    """Initializes checkbox state for each experiment."""
    for code in list_experiments():
        key = f"exp_selected_{code}"
        if key not in st.session_state:
            st.session_state[key] = False


def _get_selected_codes() -> list:
    """Returns the list of currently selected experiment codes."""
    return [
        code for code in list_experiments()
        if st.session_state.get(f"exp_selected_{code}", False)
    ]


# Clés de session du menu des cas E10
_E10_SCOPE_KEY = "e10_case_scope"
_E10_CASES_KEY = "e10_case_ids"


def _get_e10_case_ids():
    """None : tous les cas E10 ; sinon les cas choisis (liste éventuellement vide), triés."""
    if st.session_state.get(_E10_SCOPE_KEY, "all") == "all":
        return None
    chosen = st.session_state.get(_E10_CASES_KEY) or []
    return sorted(chosen, key=lambda case_id: int(case_id.lstrip("#")))


def _render_e10_case_selector(disabled: bool):
    """Menu affiché sous la carte E10 : les vingt cas, ou une sélection."""
    try:
        cases = list_e10_cases()
    except Exception as e:
        st.caption(f"Liste des cas E10 indisponible ({type(e).__name__}).")
        return
    labels = {case["case_id"]: (f"{case['case_id']} | {case['scenario']} "
                                f"(N={case['N']}, K={case['K']}, seed={case['seed']}) | "
                                f"{case['context']}")
              for case in cases}
    # Valeurs initiales posées une seule fois : widgets créés sans value ni index
    if _E10_SCOPE_KEY not in st.session_state:
        st.session_state[_E10_SCOPE_KEY] = "all"
    if _E10_CASES_KEY not in st.session_state:
        st.session_state[_E10_CASES_KEY] = []

    with st.container(border=True):
        st.markdown("**Cas E10 à auditer**")
        st.radio(
            "Portée de l'audit E10",
            options=["all", "subset"],
            format_func=lambda scope: (f"Tous les cas ({len(cases)})" if scope == "all"
                                       else "Choisir des cas"),
            key=_E10_SCOPE_KEY,
            horizontal=True,
            disabled=disabled,
            label_visibility="collapsed",
        )
        if st.session_state[_E10_SCOPE_KEY] == "subset":
            st.multiselect(
                "Cas à auditer",
                options=list(labels),
                format_func=lambda case_id: labels.get(case_id, case_id),
                key=_E10_CASES_KEY,
                disabled=disabled,
                placeholder="Choisir un ou plusieurs cas",
            )
            st.caption(
                f"{len(st.session_state[_E10_CASES_KEY])} cas sélectionnés, chacun audité "
                "sous les deux régimes. Un cas déjà OK avec le même modèle est repris sans "
                "appel API ; les cas non sélectionnés gardent leur dernier résultat du même "
                "modèle dans les CSV (sinon NOT_RUN)."
            )


def _render_e10_model_note():
    """Modèle interrogé par E10, ou clé API manquante."""
    from llm_assistant import (is_llm_available, get_active_model,
                               get_model_catalog, get_model_provider)
    active_model = get_active_model()
    label = next((m["label"] for m in get_model_catalog() if m["id"] == active_model), active_model)
    if is_llm_available():
        st.info(f"E10 interrogera uniquement **{label}**, gelé jusqu'à la fin de la campagne. "
                "Pour en changer, utilisez la barre latérale avant le lancement.")
    else:
        key_name = ("ANTHROPIC_API_KEY" if get_model_provider(active_model) == "anthropic"
                    else "GOOGLE_API_KEY")
        st.warning(f"E10 a besoin de {label}, qui n'est pas disponible. Vérifiez la clé {key_name} "
                   "dans le fichier .env. Les expériences E1 à E9 fonctionnent sans LLM.")


# ---------------------------------------------------------------------------
# UI sub-panels
# ---------------------------------------------------------------------------

def _last_run(code: str) -> str:
    """Date et version du dernier lancement, lues dans run_metadata.json."""
    paths = [path for path in (Path(config.CSV_DIR) / code).glob("*/run_metadata.json")]
    if not paths:
        return "jamais"
    latest = max(paths, key=lambda path: path.stat().st_mtime)
    date = datetime.fromtimestamp(latest.stat().st_mtime)
    try:
        version = json.loads(latest.read_text(encoding="utf-8")).get("code_version")
    except (OSError, ValueError):
        version = None
    return f"{date:%d/%m/%Y %H:%M}" + (f" (v{version})" if version else "")


def _render_experiment_row(code: str, meta: dict, disabled: bool):
    """Une ligne par expérience : choix, titre, durée, dernier lancement, détails."""
    cols = st.columns(_ROW_WIDTHS, vertical_alignment="center")
    with cols[0]:
        st.checkbox(f"Sélectionner {code}", key=f"exp_selected_{code}", disabled=disabled,
                    label_visibility="collapsed")
    cols[1].markdown(f"**{code}**")
    cols[2].markdown(meta["title"])
    cols[3].markdown(meta["estimated_time"])
    cols[4].markdown(_last_run(code))
    with cols[5].popover("Détails", width="stretch"):
        st.markdown(meta["description"])
        st.markdown(f"**Scénario** : {meta['scenario']}  \n"
                    f"**Graines** : {meta['seeds_used']}  \n"
                    f"**Résultats** : {meta['outputs_dir']}")


def _render_selection_panel(campaign_running: bool):
    """Sélection rapide et nombre d'expériences choisies."""
    def _select(codes):
        for code in list_experiments():
            st.session_state[f"exp_selected_{code}"] = code in codes

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Tout sélectionner", disabled=campaign_running, key="btn_select_all",
                  on_click=_select, args=(list_experiments(),))
        st.button("Tout désélectionner", disabled=campaign_running, key="btn_select_none",
                  on_click=_select, args=([],))
        selected = _get_selected_codes()
        if not selected:
            st.caption("Aucune expérience sélectionnée")
        else:
            plural = "s" if len(selected) > 1 else ""
            st.caption(f"{len(selected)} expérience{plural} sélectionnée{plural} : "
                       + ", ".join(selected))


def _render_launch_bar(campaign_running: bool):
    """Renders the launch/cancel action bar."""
    selected = _get_selected_codes()

    launch_cols = st.columns([1.2, 1.2, 3], vertical_alignment="center")

    with launch_cols[0]:
        from llm_assistant import is_llm_available
        e10_blocked = "E10" in selected and not is_llm_available()
        # None : les vingt cas E10 ; liste vide : sélection incomplète, lancement bloqué
        e10_case_ids = _get_e10_case_ids() if "E10" in selected else None
        e10_empty = e10_case_ids is not None and not e10_case_ids
        launch_disabled = (campaign_running or len(selected) == 0
                           or e10_blocked or e10_empty)
        if st.button(
            "Lancer la campagne",
            type="primary",
            use_container_width=True,
            key="btn_launch_campaign",
            disabled=launch_disabled,
        ):
            try:
                options = {"E10": {"case_ids": e10_case_ids}} if e10_case_ids else None
                cm.start_new_campaign(selected, options_by_code=options)
                cases_note = f" (E10 : {', '.join(e10_case_ids)})" if e10_case_ids else ""
                toast.success(f"Campagne lancée : {', '.join(selected)}{cases_note}")
                time.sleep(0.5)
                st.rerun()
            except RuntimeError as e:
                toast.error(str(e))
            except Exception as e:
                toast.error(f"Erreur au lancement : {type(e).__name__}: {e}")

    with launch_cols[1]:
        if campaign_running:
            if st.button(
                "Annuler la campagne",
                type="secondary",
                use_container_width=True,
            ):
                campaign = cm.get_current_campaign()
                if campaign:
                    campaign.request_stop()
                    toast.warning("Annulation demandée. L'expérience en cours va se terminer.")

    with launch_cols[2]:
        if launch_disabled and not campaign_running:
            if not selected:
                st.caption("Sélectionnez au moins une expérience pour activer le bouton.")
            elif e10_empty:
                st.caption("Choisissez au moins un cas E10, ou revenez à « Tous les cas ».")
            else:
                st.caption("E10 est sélectionnée mais le modèle LLM n'est pas disponible. "
                           "Vérifiez l'état du modèle et la clé API dans la barre latérale.")


def _render_monitoring_panel():
    """Renders the live monitoring panel when a campaign is active."""
    campaign = cm.get_current_campaign()
    if campaign is None:
        return

    snapshot = campaign.get_snapshot()
    state = snapshot["state"]

    # Header row: badge + info
    header_cols = st.columns([1, 2, 2])
    with header_cols[0]:
        st.markdown(_get_state_badge(state))
    with header_cols[1]:
        st.metric("Durée écoulée", _format_duration(snapshot["elapsed_seconds"]))
    with header_cols[2]:
        codes_str = ", ".join(snapshot["codes"])
        model_note = f"  \n**Modèle LLM** : {snapshot['llm_model']}" if snapshot.get("llm_model") else ""
        e10_ids = (snapshot.get("options_by_code") or {}).get("E10", {}).get("case_ids")
        cases_note = f"  \n**Cas E10** : {', '.join(e10_ids)}" if e10_ids else ""
        st.caption(f"**Expériences** : {codes_str}{model_note}{cases_note}")

    # Summary if finished
    summary = snapshot.get("summary")
    if summary:
        sum_cols = st.columns(4)
        sum_cols[0].metric("Total", summary["total"])
        sum_cols[1].metric("Réussies", summary["succeeded"])
        sum_cols[2].metric("Échouées", summary["failed"])
        sum_cols[3].metric("Durée totale", _format_duration(summary["total_duration_seconds"]))

        # Per-experiment breakdown
        if summary.get("per_experiment"):
            with st.expander("Détail par expérience", expanded=(state != "done")):
                import pandas as pd
                rows = []
                for res in summary["per_experiment"]:
                    rows.append({
                        "Code": res["code"],
                        "Statut": "Réussie" if res["success"] else "Échouée",
                        "Durée": _format_duration(res["duration_seconds"]),
                        "Erreur": res.get("error") or "aucune",
                    })
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)

        if summary.get("fatal_error"):
            with st.expander("Détails techniques de l'erreur"):
                st.code(summary.get("traceback", summary["fatal_error"]))

    # Live logs
    st.markdown("**Journal d'exécution**")
    logs = campaign.get_logs(tail=200)
    log_text = "\n".join(logs) if logs else "Aucun message pour le moment."
    st.markdown(
        f'<div class="log-console">{log_text}</div>',
        unsafe_allow_html=True,
    )

    # Actions after completion
    if state in ("done", "aborted", "failed"):
        action_cols = st.columns([1, 1, 3])
        with action_cols[0]:
            if st.button("Fermer ce suivi", use_container_width=True):
                cm.clear_finished_campaign()
                st.rerun()
        with action_cols[1]:
            if st.button("Voir les fichiers", use_container_width=True):
                st.session_state["show_outputs_browser"] = True
                st.rerun()


def _render_outputs_browser():
    """Optional browser to inspect the outputs directory."""
    if not st.session_state.get("show_outputs_browser", False):
        return

    st.markdown("**Fichiers générés**")

    results_dir = config.RESULTS_DIR
    if not results_dir.exists():
        st.info("Le dossier results/ est vide.")
        return

    # Group files by experiment folder
    grouped = {}
    for path in results_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(results_dir)
            parts = rel.parts
            if len(parts) >= 2:
                group_key = parts[1] if parts[0] in ("figures", "csv") else parts[0]
            else:
                group_key = parts[0]
            grouped.setdefault(str(group_key), []).append(str(rel))

    if not grouped:
        st.info("Aucun fichier trouvé dans results/.")
    else:
        for folder, files in sorted(grouped.items()):
            with st.expander(f"{folder} ({len(files)} fichiers)"):
                for f in sorted(files)[:100]:
                    st.code(f)
                if len(files) > 100:
                    st.caption(f"... et {len(files) - 100} autres fichiers")

    if st.button("Fermer l'explorateur"):
        st.session_state["show_outputs_browser"] = False
        st.rerun()


# ---------------------------------------------------------------------------
# Auto-refresh mechanism during running campaigns
# ---------------------------------------------------------------------------

def _auto_refresh_if_running():
    """
    Automatically refreshes the page every 2 seconds while a campaign runs.
    Uses a native Streamlit rerun trick (avoids external dependencies).
    """
    campaign = cm.get_current_campaign()
    if campaign is not None and campaign.is_running():
        time.sleep(2.0)
        st.rerun()


# ---------------------------------------------------------------------------
# MAIN RENDERER
# ---------------------------------------------------------------------------

def render():
    """Main tab entrypoint."""
    _initialize_selection_state()

    # Prerequisites check
    if not Path(config.SCENARIOS_FILE).exists():
        st.error("Les topologies des campagnes sont absentes. Régénérez-les depuis la barre latérale.")
        return

    campaign = cm.get_current_campaign()
    campaign_running = campaign is not None and campaign.is_running()

    st.caption(
        "Les expériences du mémoire, exécutées l'une après l'autre en arrière-plan, sur trente "
        "graines fixes et dans les deux régimes. Relancer une expérience remplace ses fichiers "
        "dans `results/`."
    )
    st.space("xsmall")
    with group("Expériences", "experiments"):
        _render_selection_panel(campaign_running)

        with st.container(border=True, gap="xsmall", key="experiment_table"):
            header = st.columns(_ROW_WIDTHS, vertical_alignment="center")
            for col, label in zip(header[2:5], ("Expérience", "Durée estimée", "Dernier lancement")):
                col.caption(label)
            for code in list_experiments():
                _render_experiment_row(code, get_experiment_metadata(code), campaign_running)

        # Réglages propres à E10, visibles uniquement lorsqu'elle est cochée
        if st.session_state.get("exp_selected_E10", False):
            _render_e10_model_note()
            _render_e10_case_selector(disabled=campaign_running)

        # Section 3: Launch bar
        _render_launch_bar(campaign_running)

    # Section 4: Monitoring panel (only if campaign exists)
    if campaign is not None:
        st.space("xsmall")
        with group("Suivi de la campagne", "monitoring"):
            _render_monitoring_panel()

    # Section 5: Outputs browser
    _render_outputs_browser()

    # Auto-refresh if running
    _auto_refresh_if_running()