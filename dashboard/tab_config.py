"""
Page Réseau : définition du réseau (scénario, saisie manuelle ou description lue par
le LLM), génération et aperçu de la topologie.
"""

from html import escape

import streamlit as st

import config
from scenarios import list_scenarios, get_scenario, get_scenario_description
from dashboard import session_manager as sm
from dashboard import simulation
from dashboard import network_description as nd
from dashboard.chart_factory import (
    create_weight_matrix_heatmap,
    create_channel_matrix_heatmap,
)
from dashboard.components import (
    group,
    value_table,
    info_banner,
    kpi_row,
    render_network_summary,
    empty_state,
    topology_fingerprint,
)
from dashboard.formatting import format_number
from dashboard.plot_theme import has_grid, is_dark

# Trois façons de définir le réseau
SOURCES = {
    simulation.SOURCE_PRESET: "Scénario",
    simulation.SOURCE_MANUAL: "Manuel",
    simulation.SOURCE_TEXT: "Description",
}

# Paramètre -> (clé métier, clé du champ)
_FIELDS = {
    "N": ("custom_N", "field_N"),
    "K": ("custom_K", "field_K"),
    "area": ("custom_area", "field_area"),
    "threshold": ("custom_threshold", "field_threshold"),
}
_SHORT_LABELS = {"N": "Cellules N", "K": "Canaux K", "area": "Côté A", "threshold": "Seuil θ"}
_FIELD_HELP = {
    "N": "Nombre de cellules placées au hasard dans la zone.",
    "K": "Nombre de canaux que les méthodes peuvent attribuer.",
    "area": "La zone est un carré de côté A.",
    "threshold": "Deux cellules s'interfèrent si leur distance est inférieure à θ.",
}

EXAMPLE_DESCRIPTION = (
    "Un opérateur dispose de 5 fréquences pour couvrir un quartier de 42 antennes, "
    "sur une zone de 120 mètres de côté, avec une portée d'interférence de 45 mètres."
)
_ORIGIN_LABELS = {
    nd.READ: "lu dans le texte",
    nd.INFERRED: "déduit",
    nd.DEFAULT: "par défaut",
}


# ---------------------------------------------------------------------------
# Scénario et saisie manuelle
# ---------------------------------------------------------------------------

def _init_widget_state(key: str, value):
    """
    Initialise la valeur d'un widget une seule fois. Le widget est ensuite créé
    sans argument value, ce qui évite l'avertissement Streamlit émis lorsqu'une
    valeur par défaut coexiste avec une écriture via st.session_state.
    """
    if key not in st.session_state:
        st.session_state[key] = value


def _render_scenario_selector():
    """Choix d'un scénario S1 à S7 et rappel de ses paramètres."""
    scenarios = list_scenarios()
    current = sm.get("selected_scenario", "S3")
    selected = st.selectbox(
        "Scénario",
        options=scenarios,
        index=scenarios.index(current) if current in scenarios else 0,
        format_func=lambda name: f"{name} : {get_scenario_description(name)}",
        key="scenario_selectbox",
    )
    sm.set_value("selected_scenario", selected)
    params = get_scenario(selected)
    kpi_row([{"label": _SHORT_LABELS[name], "value": params[name]} for name in _FIELDS])


def _render_manual_fields():
    """Saisie exacte de N, K, A et θ."""
    columns = st.columns(2, gap="medium")
    for position, (name, (state_key, field_key)) in enumerate(_FIELDS.items()):
        label, low, high, default = nd.PARAMETERS[name]
        _init_widget_state(field_key, int(sm.get(state_key, default)))
        with columns[position % 2]:
            value = st.number_input(label, min_value=low, max_value=high, step=1, key=field_key,
                                    help=f"{_FIELD_HELP[name]} De {low} à {high}.")
        sm.set_value(state_key, int(value))
    # Valeurs désormais saisies à la main : une description antérieure est à revalider
    sm.set_value("nl_validated", False)


# ---------------------------------------------------------------------------
# Description en français
# ---------------------------------------------------------------------------

def _use_example():
    st.session_state["nl_text_area"] = EXAMPLE_DESCRIPTION
    _discard_extraction()


def _clear_description():
    st.session_state["nl_text_area"] = ""
    _discard_extraction()


def _discard_extraction():
    sm.set_value("nl_input_text", st.session_state["nl_text_area"])
    sm.set_value("nl_extraction", None)
    sm.set_value("nl_validated", False)


def _apply_extraction():
    """Reporte les valeurs proposées dans les paramètres du réseau."""
    for name, item in sm.get("nl_extraction").values.items():
        state_key, field_key = _FIELDS[name]
        sm.set_value(state_key, item.value)
        # Recréé avec la nouvelle valeur à la prochaine ouverture de la saisie manuelle
        st.session_state.pop(field_key, None)
    sm.set_value("nl_validated", True)


def _edit_extraction():
    """Ouvre la saisie manuelle avec les valeurs proposées."""
    _apply_extraction()
    st.session_state[simulation.SOURCE_KEY] = simulation.SOURCE_MANUAL


def _model_label() -> str:
    from llm_assistant import get_active_model, get_model_catalog
    active = get_active_model()
    return next((m["label"] for m in get_model_catalog() if m["id"] == active), active)


def _render_extraction(extraction):
    """Valeurs proposées, avec leur origine et l'extrait qui les justifie."""
    if extraction.warning:
        st.warning(f"{extraction.warning} Les nombres ont été lus directement dans le texte. "
                   "Vérifiez-les.")
    if not extraction.recognized:
        st.error("Aucun paramètre reconnu. Précisez au moins un nombre d'antennes, de "
                 "fréquences, une taille de zone ou une portée.")
        return

    rows = []
    for name, item in extraction.values.items():
        origin = _ORIGIN_LABELS[item.origin]
        if item.origin == nd.DEFAULT:
            origin = f'<span class="attention">{origin}</span>'
        detail = f"«\u00a0{escape(item.evidence)}\u00a0»" if item.evidence else "absent du texte"
        if item.note:
            detail += f'<br><span class="attention">{escape(item.note)}</span>'
        rows.append((_SHORT_LABELS[name], f'<span class="number">{item.value}</span>', origin, detail))
    value_table(rows, header=("Paramètre", "Valeur", "Origine", "Passage du texte"), wide=True)

    if extraction.raw_response:
        st.caption(f"Lecture par {extraction.reader} en "
                   f"{format_number(extraction.seconds, 0)} s, puis contrôle de chaque extrait.")


def _render_description():
    """Saisie du texte, analyse et proposition à valider."""
    from llm_assistant import is_llm_available, is_model_locked
    _init_widget_state("nl_text_area", sm.get("nl_input_text", ""))

    # Formulaire : le clic envoie le texte tel qu'il est saisi, sans validation préalable
    with st.form("description_form", border=False):
        st.text_area(
            "Décrivez le réseau en français", key="nl_text_area", height=120,
            max_chars=nd.MAX_DESCRIPTION_LENGTH,
            placeholder="Nombre d'antennes, fréquences disponibles, taille de la zone, portée…",
        )
        ready = is_llm_available() and not is_model_locked()
        submitted = st.form_submit_button(
            f"Analyser avec {_model_label()}" if ready else "Analyser sans LLM")
    with st.container(horizontal=True):
        st.button("Utiliser un exemple", key="btn_nl_example", type="tertiary",
                  on_click=_use_example)
        if st.session_state.get("nl_text_area") or sm.get("nl_extraction"):
            st.button("Effacer", key="btn_clear_nl", type="tertiary",
                      on_click=_clear_description)

    if submitted:
        text = st.session_state["nl_text_area"].strip()
        _discard_extraction()
        if not text:
            st.warning("Écrivez d'abord une description.")
        else:
            limit = nd.MAX_CALLS * nd.CALL_TIMEOUT_SECONDS
            with st.spinner(f"Lecture de la description, {limit} secondes au plus", show_time=True):
                sm.set_value("nl_extraction", nd.extract_parameters(text, _model_label()))

    extraction = sm.get("nl_extraction")
    if extraction is not None:
        _render_extraction(extraction)


# ---------------------------------------------------------------------------
# Graine et génération
# ---------------------------------------------------------------------------

def _render_seed_input():
    """Graine de topologie, commune à toutes les sources."""
    _init_widget_state("input_seed", sm.get("custom_seed", 1))
    seed = st.number_input(
        "Graine de topologie", min_value=1, max_value=10000, step=1, key="input_seed",
        help="Fixe la position des cellules. Les graines 1 à 30 reproduisent les topologies "
             "des campagnes E1 à E10.",
    )
    sm.set_value("custom_seed", int(seed))


def _render_generate_actions(source: str):
    """Génération du réseau ; une description doit d'abord être analysée."""
    extraction = sm.get("nl_extraction")
    to_validate = source == simulation.SOURCE_TEXT and not sm.get("nl_validated")
    can_validate = extraction is not None and extraction.recognized > 0
    with st.container(horizontal=True):
        clicked = st.button(
            "Valider et générer le réseau" if to_validate else "Générer le réseau",
            key="btn_generate_topo",
            disabled=(not can_validate if to_validate else simulation.network_is_current()))
        if source == simulation.SOURCE_TEXT and can_validate:
            st.button("Modifier les valeurs", key="btn_edit_nl",
                      on_click=_edit_extraction)
    if clicked:
        if to_validate:
            _apply_extraction()
        if simulation.generate_network():
            st.rerun()


def _render_matrices(topology):
    """Matrices W et M du réseau généré."""
    with st.expander("Matrice d'interférence W"):
        st.plotly_chart(create_weight_matrix_heatmap(topology.weight_matrix), width="stretch",
                        key=f"heatmap_W_{topology_fingerprint(topology)}")
    with st.expander("Matrice spectrale M"):
        from metrics import create_channel_interference_matrix
        matrix = create_channel_interference_matrix(topology.K, decay=config.ALPHA,
                                                    cutoff=config.CUTOFF)
        st.plotly_chart(create_channel_matrix_heatmap(matrix), width="stretch",
                        key=f"heatmap_M_{topology_fingerprint(topology)}")
        st.caption(f"Poids de l'interférence entre deux canaux, pour K = {topology.K}.")


def _render_preview():
    """Aperçu du réseau généré."""
    topology = sm.get("topology")
    if topology is None:
        empty_state("Aucun réseau généré", "Définissez-le à gauche, puis générez-le.")
        return

    if not simulation.network_is_current():
        info_banner("L'aperçu montre le réseau précédent. Générez le réseau pour l'actualiser.",
                    kind="warning")
    render_network_summary(topology)
    from graph_model import InterferenceGraph
    from dashboard.graph_renderer import render_topology_plotly
    figure = render_topology_plotly(InterferenceGraph(topology), height=460,
                                    dark=is_dark(), grid=has_grid())
    figure.update_layout(showlegend=False)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False},
                    key=f"preview_{topology_fingerprint(topology)}")
    _render_matrices(topology)


# ---------------------------------------------------------------------------
# MAIN RENDERER
# ---------------------------------------------------------------------------

def render():
    """Point d'entrée de la page."""
    col_left, col_right = st.columns([1.1, 1], gap="medium")

    with col_left, group("Définition", "definition"):
        _init_widget_state(simulation.SOURCE_KEY, simulation.SOURCE_PRESET)
        source = st.segmented_control(
            "Source", options=list(SOURCES), format_func=SOURCES.get, key=simulation.SOURCE_KEY,
            label_visibility="collapsed", width="stretch", required=True,
        )
        if source == simulation.SOURCE_TEXT:
            _render_description()
        elif source == simulation.SOURCE_MANUAL:
            _render_manual_fields()
        else:
            _render_scenario_selector()
        _render_seed_input()
        _render_generate_actions(source)

    with col_right, group("Réseau généré", "preview"):
        _render_preview()
