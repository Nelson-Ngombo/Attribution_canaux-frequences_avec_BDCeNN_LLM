"""
Apparence du tableau de bord : feuille de style et petits éléments HTML.

Parti pris : un poste de travail classique. Arbre du projet, cadres à titre, onglets à
languettes et barre d'état, avec un relief léger et une seule couleur d'accent. La
couleur vive est réservée aux canaux, aux conflits et aux avertissements.
"""

from html import escape

import streamlit as st

from dashboard.model_icon import icon_uri, with_icon_html

CUSTOM_CSS = """
<style>
/* Palette : fenêtre, panneau, arêtes claires et foncées du relief */
:root {
    --window: #e9ebed; --panel: #f5f6f7; --edge: #a9afb6; --dark: #7d848c;
    --ink: #24292f; --muted: #4a525b; --accent: #1f4e7d; --warn: #8a4b00; --run: #1d7a43;
    --bar: 54px; --status: 28px;
}
.stApp { background: var(--window) !important; }
.stMarkdown p, .stMarkdown li { line-height: 1.5; }
/* Légendes : l'opacité de 0,6 posée par Streamlit est trop pâle à l'écran */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    font-size: 0.9rem !important; color: var(--muted) !important; opacity: 1 !important;
}

/* ---------- Bandeau ---------- */
.st-key-app_bar {
    position: fixed; top: 0; left: 0; right: 0; height: var(--bar); z-index: 999991;
    box-sizing: border-box; padding: 0 3.2rem 0 14px; justify-content: center;
    background: var(--window); border-bottom: 1px solid var(--edge); box-shadow: 0 1px 0 #fff;
}
.brand { display: flex; align-items: center; gap: 11px; }
.brand-symbol { width: 36px; height: 36px; display: block; }
.brand-name { font-size: 1.2rem; font-weight: 700; color: #1e3a5f; line-height: 1.15; }
.brand-tagline { font-size: 0.88rem; color: var(--muted); line-height: 1.2; white-space: nowrap; }
/* En-tête de Streamlit : seuls son menu et le bouton de la barre latérale restent visibles */
[data-testid="stHeader"] {
    height: var(--bar) !important; min-height: var(--bar) !important;
    background: transparent !important; z-index: 999992 !important; pointer-events: none;
}
[data-testid="stHeader"] * { pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] button * { pointer-events: auto; }
.stApp:has([data-testid="stExpandSidebarButton"]) .st-key-app_bar { padding-left: 3.4rem; }

/* ---------- Barre d'état ---------- */
.status-bar {
    position: fixed; left: 0; right: 0; bottom: 0; height: var(--status); z-index: 999991;
    box-sizing: border-box; padding: 3px 4px; display: flex; gap: 3px;
    background: var(--window); border-top: 1px solid var(--edge);
    font-size: 0.87rem; color: var(--ink);
}
.status-bar span {
    display: flex; align-items: center; padding: 0 10px; white-space: nowrap;
    border: 1px solid; border-color: var(--edge) #fff #fff var(--edge);
}
.model-icon, [data-testid="stMarkdownContainer"] img:is([alt="Claude"], [alt="Gemini"]) {
    display: inline-block; width: 1.05em !important; height: 1.05em !important;
    margin: 0 3px 0 0; vertical-align: -0.16em;
}
.status-bar .state { flex: 1; min-width: 0; overflow: hidden; }
.status-bar .attention { color: var(--warn); font-weight: 600; }

/* ---------- Arbre du projet ---------- */
section[data-testid="stSidebar"] {
    top: var(--bar); height: calc(100vh - var(--bar) - var(--status)) !important;
    background: var(--window); border: none;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    margin: 12px 4px 12px 14px; padding: 0 !important; height: calc(100% - 24px); width: auto;
    scrollbar-gutter: auto;
    background: #fff; border: 1px solid; border-color: var(--dark) #fff #fff var(--dark);
    outline: 1px solid var(--edge);
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    position: absolute; right: 0; top: 4px; height: 30px; padding: 0 6px; margin: 0; z-index: 2;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] { padding: 8px 8px 0 8px; margin: 0; }
[data-testid="stSidebarNavItems"], [data-testid="stSidebarNavItems"] > li, [data-testid="stSidebarNavItems"] ul { margin-left: 0 !important; padding-left: 0 !important; }
[data-testid="stSidebarNavSeparator"] { margin: 8px 12px 0 12px !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavItems"] { padding: 0; }
[data-testid="stNavSectionHeader"] { padding: 4px 4px 2px 4px !important; margin: 0 !important; }
[data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] * {
    font-size: 0.97rem !important; font-weight: 600 !important; color: var(--ink) !important;
}
[data-testid="stSidebarNavLinkContainer"] { margin: 0 0 0 10px !important; border-left: 1px dotted var(--dark); }
[data-testid="stSidebarNavLink"] {
    margin: 0 !important; padding: 0 8px !important; height: 27px; border-radius: 0 !important;
}
[data-testid="stSidebarNavLink"] span { font-size: 0.97rem; color: var(--ink); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: var(--accent) !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #fff !important; font-weight: 600; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 10px 12px 14px 12px; }
.side-line { font-size: 0.88rem; color: var(--muted); line-height: 1.45; }
.side-line.attention { color: #a4262c; }
.side-line b { color: var(--ink); font-weight: 600; }
.side-footer { margin-top: 4px; padding-top: 10px; border-top: 1px solid #cfd4da; }
section[data-testid="stSidebar"] .value-table { width: 100%; font-size: 0.85rem; }
section[data-testid="stSidebar"] .value-table td { padding-right: 0.4rem; word-break: break-word; }

/* ---------- Page : languette de titre et panneau ---------- */
[data-testid="stMainBlockContainer"] {
    padding: calc(var(--bar) + 12px) 14px calc(var(--status) + 14px) 14px !important;
    max-width: 1440px;
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style:first-child) {
    display: none;
}
.st-key-page_tab { padding-left: 8px; margin-bottom: -1px; z-index: 1; }
h1.page-tab {
    display: inline-flex; align-items: center; height: 32px; box-sizing: border-box;
    margin: 0; padding: 0 18px; font-size: 1rem; font-weight: 600; line-height: 1; letter-spacing: 0;
    color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
    border-bottom: none; border-radius: 4px 4px 0 0; box-shadow: inset 1px 1px 0 #fff;
}
.st-key-page_tab [data-testid="stHtml"] { line-height: 0; }
.st-key-page_panel {
    background: var(--panel); border: 1px solid var(--edge); box-shadow: inset 1px 1px 0 #fff;
    padding: 18px 16px 12px 16px;
}
.st-key-messages:not(:empty) { margin-bottom: 8px; }
[data-testid="stMain"] [data-testid="stPageLink"] p { color: var(--accent); text-decoration: underline; }

/* ---------- Cadre à titre ---------- */
[class*="st-key-group_"] {
    border: 1px solid var(--edge); box-shadow: inset 1px 1px 0 #fff, 1px 1px 0 #fff;
    padding: 0 12px 12px 12px; gap: 0.7rem;
}
.group-title {
    width: fit-content; margin-top: -0.72rem; padding: 0 6px;
    background: var(--panel); color: var(--accent);
    font-size: 0.97rem; font-weight: 600; line-height: 1.4;
}

/* ---------- Mesures : afficheurs en creux ---------- */
.figures { display: flex; flex-wrap: wrap; gap: 8px 10px; }
.figures > div { flex: 1 1 84px; max-width: 170px; min-width: 0; }
.figures .name { font-size: 0.87rem; color: var(--muted); white-space: nowrap; }
.figures .value {
    margin-top: 3px; padding: 2px 8px; text-align: right; background: #fff;
    border: 1px solid; border-color: var(--dark) #fff #fff var(--dark); outline: 1px solid var(--edge);
    font: 600 1.25rem/1.35 Consolas, "Liberation Mono", monospace; color: var(--ink);
}

/* ---------- Tableaux ---------- */
.value-table { border-collapse: collapse; font-size: 0.93rem; }
.value-table th {
    padding: 3px 10px 3px 6px; text-align: left; font-weight: 600; color: var(--ink);
    background: #dde0e3; border-bottom: 1px solid var(--dark);
}
.value-table td {
    padding: 4px 10px 4px 6px; vertical-align: top; background: #fff;
    border-bottom: 1px solid #dde0e3; color: var(--ink);
}
.value-table.wide { width: 100%; }
.value-table .number, .value-table .best { font-weight: 600; }
.value-table td:has(.best) { background: #dbe7f3; }
.value-table .attention { color: var(--warn); }

/* ---------- Zone vide ---------- */
.empty-state { padding: 14px 16px; background: #fff; border: 1px solid var(--edge); }
.empty-title { font-weight: 600; }
.empty-text { color: var(--muted); }

/* ---------- Commandes : léger relief, vert réservé à l'exécution ---------- */
.stApp button[data-testid^="stBaseButton-secondary"],
.stApp button[data-testid="stPopoverButton"] {
    background: var(--window); color: var(--ink); min-height: 32px; padding: 2px 14px;
    border: 1px solid; border-color: #fff var(--dark) var(--dark) #fff; outline: 1px solid var(--edge);
    border-radius: 0;
}
.stApp button[data-testid^="stBaseButton-primary"] {
    min-height: 32px; padding: 2px 16px; border-radius: 0; background: var(--run); color: #fff;
    border: 1px solid; border-color: #7dbd95 #0c3d20 #0c3d20 #7dbd95; outline: 1px solid #0c3d20;
}
.stApp button[data-testid^="stBaseButton-primary"] p { font-weight: 600; }
.stApp button[data-testid^="stBaseButton-secondary"]:hover:enabled { background: #f7f8f9; color: var(--ink); }
.stApp button[data-testid^="stBaseButton-primary"]:hover:enabled { background: #23904f; }
/* Triangle de lecture sur les deux lancements */
.st-key-btn_launch_bar button::before, .st-key-btn_launch_campaign button::before {
    content: ""; margin-right: 9px; border-left: 9px solid currentColor;
    border-top: 5.5px solid transparent; border-bottom: 5.5px solid transparent;
}
.stApp button[data-testid^="stBaseButton-secondary"]:active:enabled { border-color: var(--dark) #fff #fff var(--dark); }
.stApp button[data-testid^="stBaseButton-"]:focus-visible { box-shadow: inset 0 0 0 2px #4a90c8 !important; }
.stApp button[data-testid^="stBaseButton-secondary"]:disabled { background: var(--window); color: #6b737c; }
.stApp button[data-testid^="stBaseButton-primary"]:disabled {
    background: #c9ced3; color: #4a525b; border-color: #fff var(--dark) var(--dark) #fff; outline-color: var(--edge);
}

/* ---------- Onglets à languettes (page Résultats) ---------- */
.stTabs [role="tablist"] { gap: 2px !important; padding-left: 8px; border-bottom: 1px solid var(--edge); }
.stTabs [role="tablist"]::after, .stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [data-testid="stTab"] {
    height: 29px !important; padding: 0 16px !important; align-self: flex-end;
    background: #dde0e3; border: 1px solid var(--edge); border-bottom: none;
    border-radius: 4px 4px 0 0; box-shadow: inset 1px 1px 0 #fff; color: var(--ink) !important;
}
.stTabs [data-testid="stTab"] p { font-size: 1rem !important; color: var(--ink) !important; }
.stTabs [data-testid="stTab"][data-selected] { height: 32px !important; background: var(--panel); }
.stTabs [data-testid="stTab"][data-selected] p { font-weight: 600; }
.stTabs [role="tablist"] { border-bottom: none; position: relative; z-index: 1; margin-bottom: -1px; }
.stTabs [role="tabpanel"] {
    padding: 20px 16px 14px 16px !important; background: var(--panel);
    border: 1px solid var(--edge); box-shadow: inset 1px 1px 0 #fff;
}
.st-key-group_display { gap: 0.35rem; }
.st-key-replay_settings { margin-bottom: 10px; }
.st-key-replay_settings [data-testid="stRadio"] { display: flex; flex-direction: row; align-items: center; gap: 10px; }
.st-key-replay_settings [data-testid="stRadio"] > label { margin: 0; min-height: 0; }
/* Réglages d'affichage : libellé à gauche du champ */
.st-key-group_display [data-testid="stSelectbox"], .st-key-group_display [data-testid="stRadio"] {
    display: flex; flex-direction: row; align-items: center; gap: 10px;
}
.st-key-group_display [data-testid="stSelectbox"] > label, .st-key-group_display [data-testid="stRadio"] > label {
    flex: 0 0 66px; margin: 0; min-height: 0;
}
.st-key-group_display [data-testid="stSelectbox"] > div { flex: 1; }

/* ---------- Graphiques : les barres montent, puis leurs valeurs apparaissent ---------- */
@keyframes bar-grow { from { transform: scaleY(0); } to { transform: scaleY(1); } }
@keyframes fade-in { from { opacity: 0; } to { opacity: 1; } }
@keyframes draw-line { from { clip-path: inset(-10px 100% -10px 0); } to { clip-path: inset(-10px -10px -10px 0); } }
.js-plotly-plot .barlayer .point path {
    transform-box: fill-box; transform-origin: 50% 100%;
    animation: bar-grow 0.9s cubic-bezier(0.2, 0.8, 0.3, 1) backwards;
}
.js-plotly-plot .barlayer .trace:nth-child(2) .point path { animation-delay: 0.25s; }
.js-plotly-plot .barlayer .point text { animation: fade-in 0.4s ease-out 0.9s backwards; }
[class*="st-key-conv_"] .scatterlayer, [class*="st-key-overview_conv_"] .scatterlayer {
    animation: draw-line 1.3s ease-out backwards;
}
@media (prefers-reduced-motion: reduce) { .js-plotly-plot * { animation: none !important; } }

/* ---------- Divers ---------- */
.st-key-modes [data-testid="stCaptionContainer"] { margin: -0.8rem 0 0.2rem 1.55rem; }
[data-testid="stMetricLabel"] { color: var(--muted) !important; }
[data-testid="stMetricValue"] { font-size: 1.25rem !important; font-weight: 600 !important; }
.st-key-experiment_table { background: #fff; }
.st-key-experiment_table [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] {
    border-top: 1px solid #dde0e3; padding-top: 0.3rem;
}
.log-console {
    margin-bottom: 1rem;
    background: #ffffff;
    color: #24292f;
    font-family: Consolas, "Liberation Mono", monospace;
    font-size: 0.85rem;
    padding: 0.7rem 0.8rem;
    border: 1px solid #cfd4da;
    max-height: 300px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.45;
}

/* ---------- Réexécutions : aucun voile sur les éléments en attente ---------- */
[data-stale="true"], .stale-element { opacity: 1 !important; transition: none !important; }
/* Indicateur d'exécution : sans l'animation de personnages de Streamlit */
[data-testid="stStatusWidget"] img,
[data-testid="stStatusWidget"] svg,
[data-testid="stStatusWidgetRunningIcon"],
[data-testid="stStatusWidgetRunningManIcon"] { display: none !important; }
/* Bouton Stop au centre du bandeau : il ne recouvre plus les commandes */
[data-testid="stStatusWidget"] { position: fixed; top: 11px; left: 50%; background: var(--window); }

@media (max-width: 1100px) { .status-bar .optional { display: none; } }
@media (max-width: 760px) {
    .st-key-btn_save_bar { display: none; }
    .status-bar span:not(.state) { display: none; }
    .brand-tagline { display: none; }
}
</style>
"""


def apply_theme():
    """Feuille de style, à injecter une fois par exécution après set_page_config."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def page_panel(title: str):
    """Panneau de la page, surmonté d'une languette portant son titre."""
    with st.container(key="page_tab"):
        st.html(f'<h1 class="page-tab">{title}</h1>')
    return st.container(key="page_panel")


def group(title: str, key: str):
    """Cadre à titre. S'emploie avec with ; key est unique dans la page."""
    box = st.container(key=f"group_{key}")
    box.html(f'<div class="group-title">{title}</div>')
    return box


def value_table(rows: list, header: tuple = None, wide: bool = False):
    """Tableau HTML simple ; les cellules sont déjà échappées par l'appelant."""
    head = ("<thead><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr></thead>"
            if header else "")
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    st.html(f'<table class="value-table{" wide" if wide else ""}">{head}<tbody>{body}</tbody></table>')


def render_model_selector_icons(model_ids: list, selected: str):
    """Symbole du fournisseur dans le sélecteur de modèle et dans sa liste déroulante."""
    def rule(target, uri, left):
        return (f"{target} {{ background: url({uri}) no-repeat {left}px center / 16px 16px; "
                f"padding-left: {left + 22}px !important; }}") if uri else ""

    # La liste s'ouvre hors du widget : repérée par son nombre d'options
    size = len(model_ids)
    rules = [rule(f'[role="option"][aria-setsize="{size}"][aria-posinset="{rank}"] > div',
                  icon_uri(model_id), 8) for rank, model_id in enumerate(model_ids, start=1)]
    rules.append(rule('.st-key-llm_model_selector [role="group"] input', icon_uri(selected), 8))
    st.html(f"<style>{''.join(rules)}</style>")


def render_sidebar_line(text: str, attention: bool = False):
    """Ligne d'état de la barre latérale ; en rouge si une action est attendue."""
    st.html(f'<div class="side-line{" attention" if attention else ""}">{escape(text)}</div>')


def render_sidebar_llm_params(params: dict):
    """Modèle exact et réglages effectivement transmis à l'API."""
    rows = []
    if params.get("provider") == "anthropic":
        # Claude 5.5 : échantillonnage non réglable, seuls les réglages effectifs sont listés
        rows += [
            ("Température", "défaut de l'API"),
            ("Réflexion", {"disabled": "désactivée", "between_tools": "minimale"}
             .get(params.get("thinking"), "adaptative")),
            ("Jetons max.", params["max_output_tokens"]),
            ("Délai max.", f"{params.get('timeout_s', '-')} s"),
        ]
    else:
        rows += [("Température", params["temperature"]), ("Top-p", params["top_p"]),
                 ("Top-k", params["top_k"]), ("Graine", params["seed"]),
                 ("Jetons max.", params["max_output_tokens"])]
    rows += [("Directive", params["directive_version"]),
             ("Audit", params.get("semantic_audit_version", "-"))]
    value_table([("Modèle", with_icon_html(params["model"], escape(params["model"])))]
                + [(name, escape(str(value))) for name, value in rows])
    st.caption("Ces réglages servent aussi à l'expérience E10.")


def render_sidebar_footer(author: str, code_version: str,
                          affiliation: str = "Faculté Polytechnique, Université de Kinshasa"):
    """Auteur, établissement et version du code."""
    st.html(f'<div class="side-line side-footer"><b>{author}</b><br>{affiliation}<br>'
            f'Version {code_version}</div>')
