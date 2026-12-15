"""
Vue d'ensemble : réseau coloré par canal, mesures, comparaison et convergence.

Couleurs des liens : gris sans conflit, rouge pour un conflit co-canal,
orange pointillé pour un conflit adjacent (régime CCI+ACI seulement).
"""

import streamlit as st
import streamlit.components.v1 as components

from graph_model import InterferenceGraph
from dashboard import session_manager as sm
from dashboard.formatting import format_cost
from dashboard.plot_theme import grid_selector, has_grid, is_dark, theme_selector, themed
from dashboard.graph_renderer import render_topology_plotly, render_topology_pyvis_html
from dashboard.chart_factory import MODE_LABELS, create_convergence_plot, create_dual_convergence_plot
from dashboard.components import (group, kpi_row, mode_selector, solver_selector,
                                  topology_fingerprint, value_table)

LABEL_OPTIONS = {"cell": "Numéro de cellule", "channel": "Canal", "none": "Aucun"}


def _render_controls(record):
    """Méthode, régime et options d'affichage."""
    solver = solver_selector(list(record.solver_results), session_key="graph_view_solver")
    mode = mode_selector(session_key="graph_view_mode",
                         available_modes=list(record.solver_results[solver]))
    theme_selector()
    with st.container(horizontal=True, vertical_alignment="center"):
        grid_selector()
        only_conflicts = st.checkbox("Conflits seulement", key="graph_show_only_conflicts")
        with st.popover("Options"):
            label_mode = st.selectbox("Texte des nœuds", options=list(LABEL_OPTIONS),
                                      format_func=LABEL_OPTIONS.get, key="graph_label_mode")
            backend = st.radio("Moteur graphique", options=["Plotly", "PyVis"],
                               key="graph_renderer_backend",
                               help="PyVis est expérimental et ne respecte pas les positions.")
    return solver, mode, label_mode, only_conflicts, backend


def _render_cost_table(record):
    """Coût des quatre méthodes ; le meilleur de chaque régime est surligné."""
    modes = list(record.metrics["BD-CeNN"])
    best = {mode: min(values[mode].cost for values in record.metrics.values()) for mode in modes}
    rows = []
    # Le solveur étudié d'abord, puis les méthodes de comparaison
    names = [name for name in ("BD-CeNN", "DSATUR", "Greedy", "Random") if name in record.metrics]
    for name in names:
        values = record.metrics[name]
        cells = [name]
        for mode in modes:
            text = format_cost(values[mode].cost)
            leads = abs(values[mode].cost - best[mode]) < 1e-9
            cells.append(f'<span class="best">{text}</span>' if leads else text)
        rows.append(cells)
    value_table(rows, header=["Méthode"] + [f"Coût {MODE_LABELS[mode]}" for mode in modes], wide=True)


def _render_small_convergence(record):
    results = record.solver_results["BD-CeNN"]
    if len(results) == 2:
        figure = create_dual_convergence_plot(results["cci"], results["cci_aci"])
    else:
        mode, result = next(iter(results.items()))
        figure = create_convergence_plot(result, mode)
    figure.update_layout(title=None, height=215, margin=dict(l=45, r=10, t=26, b=36),
                         yaxis_title=None)
    st.plotly_chart(themed(figure), width="stretch", key=f"overview_conv_{record.experiment_id}",
                    config={"displayModeBar": False})


def _render_conflict_list(graph, assignment, mode):
    """Liens en conflit, du plus lourd au plus léger."""
    import pandas as pd
    edges = [("Co-canal", i, j) for i, j in graph.get_conflict_edges_cci(assignment)]
    if mode == "cci_aci":
        edges += [("Adjacent", i, j) for i, j in graph.get_conflict_edges_aci(assignment)]
    with st.expander(f"Liste des liens en conflit ({len(edges)})"):
        if not edges:
            st.caption("Aucun lien en conflit pour cette allocation.")
            return
        table = pd.DataFrame([{
            "Type": kind, "Cellule i": int(i), "Cellule j": int(j),
            "Canal de i": int(assignment[i]), "Canal de j": int(assignment[j]),
            "Poids W_ij": int(graph.W[i, j]),
        } for kind, i, j in edges]).sort_values("Poids W_ij", ascending=False, kind="stable")
        st.dataframe(table, width="stretch", hide_index=True, height=280)


def render():
    """Point d'entrée de la vue."""
    record = sm.get("experiment_record")
    topology = record.topology
    col_graph, col_side = st.columns([1.3, 1], gap="small")

    with col_side:
        with group("Affichage", "display"):
            solver, mode, label_mode, only_conflicts, backend = _render_controls(record)
        graph = InterferenceGraph(topology)
        assignment = record.solver_results[solver][mode].assignment
        counts = graph.get_all_conflict_counts(assignment, mode)
        with group(f"Mesures, {solver} en {MODE_LABELS[mode]}", "measures"):
            kpi_row([
                {"label": "Coût J(x)", "value": format_cost(graph.compute_cost(assignment, mode))},
                {"label": "C_CCI", "value": str(counts["n_conflicts_cci"])},
                {"label": "C_ACI", "value": str(counts["n_conflicts_aci"])},
                {"label": "K_used", "value": str(len(set(assignment.tolist())))},
            ])
        with group("Comparaison des méthodes", "costs"):
            _render_cost_table(record)
        with group("Convergence du BD-CeNN", "convergence"):
            _render_small_convergence(record)

    with col_graph, group("Réseau", "graph"):
        if backend == "Plotly":
            figure = render_topology_plotly(
                graph, assignment=assignment, mode=mode,
                show_only_conflicts=only_conflicts,
                show_labels=label_mode != "none", label_mode=label_mode, dark=is_dark(),
                grid=has_grid(),
            )
            st.plotly_chart(figure, width="stretch", config={"displaylogo": False},
                            key=f"graph_{topology_fingerprint(topology)}")
        else:
            components.html(
                render_topology_pyvis_html(graph, assignment=assignment, mode=mode,
                                           show_only_conflicts=only_conflicts, height="600px"),
                height=620, scrolling=True,
            )
        st.caption("Cellules colorées par canal",
                   help="Un nœud est une cellule, sa couleur est le canal attribué. Un lien relie deux "
                        "cellules qui s'interfèrent. Les canaux sont numérotés à partir de 0.")
        _render_conflict_list(graph, assignment, mode)
