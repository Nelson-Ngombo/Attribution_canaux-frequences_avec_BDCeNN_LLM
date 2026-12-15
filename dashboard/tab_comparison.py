"""
Vue Comparaison : les quatre méthodes sur le même réseau, par régime.
"""

import streamlit as st

import config
from dashboard import session_manager as sm
from dashboard.chart_factory import (
    build_display_table,
    create_comparison_bar_chart,
    create_delta_aci_chart,
    create_radar_chart,
    MODE_LABELS,
)
from dashboard.components import group
from dashboard.plot_theme import themed

METRICS = {
    "cost": "Coût J(x)",
    "conflicts_cci": "Conflits co-canal C_CCI",
    "conflicts_aci": "Conflits adjacents C_ACI",
    "conflicts_total": "Conflits totaux C_tot",
    "used_channels": "Canaux utilisés K_used",
    "wall_time_seconds": "Temps T",
    "n_sweeps": "Sweeps effectués",
}


def render():
    """Point d'entrée de la vue."""
    record = sm.get("experiment_record")

    table = build_display_table(record)
    st.dataframe(table, width="stretch", hide_index=True, height="content")
    bd_modes = record.solver_results.get("BD-CeNN", {})
    meta = (next(iter(bd_modes.values())).metadata if bd_modes else None) or {}
    restarts = meta.get("num_restarts", config.NUM_RESTARTS)
    st.caption("En bleu, le meilleur coût de chaque régime. Résultat d'une seule topologie : les "
               "conclusions du mémoire reposent sur trente. Le temps du BD-CeNN couvre ses "
               f"{restarts} restarts.")

    with group("Comparaison par grandeur", "by_metric"):
        metric = st.selectbox("Grandeur", options=list(METRICS), format_func=METRICS.get,
                              key="cmp_metric_select", width=320)
        st.plotly_chart(themed(create_comparison_bar_chart(record, metric=metric)), width="stretch",
                        key=f"cmp_{metric}_{record.experiment_id}")

    figure = create_delta_aci_chart(record)
    if figure is not None:
        st.space("xsmall")
        with group("Surcoût dû aux canaux adjacents", "delta"):
            st.plotly_chart(themed(figure), width="stretch", key=f"delta_{record.experiment_id}")
            st.caption("Pour chaque méthode, écart entre son coût en CCI+ACI et son coût en CCI-only. "
                       "Un pourcentage élevé peut venir d'un très faible coût en CCI-only.")

    modes = list(record.metrics.get("BD-CeNN", {}))
    with st.expander("Profil des méthodes sur cinq grandeurs"):
        for col, mode in zip(st.columns(len(modes)), modes):
            figure = create_radar_chart(record, mode)
            if figure is not None:
                figure.update_layout(height=400)
                col.plotly_chart(themed(figure), width="stretch", key=f"radar_{mode}_{record.experiment_id}")
        st.caption(f"Valeurs ramenées entre 0 et 1 dans chaque régime "
                   f"({', '.join(MODE_LABELS[m] for m in modes)}) ; 1 désigne la meilleure méthode "
                   "pour la grandeur.")
