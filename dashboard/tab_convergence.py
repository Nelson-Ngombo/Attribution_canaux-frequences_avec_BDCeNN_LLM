"""
Vue Convergence : trajectoire du coût du BD-CeNN, surcoût Δ_ACI et traçabilité.
"""

import pandas as pd
import streamlit as st

import config
from dashboard import session_manager as sm
from dashboard.chart_factory import (
    create_convergence_plot,
    create_dual_convergence_plot,
    MODE_LABELS,
)
from dashboard.plot_theme import themed
from dashboard.formatting import format_cost, format_ms, format_percent
from dashboard.components import group, kpi_row


def _render_run_traceability(record):
    """Réglages exacts de la simulation, pour la reproduire."""
    bd_modes = record.solver_results.get("BD-CeNN", {})
    meta = (next(iter(bd_modes.values())).metadata if bd_modes else None) or {}
    seed = record.topology.seed
    st.caption(
        f"Graine {seed}, code v{config.CODE_VERSION}",
        help="Réglages pour reproduire cette simulation : "
             f"graine de topologie {seed}, graine algorithmique {config.algorithm_seed(seed)}, "
             f"R = {meta.get('num_restarts', sm.get('num_restarts'))}, "
             f"P = {config.PATIENCE_SWEEPS}, "
             f"S = {meta.get('max_sweeps', sm.get('max_iter'))}.")


def render():
    """Point d'entrée de la vue."""
    record = sm.get("experiment_record")
    bd_results = record.solver_results.get("BD-CeNN", {})
    if not bd_results:
        st.warning("Le BD-CeNN n'a produit aucun résultat pour cette simulation.")
        return

    for mode, result in bd_results.items():
        with group(f"Régime {MODE_LABELS[mode]}", f"conv_{mode}"):
            kpi_row([
                {"label": "Coût J(x)", "value": format_cost(result.cost)},
                {"label": "Co-canal C_CCI", "value": str(result.n_conflicts_cci)},
                {"label": "Adjacents C_ACI", "value": str(result.n_conflicts_aci)},
                {"label": "Sweeps effectués", "value": str(result.n_sweeps)},
                {"label": "Temps T", "value": format_ms(result.wall_time_seconds)},
            ])
        st.space("xsmall")

    with group("Trajectoire du coût", "trajectory"):
        if len(bd_results) == 2:
            figure = create_dual_convergence_plot(bd_results.get("cci"), bd_results.get("cci_aci"))
        else:
            mode, result = next(iter(bd_results.items()))
            figure = create_convergence_plot(result, mode)
        st.plotly_chart(themed(figure), width="stretch", key=f"conv_{record.experiment_id}")
        with st.expander("Valeurs sweep par sweep"):
            table = pd.DataFrame({MODE_LABELS[mode]: pd.Series(result.energy_curve_forward_filled())
                                  for mode, result in bd_results.items()})
            table.index.name = "Sweep"
            st.dataframe(table, width="stretch", height=260)

    st.space("xsmall")
    if "cci" in bd_results and "cci_aci" in bd_results:
        with group("Surcoût dû aux canaux adjacents", "delta_aci"):
            kpi_row([
                {"label": "Meilleur coût en CCI-only", "value": format_cost(bd_results["cci"].cost)},
                {"label": "Meilleur coût en CCI+ACI", "value": format_cost(bd_results["cci_aci"].cost)},
                {"label": "Surcoût Δ_ACI", "value": format_percent(record.delta_aci_percent, signed=True)},
            ])
            st.caption("Δ_ACI = (J_CCI+ACI - J_CCI) / J_CCI",
                       help="Chaque coût est celui de l'allocation trouvée par le BD-CeNN dans son propre "
                            "régime. Δ_ACI n'est pas défini si J_CCI = 0 et ne mesure pas la robustesse "
                            "d'une allocation.")

    _render_run_traceability(record)
