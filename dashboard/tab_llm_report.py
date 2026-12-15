"""
Tab 5: LLM Analysis Report with Independent Regex-based Audit.
"""

import streamlit as st
import numpy as np

import config
from dashboard import session_manager as sm
from dashboard import toast
from dashboard.chart_factory import MODE_LABELS
from dashboard.formatting import format_number, format_percent
from dashboard.model_icon import active_model_label, with_icon
from dashboard.components import (
    group,
    empty_state,
    info_banner,
    mode_selector,
    render_error_box,
)


def _build_case_data(record, mode: str) -> dict:
    """Assembles the case_data payload for llm_assistant.build_prompt."""
    from graph_model import InterferenceGraph

    topology = record.topology
    bd_result = record.solver_results.get("BD-CeNN", {}).get(mode)
    if bd_result is None:
        return None

    baselines = {}
    for name in ["Random", "Greedy", "DSATUR"]:
        bres = record.solver_results.get(name, {}).get(mode)
        if bres:
            baselines[name] = {
                "cost": float(bres.cost),
                "conflicts_cci": int(bres.n_conflicts_cci),
                "conflicts_aci": int(bres.n_conflicts_aci),
                "conflicts_total": int(bres.n_conflicts_total),
                "time": float(bres.wall_time_seconds),
            }

    graph = InterferenceGraph(topology)
    if bd_result.initial_assignment is not None:
        cost_init = graph.compute_cost(bd_result.initial_assignment, mode)
    else:
        cost_init = 0.0
 
    conflict_edges = graph.get_conflict_edges_cci(bd_result.assignment)
    if mode == "cci_aci":
        conflict_edges += graph.get_conflict_edges_aci(bd_result.assignment)
    conflicting_cells = sorted(set(c for edge in conflict_edges for c in edge))

    allocations = {}
    for name, modes_dict in record.solver_results.items():
        if mode in modes_dict:
            allocations[name] = [int(c) for c in modes_dict[mode].assignment]

    cell_positions = {
        int(i): [float(topology.positions[i, 0]), float(topology.positions[i, 1])]
        for i in range(topology.N)
    }

    edges_all = []
    for i in range(topology.N):
        for j in range(i + 1, topology.N):
            if topology.W[i, j] > 0:
                edges_all.append((int(i), int(j), int(topology.W[i, j])))
    edges_all.sort(key=lambda e: -e[2])
    total_edges = len(edges_all)
    topology_edges = edges_all[:80]

    N = topology.N
    cell_degree = np.zeros(N, dtype=int)
    cell_strength = np.zeros(N, dtype=int)
    for (i, j, w) in edges_all:
        cell_degree[i] += 1
        cell_degree[j] += 1
        cell_strength[i] += w
        cell_strength[j] += w
    top_idx = np.argsort(-cell_strength)[:10]
    cell_summary = [
        {"cell": int(idx), "degree": int(cell_degree[idx]), "strength": int(cell_strength[idx])}
        for idx in top_idx
    ]

    topology_meta = {
        "seed": int(topology.seed),
        "threshold": float(topology.threshold),
        "N": int(topology.N),
        "K": int(topology.K),
    }

    model_label = "CCI-only" if mode == "cci" else "CCI+ACI"

    # Hyperparamètres réellement utilisés par le run (sliders du dashboard)
    bd_meta = bd_result.metadata or {}
    run_metadata = config.build_run_metadata(
        scenario=topology.scenario_name or "CUSTOM",
        topology_seed=topology.seed,
        interference_mode=mode,
        num_restarts=bd_meta.get("num_restarts", config.NUM_RESTARTS),
        max_sweeps=bd_meta.get("max_sweeps", config.MAX_SWEEPS_BD),
    )

    return {
        "case_id": f"DASHBOARD_{record.experiment_id}",
        "scenario": topology.scenario_name or "CUSTOM",
        "N": topology.N,
        "K": topology.K,
        "seed": topology.seed,
        "context": f"Analyse interactive depuis le dashboard [{model_label}]",
        "model_label": model_label,
        "metrics": {
            "cost_initial": float(cost_init),
            "cost_final": float(bd_result.cost),
            "conflicts": int(bd_result.n_conflicts_total),  # Total conflicts (Chantier A)
            "conflicts_cci": int(bd_result.n_conflicts_cci),
            "conflicts_aci": int(bd_result.n_conflicts_aci),
            "time_seconds": float(bd_result.wall_time_seconds),
            "sweeps": int(bd_result.n_sweeps),  # sweeps mapped for LLM key
            "used_channels": int(bd_result.used_channels),
            # Budget réellement utilisé : cité dans le prompt et admis par la whitelist
            "num_restarts": int(bd_meta.get("num_restarts", config.NUM_RESTARTS)),
        },
        "baselines": baselines,
        "conflicting_cells": conflicting_cells,
        "allocations": allocations,
        "cell_positions": cell_positions,
        "topology_edges": topology_edges,
        "total_edges": total_edges,
        "cell_summary": cell_summary,
        "topology_meta": topology_meta,
        # Hors prompt : en-tête des PDF et panneau de traçabilité
        "algorithm_seed": run_metadata["algorithm_seed"],
        "run_metadata": run_metadata,
    }


def _generate_llm_report(mode: str):
    record = sm.get("experiment_record")
    if record is None:
        toast.error("Aucun résultat disponible.")
        return

    case_data = _build_case_data(record, mode)
    if case_data is None:
        toast.error(f"Aucun résultat BD-CeNN pour le mode {MODE_LABELS[mode]}.")
        return

    sm.set_value(f"llm_case_data_{mode}", case_data)

    try:
        from llm_assistant import build_prompt, ask_llm_detailed, detect_truncation
        prompt = build_prompt(case_data)

        with st.spinner(f"Rédaction du rapport en régime {MODE_LABELS[mode]}"):
            call = ask_llm_detailed(prompt)

        # Même typologie d'échec que la campagne E10 (QUOTA_DAILY, UNAVAILABLE...)
        sm.set_value(f"llm_error_code_{mode}", call["error_code"])
        response = (f"[ERREUR LLM] {call['error_code']} : {call['error_message']}"
                    if call["error_code"] else call["text"])
        sm.set_value(f"llm_response_{mode}", response)

        # Échec d'appel : aucun audit sur un message d'erreur
        if call["error_code"]:
            for stale_key in ("audit_report", "audit_struct", "numeric_status",
                              "audit_semantic", "llm_truncation"):
                sm.set_value(f"{stale_key}_{mode}", None)
            toast.error(f"Le LLM n'a pas produit de rapport ({call['error_code']}).")
            return

        # Rapport interrompu : affiché, jamais certifié
        truncation = detect_truncation(response, call["finish_reason"])
        sm.set_value(f"llm_truncation_{mode}", truncation)

        from llm_assistant import (verify_structured_claims, semantic_audit,
                                   get_llm_inference_params)
        from verifier import combine_numeric_status

        # Paramètres et modèle ayant effectivement produit ce rapport
        sm.set_value(f"llm_params_{mode}", get_llm_inference_params())

        verifier = sm.get("verifier")
        audit = verifier.audit(response, case_data)
        sm.set_value(f"audit_report_{mode}", audit)

        # Audit numérique bloquant : whitelist ET quadruplets
        # (scénario, méthode, métrique, valeur)
        audit_struct = verify_structured_claims(response, case_data)
        sm.set_value(f"audit_struct_{mode}", audit_struct)
        numeric_status = ("TRUNCATED" if truncation["truncated"]
                          else combine_numeric_status(audit, audit_struct))
        sm.set_value(f"numeric_status_{mode}", numeric_status)

        # Audit sémantique séparé, sans effet sur la certification numérique
        sm.set_value(f"audit_semantic_{mode}",
                     semantic_audit(response, case_data, truncated=truncation["truncated"]))

        if numeric_status == "TRUNCATED":
            toast.warning("Rapport tronqué, affiché sans contrôle numérique")
        elif numeric_status == "CERTIFIED":
            toast.success(f"Rapport conforme aux contrôles numériques ({MODE_LABELS[mode]})")
        elif numeric_status == "FAILED":
            toast.warning(
                f"Rapport non conforme : {audit.invented_count} valeur(s) absente(s) des données, "
                f"{len(audit_struct['invalid_claims'])} mal attribuée(s)"
            )
        else:
            toast.info("Rapport généré, sans valeur numérique à contrôler")

    except Exception as e:
        import traceback
        render_error_box(type(e).__name__, str(e), traceback.format_exc())


def _render_audit_badge(audit_report, numeric_status=None, n_invalid_quadruplets=0,
                        truncation=None):
    """Verdict de l'audit numérique. Il atteste une conformité, jamais une vérité."""
    if audit_report is None:
        info_banner("Aucun audit réalisé.", kind="info")
        return

    # Statut combiné (liste de valeurs autorisées et quadruplets) prioritaire
    status = numeric_status or audit_report.status
    rate = format_percent(audit_report.accuracy_rate)
    if status == "TRUNCATED":
        reasons = " ; ".join((truncation or {}).get("reasons", [])) or "réponse incomplète"
        st.error(f"**Rapport tronqué, non contrôlé**  \nMotif : {reasons}.")
    elif status == "CERTIFIED":
        st.success(f"**Conforme aux contrôles numériques**  \n"
                   f"Les {audit_report.total_numbers} valeurs citées correspondent aux données "
                   f"du cas. Taux de conformité : {rate}.")
    elif status == "WARNING":
        st.warning("**Contrôle impossible**  \nLe rapport ne cite aucune valeur numérique.")
    else:
        st.error(f"**Non conforme aux contrôles numériques**  \n"
                 f"{audit_report.invented_count} valeur(s) absente(s) des données et "
                 f"{n_invalid_quadruplets} valeur(s) mal attribuée(s). "
                 f"Taux de conformité : {rate}.")


def _render_verification_table(audit_report):
    if audit_report is None or not audit_report.verifications:
        return

    import pandas as pd
    rows = []
    for v in audit_report.verifications:
        rows.append({
            "Extrait": v.extracted_raw,
            "Valeur": round(v.extracted_value, 4),
            "Statut": "Conforme" if v.matched else "Rejetée",
            "Référence": round(v.matched_reference, 4) if v.matched else None,
        })
    df = pd.DataFrame(rows)

    def _style_row(row):
        color = "#dcfce7" if row["Statut"] == "Conforme" else "#fee2e2"
        return [f"background-color: {color}"] * len(row)

    st.dataframe(df.style.apply(_style_row, axis=1),
                 use_container_width=True, height=300)


def _render_semantic_badge(semantic):
    """Statut sémantique, affiché séparément du statut numérique."""
    if semantic is None:
        info_banner("Aucun audit sémantique réalisé.", kind="info")
        return
    kind = {"SEMANTIQUE_OK": "success", "SEMANTIQUE_RESERVES": "warning"}.get(
        semantic["status"], "error")
    verdict = {"SEMANTIQUE_OK": "Conforme aux contrôles sémantiques",
               "SEMANTIQUE_RESERVES": "Conforme avec réserves"}.get(
        semantic["status"], "Contrôles sémantiques non satisfaits")
    getattr(st, kind)(
        f"**{verdict}**  \n"
        f"Taux de conformité aux contrôles {semantic['version']} : {format_number(semantic['score'], 1)} %."
    )
    for check in semantic["checks"]:
        if not check.get("evaluable", True):
            st.caption(f"{check['code']} : {check['label']} (non évaluable, rapport tronqué)")
        elif not check["passed"]:
            st.caption(f"{check['code']} : {check['label']} ({check['detail']})")


def _render_llm_params(params, case_data):
    """Modèle exact, paramètres d'inférence et métadonnées de la simulation auditée."""
    if params is None:
        from llm_assistant import get_llm_inference_params
        params = get_llm_inference_params()
    st.markdown(
        f"**Modèle** : {with_icon(params['model'], params['model'])}  \n"
        f"**temperature** = {params['temperature']}, **top_p** = {params['top_p']}, "
        f"**top_k** = {params['top_k']}, **seed** = {params['seed']}  \n"
        f"**max_output_tokens** = {params['max_output_tokens']}  \n"
        f"**Directive** : {params['directive_version']}  \n"
        f"**Audit sémantique** : {params['semantic_audit_version']}"
    )
    meta = (case_data or {}).get("run_metadata")
    if meta:
        st.caption(
            f"Scénario {meta['scenario']}, régime {meta['interference_mode']}, graine de topologie "
            f"{meta['topology_seed']}, graine algorithmique {meta['algorithm_seed']}, "
            f"R = {meta['num_restarts']}, P = {meta['patience_sweeps']}, "
            f"S = {meta['max_sweeps']}, code v{meta['code_version']}"
        )


def _render_audit_details(mode, audit_report):
    """Détail des contrôles, replié par défaut."""
    audit_struct = sm.get(f"audit_struct_{mode}")
    with st.expander("Modèle et paramètres"):
        _render_llm_params(sm.get(f"llm_params_{mode}"), sm.get(f"llm_case_data_{mode}"))
    if audit_report:
        with st.expander(f"Valeurs contrôlées ({audit_report.total_numbers})"):
            st.caption(f"{audit_report.valid_count} conformes, {audit_report.invented_count} "
                       f"rejetées. Tolérance : {format_percent(audit_report.tolerance * 100)}.")
            _render_verification_table(audit_report)
    if audit_struct and audit_struct.get("total_claims", 0) > 0:
        invalid = audit_struct["invalid_claims"]
        with st.expander(f"Attribution des valeurs ({audit_struct['total_claims']})"):
            st.caption(f"{len(audit_struct['valid_claims'])} bien attribuées, "
                       f"{len(invalid)} mal attribuées (méthode, grandeur, valeur).")
            for claim in invalid:
                st.warning(f"{claim['method']}, {claim['metric']} = {claim['value']}")


def render():
    """Point d'entrée de la page."""
    record = sm.get("experiment_record")
    if record is None:
        empty_state("Aucun résultat à commenter",
                    "Lancez une simulation, puis revenez ici pour demander le rapport.")
        return

    available_modes = list(record.solver_results.get("BD-CeNN", {}).keys())
    if not available_modes:
        info_banner("Le BD-CeNN n'a produit aucun résultat.", kind="warning")
        return

    from llm_assistant import (is_llm_available, get_initialization_error, is_model_locked)
    available = is_llm_available()

    cols = st.columns([1.2, 1.2, 3], vertical_alignment="bottom")
    with cols[0]:
        mode = mode_selector(session_key="llm_view_mode", available_modes=available_modes)
    with cols[1]:
        clicked = st.button("Générer le rapport", type="primary", width="stretch",
                            key="btn_gen_llm",
                            disabled=(not available or is_model_locked()))
    with cols[2]:
        if available:
            st.caption(active_model_label(),
                       help="Le modèle rédige le rapport à partir des résultats de la simulation. Chaque "
                            "valeur citée est ensuite contrôlée.")
        elif get_initialization_error():
            st.caption("Le modèle LLM n'est pas disponible. Le détail figure dans la barre latérale.")
        else:
            st.caption("Connexion au modèle LLM en cours.")
    if clicked:
        _generate_llm_report(mode)
        st.rerun()

    response = sm.get(f"llm_response_{mode}")
    if response is None:
        empty_state(f"Aucun rapport en régime {MODE_LABELS[mode]}",
                    "Cliquez sur « Générer le rapport ».")
        return
    if response.startswith(("[ERREUR LLM]", "[LLM_ERROR]")):
        st.error("Le rapport n'a pas pu être généré. "
                 + response.replace("[ERREUR LLM]", "").replace("[LLM_ERROR]", "").strip())
        return

    audit_report = sm.get(f"audit_report_{mode}")
    struct_report = sm.get(f"audit_struct_{mode}")
    col_left, col_right = st.columns([1.6, 1], gap="large")
    with col_left, group(f"Rapport en régime {MODE_LABELS[mode]}", "report"):
        if sm.get(f"numeric_status_{mode}") == "FAILED":
            st.error("Ce rapport contient des valeurs non conformes. N'en reprenez aucun chiffre.")
        st.markdown(response)
    with col_right:
        with group("Contrôles numériques", "numeric"):
            _render_audit_badge(
                audit_report,
                numeric_status=sm.get(f"numeric_status_{mode}"),
                n_invalid_quadruplets=len(struct_report["invalid_claims"]) if struct_report else 0,
                truncation=sm.get(f"llm_truncation_{mode}"),
            )
        st.space("xsmall")
        with group("Contrôles sémantiques", "semantic"):
            _render_semantic_badge(sm.get(f"audit_semantic_{mode}"))
        _render_audit_details(mode, audit_report)
