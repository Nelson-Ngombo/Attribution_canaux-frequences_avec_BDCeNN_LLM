"""
Tab: Export experiment results.

Provides download options for:
    - CSV metrics (combined, CCI-only, CCI+ACI)
    - JSON full record
    - LLM audit PDF reports (one per interference mode, format identical to E10)
    - LLM raw text reports
    - Audit JSON
    - Complete ZIP bundle

Strict separation of CCI and CCI+ACI outputs.
"""

import json
import io
import zipfile
import numpy as np
import streamlit as st

from dashboard import session_manager as sm
from dashboard import toast
from dashboard.chart_factory import (
    build_metrics_dataframe,
    create_convergence_plot,
    create_comparison_bar_chart,
    create_delta_aci_chart,
    MODE_LABELS,
)
from dashboard.components import (
    group,
    empty_state,
)
from dashboard.pdf_export import generate_llm_pdf
from export_manager import (
    record_to_traceable_dict,
    annotate_with_metadata,
    export_record_json,
    export_metrics_csv,
    export_metrics_split_csv,
    export_convergence_csv,
    export_figure_html,
    build_zip_bundle,
    get_output_dirs,
)


def _Figures_for_bundle(record):
    figures = []
    try:
        figures.append(("cost_comparison", create_comparison_bar_chart(record, metric="cost")))
        figures.append(("conflicts_cci_comparison", create_comparison_bar_chart(record, metric="conflicts_cci")))
        figures.append(("conflicts_aci_comparison", create_comparison_bar_chart(record, metric="conflicts_aci")))
        figures.append(("conflicts_total_comparison", create_comparison_bar_chart(record, metric="conflicts_total")))
        figures.append(("runtime_comparison", create_comparison_bar_chart(record, metric="wall_time_seconds")))

        delta_fig = create_delta_aci_chart(record)
        if delta_fig is not None:
            figures.append(("delta_aci", delta_fig))

        bd_results = record.solver_results.get("BD-CeNN", {})
        for mode, result in bd_results.items():
            figures.append((f"convergence_{mode}", create_convergence_plot(result, mode)))
    except Exception as e:
        toast.warning(f"Échec de préparation de certaines figures : {e}")

    return figures


def _generate_llm_pdf_bytes(record, mode: str):
    response = sm.get(f"llm_response_{mode}")
    audit = sm.get(f"audit_report_{mode}")

    if not response or response.startswith("[ERREUR"):
        return None

    case_data = _build_case_data(record, mode)
    if case_data is None:
        return None

    try:
        from llm_assistant import build_prompt, get_llm_inference_params
        prompt = build_prompt(case_data)
        # Modèle ayant effectivement produit le rapport, figé lors de la génération
        params = sm.get(f"llm_params_{mode}") or get_llm_inference_params()
        model_name = params["model"]
    except Exception:
        prompt = "(prompt indisponible)"
        model_name = None

    try:
        pdf_bytes = generate_llm_pdf(
            case_data=case_data,
            prompt=prompt,
            response=response,
            verification=_audit_to_verification_dict(audit),
            model_name=model_name,
            structured=sm.get(f"audit_struct_{mode}"),
            semantic=sm.get(f"audit_semantic_{mode}"),
            truncation=sm.get(f"llm_truncation_{mode}"),
        )
        return pdf_bytes
    except Exception as e:
        toast.error(f"Échec de la préparation du PDF ({MODE_LABELS[mode]}) : {e}")
        return None


def _audit_to_verification_dict(audit) -> dict:
    if audit is None:
        return {
            "all_numbers": [],
            "allowed_numbers": set(),
            "valid_numbers": [],
            "invented_numbers": [],
            "has_hallucination": False,
            "accuracy_rate": 100.0,
        }

    valid = [(v.extracted_value, v.extracted_raw) for v in audit.verifications if v.matched]
    invented = [(v.extracted_value, v.extracted_raw) for v in audit.verifications if not v.matched]
    all_numbers = [(v.extracted_value, v.extracted_raw) for v in audit.verifications]

    return {
        "all_numbers": all_numbers,
        "allowed_numbers": set(),
        "valid_numbers": valid,
        "invented_numbers": invented,
        "has_hallucination": audit.invented_count > 0,
        "accuracy_rate": audit.accuracy_rate,
    }


def _build_case_data(record, mode: str) -> dict:
    # Source unique : dossier identique à celui transmis au LLM, traçabilité incluse
    from dashboard.tab_llm_report import _build_case_data as build_llm_case_data
    return build_llm_case_data(record, mode)


def save_to_disk(record):
    """Enregistre la simulation dans results/dashboard_runs/ et liste les fichiers écrits."""
    try:
        saved_paths = []

        json_path = export_record_json(record)
        saved_paths.append(str(json_path))

        csv_paths = export_metrics_split_csv(record)
        for p in csv_paths.values():
            saved_paths.append(str(p))

        conv_path = export_convergence_csv(record)
        if conv_path:
            saved_paths.append(str(conv_path))

        for mode in ["cci", "cci_aci"]:
            response = sm.get(f"llm_response_{mode}")
            if response:
                dirs = get_output_dirs(mode)
                llm_path = dirs["reports"] / f"llm_report_{record.experiment_id}.txt"
                llm_path.write_text(response, encoding="utf-8")
                saved_paths.append(str(llm_path))

            audit = sm.get(f"audit_report_{mode}")
            if audit:
                dirs = get_output_dirs(mode)
                audit_path = dirs["reports"] / f"audit_{record.experiment_id}.json"
                audit_path.write_text(
                    json.dumps(audit.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                saved_paths.append(str(audit_path))

            pdf_bytes = _generate_llm_pdf_bytes(record, mode)
            if pdf_bytes is not None:
                dirs = get_output_dirs(mode)
                pdf_path = dirs["reports"] / f"rapport_audit_llm_{record.experiment_id}_{mode}.pdf"
                pdf_path.write_bytes(pdf_bytes)
                saved_paths.append(str(pdf_path))

        figures = _Figures_for_bundle(record)
        for fname, fig in figures:
            mode_key = "cci_aci" if "cci_aci" in fname else "cci"
            dirs = get_output_dirs(mode_key)
            fig_path = dirs["figures"] / f"{fname}_{record.experiment_id}.html"
            export_figure_html(fig, fig_path)
            saved_paths.append(str(fig_path))

        toast.success(f"Simulation enregistrée, {len(saved_paths)} fichiers écrits")

        with st.expander("Fichiers écrits"):
            for p in saved_paths:
                st.code(p)

    except Exception as e:
        import traceback
        toast.error(f"Échec d'écriture sur le disque : {e}")
        with st.expander("Détails techniques"):
            st.code(traceback.format_exc())


def render():
    """Point d'entrée de la page."""
    record = sm.get("experiment_record")
    if record is None:
        empty_state("Aucun résultat à exporter", "Lancez d'abord une simulation.")
        return

    try:
        df = annotate_with_metadata(build_metrics_dataframe(record), record)
    except Exception as e:
        st.error(f"Le tableau des résultats n'a pas pu être préparé. {type(e).__name__} : {e}")
        return

    # 2. Téléchargements individuels
    with group("Résultats de la simulation", "results"):

        dl_col1, dl_col2, dl_col3 = st.columns(3)

        with dl_col1:
            try:
                json_bytes = json.dumps(record_to_traceable_dict(record), indent=2,
                                        ensure_ascii=False).encode("utf-8")
                st.download_button(
                    label="Simulation complète (JSON)",
                    data=json_bytes,
                    file_name=f"experiment_{record.experiment_id}.json",
                    mime="application/json",
                    use_container_width=True,
                    key="dl_json_full",
                )
            except Exception as e:
                st.button("Simulation complète (JSON)", disabled=True, use_container_width=True)

        with dl_col2:
            try:
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Métriques, deux régimes (CSV)",
                    data=csv_bytes,
                    file_name=f"metrics_{record.experiment_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_csv_combined",
                )
            except Exception:
                st.button("Métriques, deux régimes (CSV)", disabled=True, use_container_width=True)

        with dl_col3:
            cci_df = df[df["Mode"] == "CCI-only"]
            if not cci_df.empty:
                st.download_button(
                    label="Métriques CCI-only (CSV)",
                    data=cci_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"metrics_{record.experiment_id}_cci.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_csv_cci",
                )
            else:
                st.button("Métriques CCI-only (CSV)", disabled=True, use_container_width=True)

        dl_col4, dl_col5, dl_col6 = st.columns(3)

        with dl_col4:
            aci_df = df[df["Mode"] == "CCI+ACI"]
            if not aci_df.empty:
                st.download_button(
                    label="Métriques CCI+ACI (CSV)",
                    data=aci_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"metrics_{record.experiment_id}_cci_aci.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_csv_aci",
                )
            else:
                st.button("Métriques CCI+ACI (CSV)", disabled=True, use_container_width=True)

        with dl_col5:
            llm_cci = sm.get("llm_response_cci")
            llm_aci = sm.get("llm_response_cci_aci")
            combined_llm = ""
            if llm_cci:
                combined_llm += f"=== CCI-only ===\n\n{llm_cci}\n\n"
            if llm_aci:
                combined_llm += f"=== CCI+ACI ===\n\n{llm_aci}\n\n"
            if combined_llm:
                st.download_button(
                    label="Rapport LLM (TXT)",
                    data=combined_llm.encode("utf-8"),
                    file_name=f"llm_report_{record.experiment_id}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="dl_llm_txt",
                )
            else:
                st.button("Rapport LLM (TXT)", disabled=True, use_container_width=True)

        with dl_col6:
            audit_cci = sm.get("audit_report_cci")
            audit_aci = sm.get("audit_report_cci_aci")
            combined_audit = {}
            if audit_cci:
                combined_audit["cci"] = audit_cci.to_dict()
            if audit_aci:
                combined_audit["cci_aci"] = audit_aci.to_dict()
            if combined_audit:
                audit_bytes = json.dumps(combined_audit, indent=2, ensure_ascii=False).encode("utf-8")
                st.download_button(
                    label="Contrôles du rapport (JSON)",
                    data=audit_bytes,
                    file_name=f"audit_{record.experiment_id}.json",
                    mime="application/json",
                    use_container_width=True,
                    key="dl_audit_json",
                )
            else:
                st.button("Contrôles du rapport (JSON)", disabled=True, use_container_width=True)

    # 3. Rapports PDF LLM d'Audit (Style E10, Chantier B+C)
    st.space("xsmall")
    with group("Rapport d'audit en PDF", "pdf"):
        st.caption("Même format que l'expérience E10 : données du cas, prompt, réponse du modèle et "
                   "contrôles. Disponible une fois le rapport LLM généré.")

        dl_col7, dl_col8 = st.columns(2)

        with dl_col7:
            llm_cci = sm.get("llm_response_cci")
            if llm_cci and not llm_cci.startswith("[ERREUR"):
                if st.button("Préparer le PDF CCI-only", use_container_width=True, key="btn_gen_pdf_cci"):
                    with st.spinner("Préparation du PDF"):
                        pdf_bytes = _generate_llm_pdf_bytes(record, "cci")
                    if pdf_bytes is not None:
                        st.session_state["_pdf_cci_bytes"] = pdf_bytes
                        toast.success("PDF CCI-only prêt")
                    else:
                        toast.error("Le PDF n'a pas pu être préparé.")

                pdf_cci_bytes = st.session_state.get("_pdf_cci_bytes")
                if pdf_cci_bytes:
                    st.download_button(
                        label="Télécharger le PDF CCI-only",
                        data=pdf_cci_bytes,
                        file_name=f"rapport_audit_llm_{record.experiment_id}_cci.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        key="dl_pdf_cci",
                    )
            else:
                st.button("Préparer le PDF CCI-only", disabled=True, use_container_width=True)

        with dl_col8:
            llm_aci = sm.get("llm_response_cci_aci")
            if llm_aci and not llm_aci.startswith("[ERREUR"):
                if st.button("Préparer le PDF CCI+ACI", use_container_width=True, key="btn_gen_pdf_aci"):
                    with st.spinner("Préparation du PDF"):
                        pdf_bytes = _generate_llm_pdf_bytes(record, "cci_aci")
                    if pdf_bytes is not None:
                        st.session_state["_pdf_aci_bytes"] = pdf_bytes
                        toast.success("PDF CCI+ACI prêt")
                    else:
                        toast.error("Le PDF n'a pas pu être préparé.")

                pdf_aci_bytes = st.session_state.get("_pdf_aci_bytes")
                if pdf_aci_bytes:
                    st.download_button(
                        label="Télécharger le PDF CCI+ACI",
                        data=pdf_aci_bytes,
                        file_name=f"rapport_audit_llm_{record.experiment_id}_cci_aci.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        key="dl_pdf_aci",
                    )
            else:
                st.button("Préparer le PDF CCI+ACI", disabled=True, use_container_width=True)

    # 4. ZIP Bundle complet
    st.space("xsmall")
    with group("Archive complète", "archive"):

        include_llm = st.checkbox(
            "Inclure le rapport LLM et ses contrôles",
            value=sm.get("export_include_llm", True),
            key="chk_bundle_llm",
        )
        include_figs = st.checkbox(
            "Inclure les figures interactives (HTML)",
            value=sm.get("export_include_figures", True),
            key="chk_bundle_figs",
        )
        sm.set_value("export_include_llm", include_llm)
        sm.set_value("export_include_figures", include_figs)

        if st.button("Préparer l'archive ZIP", key="btn_prepare_zip"):
            with st.spinner("Préparation de l'archive"):
                try:
                    figures = _Figures_for_bundle(record) if include_figs else None
                    zip_bytes = build_zip_bundle(
                        record,
                        figures=figures,
                        include_llm_report=include_llm,
                    )

                    if include_llm:
                        buffer = io.BytesIO(zip_bytes)
                        with zipfile.ZipFile(buffer, "a", zipfile.ZIP_DEFLATED) as zf:
                            for mode_key in ["cci", "cci_aci"]:
                                pdf_bytes = _generate_llm_pdf_bytes(record, mode_key)
                                if pdf_bytes is not None:
                                    zf.writestr(f"rapport_audit_llm_{mode_key}.pdf", pdf_bytes)
                        buffer.seek(0)
                        zip_bytes = buffer.getvalue()

                    st.download_button(
                        label="Télécharger l'archive ZIP",
                        data=zip_bytes,
                        file_name=f"run_bundle_{record.experiment_id}.zip",
                        mime="application/zip",
                        use_container_width=True,
                        key="dl_zip_final",
                    )
                    toast.success("L'archive ZIP est prête.")
                except Exception as e:
                    import traceback
                    toast.error(f"Échec de compilation ZIP : {e}")
                    with st.expander("Détails techniques"):
                        st.code(traceback.format_exc())

    # 5. Sauvegarde disque manuelle
    st.space("xsmall")
    with group("Enregistrement sur le disque", "disk"):

        st.caption(
            "Classe les fichiers de cette simulation dans `results/dashboard_runs/`."
        )

        if st.button("Enregistrer la simulation", icon=":material/save:", key="btn_save_disk"):
            save_to_disk(record)
