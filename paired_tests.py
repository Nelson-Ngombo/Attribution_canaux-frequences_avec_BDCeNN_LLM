"""
Tests statistiques appariés BD-CeNN contre chaque baseline (recommandation P0).

Les expériences E2, E3, E4 et E6 évaluent les quatre méthodes sur les mêmes
30 topologies, avec la même graine algorithmique a(s) : chaque topologie forme
une paire. Pour chaque configuration, chaque baseline et chaque métrique, le
script calcule sur les 30 paires :

    d_s = valeur(baseline, s) - valeur(BD-CeNN, s)

d_s > 0 signifie que le BD-CeNN obtient une valeur plus faible (meilleure pour le
coût J comme pour le temps). Sorties par paire de configurations :
    différence moyenne et IC à 95 % (loi de Student), médiane des différences,
    victoires / égalités / défaites du BD-CeNN,
    test de Wilcoxon des rangs signés (bilatéral, paires nulles exclues),
    p-valeurs corrigées par Holm-Bonferroni par famille (expérience, régime, métrique),
    tailles d'effet : corrélation rang-bisériale r_rb et d_z de Cohen.

Le script lit les CSV bruts existants ; il ne relance aucune expérience.

Sorties :
    results/csv/STATS/<cochannel|adjacent>/paired_tests.csv
    results/validation/STATS/<cochannel|adjacent>/table_paired_<E>_<mode>.pdf
    results/figures/STATS/<cochannel|adjacent>/paired_<E>_<mode>.(png|pdf)
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

import config

REFERENCE_METHOD = "BD-CeNN"
BASELINES = ("Random", "Greedy", "DSATUR")
ALPHA = 0.05
CONFIDENCE = 0.95
# Configurations propres à chaque expérience : colonnes qui définissent une cellule
EXPERIMENTS = {
    "E2": ("N", "K", "density_label"),
    "E3": ("K",),
    "E4": ("density_label",),
    "E6": ("N",),
}
METRICS = {"cost": "coût J", "time": "temps"}
DENSITY_ORDER = {"Low": 0, "Medium": 1, "High": 2}
BASELINE_COLORS = {"Random": "royalblue", "Greedy": "forestgreen", "DSATUR": "darkorange"}
STATS_CSV_DIR = config.CSV_DIR / "STATS"
STATS_TABLE_DIR = config.VALIDATION_DIR / "STATS"
STATS_FIG_DIR = config.FIGURES_DIR / "STATS"


def rank_biserial(differences: np.ndarray) -> float:
    """r_rb = (R+ - R-) / (R+ + R-) sur les paires non nulles ; rangs moyens si ex aequo."""
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return np.nan
    ranks = stats.rankdata(np.abs(nonzero))
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def paired_statistics(differences: np.ndarray) -> dict:
    n = differences.size
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1)) if n > 1 else np.nan
    if n > 1 and sd > 0:
        half_width = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * sd / np.sqrt(n)
        ci_low, ci_high = mean - half_width, mean + half_width
    else:
        # Différences constantes : intervalle réduit à la moyenne
        ci_low = ci_high = mean
    n_nonzero = int(np.count_nonzero(differences))
    if n_nonzero == 0:
        statistic = p_value = np.nan
    else:
        result = stats.wilcoxon(differences, zero_method="wilcox",
                                alternative="two-sided")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    return {
        "n_pairs": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "median_diff": float(np.median(differences)),
        "n_bd_better": int(np.sum(differences > 0)),
        "n_ties": n - n_nonzero,
        "n_bd_worse": int(np.sum(differences < 0)),
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
        "rank_biserial": rank_biserial(differences),
        "cohen_dz": mean / sd if n > 1 and sd > 0 else np.nan,
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Correction de Holm-Bonferroni ; les p-valeurs indéfinies restent NaN."""
    valid = p_values.dropna().sort_values()
    m = len(valid)
    adjusted, running_max = {}, 0.0
    for rank, (index, p) in enumerate(valid.items()):
        running_max = max(running_max, min(1.0, (m - rank) * p))
        adjusted[index] = running_max
    return pd.Series(adjusted).reindex(p_values.index)


def verdict(row) -> str:
    if row["n_ties"] == row["n_pairs"]:
        return "identiques"
    if pd.isna(row["p_holm"]) or row["p_holm"] >= ALPHA:
        return "non significatif"
    return "BD-CeNN meilleur" if row["rank_biserial"] > 0 else "baseline meilleure"


def config_label(row, keys) -> str:
    parts = []
    for key in keys:
        value = row[key]
        parts.append(f"{key} = {int(value)}" if key in ("N", "K") else str(value))
    return ", ".join(parts)


def analyse(experiment: str, mode: str) -> pd.DataFrame:
    path = config.CSV_DIR / experiment / mode / "raw_metrics.csv"
    if not path.exists():
        print(f"[INFO] {experiment}/{mode} : {path.name} absent, expérience ignorée.")
        return pd.DataFrame()
    raw = pd.read_csv(path)
    keys = list(EXPERIMENTS[experiment])
    rows = []
    for metric in METRICS:
        if metric not in raw.columns:
            continue
        table = raw.pivot_table(index=keys + ["seed"], columns="method",
                                values=metric, aggfunc="first")
        for config_values, block in table.groupby(level=keys):
            config_values = config_values if isinstance(config_values, tuple) else (config_values,)
            for baseline in BASELINES:
                if baseline not in block.columns or REFERENCE_METHOD not in block.columns:
                    continue
                pairs = block[[baseline, REFERENCE_METHOD]].dropna()
                n_dropped = len(block) - len(pairs)
                differences = (pairs[baseline] - pairs[REFERENCE_METHOD]).to_numpy(dtype=float)
                if differences.size < 2:
                    continue
                rows.append({
                    "experiment": experiment,
                    "interference_mode": config.INTERFERENCE_MODE_LABELS[mode],
                    "metric": metric,
                    **dict(zip(keys, config_values)),
                    "baseline": baseline,
                    "n_incomplete_pairs": n_dropped,
                    **paired_statistics(differences),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Une famille de tests par (expérience, régime, métrique)
    df["p_holm"] = df.groupby("metric", group_keys=False)["p_value"].apply(holm)
    df["verdict"] = df.apply(verdict, axis=1)
    df["config"] = df.apply(lambda r: config_label(r, keys), axis=1)
    df["code_version"] = (raw["code_version"].iloc[0]
                          if "code_version" in raw.columns else "inconnue")
    sort_keys = [k if k != "density_label" else "_density_rank" for k in keys]
    if "density_label" in keys:
        df["_density_rank"] = df["density_label"].map(DENSITY_ORDER)
    df["_baseline_rank"] = df["baseline"].map({b: i for i, b in enumerate(BASELINES)})
    df = (df.sort_values(["metric"] + sort_keys + ["_baseline_rank"])
            .drop(columns=[c for c in ("_density_rank", "_baseline_rank") if c in df.columns])
            .reset_index(drop=True))
    return df


def _fr(value, digits):
    if pd.isna(value):
        return "-"
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _p_text(p):
    if pd.isna(p):
        return "-"
    return "&lt; 0,001" if p < 0.001 else _fr(p, 3)


def build_table(df: pd.DataFrame, experiment: str, mode: str) -> bool:
    """Table de la métrique coût, au format des tables standalone de validation."""
    try:
        import validate_results as vr
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle
    except ImportError:
        return False
    sub = df[df["metric"] == "cost"]
    if sub.empty or not vr.REPORTLAB_AVAILABLE:
        return False
    st = vr._e1_styles()
    hdr = st["header"]
    # Polices PDF standard sans grec : la différence est notée d
    header = [Paragraph("Configuration", st["header_left"]), Paragraph("Baseline", hdr),
              Paragraph("d moyen [IC 95 %]", hdr), Paragraph("d méd.", hdr),
              Paragraph("V / E / D", hdr), Paragraph("p Holm", hdr),
              Paragraph("r<sub>rb</sub>", hdr)]
    data, previous = [header], None
    for _, r in sub.iterrows():
        label = r["config"] if r["config"] != previous else ""
        previous = r["config"]
        data.append([
            Paragraph(label, st["cell_left"]),
            Paragraph(r["baseline"], st["cell"]),
            Paragraph(f"{_fr(r['mean_diff'], 2)} [{_fr(r['ci_low'], 2)} ; "
                      f"{_fr(r['ci_high'], 2)}]", st["cell"]),
            Paragraph(_fr(r["median_diff"], 2), st["cell"]),
            Paragraph(f"{r['n_bd_better']} / {r['n_ties']} / {r['n_bd_worse']}", st["cell"]),
            Paragraph(_p_text(r["p_holm"]), st["cell"]),
            Paragraph(_fr(r["rank_biserial"], 2), st["cell"]),
        ])
    widths = [w * vr._E1_SCALE * cm for w in (2.4, 1.8, 3.6, 1.4, 1.9, 1.5, 1.2)]
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle(vr._e1_booktabs_commands(n_header_rows=1)))
    n_pairs = int(sub["n_pairs"].max())
    caption = (f"Tests appariés BD-CeNN contre chaque baseline, coût J, {experiment}, "
               f"régime {vr._e1_regime_label(mode)} ({n_pairs} topologies par configuration).")
    note = (
        "<i>Note.</i> d = J(baseline) − J(BD-CeNN) sur chaque topologie : d &gt; 0 indique "
        "un coût plus faible pour le BD-CeNN. IC 95 % de la différence moyenne (loi de "
        "Student). V / E / D = topologies où le BD-CeNN est meilleur, à égalité, moins bon. "
        "p Holm = test de Wilcoxon des rangs signés, bilatéral, paires nulles exclues, "
        f"corrigé par Holm-Bonferroni sur les {len(sub)} comparaisons de la table. "
        "r<sub>rb</sub> = corrélation rang-bisériale, de −1 à 1 (1 : le BD-CeNN gagne sur "
        "toutes les paires non nulles). Traçabilité : code v"
        f"{sub['code_version'].iloc[0]}, graines appariées a(s) = "
        f"{config.ALGORITHM_SEED_OFFSET} + s, mode {config.INTERFERENCE_MODE_LABELS[mode]}."
    )
    out_dir = STATS_TABLE_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"table_paired_{experiment.lower()}_{mode}.pdf"
    vr._e1_build_document(vr._e1_framed_story(caption, tbl, note, sum(widths), st), out_path)
    print(f"[SUCCESS] Table {out_path.name} saved.")
    return True


def build_figure(df: pd.DataFrame, experiment: str, mode: str) -> None:
    """
    Différence moyenne et IC 95 % par configuration, un panneau par baseline :
    échelles séparées, l'écart à Random masquant sinon les deux autres.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    sub = df[df["metric"] == "cost"]
    if sub.empty:
        return
    configs = list(dict.fromkeys(sub["config"]))
    height = max(3.2, 0.38 * len(configs) + 1.6)
    fig = Figure(figsize=(11, height))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(BASELINES), sharey=True)
    positions = np.arange(len(configs))
    for ax, letter, baseline in zip(axes, "abc", BASELINES):
        rows = sub[sub["baseline"] == baseline].set_index("config").reindex(configs)
        ax.errorbar(rows["mean_diff"], positions,
                    xerr=[rows["mean_diff"] - rows["ci_low"],
                          rows["ci_high"] - rows["mean_diff"]],
                    fmt="o", color=BASELINE_COLORS[baseline], capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"({letter}) {baseline}", fontsize=11)
        ax.set_xlabel("d moyen, IC 95 %", fontsize=9)
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(configs, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"Tests appariés {experiment} - {config.INTERFERENCE_MODE_LABELS[mode]}"
                 "  (d > 0 : BD-CeNN meilleur)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_dir = STATS_FIG_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(str(out_dir / f"paired_{experiment.lower()}_{mode}.{extension}"), dpi=300)
    print(f"[SUCCESS] Figure paired_{experiment.lower()}_{mode}.pdf saved.")


def main():
    for mode in ("cochannel", "adjacent"):
        frames = [analyse(experiment, mode) for experiment in EXPERIMENTS]
        frames = [f for f in frames if not f.empty]
        if not frames:
            continue
        out_dir = STATS_CSV_DIR / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(out_dir / "paired_tests.csv", index=False, float_format="%.6g")
        with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
            json.dump(config.build_run_metadata(
                interference_mode=mode, experiment_id="STATS",
                test="Wilcoxon signed-rank, bilateral, zero_method=wilcox",
                correction="Holm-Bonferroni par (experience, regime, metrique)",
                confidence_interval="Student, 95 %", alpha=ALPHA), f,
                indent=2, ensure_ascii=False)
        print(f"[SUCCESS] CSV STATS/{mode}/paired_tests.csv saved ({len(result)} tests).")
        for frame in frames:
            experiment = frame["experiment"].iloc[0]
            build_table(frame, experiment, mode)
            build_figure(frame, experiment, mode)
            cost = frame[frame["metric"] == "cost"]
            print(f"[INFO] {experiment}/{mode} coût : "
                  + ", ".join(f"{k} = {v}" for k, v in cost["verdict"].value_counts().items()))
    # Synthèse des verdicts : CSV bruts recalculés avant écriture
    import synthesis_tables
    synthesis_tables.generate(["STATS"])


if __name__ == "__main__":
    main()
