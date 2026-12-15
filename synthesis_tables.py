"""
Tables de synthèse du mémoire, produites en PDF à partir des CSV bruts.

Chaque table suit la même chaîne de contrôle avant écriture :
    1. recalcul indépendant de J(x), C_CCI et C_ACI sur toutes les lignes des
       CSV bruts utilisés (validate_results.independent_recompute) ;
    2. agrégation refaite depuis raw_metrics.csv et confrontée à
       summary_metrics.csv lorsque ce fichier existe ;
    3. aucune table écrite si une anomalie subsiste, l'ancienne version du PDF
       étant alors retirée pour ne pas laisser une table périmée.

Le script lit les CSV existants ; il ne relance aucune expérience.

Sorties :
    results/validation/E1/table_e1_synthese.pdf
    results/validation/E2/table_e2_synthese.pdf
    results/validation/E6/table_e6_synthese.pdf
    results/validation/E7/table_e7_synthese.pdf
    results/validation/E8/table_e8_synthese.pdf
    results/validation/STATS/table_paired_synthese.pdf

Usage : python synthesis_tables.py [E1 E2 E6 E7 E8 STATS]
"""

import json
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

import config

MODES = ("cochannel", "adjacent")
METHODS = ("Random", "Greedy", "DSATUR", "BD-CeNN")
VERDICTS = ("BD-CeNN meilleur", "non significatif", "identiques", "baseline meilleure")
PAIRED_EXPERIMENTS = ("E2", "E3", "E4", "E6")
# Les CSV de synthèse sont arrondis à une décimale pour les coûts et compteurs
SUMMARY_TOLERANCE = 0.0501
_recompute_cache = {}
NBSP, MINUS = chr(0x00A0), chr(0x2212)


class ControlError(RuntimeError):
    """Contrôle en échec : la table concernée n'est pas produite."""


# -----------------------------------------------------------------------------
# 1. LECTURE ET CONTRÔLES
# -----------------------------------------------------------------------------

def checked_raw(experiment: str, mode: str, filename: str = "raw_metrics.csv") -> pd.DataFrame:
    """CSV brut d'une expérience, après recalcul indépendant de toutes ses lignes."""
    import validate_results as vr

    csv_dir = config.CSV_DIR / experiment / mode
    path = csv_dir / filename
    if not path.exists():
        raise ControlError(f"{experiment}/{mode} : {filename} absent")
    key = (experiment, mode)
    if key not in _recompute_cache:
        _recompute_cache[key] = vr.independent_recompute(experiment, mode, csv_dir)
    audit = _recompute_cache[key]
    if audit["anomalies"] or audit["n_rows"] == 0 or audit["n_verified"] != audit["n_rows"]:
        detail = audit["anomalies"][0] if audit["anomalies"] else "aucune ligne recalculée"
        raise ControlError(f"{experiment}/{mode} : {len(audit['anomalies'])} anomalie(s), {detail}")
    print(f"[CONTROLE] {experiment}/{mode} : {audit['n_verified']}/{audit['n_rows']} "
          "lignes recalculées sans écart.")
    return pd.read_csv(path)


def check_against_summary(experiment: str, mode: str, aggregated: pd.DataFrame,
                          keys: list, columns: dict) -> pd.DataFrame:
    """
    Confronte les agrégats refaits ici à ceux de summary_metrics.csv et renvoie
    ces derniers : synthèses et tables détaillées affichent le même arrondi.
    """
    summary = pd.read_csv(config.CSV_DIR / experiment / mode / "summary_metrics.csv")
    summary = summary.set_index(keys)
    for index, row in aggregated.iterrows():
        for own, reference in columns.items():
            recorded = float(summary.loc[index, reference])
            tolerance = max(SUMMARY_TOLERANCE, 1e-6 * abs(recorded))
            if abs(float(row[own]) - recorded) > tolerance:
                raise ControlError(
                    f"{experiment}/{mode} {index} : {own} = {row[own]:.4f} "
                    f"mais {reference} = {recorded:.4f} dans summary_metrics.csv")
    return (summary[list(columns.values())]
            .rename(columns={reference: own for own, reference in columns.items()}))


def read_metadata(experiment: str, mode: str) -> dict:
    path = config.CSV_DIR / experiment / mode / "run_metadata.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def version_note(experiment: str) -> str:
    versions = [read_metadata(experiment, mode)["code_version"] for mode in MODES]
    if versions[0] == versions[1]:
        return f"code v{versions[0]}"
    return f"code v{versions[0]} (CCI-only) et v{versions[1]} (CCI+ACI)"


# -----------------------------------------------------------------------------
# 2. MISE EN PAGE
# -----------------------------------------------------------------------------

def fr(value, digits: int = 1) -> str:
    if pd.isna(value):
        return "-"
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(str(round(float(value), 9))).quantize(quantum, rounding=ROUND_HALF_UP)
    text = f"{rounded:,}".replace(",", NBSP).replace(".", ",")
    # Arrondi d'une valeur négative minuscule : pas de « -0,0 »
    if text.startswith("-") and not text.strip("-0,"):
        text = text[1:]
    return text.replace("-", MINUS)


def build_pdf(output_path, header_rows: list, body_rows: list, widths_cm: list,
              note: str, spans: list = (), rules: list = (), separators: list = ()) -> None:
    """
    Table au format booktabs, sans titre : la légende est portée par \\caption.
    Page ajustée au contenu, police de 10 points à l'échelle 1.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
                                    Table, TableStyle)

    cell = ParagraphStyle("cell", fontName="Times-Roman", fontSize=10, leading=12,
                          alignment=TA_CENTER)
    left = ParagraphStyle("left", parent=cell, alignment=TA_LEFT)
    head = ParagraphStyle("head", parent=cell, fontName="Times-Bold")
    small = ParagraphStyle("note", fontName="Times-Italic", fontSize=8, leading=10.4,
                           alignment=TA_LEFT)

    n_header = len(header_rows)
    data = [[Paragraph(c, head) if c else "" for c in row] for row in header_rows]
    data += [[Paragraph(str(c), left if j == 0 else cell) for j, c in enumerate(row)]
             for row in body_rows]
    widths = [w * cm for w in widths_cm]
    table = Table(data, colWidths=widths)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
        ("LINEBELOW", (0, n_header - 1), (-1, n_header - 1), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, n_header - 1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]
    commands += [("SPAN", a, b) for a, b in spans]
    commands += [("LINEBELOW", a, b, 0.5, colors.black) for a, b in rules]
    commands += [("LINEAFTER", (col, 0), (col, -1), 0.4, colors.black) for col in separators]
    table.setStyle(TableStyle(commands))

    note_box = Table([[Paragraph(f"Note. {note}", small)]], colWidths=[sum(widths)])
    note_box.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                                  ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                  ("TOPPADDING", (0, 0), (-1, -1), 0),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story = [table, Spacer(1, 0.12 * cm), note_box]
    # Cadre sans marge interne : le PDF s'insère dans LaTeX sans blanc parasite
    margin = 2.0
    width = sum(widths) + 2 * margin
    height = sum(flow.wrap(sum(widths), A4[1])[1] for flow in story) + 2 * margin + 1
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(str(output_path), pagesize=(width, height),
                               title=output_path.stem, author="validate_results")
    frame = Frame(margin, margin, width - 2 * margin, height - 2 * margin,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(id="table", frames=[frame]))
    document.build(story)


def regime_header(first: str, sub_labels: list) -> tuple:
    """En-tête à deux niveaux : une colonne d'identification puis les deux régimes."""
    n = len(sub_labels)
    top = [first, "CCI-only"] + [""] * (n - 1) + ["CCI+ACI"] + [""] * (n - 1)
    sub = [""] + list(sub_labels) * 2
    spans = [((0, 0), (0, 1)), ((1, 0), (n, 0)), ((n + 1, 0), (2 * n, 0))]
    rules = [((1, 0), (n, 0)), ((n + 1, 0), (2 * n, 0))]
    return [top, sub], spans, rules, [0, n]


# -----------------------------------------------------------------------------
# 3. TABLES
# -----------------------------------------------------------------------------

def table_e1(path) -> None:
    rows = {}
    for mode in MODES:
        df = checked_raw("E1", mode, "method_metrics.csv").set_index("Method")
        for key in ("Random", "Greedy", "DSATUR", "BD-CeNN_initial", "BD-CeNN_final"):
            r = df.loc[key]
            rows.setdefault(key, []).extend(
                [fr(r["Cout"], 2), int(r["conflicts_cci"]), int(r["conflicts_aci"])])
    labels = {"BD-CeNN_initial": "BD-CeNN, état initial",
              "BD-CeNN_final": "BD-CeNN, allocation finale"}
    header, spans, rules, seps = regime_header(
        "Méthode", ["<i>J</i>(<i>x</i>)", "<i>C</i><sub>CCI</sub>", "<i>C</i><sub>ACI</sub>"])
    build_pdf(path, header, [[labels.get(k, k)] + v for k, v in rows.items()],
              [4.8] + [1.8] * 6,
              "Scénario S1, N = 8, K = 3, graine de topologie 1. En régime CCI-only, "
              "C<sub>ACI</sub> vaut 0 par construction. Coûts et compteurs recalculés depuis "
              f"les allocations exportées. Traçabilité : {version_note('E1')}, "
              f"a(s) = {config.ALGORITHM_SEED_OFFSET} + s.", spans, rules, seps)


def table_e2(path) -> None:
    n_values, k_value, density = (30, 50), 4, "High"
    rows = {method: [] for method in METHODS}
    n_topologies, threshold = set(), set()
    for mode in MODES:
        raw = checked_raw("E2", mode)
        keys = ["N", "K", "density_label", "method"]
        grouped = raw.groupby(keys)["cost"].agg(["mean", "std", "count"])
        shown = check_against_summary("E2", mode, grouped, keys,
                                      {"mean": "cost_mean", "std": "cost_std"})
        for method in METHODS:
            for n in n_values:
                key = (n, k_value, density, method)
                rows[method].append(f"{fr(shown.loc[key, 'mean'])} ({fr(shown.loc[key, 'std'])})")
                n_topologies.add(int(grouped.loc[key, "count"]))
        selected = raw[(raw["K"] == k_value) & (raw["density_label"] == density)]
        threshold.update(selected["threshold"].astype(int))
    if len(n_topologies) != 1 or len(threshold) != 1:
        raise ControlError("E2 : effectifs ou seuils hétérogènes")
    header, spans, rules, seps = regime_header(
        "Méthode", ["S2, <i>N</i> = 30", "S3, <i>N</i> = 50"])
    build_pdf(path, header, [[m] + rows[m] for m in METHODS], [2.6] + [3.3] * 4,
              f"Coût J moyen (écart-type) sur {n_topologies.pop()} topologies, K = {k_value}, "
              f"seuil {threshold.pop()}. Traçabilité : {version_note('E2')}, "
              f"a(s) = {config.ALGORITHM_SEED_OFFSET} + s.", spans, rules, seps)


def table_e6(path) -> None:
    sizes, rows = None, {}
    for mode in MODES:
        raw = checked_raw("E6", mode)
        keys = ["N", "method"]
        grouped = raw.groupby(keys).agg(cost=("cost", "mean"), time=("time", "median"))
        grouped = check_against_summary("E6", mode, grouped, keys,
                                        {"cost": "cost_mean", "time": "time_median"})
        sizes = sorted(raw["N"].unique())
        for n in sizes:
            bd, ds = grouped.loc[(n, "BD-CeNN")], grouped.loc[(n, "DSATUR")]
            rows.setdefault(int(n), []).extend(
                [fr(bd["cost"]), fr(ds["cost"]), fr(bd["time"] * 1e3), fr(ds["time"] * 1e3)])
    header, spans, rules, seps = regime_header(
        "<i>N</i>", ["<i>J</i> BD-CeNN", "<i>J</i> DSATUR", "<i>T</i> BD-CeNN", "<i>T</i> DSATUR"])
    build_pdf(path, header, [[n] + rows[n] for n in rows], [1.1] + [1.9, 1.85, 2.0, 1.85] * 2,
              "J = coût moyen, T = temps médian en millisecondes, sur trente topologies, K = 8. "
              f"Traçabilité : {version_note('E6')}, a(s) = {config.ALGORITHM_SEED_OFFSET} + s.",
              spans, rules, seps)


def table_e7(path) -> None:
    rows = []
    for mode in MODES:
        raw = checked_raw("E7", mode)
        delta = raw["cost_noisy"] - raw["cost_ref"]
        if not np.allclose(delta, raw["cost_abs_diff"], atol=1e-4):
            raise ControlError(f"E7/{mode} : cost_abs_diff incohérent avec les deux coûts")
        grouped = raw.groupby("noise_level").agg(
            d_mean=("cost_abs_diff", "mean"), d_std=("cost_abs_diff", "std"),
            d_med=("cost_abs_diff", "median"), d_min=("cost_abs_diff", "min"),
            d_max=("cost_abs_diff", "max"), c_mean=("change_rate", "mean"),
            c_std=("change_rate", "std"), c_med=("change_rate", "median"))
        shown = check_against_summary("E7", mode, grouped, ["noise_level"],
                              {"d_mean": "cost_abs_mean", "d_std": "cost_abs_std",
                               "d_med": "cost_abs_median", "d_min": "cost_abs_min",
                               "d_max": "cost_abs_max", "c_mean": "change_mean",
                               "c_std": "change_std", "c_med": "change_median"})
        for k, (level, r) in enumerate(shown.iterrows()):
            label = "0 (témoin)" if level == 0 else f"{int(level)}"
            rows.append([config.INTERFERENCE_MODE_LABELS[mode] if k == 0 else "", label]
                        + [fr(r[c], 2) for c in ("d_mean", "d_std", "d_med", "d_min", "d_max")]
                        + [fr(r[c]) for c in ("c_mean", "c_std", "c_med")])
    # Polices PDF standard sans grec : l'écart est nommé, son symbole est donné dans la légende
    gap = "Écart absolu de coût"
    header = [["Régime", "Bruit (%)", gap] + [""] * 4 + ["Cellules réaffectées (%)", "", ""],
              ["", "", "moy.", "é.t.", "méd.", "min", "max", "moy.", "é.t.", "méd."]]
    spans = [((0, 0), (0, 1)), ((1, 0), (1, 1)), ((2, 0), (6, 0)), ((7, 0), (9, 0))]
    rules = [((2, 0), (6, 0)), ((7, 0), (9, 0)), ((0, 5), (-1, 5))]
    build_pdf(path, header, rows, [2.0, 2.0] + [1.45] * 5 + [1.6] * 3,
              f"{gap} = J(x<sub>bruit</sub>, W) − J(x<sub>ref</sub>, W), en unités de "
              "coût, sur trente topologies. Ligne 0 : même matrice W, sans bruit, graine "
              f"algorithmique {config.CONTROL_SEED_OFFSET} + s au lieu de {config.ALGORITHM_SEED_OFFSET} + s. "
              f"Réaffectations comptées à renommage près. Traçabilité : {version_note('E7')}, "
              "scénario S6.", spans, rules, [1, 6])


def table_e8(path) -> None:
    strategies = (("warm", "Warm Start, <i>R</i> = 1"), ("cold_r1", "Cold Start, <i>R</i> = 1"),
                  ("cold", "Cold Start, <i>R</i> = 10"))
    mode = "adjacent"
    raw = checked_raw("E8", mode)
    checked_raw("E8", "cochannel")
    keys = ["mod_level", "mode"]
    grouped = raw.groupby(keys).agg(cost=("cost", "mean"), changes=("changes", "mean"),
                                    time=("time", "median"))
    grouped = check_against_summary("E8", mode, grouped, keys,
                                    {"cost": "cost_mean", "changes": "changes_mean", "time": "time_median"})
    levels = sorted(raw["mod_level"].unique())
    body = []
    for key, label in strategies:
        block = [grouped.loc[(level, key)] for level in levels]
        body.append([label] + [fr(b["cost"]) for b in block] + [fr(b["changes"]) for b in block]
                    + [fr(b["time"] * 1e3) for b in block])
    percent = [f"{int(round(level))} %" for level in levels]
    header = [["Stratégie", "Coût final <i>J</i>(<i>x</i>, <i>W'</i>)", "", "",
               "Cellules réaffectées", "", "", "Temps (ms)", "", ""], [""] + percent * 3]
    spans = [((0, 0), (0, 1)), ((1, 0), (3, 0)), ((4, 0), (6, 0)), ((7, 0), (9, 0))]
    build_pdf(path, header, body, [3.9] + [1.35] * 3 + [1.35] * 3 + [1.5] * 3,
              "Scénario S7, régime CCI+ACI, coûts et réaffectations moyens, temps médians, sur "
              f"trente topologies. Traçabilité : {version_note('E8')}.",
              spans, [((1, 0), (3, 0)), ((4, 0), (6, 0)), ((7, 0), (9, 0))], [0, 3, 6])


def table_paired(path) -> None:
    """Décompte des verdicts des tests appariés sur le coût, refaits depuis les CSV bruts."""
    import paired_tests as pt

    counts = {}
    for mode in MODES:
        recorded = pd.read_csv(config.CSV_DIR / "STATS" / mode / "paired_tests.csv")
        recorded = recorded[recorded["metric"] == "cost"]
        for experiment in PAIRED_EXPERIMENTS:
            checked_raw(experiment, mode)
            fresh = pt.analyse(experiment, mode)
            fresh = fresh[fresh["metric"] == "cost"]
            saved = recorded[recorded["experiment"] == experiment]
            key = ["config", "baseline"]
            if (fresh.set_index(key)["verdict"].to_dict()
                    != saved.set_index(key)["verdict"].to_dict()):
                raise ControlError(f"{experiment}/{mode} : verdicts différents de paired_tests.csv")
            against = fresh[fresh["baseline"] == "DSATUR"]
            counts[(experiment, mode)] = [
                np.array([(part["verdict"] == v).sum() for v in VERDICTS])
                for part in (fresh, against)]

    def line(label, experiments):
        cells = []
        for mode in MODES:
            total, dsatur = (sum(counts[(e, mode)][i] for e in experiments) for i in (0, 1))
            cells += [f"{t} ({d})" for t, d in zip(total, dsatur)]
        return [label] + cells

    body = [line(e, [e]) for e in PAIRED_EXPERIMENTS]
    body.append(line("Total", PAIRED_EXPERIMENTS))
    body.append(line("Sans E4", [e for e in PAIRED_EXPERIMENTS if e != "E4"]))
    header, spans, rules, seps = regime_header(
        "Exp.", ["BD-CeNN<br/>meilleur", "Non<br/>signif.", "Identiques", "Baseline<br/>meilleure"])
    rules.append(((0, 5), (-1, 5)))
    build_pdf(path, header, body, [1.5] + [1.95, 1.75, 1.85, 1.95] * 2,
              "Nombre de tests sur le coût J, les trois baselines confondues, et entre "
              "parenthèses la part due à DSATUR seul. Wilcoxon des rangs signés, bilatéral, "
              "trente paires par test, correction de Holm par expérience et par régime, seuil de "
              "5 %. E4 reprend les paires de E2 à N = 50 et K = 6, d'où la dernière ligne. "
              f"Traçabilité : {version_note('E2')}.", spans, rules, seps)


TABLES = {
    "E1": ("E1", "table_e1_synthese.pdf", table_e1),
    "E2": ("E2", "table_e2_synthese.pdf", table_e2),
    "E6": ("E6", "table_e6_synthese.pdf", table_e6),
    "E7": ("E7", "table_e7_synthese.pdf", table_e7),
    "E8": ("E8", "table_e8_synthese.pdf", table_e8),
    "STATS": ("STATS", "table_paired_synthese.pdf", table_paired),
}


def generate(targets=None) -> int:
    """Produit les tables demandées ; renvoie le nombre d'échecs."""
    failures = 0
    # Les CSV ont pu changer depuis un appel précédent dans la même session
    _recompute_cache.clear()
    for name in targets or TABLES:
        if name not in TABLES:
            continue
        folder, filename, builder = TABLES[name]
        path = config.VALIDATION_DIR / folder / filename
        try:
            builder(path)
            print(f"[SUCCESS] Table de synthèse {filename}")
        except (ControlError, OSError, KeyError, ValueError) as exc:
            failures += 1
            path.unlink(missing_ok=True)
            print(f"[ERROR] {filename} non produite : {exc}")
    return failures


if __name__ == "__main__":
    sys.exit(1 if generate(sys.argv[1:] or None) else 0)
