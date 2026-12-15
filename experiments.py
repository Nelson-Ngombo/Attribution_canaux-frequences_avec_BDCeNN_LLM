# experiments.py

"""
Comprehensive evaluation framework executing academic experiments E1 to E10.
Produces comparative tables, charts, convergence curves, and audits LLM correctness.

Note de robustesse : toutes les figures utilisent le pattern [FIX-LAYOUT]
base sur Figure() + FigureCanvasAgg() + set_layout_engine('none') au lieu
de plt.figure(). Cela court-circuite totalement le moteur de layout pyplot
(constrained/tight/autolayout) et immunise les figures contre toute
pollution d'etat pyplot entre deux runs.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Configuration matplotlib robuste (defense en profondeur) ---
plt.rcParams['figure.constrained_layout.use'] = False
plt.rcParams['figure.autolayout'] = False

# [FIX-LAYOUT] Imports pour creer des figures independantes de pyplot.
# Ces deux classes permettent de sortir du registre global pyplot (Gcf),
# ce qui rend les figures insensibles aux moteurs de layout automatiques.
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

import os
import time
import json
import itertools
import shutil
from datetime import datetime, timedelta
import networkx as nx
from matplotlib.patches import Patch

import config
from baselines import greedy_allocation, dsatur_allocation, random_allocation
from bdcenn_solver import bdcenn_allocation, bdcenn_restart_trace
from data_generator import (apply_measurement_noise, apply_dynamic_modification,
                            build_weight_matrix)
from metrics import (
    create_channel_interference_matrix,
    compute_cost_cci,
    compute_cost_cci_aci,
    count_conflicts_cci,
    count_conflicts_aci,
    count_conflicts_total
)
from llm_assistant import (audit_case, get_llm_inference_params, make_audit_record,
                           seconds_until_quota_reset, format_duration,
                           _get_mode_folders, get_model_family_folder, AUDIT_RECORD_SUFFIX,
                           lock_campaign_model, CAMPAIGN_STOP_ERROR_CODES)

# --- Database Scenario Initialization ---
try:
    with open(config.SCENARIOS_FILE, "r", encoding="utf-8") as f:
        all_instances = json.load(f)
    all_data = {}
    for name, instances in all_instances.items():
        if "1" in instances:
            inst = instances["1"]
        else:
            first_key = list(instances.keys())[0]
            inst = instances[first_key]
        N = inst["N"]
        W = np.array(inst["W"])
        positions = np.array(inst["positions"])
        G = nx.Graph()
        G.add_nodes_from(range(N))
        for i in range(N):
            for j in range(i+1, N):
                if W[i, j] > 0:
                    G.add_edge(i, j, weight=W[i, j])
        all_data[name] = {
            "seed": inst["seed"],
            "N": N,
            "K": inst["K"],
            "threshold": inst["threshold"],
            "positions": positions.tolist(),
            "W": W.tolist(),
            "graph": G
        }
except FileNotFoundError:
    print("[ERROR] 'scenarios_data.json' database not found. Execute data_generator.py first.")
    import sys
    sys.exit(1)

os.makedirs(config.CSV_DIR, exist_ok=True)
os.makedirs(config.FIGURES_DIR, exist_ok=True)


# ============================================================================
# HELPER FUNCTIONS FOR INDEPENDENT METRICS & VALIDATION
# ============================================================================

def _new_figure(figsize):
    """
    [FIX-LAYOUT] Helper : cree une figure matplotlib totalement independante
    de pyplot et de tout moteur de layout automatique.

    Retourne (fig, canvas) : le canvas est necessaire pour que fig.savefig()
    fonctionne hors du registre pyplot (Gcf).
    """
    fig = Figure(figsize=figsize)
    canvas = FigureCanvasAgg(fig)
    try:
        fig.set_layout_engine('none')
    except Exception:
        pass
    return fig, canvas


def _compute_all_conflicts(x, W, M=None):
    n_cci = count_conflicts_cci(x, W)
    n_aci = count_conflicts_aci(x, W, cutoff=config.CUTOFF) if M is not None else 0
    return n_cci, n_aci, n_cci + n_aci


def _compute_cost(x, W, M=None):
    if M is not None:
        return compute_cost_cci_aci(x, W, M)
    return compute_cost_cci(x, W)


def _assignment_json(x):
    """Allocation sérialisée en liste JSON d'entiers (colonne « assignment »)."""
    return json.dumps([int(c) for c in x])


def _display_weight(value):
    """Poids entier conservé tel quel ; poids bruité (E10 S6) arrondi à 1e-2."""
    value = float(value)
    return int(value) if value.is_integer() else round(value, 2)


def _w_provenance(scenario, N, K, seed, source="stored", threshold=None,
                  area=None, perturbation_kind="none", perturbation_level=0.0):
    """
    Colonnes permettant au validateur de reconstruire W sans relire aucun coût :
    source de la topologie, paramètres géométriques et perturbation appliquée.
    """
    return {
        "scenario": scenario,
        "N": int(N),
        "K": int(K),
        "seed": int(seed),
        "w_source": source,
        "threshold": threshold,
        "area": area,
        "perturbation_kind": perturbation_kind,
        "perturbation_level": float(perturbation_level),
        "perturbation_seed": (config.perturbation_seed(seed, perturbation_level)
                              if perturbation_kind != "none" else np.nan),
    }


def _best_prefix(trace, budget):
    """
    Meilleur élément des `budget` premiers essais (égalité stricte, comme
    bdcenn_allocation) et temps cumulé de ces essais.
    """
    best = trace[0]
    for item in trace[1:budget]:
        if item["cost"] < best["cost"]:
            best = item
    return best, float(sum(item["time"] for item in trace[:budget]))


def _annotate_metadata(df, scenario, mode_name, llm_model=None):
    """Colonnes de traçabilité ajoutées à chaque ligne brute (recommandation C)."""
    df = df.copy()
    if "scenario" not in df.columns:
        df["scenario"] = scenario
    if "seed" in df.columns and "algorithm_seed" not in df.columns:
        df["algorithm_seed"] = df["seed"].map(config.algorithm_seed)
    if "num_restarts" not in df.columns:
        df["num_restarts"] = float(config.NUM_RESTARTS)
        # Les baselines n'ont pas de restart : valeur explicitement absente
        method_col = next((c for c in ("method", "Method") if c in df.columns), None)
        if method_col is not None:
            is_bdcenn = df[method_col].astype(str).str.startswith("BD-CeNN")
            df.loc[~is_bdcenn, "num_restarts"] = np.nan
    df["patience_sweeps"] = config.PATIENCE_SWEEPS
    df["max_sweeps"] = config.MAX_SWEEPS_BD
    df["interference_mode"] = config.INTERFERENCE_MODE_LABELS[mode_name]
    df["code_version"] = config.CODE_VERSION
    df["llm_model"] = llm_model or config.NO_LLM_LABEL
    return df


def _write_run_metadata(model_csv_dir, experiment_id, scenario, mode_name,
                        llm_model=None, **extra):
    """Fichier run_metadata.json, lu par le PDF d'audit et les tables du mémoire."""
    fields = {
        "topology_seeds": f"{config.TOPOLOGY_SEEDS[0]}-{config.TOPOLOGY_SEEDS[-1]}",
        "algorithm_seed_rule": f"a(s) = {config.ALGORITHM_SEED_OFFSET} + s",
        "seed_column": "seed = topology_seed",
    }
    fields.update(extra)
    metadata = config.build_run_metadata(
        scenario=scenario,
        interference_mode=mode_name,
        llm_model=llm_model,
        experiment_id=experiment_id,
        **fields,
    )
    with open(model_csv_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return metadata

# Chauffe unique par processus : la première mesure chronométrée ne doit pas
# supporter le coût des premiers appels (chemins de code, caches, allocations NumPy)
_SOLVERS_WARMED_UP = False


def _warmup_solvers():
    """Appel non chronométré de chaque méthode sur une petite instance, en CCI et CCI+ACI."""
    global _SOLVERS_WARMED_UP
    if _SOLVERS_WARMED_UP:
        return
    # État du générateur global restauré : aucune graine des campagnes n'est décalée
    rng_state = np.random.get_state()
    n_cells, n_channels = 12, 3
    positions = np.random.RandomState(0).rand(n_cells, 2) * 100
    W = build_weight_matrix(positions, 50.0)
    order = list(range(n_cells))
    for M in (None, create_channel_interference_matrix(n_channels)):
        random_allocation(n_cells, n_channels)
        greedy_allocation(n_cells, n_channels, W, order=order, M=M)
        dsatur_allocation(n_cells, n_channels, W, M=M)
        bdcenn_allocation(n_cells, n_channels, W, M=M, num_restarts=1,
                          max_sweeps=config.MAX_SWEEPS_BD,
                          random_order=config.RANDOM_ORDER, seed=0, verbose=False)
        # Chemin chronométré par E9
        bdcenn_restart_trace(n_cells, n_channels, W, M=M, num_restarts=1,
                             max_sweeps=config.MAX_SWEEPS_BD,
                             random_order=config.RANDOM_ORDER, seed=0)
    np.random.set_state(rng_state)
    _SOLVERS_WARMED_UP = True

# Répétitions chronométrées par (méthode, topologie) : la médiane écarte les pics
# ponctuels du système (ordonnanceur, ramasse-miettes, fréquence du processeur)
TIMING_REPEATS = 3


def _run_method_once(method_name, method_func, N, K, W, M, algo_seed):
    """Une exécution chronométrée ; l'initialisation du générateur reste hors mesure."""
    total_sweeps = np.nan
    if method_name == "Random":
        np.random.seed(algo_seed)
        start_time = time.perf_counter()
        x = method_func(N, K)
        n_sweeps = np.nan
    elif method_name == "Greedy":
        np.random.seed(algo_seed)
        start_time = time.perf_counter()
        order = np.random.permutation(N).tolist()
        x = method_func(N, K, W, order=order, M=M)
        n_sweeps = np.nan
    elif method_name == "DSATUR":
        start_time = time.perf_counter()
        x = method_func(N, K, W, M=M)
        n_sweeps = np.nan
    else:
        start_time = time.perf_counter()
        x, _, _, _, _, n_sweeps, total_sweeps = method_func(
            N, K, W, M=M,
            num_restarts=config.NUM_RESTARTS,
            max_sweeps=config.MAX_SWEEPS_BD,
            random_order=config.RANDOM_ORDER,
            seed=algo_seed,
            verbose=False,
            return_sweep_stats=True,
        )
    return x, n_sweeps, total_sweeps, time.perf_counter() - start_time


def _timed_method_run(method_name, method_func, N, K, W, M, algo_seed,
                      n_repeats=TIMING_REPEATS):
    """
    Allocation de la première exécution et médiane des temps de n_repeats
    exécutions identiques (même graine algorithmique).
    """
    x, n_sweeps, total_sweeps, first_time = _run_method_once(
        method_name, method_func, N, K, W, M, algo_seed)
    durations = [first_time]
    for _ in range(n_repeats - 1):
        x_repeat, _, _, duration = _run_method_once(
            method_name, method_func, N, K, W, M, algo_seed)
        # Une répétition divergente invaliderait la médiane
        if not np.array_equal(np.asarray(x_repeat), np.asarray(x)):
            raise RuntimeError(
                f"{method_name} non deterministe a graine fixee ({algo_seed})")
        durations.append(duration)
    return x, n_sweeps, total_sweeps, float(np.median(durations))

def _timed_bdcenn_run(N, K, W, M, seed, num_restarts, initial_assignment=None,
                      n_repeats=TIMING_REPEATS):
    """
    BD-CeNN chronométré n_repeats fois avec la même graine : allocation et
    historique de la première exécution, médiane des durées.
    """
    durations = []
    first_x, first_history = None, None
    for _ in range(n_repeats):
        start = time.perf_counter()
        x, history, _, _, _, _ = bdcenn_allocation(
            N, K, W, M=M,
            num_restarts=num_restarts,
            max_sweeps=config.MAX_SWEEPS_BD,
            random_order=config.RANDOM_ORDER,
            seed=seed,
            initial_assignment=initial_assignment,
            verbose=False
        )
        durations.append(time.perf_counter() - start)
        if first_x is None:
            first_x, first_history = x, history
        # Une répétition divergente invaliderait la médiane
        elif not np.array_equal(np.asarray(x), np.asarray(first_x)):
            raise RuntimeError(f"BD-CeNN non deterministe a graine fixee ({seed})")
    return first_x, first_history, float(np.median(durations))

# Compteurs entiers par configuration (conflits, canaux utilisés)
_COUNTER_PREFIXES = ("conflicts_cci", "conflicts_aci", "conflicts_total", "used_channels")


def _round_counter_stats(summary):
    """
    Statistiques des compteurs entiers : min et max entiers, moyenne à deux
    décimales, médiane et écart-type à une décimale (médiane x,5 possible sur 30 valeurs).
    """
    for col in summary.columns:
        if not col.startswith(_COUNTER_PREFIXES):
            continue
        stat = col.rsplit("_", 1)[-1]
        if stat in ("min", "max"):
            summary[col] = summary[col].fillna(0).round(0).astype(int)
        elif stat == "mean":
            summary[col] = summary[col].round(2)
        elif stat in ("median", "std"):
            summary[col] = summary[col].round(1)
    return summary

def _invariant_change_rate(x_ref, x_new, K, mode):
    """
    Taux de réaffectation (%) invariant par les symétries de J : permutation
    quelconque des canaux en CCI-only (K! renommages), réflexion c -> K-1-c
    en CCI+ACI (M ne dépend que de |k - l|).
    """
    x_ref = np.asarray(x_ref, dtype=int)
    x_new = np.asarray(x_new, dtype=int)
    n_cells = len(x_ref)
    if mode == "cochannel":
        # confusion[a, b] : cellules de canal a dans x_ref et b dans x_new
        confusion = np.zeros((K, K), dtype=int)
        np.add.at(confusion, (x_ref, x_new), 1)
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(-confusion)
            matches = int(confusion[rows, cols].sum())
        except ImportError:
            # Repli exhaustif, suffisant pour K <= 6 (720 permutations)
            matches = max(int(confusion[np.arange(K), list(perm)].sum())
                          for perm in itertools.permutations(range(K)))
        return 100.0 * (1.0 - matches / n_cells)
    # CCI+ACI : seules l'identité et la réflexion laissent J invariant
    rate_identity = np.mean(x_new != x_ref)
    rate_reflected = np.mean((K - 1 - x_new) != x_ref)
    return 100.0 * float(min(rate_identity, rate_reflected))

def _validate_if_available(experiment_id: str, modes: list = None):
    try:
        from validate_results import validate_experiment
        if modes is None:
            modes = ["cochannel", "adjacent"]
        validate_experiment(experiment_id=experiment_id, modes=modes)
    except ImportError:
        pass
    except Exception as e:
        print(f"[WARNING] Validation pipeline failed for {experiment_id}: {e}")


# ============================================================================
# E1 - VISUAL VALIDATION
# ============================================================================
# ============================================================================
# E1 (complément) - RÉFÉRENCE EXACTE SUR S1 (recommandation P2)
# ============================================================================
# Tolérance d'égalité des coûts : poids entiers, pénalités M multiples de 0,25
EXACT_COST_TOLERANCE = 1e-9
EXACT_METHOD_ORDER = ("Random", "Greedy", "DSATUR", "BD-CeNN")
EXACT_METHOD_COLORS = {"Random": "royalblue", "Greedy": "forestgreen",
                       "DSATUR": "darkorange", "BD-CeNN": "firebrick"}


def _exhaustive_optimum(W, K, M=None):
    """
    Énumération des K^N allocations, coût vectorisé sur les arêtes. Renvoie J*,
    le nombre d'allocations optimales, la première dans l'ordre lexicographique
    et le nombre d'allocations énumérées.
    """
    N = W.shape[0]
    allocations = np.array(list(itertools.product(range(K), repeat=N)), dtype=int)
    penalty = M if M is not None else np.eye(K)
    costs = np.zeros(len(allocations))
    for i, j in zip(*np.nonzero(np.triu(W, k=1))):
        costs += W[i, j] * penalty[allocations[:, i], allocations[:, j]]
    optimum = float(costs.min())
    optimal = np.flatnonzero(costs <= optimum + EXACT_COST_TOLERANCE)
    return optimum, int(len(optimal)), allocations[optimal[0]], len(allocations)


def _plot_e1_exact_reference(df_raw, folder, model_fig_dir):
    """
    (a) topologies où chaque méthode atteint J* ; (b) distribution des écarts
    J(x) - J* par classe. Sorties PNG et PDF.
    """
    n_topologies = int(df_raw["seed"].nunique())
    fig, canvas = _new_figure((11, 4.6))
    ax_rate = fig.add_axes([0.07, 0.17, 0.36, 0.68])
    ax_gap = fig.add_axes([0.53, 0.17, 0.44, 0.68])

    optimal_counts = [int(df_raw.loc[df_raw["method"] == m, "is_optimal"].sum())
                      for m in EXACT_METHOD_ORDER]
    bars = ax_rate.bar(EXACT_METHOD_ORDER, optimal_counts, edgecolor="black",
                       color=[EXACT_METHOD_COLORS[m] for m in EXACT_METHOD_ORDER])
    for bar, count in zip(bars, optimal_counts):
        ax_rate.text(bar.get_x() + bar.get_width() / 2, count + 0.4,
                     f"{count}/{n_topologies}", ha="center", fontsize=10)
    ax_rate.set_ylim(0, n_topologies * 1.15)
    ax_rate.set_ylabel("Topologies où J(x) = J*", fontsize=10)
    ax_rate.set_title("(a) Optimum exact atteint", fontsize=11)
    ax_rate.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Classes d'écart en unités de coût : la première isole l'optimum atteint
    tol = EXACT_COST_TOLERANCE
    gap_classes = [("0", lambda g: g <= tol),
                   ("]0 ; 1]", lambda g: (g > tol) & (g <= 1 + tol)),
                   ("]1 ; 2]", lambda g: (g > 1 + tol) & (g <= 2 + tol)),
                   ("> 2", lambda g: g > 2 + tol)]
    positions = np.arange(len(gap_classes))
    width = 0.2
    for k, method in enumerate(EXACT_METHOD_ORDER):
        gaps = df_raw.loc[df_raw["method"] == method, "gap"].to_numpy()
        heights = [int(np.sum(member(gaps))) for _, member in gap_classes]
        ax_gap.bar(positions + (k - 1.5) * width, heights, width, edgecolor="black",
                   color=EXACT_METHOD_COLORS[method], label=method)
    ax_gap.set_xticks(positions)
    ax_gap.set_xticklabels([label for label, _ in gap_classes])
    ax_gap.set_xlabel("Écart à l'optimum J(x) − J* (unités de coût)", fontsize=10)
    ax_gap.set_ylabel("Nombre de topologies", fontsize=10)
    ax_gap.set_title("(b) Distribution des écarts", fontsize=11)
    ax_gap.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_gap.legend(fontsize=9)
    for ax in (ax_rate, ax_gap):
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    regime = config.INTERFERENCE_MODE_LABELS[folder]
    fig.suptitle(f"Écart à l'optimum exact - S1, {regime}",
                 fontsize=12, fontweight="bold", y=0.97)
    for extension in ("png", "pdf"):
        filename = f"exact_reference_{folder}.{extension}"
        fig.savefig(str(model_fig_dir / filename), dpi=300)
        print(f"[INFO] Figure E1/{folder}/{filename} saved.")


def _e1_exact_reference(folder, M, model_csv_dir, model_fig_dir):
    """
    Écart des quatre méthodes à l'optimum exact sur les 30 topologies de S1,
    avec le protocole de graines de E2 à E9 (permutation aléatoire pour Greedy).
    """
    instances = all_instances.get("S1", {})
    seeds = sorted(int(s) for s in instances.keys() if s.isdigit())
    rows = []
    for seed in seeds:
        inst = instances[str(seed)]
        N, K = int(inst["N"]), int(inst["K"])
        W = np.array(inst["W"], dtype=float)
        start = time.perf_counter()
        optimum, n_optimal, x_exact, n_enumerated = _exhaustive_optimum(W, K, M)
        exhaustive_time = time.perf_counter() - start
        # Contrôle croisé : l'optimum énuméré est réévalué par metrics.py
        if abs(_compute_cost(x_exact, W, M) - optimum) > EXACT_COST_TOLERANCE:
            raise RuntimeError(f"Optimum exact incohérent (S1, topologie {seed})")

        algo_seed = config.algorithm_seed(seed)
        np.random.seed(algo_seed)
        x_random = random_allocation(N, K)
        np.random.seed(algo_seed)
        order = np.random.permutation(N).tolist()
        x_greedy = greedy_allocation(N, K, W, order=order, M=M)
        x_dsatur = dsatur_allocation(N, K, W, M=M)
        x_bdcenn, _, _, _, _, _ = bdcenn_allocation(
            N, K, W, M=M,
            num_restarts=config.NUM_RESTARTS,
            max_sweeps=config.MAX_SWEEPS_BD,
            random_order=config.RANDOM_ORDER,
            seed=algo_seed,
            verbose=False,
        )

        for method, x in (("BD-CeNN", x_bdcenn), ("Random", x_random),
                          ("Greedy", x_greedy), ("DSATUR", x_dsatur)):
            cost = _compute_cost(x, W, M)
            if cost < optimum - EXACT_COST_TOLERANCE:
                raise RuntimeError(f"{method} sous l'optimum exact (S1, topologie {seed})")
            gap = cost - optimum
            rows.append({
                "seed": seed,
                "algorithm_seed": algo_seed,
                "method": method,
                "cost": cost,
                "cost_exact": optimum,
                "gap": gap,
                # Écart relatif indéfini si J* = 0 : NaN explicite, jamais 0
                "gap_relative": gap / optimum * 100.0 if optimum > 0 else np.nan,
                "is_optimal": bool(gap <= EXACT_COST_TOLERANCE),
                "n_optimal_allocations": n_optimal,
                "n_enumerated": n_enumerated,
                "exhaustive_time_s": exhaustive_time,
                "assignment": _assignment_json(x),
                "assignment_exact": _assignment_json(x_exact),
                **_w_provenance("S1", N, K, seed),
            })

    df_raw = _annotate_metadata(pd.DataFrame(rows), "S1", folder)
    df_raw.to_csv(str(model_csv_dir / "exact_reference_raw.csv"), index=False,
                  float_format="%.6f")
    summary_rows = []
    for method in EXACT_METHOD_ORDER:
        sub = df_raw[df_raw["method"] == method]
        defined = sub["gap_relative"].dropna()
        summary_rows.append({
            "method": method,
            "n_topologies": len(sub),
            "n_optimal": int(sub["is_optimal"].sum()),
            "optimal_rate": round(100.0 * sub["is_optimal"].mean(), 1),
            "gap_mean": round(sub["gap"].mean(), 2),
            "gap_std": round(sub["gap"].std(), 2),
            "gap_median": round(sub["gap"].median(), 2),
            "gap_max": round(sub["gap"].max(), 2),
            "gap_relative_mean": round(defined.mean(), 1) if len(defined) else np.nan,
            # Nombre de topologies où J* = 0 (écart relatif non défini)
            "n_gap_relative_undefined": int(sub["gap_relative"].isna().sum()),
            "n_enumerated": int(sub["n_enumerated"].iloc[0]),
            "topology_seeds": f"{seeds[0]}-{seeds[-1]}",
            "code_version": config.CODE_VERSION,
        })
    pd.DataFrame(summary_rows).to_csv(
        str(model_csv_dir / "exact_reference_summary.csv"), index=False)
    print(f"[SUCCESS] CSV E1/{folder}/exact_reference_raw.csv et "
          f"exact_reference_summary.csv saved ({len(seeds)} topologies S1).")
    _plot_e1_exact_reference(df_raw, folder, model_fig_dir)


def run_experiment_E1(verbose=False):
    plt.close('all')
    scenario_name = "S1"
    data = all_data[scenario_name]
    N = data["N"]
    K = data["K"]
    W = np.array(data["W"])
    positions = data["positions"]
    G = data["graph"]
    seed = data["seed"]

    channel_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    colors = {c: channel_colors[c % len(channel_colors)] for c in range(K)}
    pos_dict = {i: tuple(positions[i]) for i in range(N)}

    e1_fig_dir = config.FIGURES_DIR / "E1"
    e1_csv_dir = config.CSV_DIR / "E1"
    os.makedirs(e1_fig_dir, exist_ok=True)
    os.makedirs(e1_csv_dir, exist_ok=True)

    # 1. Base Interference Graph Plot
    # [FIX-LAYOUT] Figure() au lieu de plt.figure() : figure hors registre pyplot.
    fig, canvas = _new_figure((8, 6))
    ax = fig.add_subplot(111)
    nx.draw_networkx_nodes(G, pos_dict, ax=ax, node_color='lightblue',
                           node_size=500, edgecolors='black', linewidths=1)
    nx.draw_networkx_edges(G, pos_dict, ax=ax, edge_color='gray', width=2)
    nx.draw_networkx_labels(G, pos_dict, ax=ax, font_size=10, font_weight='bold')

    x_coords = [p[0] for p in positions]
    y_coords = [p[1] for p in positions]
    x_range = max(x_coords) - min(x_coords)
    y_range = max(y_coords) - min(y_coords)
    if x_range <= 0:
        x_range = 1.0
    if y_range <= 0:
        y_range = 1.0
    margin_x = x_range * 0.15
    margin_y = y_range * 0.15

    ax.set_xlim(min(x_coords) - margin_x, max(x_coords) + margin_x)
    ax.set_ylim(min(y_coords) - margin_y, max(y_coords) + margin_y)

    ax.set_title(f"Scenario {scenario_name} - Interference Graph "
                 f"(N={N}, K={K}, seed={seed})",
                 fontsize=12, fontweight='bold')
    ax.axis('off')

    # [FIX-LAYOUT] Marges explicites + fig.savefig (le canvas est deja attache).
    fig.subplots_adjust(top=0.92, bottom=0.05, left=0.05, right=0.95)
    fig.savefig(str(e1_fig_dir / "interference_graph.png"), dpi=300)
    print("[INFO] Figure E1/interference_graph.png saved.")

    # 2. Matrix W Visualization
    # [FIX-LAYOUT] Figure() + positions en coordonnees figure via add_axes.
    # La colorbar utilise une cax dediee, ce qui evite tout conflit avec
    # un eventuel moteur de layout.
    fig, canvas = _new_figure((8, 6))

    # Axes principal : position explicite [left, bottom, w, h]
    ax = fig.add_axes([0.12, 0.12, 0.70, 0.75])
    im = ax.imshow(W, cmap='Reds', interpolation='nearest', vmin=0, vmax=4)

    ax.set_xticks(np.arange(N))
    ax.set_yticks(np.arange(N))
    ax.set_xticklabels([str(i) for i in range(N)], fontsize=10)
    ax.set_yticklabels([str(i) for i in range(N)], fontsize=10)

    for i in range(N):
        for j in range(N):
            if W[i, j] > 0:
                text_color = "white" if W[i, j] >= 2 else "black"
                ax.text(j, i, int(W[i, j]), ha='center', va='center',
                        color=text_color, fontsize=10, fontweight='bold')

    # Axes dedie exclusivement a la colorbar (position fixe sur la droite)
    cax = fig.add_axes([0.84, 0.12, 0.03, 0.75])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Intensite de couplage W_ij", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(f"Scenario {scenario_name} - Weight Matrix W (N={N}, seed={seed})",
                 fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Cellule j", fontsize=11)
    ax.set_ylabel("Cellule i", fontsize=11)

    fig.savefig(str(e1_fig_dir / "matrix_W.png"), dpi=300)
    print("[INFO] Figure E1/matrix_W.png saved.")

    # Helper functions for colored graphs
    def draw_colored_graph(ax, x, title):
        node_colors = [colors[c] for c in x]
        nx.draw_networkx_nodes(G, pos_dict, ax=ax, node_color=node_colors,
                               node_size=500, edgecolors='black', linewidths=1)
        nx.draw_networkx_edges(G, pos_dict, ax=ax, edge_color='gray', width=2)
        nx.draw_networkx_labels(G, pos_dict, ax=ax, font_size=10, font_weight='bold')
        ax.set_title(title, fontsize=12)
        ax.axis('off')

    def save_colored_graph(method_name, x, fig_dir, subfolder, label_suffix="",
                           file_stem=None, formats=("png",), figure_title=None,
                           axis_title=""):
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        # Combine fig.legend global + fig.suptitle + subplots_adjust : c'etait
        # le pattern le plus sensible au moteur de layout (bug E2 d'origine).
        fig, canvas = _new_figure((8, 6))
        ax = fig.add_subplot(111)
        title = f"{method_name}{label_suffix}"
        # Titre court imposé : une ligne principale, le détail en sous-titre
        draw_colored_graph(ax, x, axis_title if figure_title else title)

        x_coords_col = [p[0] for p in positions]
        y_coords_col = [p[1] for p in positions]
        margin_x_col = (max(x_coords_col) - min(x_coords_col)) * 0.15 if len(x_coords_col) > 1 else 10.0
        margin_y_col = (max(y_coords_col) - min(y_coords_col)) * 0.15 if len(y_coords_col) > 1 else 10.0
        ax.set_xlim(min(x_coords_col) - margin_x_col, max(x_coords_col) + margin_x_col)
        ax.set_ylim(min(y_coords_col) - margin_y_col, max(y_coords_col) + margin_y_col)

        legend_elements = [Patch(facecolor=colors[c], edgecolor='black',
                                 label=f'Channel {c}') for c in range(K)]
        fig.legend(handles=legend_elements, loc='lower center', ncol=K,
                   fontsize=10, bbox_to_anchor=(0.5, 0.02))
        default_title = f"E1 - {fig_dir.name} - {title} - S1 (N={N}, K={K}, seed={seed})"
        fig.suptitle(figure_title or default_title,
                     fontsize=13, fontweight='bold', y=0.97)

        # Marges explicites : bottom eleve pour accueillir la legende
        fig.subplots_adjust(top=0.90, bottom=0.14, left=0.05, right=0.95)

        stem = file_stem or (f"{method_name.lower().replace(' ', '_')}"
                             f"{label_suffix.replace(' ', '_').replace('(', '').replace(')', '')}")
        for extension in formats:
            filename = f"{stem}.{extension}"
            fig.savefig(str(fig_dir / subfolder / filename), dpi=300)
            print(f"[INFO] Figure E1/{subfolder}/{filename} saved.")

    models = [
        {"name": "cochannel", "M": None, "suffix": " (co-channel)", "folder": "cochannel"},
        {"name": "adjacent", "M": create_channel_interference_matrix(K),
         "suffix": " (adjacent)", "folder": "adjacent"}
    ]

    for model in models:
        M = model["M"]
        suffix = model["suffix"]
        folder = model["folder"]
        model_fig_dir = e1_fig_dir / folder
        model_csv_dir = e1_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        # seed : graine de topologie (S1, instance 1) ; aléa algorithmique séparé
        np.random.seed(config.algorithm_seed(seed))
        x_rand = random_allocation(N, K)
        x_greedy = greedy_allocation(N, K, W, M=M)
        x_dsatur = dsatur_allocation(N, K, W, M=M)

        x_bd_final, history_bd, _, n_cci, n_aci, best_sweep = bdcenn_allocation(
            N, K, W, M=M,
            num_restarts=config.NUM_RESTARTS,
            max_sweeps=config.MAX_SWEEPS_BD,
            random_order=config.RANDOM_ORDER,
            seed=config.algorithm_seed(seed),
            verbose=False
        )
        x_bd_initial = history_bd[0][2]

        results = {}
        for name, x_arr in [("Random", x_rand), ("Greedy", x_greedy),
                            ("DSATUR", x_dsatur), ("BD-CeNN_initial", x_bd_initial),
                            ("BD-CeNN_final", x_bd_final)]:
            cost = _compute_cost(x_arr, W, M)
            c_cci, c_aci, c_tot = _compute_all_conflicts(x_arr, W, M)
            results[name] = {
                "cost": cost,
                "conflicts_cci": c_cci,
                "conflicts_aci": c_aci,
                "conflicts_total": c_tot,
                "used_channels": len(set(x_arr)),
                "assignment": _assignment_json(x_arr),
            }

        save_colored_graph("Random", x_rand, e1_fig_dir, folder, suffix)
        save_colored_graph("Greedy", x_greedy, e1_fig_dir, folder, suffix)
        save_colored_graph("DSATUR", x_dsatur, e1_fig_dir, folder, suffix)
        save_colored_graph("BD-CeNN initial", x_bd_initial, e1_fig_dir, folder,
                           suffix + " (initial)")
        save_colored_graph("BD-CeNN final", x_bd_final, e1_fig_dir, folder,
                           suffix + " (final)")

        df_cell_channels = pd.DataFrame({
            "Cell": list(range(N)),
            "Random": x_rand,
            "Greedy": x_greedy,
            "DSATUR": x_dsatur,
            "BD-CeNN_initial": x_bd_initial,
            "BD-CeNN_final": x_bd_final,
            "seed": seed
        })
        df_cell_channels.to_csv(str(model_csv_dir / "cell_channels.csv"), index=False)
        print(f"[SUCCESS] CSV E1/{folder}/cell_channels.csv saved.")

        df_metrics = pd.DataFrame([
            {
                "Method": name,
                "Cout": v["cost"],
                "conflicts_cci": v["conflicts_cci"],
                "conflicts_aci": v["conflicts_aci"],
                "conflicts_total": v["conflicts_total"],
                "used_channels": v["used_channels"],
                "seed": seed,
                "assignment": v["assignment"],
                **_w_provenance(scenario_name, N, K, seed),
            }
            for name, v in results.items()
        ])
        df_metrics = _annotate_metadata(df_metrics, scenario_name, folder)
        df_metrics.to_csv(str(model_csv_dir / "method_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E1", scenario_name, folder, topology_seeds=str(seed))
        print(f"[SUCCESS] CSV E1/{folder}/method_metrics.csv saved.")

        # Référence exacte : une allocation optimale de l'instance affichée, puis
        # écart des quatre méthodes à l'optimum sur les 30 topologies de S1
        cost_exact, n_exact, x_exact, _ = _exhaustive_optimum(W, K, M)
        save_colored_graph("Optimum exact", x_exact, e1_fig_dir, folder,
                           file_stem="optimum_exact", formats=("png", "pdf"),
                           figure_title=(f"Optimum exact - S1, "
                                         f"{config.INTERFERENCE_MODE_LABELS[folder]}"),
                           axis_title=(f"J* = {cost_exact:.2f}, une des {n_exact} "
                                       f"allocations optimales (seed {seed})"))
        _e1_exact_reference(folder, M, model_csv_dir, model_fig_dir)

    _validate_if_available("E1")
    print("[SUCCESS] Experiment E1 completed.")


# ============================================================================
# E2 - FACTORIAL RUN  [FIX-LAYOUT] deja migre
# ============================================================================
def run_experiment_E2(verbose=False):
    """
    E2 - Factorial runtime comparison over multiple settings.
    Studies the sensitivity profile of N, K, and density across algorithms.

    Note de mise en page : les figures 2x2 avec fig.legend + fig.suptitle
    utilisent le pattern Figure() + FigureCanvasAgg() + set_layout_engine('none')
    avec positions explicites via add_axes(), ce qui garantit l'absence de
    chevauchement et de page blanche.
    """
    plt.close('all')
    sc_instances = {}
    for sc_name in ["S2", "S3"]:
        inst = all_instances.get(sc_name, {})
        if not inst:
            print(f"[ERROR] Scenario {sc_name} missing from database.")
            return
        sc_instances[sc_name] = inst

    seeds = sorted([int(s) for s in list(sc_instances["S2"].keys()) if s.isdigit()])

    configs = [
        {"N": 30, "K": 4, "scenario": "S2", "area": 150},
        {"N": 30, "K": 6, "scenario": "S2", "area": 150},
        {"N": 50, "K": 4, "scenario": "S3", "area": 200},
        {"N": 50, "K": 6, "scenario": "S3", "area": 200}
    ]

    density_configs = [
        {"label": "Low", "threshold": 30},
        {"label": "Medium", "threshold": 50},
        {"label": "High", "threshold": 70}
    ]

    e2_fig_dir = config.FIGURES_DIR / "E2"
    e2_csv_dir = config.CSV_DIR / "E2"
    os.makedirs(e2_fig_dir, exist_ok=True)
    os.makedirs(e2_csv_dir, exist_ok=True)
    _warmup_solvers()

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    methods = {
        "Random": random_allocation,
        "Greedy": greedy_allocation,
        "DSATUR": dsatur_allocation,
        "BD-CeNN": bdcenn_allocation
    }

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e2_fig_dir / folder
        model_csv_dir = e2_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []

        for cfg in configs:
            N = cfg["N"]
            K = cfg["K"]
            sc_name = cfg["scenario"]
            inst_sc = sc_instances[sc_name]

            for dens in density_configs:
                th = dens["threshold"]
                label = dens["label"]
                M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

                for seed in seeds:
                    inst = inst_sc.get(str(seed))
                    if inst is None:
                        continue
                    positions = np.array(inst["positions"])
                    W = np.zeros((N, N))
                    for i in range(N):
                        for j in range(i+1, N):
                            dist = np.linalg.norm(positions[i] - positions[j])
                            if dist < th * 0.4:
                                w = 4
                            elif dist < th * 0.65:
                                w = 2
                            elif dist < th:
                                w = 1
                            else:
                                w = 0
                            W[i, j] = w
                            W[j, i] = w

                    for method_name, method_func in methods.items():
                        # Graine appariée ; temps = médiane de TIMING_REPEATS
                        # exécutions identiques, allocation de la première
                        algo_seed = config.algorithm_seed(seed)
                        x, n_sweeps, total_sweeps, elapsed = _timed_method_run(
                        method_name, method_func, N, K, W, M, algo_seed
                        )

                        cost = _compute_cost(x, W, M)
                        c_cci, c_aci, c_tot = _compute_all_conflicts(x, W, M)

                        raw_data.append({
                            "N": N,
                            "K": K,
                            "scenario": sc_name,
                            "density_label": label,
                            "threshold": th,
                            "seed": seed,
                            "method": method_name,
                            "cost": cost,
                            "conflicts_cci": c_cci,
                            "conflicts_aci": c_aci,
                            "conflicts_total": c_tot,
                            "used_channels": len(set(x)),
                            "time": elapsed,
                            "time_repeats": TIMING_REPEATS,
                            "n_sweeps": n_sweeps,
                            # Sweeps cumulés des R restarts : travail total couvert par la mesure de temps
                            "total_sweeps_all_restarts": total_sweeps,
                            "assignment": _assignment_json(x),
                            **_w_provenance(sc_name, N, K, seed, source="positions",
                                            threshold=th),
                        })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), "S2/S3", model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E2", "S2/S3", model_name,
                            timing_repeats=TIMING_REPEATS)
        print(f"[SUCCESS] CSV E2/{folder}/raw_metrics.csv saved.")

        summary = df_raw.groupby(["N", "K", "density_label", "threshold", "method"]).agg({
            "cost": ["mean", "std", "min", "max", "median"],
            "conflicts_cci": ["mean", "std", "min", "max", "median"],
            "conflicts_aci": ["mean", "std", "min", "max", "median"],
            "conflicts_total": ["mean", "std", "min", "max", "median"],
            "used_channels": ["mean", "std", "min", "max", "median"],
            "time": ["mean", "std", "min", "max", "median"],
            "n_sweeps": ["mean", "std", "min", "max", "median"],
            "total_sweeps_all_restarts": ["mean", "std", "min", "max", "median"]
        }).reset_index()

        summary.columns = [
            'N', 'K', 'density_label', 'threshold', 'method',
            'cost_mean', 'cost_std', 'cost_min', 'cost_max', 'cost_median',
            'conflicts_cci_mean', 'conflicts_cci_std', 'conflicts_cci_min', 'conflicts_cci_max', 'conflicts_cci_median',
            'conflicts_aci_mean', 'conflicts_aci_std', 'conflicts_aci_min', 'conflicts_aci_max', 'conflicts_aci_median',
            'conflicts_total_mean', 'conflicts_total_std', 'conflicts_total_min', 'conflicts_total_max', 'conflicts_total_median',
            'used_channels_mean', 'used_channels_std', 'used_channels_min', 'used_channels_max', 'used_channels_median',
            'time_mean', 'time_std', 'time_min', 'time_max', 'time_median',
            'n_sweeps_mean', 'n_sweeps_std', 'n_sweeps_min', 'n_sweeps_max', 'n_sweeps_median',
            'total_sweeps_all_restarts_mean', 'total_sweeps_all_restarts_std',
            'total_sweeps_all_restarts_min', 'total_sweeps_all_restarts_max',
            'total_sweeps_all_restarts_median'
        ]

        # Durées en secondes pleine précision (ms au PDF) ; compteurs traités à part
        for col in summary.columns[5:]:
            if not col.startswith("time_") and not col.startswith(_COUNTER_PREFIXES):
                summary[col] = summary[col].round(1)
        summary = _round_counter_stats(summary)

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False)
        print(f"[SUCCESS] CSV E2/{folder}/summary_metrics.csv saved.")

        # ---- Figures ----
        metrics_to_plot = [
            ('cost', 'Mean Global Cost J(x)'),
            ('conflicts_total', 'Mean Conflicted Links'),
            ('used_channels', 'Mean Channels Used'),
            ('time', "Temps d'exécution médian (ms, échelle log)")
        ]

        # Quartiles des temps par configuration, sur les médianes par topologie
        time_quartiles = (df_raw.groupby(["N", "K", "density_label", "method"])["time"]
                          .quantile([0.25, 0.75]).unstack())

        subplots_config = [
            (30, 4, "N=30, K=4"),
            (30, 6, "N=30, K=6"),
            (50, 4, "N=50, K=4"),
            (50, 6, "N=50, K=6")
        ]

        method_colors = {
            'Random': 'royalblue',
            'Greedy': 'forestgreen',
            'DSATUR': 'darkorange',
            'BD-CeNN': 'firebrick'
        }

        for metric_col, ylabel in metrics_to_plot:
            # [FIX-LAYOUT] Figure() + FigureCanvasAgg() : figure hors pyplot.
            fig, canvas = _new_figure((14, 10))

            # Positions en coordonnees figure [left, bottom, width, height]
            positions = [
                (0.07, 0.54, 0.41, 0.34),  # haut-gauche   : N=30, K=4
                (0.55, 0.54, 0.41, 0.34),  # haut-droite   : N=30, K=6
                (0.07, 0.13, 0.41, 0.34),  # bas-gauche    : N=50, K=4
                (0.55, 0.13, 0.41, 0.34),  # bas-droite    : N=50, K=6
            ]
            axes_flat = [fig.add_axes(pos) for pos in positions]

            for ax, (N, K, title) in zip(axes_flat, subplots_config):
                sub = summary[(summary['N'] == N) & (summary['K'] == K)]
                if sub.empty:
                    ax.set_title(f"{title} (No Data)")
                    ax.axis('off')
                    continue

                density_order = ["Low", "Medium", "High"]
                # Temps : médiane et intervalle interquartile, robustes aux pics isolés
                center_stat = 'median' if metric_col == 'time' else 'mean'
                pivot_mean = sub.pivot(
                    index='density_label', columns='method',
                    values=f'{metric_col}_{center_stat}'
                ).reindex(density_order)
                pivot_std = sub.pivot(
                    index='density_label', columns='method',
                    values=f'{metric_col}_std'
                ).reindex(density_order)

                x = np.arange(len(density_order))
                width = 0.2
                for i, method in enumerate(methods.keys()):
                    if method not in pivot_mean.columns:
                        continue
                    # Durées en secondes dans le CSV, tracées en ms
                    scale = 1e3 if metric_col == 'time' else 1.0
                    means = pivot_mean[method].fillna(0).values * scale
                    if metric_col == 'time':
                        quartiles = time_quartiles.reindex(
                            [(N, K, d, method) for d in density_order])
                        q_low = quartiles[0.25].fillna(0).values * scale
                        q_high = quartiles[0.75].fillna(0).values * scale
                        errors = [np.clip(means - q_low, 0, None),
                                  np.clip(q_high - means, 0, None)]
                    else:
                        errors = pivot_std[method].fillna(0).values * scale
                    offset = (i - 1.5) * width
                    ax.bar(x + offset, means, width, yerr=errors,
                           capsize=3, label=method,
                           color=method_colors[method], alpha=0.8)

                ax.set_xticks(x)
                ax.set_xticklabels(density_order, fontsize=10)
                ax.set_title(title, fontsize=11, fontweight='bold')
                ax.set_ylabel(ylabel, fontsize=10)
                ax.grid(axis='y', linestyle='--', alpha=0.3)
                if metric_col == 'used_channels':
                    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                if metric_col == 'time':
                    # Baselines et BD-CeNN séparés de plusieurs ordres de grandeur
                    ax.set_yscale('log')

            handles, labels = axes_flat[0].get_legend_handles_labels()
            fig.legend(
                handles, labels,
                loc='lower center',
                ncol=len(methods),
                fontsize=10,
                bbox_to_anchor=(0.5, 0.005),
                frameon=False
            )

            fig.suptitle(
                f"E2 - {ylabel} Evaluation - {model_name}",
                fontsize=14, fontweight='bold', y=0.96
            )

            fname = f"E2_{metric_col}_{model_name}.png"
            fig.savefig(str(model_fig_dir / fname), dpi=300)
            print(f"[INFO] Figure E2/{folder}/{fname} saved.")

    _validate_if_available("E2")
    print("[SUCCESS] Experiment E2 completed.")


# ============================================================================
# E3 - SPECTRUM SCALING (K-SENSITIVITY)
# ============================================================================
def run_experiment_E3(verbose=False):
    plt.close('all')
    scenario_name = "S4"
    instances = all_instances.get(scenario_name, {})
    if not instances:
        print(f"[ERROR] Scenario {scenario_name} missing from database."); return

    first_inst = list(instances.values())[0]
    N = first_inst["N"]
    K_values = [2, 3, 4, 6, 8]
    seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

    e3_fig_dir = config.FIGURES_DIR / "E3"
    e3_csv_dir = config.CSV_DIR / "E3"
    os.makedirs(e3_fig_dir, exist_ok=True)
    os.makedirs(e3_csv_dir, exist_ok=True)

    models = [
        {"name": "cochannel", "suffix": "_co", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "suffix": "_adj", "M": None, "folder": "adjacent"}
    ]

    methods = {
        "Random": random_allocation,
        "Greedy": greedy_allocation,
        "DSATUR": dsatur_allocation,
        "BD-CeNN": bdcenn_allocation
    }

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e3_fig_dir / folder
        model_csv_dir = e3_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []

        for K in K_values:
            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

            for seed in seeds:
                inst = instances.get(str(seed))
                if inst is None:
                    continue
                W = np.array(inst["W"])

                for method_name, method_func in methods.items():
                    if method_name == "Random":
                        np.random.seed(config.algorithm_seed(seed))
                        x = method_func(N, K)
                    elif method_name == "Greedy":
                        np.random.seed(config.algorithm_seed(seed))
                        order = np.random.permutation(N).tolist()
                        x = method_func(N, K, W, order=order, M=M)
                    elif method_name == "DSATUR":
                        x = method_func(N, K, W, M=M)
                    else:
                        x, _, _, _, _, _ = method_func(
                            N, K, W, M=M,
                            num_restarts=config.NUM_RESTARTS,
                            max_sweeps=config.MAX_SWEEPS_BD,
                            random_order=config.RANDOM_ORDER,
                            seed=config.algorithm_seed(seed),
                            verbose=False
                        )

                    cost = _compute_cost(x, W, M)
                    c_cci, c_aci, c_tot = _compute_all_conflicts(x, W, M)

                    raw_data.append({
                        "K": K,
                        "seed": seed,
                        "method": method_name,
                        "cost": cost,
                        "conflicts_cci": c_cci,
                        "conflicts_aci": c_aci,
                        "conflicts_total": c_tot,
                        "used_channels": len(set(x)),
                        "assignment": _assignment_json(x),
                        # W de S4 indépendante de K : seule M dépend du K de la ligne
                        **_w_provenance(scenario_name, N, K, seed),
                    })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), scenario_name, model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E3", scenario_name, model_name)
        print(f"[SUCCESS] CSV E3/{folder}/raw_metrics.csv saved.")

        summary = df_raw.groupby(["K", "method"]).agg({
            "cost": ["mean", "std", "min", "max", "median"],
            "conflicts_cci": ["mean", "std", "min", "max", "median"],
            "conflicts_aci": ["mean", "std", "min", "max", "median"],
            "conflicts_total": ["mean", "std", "min", "max", "median"],
            "used_channels": ["mean", "std", "min", "max", "median"]
        })

        # Aplatissement des colonnes multi-niveaux vers la nomenclature du projet
        summary.columns = [
            f"{col}_{stat}" for col, stat in summary.columns
        ]
        summary = summary.reset_index()

        # Coûts au dixième ; compteurs traités à part
        for col in summary.columns[2:]:
            if not col.startswith(_COUNTER_PREFIXES):
                summary[col] = summary[col].round(1)
        summary = _round_counter_stats(summary)

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False)
        print(f"[SUCCESS] CSV E3/{folder}/summary_metrics.csv saved.")

        pivot_cost = summary.pivot(index='K', columns='method', values=['cost_mean', 'cost_std'])
        pivot_conflicts = summary.pivot(index='K', columns='method',
                                        values=['conflicts_total_mean', 'conflicts_total_std'])

        method_colors = {'Random': 'royalblue', 'Greedy': 'forestgreen',
                         'DSATUR': 'darkorange', 'BD-CeNN': 'firebrick'}
        method_markers = {'Random': 'o', 'Greedy': 's', 'DSATUR': '^', 'BD-CeNN': 'D'}

        # ---- Figure 1 : Cost vs K ----
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig1, canvas1 = _new_figure((10, 6))
        ax1 = fig1.add_subplot(111)

        for method in methods.keys():
            means = pivot_cost[('cost_mean', method)].values
            stds = pivot_cost[('cost_std', method)].values
            ax1.errorbar(K_values, means, yerr=stds,
                         label=method, color=method_colors[method],
                         marker=method_markers[method],
                         capsize=5, linewidth=2, markersize=8)

        ax1.set_xlabel("Nombre de canaux K", fontsize=12)
        ax1.set_ylabel("Coût global moyen J(x)", fontsize=12)
        ax1.set_title(f"E3 - Impact de K sur le coût moyen - {model_name}",
                      fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.3)
        fig1.subplots_adjust(top=0.92, bottom=0.10, left=0.09, right=0.97)
        fig1.savefig(str(model_fig_dir / f"cost_vs_K_{model_name}.png"), dpi=300)
        print(f"[INFO] Figure E3/{folder}/cost_vs_K_{model_name}.png saved.")

        # ---- Figure 2 : Conflicts vs K ----
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig2, canvas2 = _new_figure((10, 6))
        ax2 = fig2.add_subplot(111)

        for method in methods.keys():
            means = pivot_conflicts[('conflicts_total_mean', method)].values
            stds = pivot_conflicts[('conflicts_total_std', method)].values
            ax2.errorbar(K_values, means, yerr=stds,
                         label=method, color=method_colors[method],
                         marker=method_markers[method],
                         capsize=5, linewidth=2, markersize=8)

        ax2.set_xlabel("Nombre de canaux K", fontsize=12)
        ax2.set_ylabel("Conflits totaux moyens", fontsize=12)
        ax2.set_title(f"E3 - Impact de K sur les conflits moyens - {model_name}",
                      fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.3)
        fig2.subplots_adjust(top=0.92, bottom=0.10, left=0.09, right=0.97)
        fig2.savefig(str(model_fig_dir / f"conflicts_vs_K_{model_name}.png"), dpi=300)
        print(f"[INFO] Figure E3/{folder}/conflicts_vs_K_{model_name}.png saved.")

    _validate_if_available("E3")
    print("[SUCCESS] Experiment E3 completed.")


# ============================================================================
# E4 - IMPACT DE LA DENSITÉ
# ============================================================================
def run_experiment_E4(verbose=False):
    plt.close('all')
    scenario_name = "S3"
    instances = all_instances.get(scenario_name, {})
    if not instances:
        print(f"[ERROR] Scenario {scenario_name} missing from database."); return

    first_inst = list(instances.values())[0]
    N = first_inst["N"]
    K = first_inst["K"]
    density_configs = [
        {"label": "Low", "threshold": 30},
        {"label": "Medium", "threshold": 50},
        {"label": "High", "threshold": 70}
    ]

    seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

    e4_fig_dir = config.FIGURES_DIR / "E4"
    e4_csv_dir = config.CSV_DIR / "E4"
    os.makedirs(e4_fig_dir, exist_ok=True)
    os.makedirs(e4_csv_dir, exist_ok=True)
    _warmup_solvers()

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    methods = {
        "Random": random_allocation,
        "Greedy": greedy_allocation,
        "DSATUR": dsatur_allocation,
        "BD-CeNN": bdcenn_allocation
    }

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e4_fig_dir / folder
        model_csv_dir = e4_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []

        for dens in density_configs:
            th = dens["threshold"]
            label = dens["label"]

            for seed in seeds:
                inst = instances.get(str(seed))
                if inst is None:
                    continue
                positions = np.array(inst["positions"])
                W = np.zeros((N, N))
                for i in range(N):
                    for j in range(i+1, N):
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < th * 0.4:
                            w = 4
                        elif dist < th * 0.65:
                            w = 2
                        elif dist < th:
                            w = 1
                        else:
                            w = 0
                        W[i, j] = w
                        W[j, i] = w

                M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

                for method_name, method_func in methods.items():
                    # Graine appariée ; temps = médiane de TIMING_REPEATS
                    # exécutions identiques, allocation de la première
                    algo_seed = config.algorithm_seed(seed)
                    x, n_sweeps, total_sweeps, elapsed = _timed_method_run(
                    method_name, method_func, N, K, W, M, algo_seed
                    )

                    cost = _compute_cost(x, W, M)
                    c_cci, c_aci, c_tot = _compute_all_conflicts(x, W, M)

                    raw_data.append({
                        "density_label": label,
                        "threshold": th,
                        "seed": seed,
                        "method": method_name,
                        "cost": cost,
                        "conflicts_cci": c_cci,
                        "conflicts_aci": c_aci,
                        "conflicts_total": c_tot,
                        "used_channels": len(set(x)),
                        "time": elapsed,
                        "time_repeats": TIMING_REPEATS,
                        "n_sweeps": n_sweeps,
                        # Sweeps cumulés des R restarts : travail total couvert par la mesure de temps
                        "total_sweeps_all_restarts": total_sweeps,
                        "assignment": _assignment_json(x),
                        **_w_provenance(scenario_name, N, K, seed, source="positions",
                                        threshold=th),
                    })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), scenario_name, model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E4", scenario_name, model_name,
                            timing_repeats=TIMING_REPEATS)
        print(f"[SUCCESS] CSV E4/{folder}/raw_metrics.csv saved.")

        summary = df_raw.groupby(["density_label", "threshold", "method"]).agg({
            "cost": ["mean", "std", "min", "max", "median"],
            "conflicts_cci": ["mean", "std", "min", "max", "median"],
            "conflicts_aci": ["mean", "std", "min", "max", "median"],
            "conflicts_total": ["mean", "std", "min", "max", "median"],
            "used_channels": ["mean", "std", "min", "max", "median"],
            "time": ["mean", "std", "min", "max", "median"],
            "n_sweeps": ["mean", "std", "min", "max", "median"],
            "total_sweeps_all_restarts": ["mean", "std", "min", "max", "median"]
        }).reset_index()

        summary.columns = [
            'density_label', 'threshold', 'method',
            'cost_mean', 'cost_std', 'cost_min', 'cost_max', 'cost_median',
            'conflicts_cci_mean', 'conflicts_cci_std', 'conflicts_cci_min',
            'conflicts_cci_max', 'conflicts_cci_median',
            'conflicts_aci_mean', 'conflicts_aci_std', 'conflicts_aci_min',
            'conflicts_aci_max', 'conflicts_aci_median',
            'conflicts_total_mean', 'conflicts_total_std', 'conflicts_total_min',
            'conflicts_total_max', 'conflicts_total_median',
            'used_channels_mean', 'used_channels_std', 'used_channels_min',
            'used_channels_max', 'used_channels_median',
            'time_mean', 'time_std', 'time_min', 'time_max', 'time_median',
            'n_sweeps_mean', 'n_sweeps_std', 'n_sweeps_min', 'n_sweeps_max', 'n_sweeps_median',
            'total_sweeps_all_restarts_mean', 'total_sweeps_all_restarts_std',
            'total_sweeps_all_restarts_min', 'total_sweeps_all_restarts_max',
            'total_sweeps_all_restarts_median'
        ]

        # Durées en secondes pleine précision (ms au PDF) ; compteurs traités à part
        for col in summary.columns[3:]:
            if not col.startswith("time_") and not col.startswith(_COUNTER_PREFIXES):
                summary[col] = summary[col].round(1)
        summary = _round_counter_stats(summary)

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False)
        print(f"[SUCCESS] CSV E4/{folder}/summary_metrics.csv saved.")

        pivot_cost = summary.pivot(index='threshold', columns='method',
                                   values=['cost_mean', 'cost_std'])
        x_vals = sorted(summary['threshold'].unique())
        density_labels = [d["label"] for d in density_configs]

        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        # Cas sensible : combine ax.twiny() + ax.legend() + marges explicites.
        # On utilise add_axes() pour fixer la position en coordonnees figure,
        # ce qui empeche tout moteur de layout de recalculer les marges.
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_axes([0.09, 0.22, 0.88, 0.68])  # bottom=0.22 pour twiny
        method_colors = {'Random': 'royalblue', 'Greedy': 'forestgreen',
                         'DSATUR': 'darkorange', 'BD-CeNN': 'firebrick'}
        method_markers = {'Random': 'o', 'Greedy': 's', 'DSATUR': '^', 'BD-CeNN': 'D'}

        for method in methods.keys():
            means = pivot_cost[('cost_mean', method)].values
            stds = pivot_cost[('cost_std', method)].values
            ax.errorbar(x_vals, means, yerr=stds,
                        label=method, color=method_colors[method],
                        marker=method_markers[method],
                        capsize=5, linewidth=2, markersize=8)

        ax.set_xlabel("Seuil d'interférence (threshold) - Densité croissante", fontsize=12)
        ax.set_ylabel("Coût global moyen J(x)", fontsize=12)
        ax.set_title(f"E4 - Impact de la densité sur le coût moyen - {model_name}",
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x_vals)
        ax.set_xticklabels([f"{th}" for th in x_vals])

        ax2 = ax.twiny()
        ax2.set_xticks(x_vals)
        ax2.set_xticklabels(density_labels)
        ax2.set_xlabel("Niveau de densité")
        ax2.xaxis.set_label_position('bottom')
        ax2.xaxis.tick_bottom()
        ax2.xaxis.set_ticks_position('bottom')
        ax2.spines['bottom'].set_position(('outward', 40))

        ax.legend(loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.3)
        # [FIX-LAYOUT] subplots_adjust supprime : position deja fixee par add_axes.
        fig.savefig(str(model_fig_dir / f"cost_vs_density_{model_name}.png"), dpi=300)

        # ---- Figure 2 : temps d'exécution vs densité (médiane, IQR, échelle log) ----
        time_quartiles = (df_raw.groupby(["threshold", "method"])["time"]
                          .quantile([0.25, 0.75]).unstack())
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_axes([0.10, 0.14, 0.87, 0.76])
        for method in methods.keys():
            sub = summary[summary['method'] == method].set_index('threshold').reindex(x_vals)
            centers = sub['time_median'].values * 1e3
            quartiles = time_quartiles.reindex([(th, method) for th in x_vals])
            yerr = [np.clip(centers - quartiles[0.25].values * 1e3, 0, None),
                    np.clip(quartiles[0.75].values * 1e3 - centers, 0, None)]
            ax.errorbar(x_vals, centers, yerr=yerr, label=method,
                        color=method_colors[method], marker=method_markers[method],
                        capsize=5, linewidth=2, markersize=8)
        # Baselines et BD-CeNN séparés de plusieurs ordres de grandeur
        ax.set_yscale('log')
        ax.set_xticks(x_vals)
        ax.set_xticklabels([f"{th}\n({lbl})" for th, lbl in zip(x_vals, density_labels)])
        ax.set_xlabel("Seuil d'interférence (threshold) - Densité croissante", fontsize=12)
        ax.set_ylabel("Temps d'exécution médian (ms, échelle log)", fontsize=12)
        ax.set_title(f"E4 - Impact de la densité sur le temps d'exécution - {model_name}",
                     fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, linestyle='--', alpha=0.3)
        fname = f"time_vs_density_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E4/{folder}/{fname} saved.")

    _validate_if_available("E4")
    print("[SUCCESS] Experiment E4 completed.")


# ============================================================================
# E5 - CONVERGENCE DYNAMICS
# ============================================================================
def run_experiment_E5(verbose=False):
    plt.close('all')
    scenarios_to_run = ["S2", "S3"]
    horizon = config.MAX_SWEEPS_BD

    e5_fig_dir = config.FIGURES_DIR / "E5"
    e5_csv_dir = config.CSV_DIR / "E5"
    os.makedirs(e5_fig_dir, exist_ok=True)
    os.makedirs(e5_csv_dir, exist_ok=True)

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e5_fig_dir / folder
        model_csv_dir = e5_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        scenario_trajectories = {}
        scenario_sweeps = {}
        scenario_cost_initial = {}
        scenario_cost_final = {}
        raw_rows = []

        for scenario_name in scenarios_to_run:
            instances = all_instances.get(scenario_name, {})
            if not instances:
                print(f"[ERROR] Scenario {scenario_name} missing from database."); continue

            first_inst = list(instances.values())[0]
            N, K = first_inst["N"], first_inst["K"]
            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
            seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

            trajectories_matrix = np.zeros((len(seeds), horizon + 1))
            sweeps_per_seed = []
            cost_initial_per_seed = []
            cost_final_per_seed = []

            print(f"[INFO] E5 - Scenario {scenario_name} ({model_name}): "
                  f"evaluating convergence on 30 certified topologies...")

            for idx, seed in enumerate(seeds):
                inst = instances.get(str(seed))
                if inst is None: continue
                W = np.array(inst["W"])

                x_final, history, elapsed, _, _, best_sweep = bdcenn_allocation(
                    N, K, W, M=M,
                    num_restarts=config.NUM_RESTARTS,
                    max_sweeps=horizon,
                    random_order=config.RANDOM_ORDER,
                    seed=config.algorithm_seed(seed),
                    verbose=False
                )

                # Une ligne brute par (scénario, seed) : base du recalcul indépendant
                n_cci_f, n_aci_f, n_tot_f = _compute_all_conflicts(x_final, W, M)
                raw_rows.append({
                    "seed": seed,
                    "cost_final": _compute_cost(x_final, W, M),
                    "conflicts_cci": n_cci_f,
                    "conflicts_aci": n_aci_f,
                    "conflicts_total": n_tot_f,
                    "n_sweeps": best_sweep,
                    "assignment": _assignment_json(x_final),
                    **_w_provenance(scenario_name, N, K, seed),
                })

                raw_trajectory = [entry[1] for entry in history]
                actual_length = len(raw_trajectory)

                if actual_length > 0:
                    cost_initial = raw_trajectory[0]
                    cost_final = raw_trajectory[-1]

                    filled = np.zeros(horizon + 1)
                    for t in range(horizon + 1):
                        filled[t] = raw_trajectory[t] if t < len(raw_trajectory) else raw_trajectory[-1]
                    trajectories_matrix[idx, :] = filled

                    sweeps_per_seed.append(best_sweep)
                    cost_initial_per_seed.append(cost_initial)
                    cost_final_per_seed.append(cost_final)

            scenario_trajectories[scenario_name] = {
                "mean": np.mean(trajectories_matrix, axis=0),
                "std": np.std(trajectories_matrix, axis=0, ddof=1),
                "N": N, "K": K}
            scenario_sweeps[scenario_name] = np.array(sweeps_per_seed)
            scenario_cost_initial[scenario_name] = np.array(cost_initial_per_seed)
            scenario_cost_final[scenario_name] = np.array(cost_final_per_seed)

        # ---- Figure 1 : Convergence curves ----
        for scenario_name in scenarios_to_run:
            if scenario_name not in scenario_trajectories: continue
            data = scenario_trajectories[scenario_name]
            # [FIX-LAYOUT] Figure() au lieu de plt.figure().
            fig, canvas = _new_figure((10, 6))
            ax = fig.add_subplot(111)
            iters = np.arange(horizon + 1)
            ax.plot(iters, data["mean"], color='firebrick', linewidth=2.5,
                    label='Cout moyen J(t)', zorder=3)
            ax.fill_between(iters, data["mean"] - data["std"],
                            data["mean"] + data["std"],
                            color='firebrick', alpha=0.20,
                            label='Plus ou moins 1 SD')
            ax.set_xlabel("Sweeps (balayages complets)", fontsize=12)
            ax.set_ylabel("Cout global J(x)", fontsize=12)
            ax.set_title(f"E5 - Convergence BD-CeNN - {scenario_name} "
                         f"(N={data['N']}, K={data['K']}) - {model_name}",
                         fontsize=13, fontweight='bold')
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(loc='upper right', fontsize=11)
            ax.set_xlim([0, horizon])
            fig.subplots_adjust(top=0.90, bottom=0.10, left=0.09, right=0.97)
            fig.savefig(str(model_fig_dir / f"convergence_curve_{scenario_name}_{model_name}.png"), dpi=300)

        # ---- Figure 2 : Sweeps histogram ----
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig, canvas = _new_figure((9, 6))
        ax = fig.add_subplot(111)
        bar_labels, bar_means, bar_stds = [], [], []
        for scenario_name in scenarios_to_run:
            if scenario_name not in scenario_sweeps: continue
            sw = scenario_sweeps[scenario_name]
            data = scenario_trajectories[scenario_name]
            bar_labels.append(f"{scenario_name}\n(N={data['N']}, K={data['K']})")
            bar_means.append(int(round(np.mean(sw))) if len(sw) > 0 else 0)
            bar_stds.append(float(np.std(sw, ddof=1)) if len(sw) > 1 else 0.0)
        x_pos = np.arange(len(bar_labels))
        bars = ax.bar(x_pos, bar_means, yerr=bar_stds, capsize=10,
                      color=['steelblue', 'darkorange'][:len(bar_labels)],
                      edgecolor='black', linewidth=1.2, alpha=0.85)
        for i, (bar, m, s) in enumerate(zip(bars, bar_means, bar_stds)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.5,
                    f"{m} +/- {s:.1f} sweeps", ha='center', va='bottom',
                    fontsize=11, fontweight='bold')
        ax.set_xticks(x_pos); ax.set_xticklabels(bar_labels, fontsize=11)
        ax.set_ylabel("Sweeps moyens vers le minimum", fontsize=12)
        ax.set_title(f"E5 - Sweeps moyens - {model_name}", fontsize=13, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        if bar_means:
            ax.set_ylim([0, max(bar_means) + max(bar_stds)*2 + 5])
        fig.subplots_adjust(top=0.90, bottom=0.12, left=0.10, right=0.97)
        fig.savefig(str(model_fig_dir / f"sweeps_histogram_{model_name}.png"), dpi=300)

        # ---- CSV convergence metrics ----
        rows = []
        for scenario_name in scenarios_to_run:
            if scenario_name not in scenario_sweeps: continue
            sw = scenario_sweeps[scenario_name]
            ci = scenario_cost_initial[scenario_name]
            cf = scenario_cost_final[scenario_name]
            data = scenario_trajectories[scenario_name]
            def _s(a):
                if len(a) == 0: return dict(mean=0,std=0,median=0,min=0,max=0)
                return dict(mean=float(np.mean(a)),
                            std=float(np.std(a,ddof=1)) if len(a)>1 else 0.0,
                            median=float(np.median(a)),
                            min=float(np.min(a)), max=float(np.max(a)))
            ss, cis, cfs = _s(sw), _s(ci), _s(cf)
            rows.append({"scenario": scenario_name, "N": data["N"], "K": data["K"],
                         "n_seeds": len(sw),
                         "n_sweeps_mean": round(ss["mean"],2),
                         "n_sweeps_std": round(ss["std"],2),
                         "n_sweeps_median": round(ss["median"],2),
                         "n_sweeps_min": int(ss["min"]),
                         "n_sweeps_max": int(ss["max"]),
                         "cost_initial_mean": round(cis["mean"],4),
                         "cost_initial_std": round(cis["std"],4),
                         "cost_final_mean": round(cfs["mean"],4),
                         "cost_final_std": round(cfs["std"],4)})
        pd.DataFrame(rows).to_csv(str(model_csv_dir / "convergence_metrics.csv"),
                                  index=False, float_format="%.6f")

        for scenario_name in scenarios_to_run:
            if scenario_name not in scenario_trajectories: continue
            data = scenario_trajectories[scenario_name]
            pd.DataFrame({"sweep": np.arange(horizon+1),
                          "mean_cost": data["mean"], "std_cost": data["std"]
                          }).to_csv(str(model_csv_dir / f"trajectory_{scenario_name}.csv"),
                                    index=False, float_format="%.6f")

        pd.DataFrame(raw_rows).pipe(_annotate_metadata, "S2/S3", model_name).to_csv(
            str(model_csv_dir / "raw_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E5", "S2/S3", model_name)

    _validate_if_available("E5")
    print("[SUCCESS] Experiment E5 completed.")


# ============================================================================
# E6 - SCALABILITE
# ============================================================================
def run_experiment_E6(verbose=False):
    plt.close('all')
    K = 8
    area = 300
    threshold = 50
    N_values = [8, 30, 50, 100, 200]
    seeds = list(range(1, config.NUM_RUNS + 1))

    e6_fig_dir = config.FIGURES_DIR / "E6"
    e6_csv_dir = config.CSV_DIR / "E6"
    os.makedirs(e6_fig_dir, exist_ok=True)
    os.makedirs(e6_csv_dir, exist_ok=True)
    _warmup_solvers()

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    methods = {
        "Random": random_allocation,
        "Greedy": greedy_allocation,
        "DSATUR": dsatur_allocation,
        "BD-CeNN": bdcenn_allocation
    }

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e6_fig_dir / folder
        model_csv_dir = e6_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []

        for N in N_values:
            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

            for seed in seeds:
                # Graine de topologie sur générateur local (positions inchangées)
                positions = np.random.RandomState(seed).rand(N, 2) * area
                W = np.zeros((N, N))
                for i in range(N):
                    for j in range(i+1, N):
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < threshold * 0.4:
                            w = 4
                        elif dist < threshold * 0.65:
                            w = 2
                        elif dist < threshold:
                            w = 1
                        else:
                            w = 0
                        W[i, j] = w
                        W[j, i] = w
                # Même convention que J (somme sur i < j) : triangle supérieur strict,
                # sinon chaque paire est comptée deux fois au dénominateur
                sum_weights = np.sum(np.triu(W, k=1))

                for method_name, method_func in methods.items():
                    # Graine appariée ; temps = médiane de TIMING_REPEATS
                    # exécutions identiques, allocation de la première
                    algo_seed = config.algorithm_seed(seed)
                    x, n_sweeps, total_sweeps, elapsed = _timed_method_run(
                    method_name, method_func, N, K, W, M, algo_seed
                    )

                    cost = _compute_cost(x, W, M)
                    c_cci, c_aci, c_tot = _compute_all_conflicts(x, W, M)
                    normalized_cost = cost / sum_weights if sum_weights > 0 else np.nan

                    raw_data.append({
                        "N": N,
                        "seed": seed,
                        "method": method_name,
                        "cost": cost,
                        "normalized_cost": normalized_cost,
                        "conflicts_cci": c_cci,
                        "conflicts_aci": c_aci,
                        "conflicts_total": c_tot,
                        "used_channels": len(set(x)),
                        "time": elapsed,
                        "time_repeats": TIMING_REPEATS,
                        "n_sweeps": n_sweeps,
                        # Sweeps cumulés des R restarts : travail total couvert par la mesure de temps
                        "total_sweeps_all_restarts": total_sweeps,
                        "assignment": _assignment_json(x),
                        # Topologie générée à la volée : (area, threshold) suffisent au validateur
                        **_w_provenance("E6", N, K, seed, source="generated",
                                        threshold=threshold, area=area),
                    })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), "E6 (généré)", model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False)
        _write_run_metadata(model_csv_dir, "E6", "E6 (généré, area=300, threshold=50)",
                            model_name, timing_repeats=TIMING_REPEATS)
        print(f"[SUCCESS] CSV E6/{folder}/raw_metrics.csv saved.")

        summary = df_raw.groupby(["N", "method"]).agg({
            "cost": ["mean", "std", "min", "max", "median"],
            "normalized_cost": ["mean", "std", "min", "max", "median"],
            "conflicts_cci": ["mean", "std", "min", "max", "median"],
            "conflicts_aci": ["mean", "std", "min", "max", "median"],
            "conflicts_total": ["mean", "std", "min", "max", "median"],
            "used_channels": ["mean", "std", "min", "max", "median"],
            "time": ["mean", "std", "min", "max", "median"],
            "n_sweeps": ["mean", "std", "min", "max", "median"],
            "total_sweeps_all_restarts": ["mean", "std", "min", "max", "median"]
        }).reset_index()

        summary.columns = [
            'N', 'method',
            'cost_mean', 'cost_std', 'cost_min', 'cost_max', 'cost_median',
            'normalized_cost_mean', 'normalized_cost_std', 'normalized_cost_min',
            'normalized_cost_max', 'normalized_cost_median',
            'conflicts_cci_mean', 'conflicts_cci_std', 'conflicts_cci_min',
            'conflicts_cci_max', 'conflicts_cci_median',
            'conflicts_aci_mean', 'conflicts_aci_std', 'conflicts_aci_min',
            'conflicts_aci_max', 'conflicts_aci_median',
            'conflicts_total_mean', 'conflicts_total_std', 'conflicts_total_min',
            'conflicts_total_max', 'conflicts_total_median',
            'used_channels_mean', 'used_channels_std', 'used_channels_min',
            'used_channels_max', 'used_channels_median',
            'time_mean', 'time_std', 'time_min', 'time_max', 'time_median',
            'n_sweeps_mean', 'n_sweeps_std', 'n_sweeps_min', 'n_sweeps_max', 'n_sweeps_median',
            'total_sweeps_all_restarts_mean', 'total_sweeps_all_restarts_std',
            'total_sweeps_all_restarts_min', 'total_sweeps_all_restarts_max',
            'total_sweeps_all_restarts_median'
        ]

        # Durées en secondes pleine précision (conversion en ms au PDF) ;
        # coût normalisé de l'ordre de 1e-2 : six décimales conservées
        for col in summary.columns[2:]:
            if col.startswith("time_") or col.startswith(_COUNTER_PREFIXES):
                continue
            if col.startswith("normalized_cost_"):
                summary[col] = summary[col].round(6)
            else:
                summary[col] = summary[col].round(1)
        summary = _round_counter_stats(summary)

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False)
        print(f"[SUCCESS] CSV E6/{folder}/summary_metrics.csv saved.")

        metrics_to_plot = [
            ('cost_mean', 'cost_std', 'Cout global moyen J(x)'),
            ('time_median', 'time_std', "Temps d'execution median (ms)"),
            ('n_sweeps_mean', 'n_sweeps_std', "Sweeps moyens (BD-CeNN)")
        ]

        method_colors = {'Random': 'royalblue', 'Greedy': 'forestgreen',
                         'DSATUR': 'darkorange', 'BD-CeNN': 'firebrick'}
        method_markers = {'Random': 'o', 'Greedy': 's', 'DSATUR': '^', 'BD-CeNN': 'D'}

        # Quartiles des temps par (N, méthode), sur les médianes par topologie
        time_quartiles = (df_raw.groupby(["N", "method"])["time"]
                          .quantile([0.25, 0.75]).unstack())

        for metric_col, std_col, ylabel in metrics_to_plot:
            # [FIX-LAYOUT] Figure() au lieu de plt.figure().
            fig, canvas = _new_figure((10, 6))
            ax = fig.add_subplot(111)

            if 'sweeps' in metric_col:
                sub = summary[summary['method'] == 'BD-CeNN'].set_index('N').reindex(N_values).reset_index()
                ax.errorbar(sub['N'].values, sub[metric_col].values, yerr=sub[std_col].values,
                            fmt='o-', capsize=5, color='firebrick', label='BD-CeNN',
                            linewidth=2, markersize=8)
                ax.set_title(f"E6 - Complexite dynamique - {ylabel} (BD-CeNN)")
            else:
                # Durées en secondes dans le CSV, tracées en ms
                is_time = metric_col == 'time_median'
                scale = 1e3 if is_time else 1.0
                for method in methods.keys():
                    sub = summary[summary['method'] == method].set_index('N').reindex(N_values).reset_index()
                    centers = sub[metric_col].values * scale
                    if is_time:
                        # Intervalle interquartile asymétrique autour de la médiane
                        quartiles = time_quartiles.reindex([(n, method) for n in N_values])
                        yerr = [np.clip(centers - quartiles[0.25].values * scale, 0, None),
                                np.clip(quartiles[0.75].values * scale - centers, 0, None)]
                    else:
                        yerr = sub[std_col].values * scale
                    ax.errorbar(sub['N'].values, centers, yerr=yerr,
                                fmt=method_markers[method]+'-', capsize=5,
                                color=method_colors[method], label=method,
                                linewidth=2, markersize=8)
                if is_time:
                    # Plusieurs ordres de grandeur entre baselines et BD-CeNN
                    ax.set_xscale('log')
                    ax.set_yscale('log')
                    ax.set_xticks(N_values)
                    ax.set_xticklabels([str(n) for n in N_values])
                    ax.minorticks_off()
                    ax.set_title(f"E6 - Complexite structurelle - {ylabel} "
                                 f"(IQR, echelle log-log)")
                else:
                    ax.set_title(f"E6 - Complexite structurelle - {ylabel}")

            ax.set_xlabel("Nombre de cellules N", fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.3)
            fig.subplots_adjust(top=0.92, bottom=0.10, left=0.09, right=0.97)

            # Nom inchangé (time_vs_N, cost_vs_N...) quelle que soit la statistique tracée
            fname = f"{metric_col.replace('_mean','').replace('_median','')}_vs_N_{model_name}.png"
            fig.savefig(str(model_fig_dir / fname), dpi=300)
            print(f"[INFO] Figure E6/{folder}/{fname} saved.")

        # ---- Figure 4 : Normalized Cost vs N ----
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_subplot(111)

        for method in methods.keys():
            sub = summary[summary['method'] == method].set_index('N').reindex(N_values).reset_index()
            ax.errorbar(sub['N'].values, sub['normalized_cost_mean'].values,
                        yerr=sub['normalized_cost_std'].values,
                        fmt=method_markers[method]+'-', capsize=5,
                        color=method_colors[method], label=method,
                        linewidth=2, markersize=8)

        ax.set_xlabel("Nombre de cellules N", fontsize=12)
        ax.set_ylabel("Cout normalise moyen", fontsize=12)
        ax.set_title(f"E6 - Cout normalise moyen - {model_name}",
                     fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        fig.subplots_adjust(top=0.92, bottom=0.10, left=0.09, right=0.97)

        fname = f"normalized_cost_vs_N_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E6/{folder}/{fname} saved.")
        print(f"[INFO] Operational charts saved inside E6/{folder}/.")

    _validate_if_available("E6")
    print("[SUCCESS] Experiment E6 completed.")


# ============================================================================
# E7 - ROBUSTESSE AU BRUIT
# ============================================================================
def run_experiment_E7(verbose=False):
    plt.close('all')
    scenario_name = "S6"
    instances = all_instances.get(scenario_name, {})
    if not instances:
        print(f"[ERROR] Scenario {scenario_name} missing from database.")
        return

    first_inst = list(instances.values())[0]
    N = first_inst["N"]
    K = first_inst["K"]
    seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

    noise_levels = [0.05, 0.10, 0.20]
    noise_labels = ["5%", "10%", "20%"]

    e7_fig_dir = config.FIGURES_DIR / "E7"
    e7_csv_dir = config.CSV_DIR / "E7"
    os.makedirs(e7_fig_dir, exist_ok=True)
    os.makedirs(e7_csv_dir, exist_ok=True)

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    method_func = bdcenn_allocation

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e7_fig_dir / folder
        model_csv_dir = e7_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []
        ref_x = {}
        ref_cost = {}
        ref_W = {}

        for seed in seeds:
            inst = instances.get(str(seed))
            if inst is None:
                continue
            # Matrice de référence lue telle quelle : la topologie n'est pas régénérée
            W_clean = np.array(inst["W"], dtype=float)
            ref_W[seed] = W_clean

            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

            x_ref, _, _, _, _, _ = method_func(
                N, K, W_clean, M=M,
                num_restarts=config.NUM_RESTARTS,
                max_sweeps=config.MAX_SWEEPS_BD,
                random_order=config.RANDOM_ORDER,
                seed=config.algorithm_seed(seed),
                verbose=False
            )
            ref_x[seed] = x_ref
            ref_cost[seed] = _compute_cost(x_ref, W_clean, M)

        upper = np.triu_indices(N, k=1)
        # Témoin sans bruit (niveau 0) : même W_ref, graine algorithmique distincte.
        # Il mesure la variabilité propre au solveur, à laquelle l'effet du bruit
        # doit être comparé.
        for seed in seeds:
            W_clean = ref_W[seed]
            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
            seed_control = config.control_algorithm_seed(seed)
            x_control, _, _, _, _, _ = method_func(
                N, K, W_clean, M=M,
                num_restarts=config.NUM_RESTARTS,
                max_sweeps=config.MAX_SWEEPS_BD,
                random_order=config.RANDOM_ORDER,
                seed=seed_control,
                verbose=False
            )
            cost_control = _compute_cost(x_control, W_clean, M)
            raw_data.append({
                "noise_level": 0.0,
                "seed": seed,
                "run_kind": "temoin",
                "algorithm_seed": seed_control,
                "cost_ref": ref_cost[seed],
                # Colonnes communes au bruit : ici x_temoin évalué sur W_ref
                "cost_noisy": cost_control,
                "cost_noisy_on_w_noisy": cost_control,
                "cost_relatif": ((cost_control - ref_cost[seed]) / ref_cost[seed] * 100
                                 if ref_cost[seed] > 0 else np.nan),
                "cost_abs_diff": cost_control - ref_cost[seed],
                "change_rate": _invariant_change_rate(ref_x[seed], x_control, K, model_name),
                "change_rate_raw": np.sum(x_control != ref_x[seed]) / N * 100,
                "perturbed_edges": 0,
                "assignment_ref": _assignment_json(ref_x[seed]),
                "assignment_noisy": _assignment_json(x_control),
                **_w_provenance("S6", N, K, seed),
            })

        for b_noise, noise_label in zip(noise_levels, noise_labels):
            for seed in seeds:
                W_clean = ref_W[seed]
                # W_bruit = max(0, W_ref + bruit), continu et symétrique (sans arrondi)
                W_noisy = apply_measurement_noise(
                    W_clean, b_noise, config.perturbation_seed(seed, b_noise)
                )

                M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
                # Graine algorithmique identique à la référence (nombres
                # aléatoires communs) : seule la perturbation de W diffère.
                seed_noisy = config.algorithm_seed(seed)

                x_noisy, _, _, _, _, _ = method_func(
                    N, K, W_noisy, M=M,
                    num_restarts=config.NUM_RESTARTS,
                    max_sweeps=config.MAX_SWEEPS_BD,
                    random_order=config.RANDOM_ORDER,
                    seed=seed_noisy,
                    verbose=False
                )
                # Réévaluation sur W_ref, seule matrice « réelle » : J(x_bruit, W_ref)
                cost_noisy = _compute_cost(x_noisy, W_clean, M)
                cost_noisy_on_w_noisy = _compute_cost(x_noisy, W_noisy, M)

                # Delta_Bruit indéfini si J(x_ref, W_ref) = 0 : NaN explicite, jamais 0
                if ref_cost[seed] > 0:
                    cost_relatif = (cost_noisy - ref_cost[seed]) / ref_cost[seed] * 100
                else:
                    cost_relatif = np.nan
                # Taux brut sur les étiquettes, conservé pour traçabilité
                changes = np.sum(x_noisy != ref_x[seed])
                change_rate_raw = (changes / N) * 100
                # Taux invariant par les symétries de J : seul comparable entre solutions
                change_rate = _invariant_change_rate(ref_x[seed], x_noisy, K, model_name)

                raw_data.append({
                    "noise_level": b_noise * 100,
                    "seed": seed,
                    "run_kind": "bruit",
                    "algorithm_seed": seed_noisy,
                    "cost_ref": ref_cost[seed],
                    "cost_noisy": cost_noisy,
                    "cost_noisy_on_w_noisy": cost_noisy_on_w_noisy,
                    "cost_relatif": cost_relatif,
                    # Écart absolu, toujours défini : base des tests appariés
                    "cost_abs_diff": cost_noisy - ref_cost[seed],
                    "change_rate": change_rate,
                    "change_rate_raw": change_rate_raw,
                    # Preuve que le bruit agit réellement sur W
                    "perturbed_edges": int(np.sum(W_noisy[upper] != W_clean[upper])),
                    "assignment_ref": _assignment_json(ref_x[seed]),
                    "assignment_noisy": _assignment_json(x_noisy),
                    **_w_provenance("S6", N, K, seed, perturbation_kind="noise",
                                    perturbation_level=b_noise),
                })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), "S6", model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False, float_format='%.9f')
        _write_run_metadata(model_csv_dir, "E7", "S6", model_name,
                            control_seed_rule=f"t(s) = {config.CONTROL_SEED_OFFSET} + s "
                                              "(temoin sans bruit, niveau 0)")
        print(f"[SUCCESS] CSV E7/{folder}/raw_metrics.csv saved.")

        # [FIX-E7] Ordre des statistiques aligne sur la convention du memoire :
        # moyenne -> ecart-type -> mediane -> minimum -> maximum
        summary = df_raw.groupby("noise_level").agg({
            "cost_relatif": ["mean", "std", "median", "min", "max"],
            "cost_abs_diff": ["mean", "std", "median", "min", "max"],
            "change_rate": ["mean", "std", "median", "min", "max"],
            "change_rate_raw": ["mean", "std", "median", "min", "max"],
            "cost_ref": ["mean", "median", "min", "max"]
        }).reset_index()
        summary.columns = ['noise_level',
                           'cost_rel_mean', 'cost_rel_std', 'cost_rel_median',
                           'cost_rel_min', 'cost_rel_max',
                           # cost_abs_* : J(x, W_ref) - J(x_ref, W_ref), en unités de coût
                           'cost_abs_mean', 'cost_abs_std', 'cost_abs_median',
                           'cost_abs_min', 'cost_abs_max',
                           # change_* : taux invariant par renommage des canaux
                           'change_mean', 'change_std', 'change_median',
                           'change_min', 'change_max',
                           # change_raw_* : taux brut sur étiquettes (traçabilité)
                           'change_raw_mean', 'change_raw_std', 'change_raw_median',
                           'change_raw_min', 'change_raw_max',
                           # J(x_ref, W_ref) : dénominateur du coût relatif
                           'cost_ref_mean', 'cost_ref_median',
                           'cost_ref_min', 'cost_ref_max']
        # Pourcentages au dixième ; coûts au centième (poids M de 0,25 en CCI+ACI)
        for col in summary.columns[1:]:
            summary[col] = summary[col].round(
                2 if col.startswith(("cost_ref_", "cost_abs_")) else 1)
        # Delta_Bruit non défini (J_ref = 0) : décompte explicite, exclu des moyennes
        summary["n_delta_undefined"] = (
            df_raw.groupby("noise_level")["cost_relatif"]
            .apply(lambda s: int(s.isna().sum())).values
        )
        # Topologies dont x_bruit coïncide avec x_ref à un renommage près
        summary["n_identical_invariant"] = (
            df_raw.groupby("noise_level")["change_rate"]
            .apply(lambda s: int(np.isclose(s, 0.0).sum())).values
        )

        # Sans float_format global : J_ref garde ses deux décimales
        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False)
        print(f"[SUCCESS] CSV E7/{folder}/summary_metrics.csv saved.")

        # [FIX] Pattern robuste + correction du bug : 'change_rate_std' -> 'change_std'
        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_subplot(111)
        # Le point 0 est le témoin mesuré, et non plus une origine fixée à zéro
        noise_vals = summary['noise_level'].tolist()
        cost_means = summary['cost_rel_mean'].tolist()
        cost_stds = summary['cost_rel_std'].tolist()
        change_means = summary['change_mean'].tolist()
        change_stds = summary['change_std'].tolist()

        ax.errorbar(noise_vals, cost_means, yerr=cost_stds, fmt='o-', capsize=6,
                    color='red', label='Degradation relative du cout (%)',
                    linewidth=2, markersize=8)
        ax.errorbar(noise_vals, change_means, yerr=change_stds, fmt='s-', capsize=6,
                    color='blue', label='Taux de changement de canal (%)',
                    linewidth=2, markersize=8)

        ax.set_xlabel("Niveau de bruit injecte (%) ; 0 = temoin sans bruit, autre graine",
                      fontsize=11)
        ax.set_ylabel("Pourcentage (%)", fontsize=11)
        ax.set_title(f"E7 - Robustesse au bruit de mesure - {model_name}",
                     fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_ylim(-50, 100)

        fig.subplots_adjust(top=0.90, bottom=0.12, left=0.10, right=0.97)
        fname = f"robustness_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E7/{folder}/{fname} saved.")

    _validate_if_available("E7")
    print("[SUCCESS] Experiment E7 completed.")


# ============================================================================
# E8 - RESEAU DYNAMIQUE
# ============================================================================
def run_experiment_E8(verbose=False):
    plt.close('all')
    scenario_name = "S7"
    instances = all_instances.get(scenario_name, {})
    if not instances:
        print(f"[ERROR] Scenario {scenario_name} missing from database.")
        return

    first_inst = list(instances.values())[0]
    N = first_inst["N"]
    K = first_inst["K"]
    threshold = 30
    seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

    mod_levels = [0.05, 0.10, 0.20]
    mod_labels = ["5%", "10%", "20%"]

    e8_fig_dir = config.FIGURES_DIR / "E8"
    e8_csv_dir = config.CSV_DIR / "E8"
    os.makedirs(e8_fig_dir, exist_ok=True)
    os.makedirs(e8_csv_dir, exist_ok=True)
    _warmup_solvers()

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    method_func = bdcenn_allocation

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e8_fig_dir / folder
        model_csv_dir = e8_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []
        ref_x = {}
        ref_W = {}

        for seed in seeds:
            inst = instances.get(str(seed))
            if inst is None:
                continue
            # Matrice de référence lue telle quelle : la topologie n'est pas régénérée
            W_orig = np.array(inst["W"], dtype=float)
            ref_W[seed] = W_orig

            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None

            x_init, _, _, _, _, _ = method_func(
                N, K, W_orig, M=M,
                num_restarts=config.NUM_RESTARTS,
                max_sweeps=config.MAX_SWEEPS_BD,
                random_order=config.RANDOM_ORDER,
                seed=config.algorithm_seed(seed),
                verbose=False
            )
            ref_x[seed] = x_init

        for b_mod, mod_label in zip(mod_levels, mod_labels):
            for seed in seeds:
                W_orig = ref_W[seed]
                W_dyn = apply_dynamic_modification(
                    W_orig, b_mod, config.perturbation_seed(seed, b_mod)
                )

                M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
                x_prev = ref_x[seed]

                # Dégradation à corriger : ancienne solution sur la matrice modifiée,
                # avant toute réoptimisation
                cost_prev_on_dyn = _compute_cost(x_prev, W_dyn, M)
                upper = np.triu_indices(N, k=1)
                n_edges_modified = int(np.sum(W_dyn[upper] != W_orig[upper]))

                warm_seed = config.algorithm_seed(seed)
                cold_seed = config.algorithm_seed(seed) + int(b_mod * 1000) + 400
                # (mode, graine, restarts, allocation initiale imposée)
                strategies = [
                    # Warm Start : un unique restart qui part exactement de x_prev
                    ("warm", warm_seed, 1, x_prev),
                    # Cold Start : multistart complet depuis des initialisations aléatoires
                    ("cold", cold_seed, config.NUM_RESTARTS, None),
                    # Cold Start à un restart, même graine : son unique restart est le
                    # premier du Cold Start, ce qui isole l'effet du nombre de restarts
                    ("cold_r1", cold_seed, 1, None),
                ]

                provenance = _w_provenance("S7", N, K, seed, perturbation_kind="dynamic",
                                           perturbation_level=b_mod)
                for strategy, run_seed, n_restarts, init in strategies:
                    x_new, history, elapsed = _timed_bdcenn_run(
                        N, K, W_dyn, M, run_seed, n_restarts, initial_assignment=init
                    )
                    # Réaffectations invariantes par les symétries de J (taux puis cellules)
                    reassign_rate = _invariant_change_rate(x_prev, x_new, K, model_name)
                    changes_raw = int(np.sum(x_new != x_prev))
                    raw_data.append({
                        "mod_level": b_mod * 100, "seed": seed, "mode": strategy,
                        "time": elapsed, "time_repeats": TIMING_REPEATS,
                        "changes": int(round(reassign_rate * N / 100.0)),
                        "reassign_rate": reassign_rate,
                        # Comptes bruts sur étiquettes, conservés pour traçabilité
                        "changes_raw": changes_raw,
                        "reassign_rate_raw": changes_raw / N * 100,
                        "cost": _compute_cost(x_new, W_dyn, M),
                        "cost_prev_on_dyn": cost_prev_on_dyn,
                        "n_edges_modified": n_edges_modified,
                        "num_restarts": n_restarts, "algorithm_seed": run_seed,
                        "warm_from_prev": (bool(np.array_equal(history[0][2], x_prev))
                                           if init is not None else False),
                        "assignment": _assignment_json(x_new), **provenance,
                    })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), "S7", model_name)
        # Résolution nanoseconde : pleine précision conservée avant l'affichage en ms
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False, float_format='%.9f')
        _write_run_metadata(model_csv_dir, "E8", "S7", model_name,
                            timing_repeats=TIMING_REPEATS)
        print(f"[SUCCESS] CSV E8/{folder}/raw_metrics.csv saved.")

        # [FIX-E8] Ordre des statistiques aligne sur la convention du memoire :
        # moyenne -> ecart-type -> mediane -> minimum -> maximum
        stats = ["mean", "std", "median", "min", "max"]
        summary = df_raw.groupby(["mod_level", "mode"]).agg({
            "time": stats,
            "changes": stats,
            "cost": stats,
            "reassign_rate": stats,
            # Taux bruts sur étiquettes (traçabilité)
            "changes_raw": stats,
            "reassign_rate_raw": stats,
            # Dégradation subie avant réoptimisation, commune aux trois stratégies
            "cost_prev_on_dyn": stats,
            "n_edges_modified": stats,
        })
        # Noms aplatis identiques aux précédents (time_mean, changes_std, ...)
        summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
        summary = summary.reset_index()
        for col in summary.columns:
            if col not in ['mod_level', 'mode']:
                # Durées en secondes à la nanoseconde ; comptes, coûts et taux au dixième
                summary[col] = (summary[col].round(9) if col.startswith("time_")
                                else summary[col].round(1))

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False, float_format='%.9f')
        print(f"[SUCCESS] CSV E8/{folder}/summary_metrics.csv saved.")

        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_subplot(111)
        warm_data = summary[summary['mode'] == 'warm']
        cold_data = summary[summary['mode'] == 'cold']

        mod_vals_warm = [0] + sorted(warm_data['mod_level'].unique())
        changes_warm_means = [0] + warm_data['changes_mean'].tolist()
        changes_warm_stds = [0] + warm_data['changes_std'].tolist()

        mod_vals_cold = [0] + sorted(cold_data['mod_level'].unique())
        changes_cold_means = [0] + cold_data['changes_mean'].tolist()
        changes_cold_stds = [0] + cold_data['changes_std'].tolist()

        ax.errorbar(mod_vals_warm, changes_warm_means, yerr=changes_warm_stds,
                    fmt='o-', capsize=6, color='green',
                    label='Warm Start Optimization', linewidth=2, markersize=8)
        ax.errorbar(mod_vals_cold, changes_cold_means, yerr=changes_cold_stds,
                    fmt='s-', capsize=6, color='purple',
                    label='Cold Start Optimization', linewidth=2, markersize=8)

        ax.set_xlabel("Taux de modification dynamique (%)", fontsize=11)
        ax.set_ylabel("Nombre moyen de cellules reaffectees", fontsize=11)
        ax.set_title(f"E8 - Convergence en environnement instable - {model_name}",
                     fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        y_min = min(changes_warm_means + changes_cold_means) - 2
        y_max = max(changes_warm_means + changes_cold_means) + 2
        ax.set_ylim([max(y_min, 0), y_max + 5])
        fig.subplots_adjust(top=0.90, bottom=0.12, left=0.10, right=0.97)
        fname = f"adaptation_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E8/{folder}/{fname} saved.")

    _validate_if_available("E8")
    print("[SUCCESS] Experiment E8 completed.")


# ============================================================================
# E9 - MINIMA LOCAUX
# ============================================================================
def run_experiment_E9(verbose=False):
    plt.close('all')
    scenario_name = "S3"
    instances = all_instances.get(scenario_name, {})
    if not instances:
        print(f"[ERROR] Scenario {scenario_name} missing from database.")
        return

    first_inst = list(instances.values())[0]
    N = first_inst["N"]
    K = first_inst["K"]
    threshold = 60
    seeds = sorted([int(s) for s in instances.keys() if s.isdigit()])

    values = [1, 5, 10, 20]

    e9_fig_dir = config.FIGURES_DIR / "E9"
    e9_csv_dir = config.CSV_DIR / "E9"
    os.makedirs(e9_fig_dir, exist_ok=True)
    os.makedirs(e9_csv_dir, exist_ok=True)
    _warmup_solvers()

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"}
    ]

    method_bd = bdcenn_allocation
    method_greedy = greedy_allocation

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_fig_dir = e9_fig_dir / folder
        model_csv_dir = e9_csv_dir / folder
        os.makedirs(model_fig_dir, exist_ok=True)
        os.makedirs(model_csv_dir, exist_ok=True)

        raw_data = []
        topologies = {}
        for seed in seeds:
            inst = instances.get(str(seed))
            if inst is None:
                continue
            positions = np.array(inst["positions"])
            W = np.zeros((N, N))
            for i in range(N):
                for j in range(i+1, N):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist < threshold * 0.4:
                        w = 4
                    elif dist < threshold * 0.65:
                        w = 2
                    elif dist < threshold:
                        w = 1
                    else:
                        w = 0
                    W[i, j] = w
                    W[j, i] = w
            topologies[seed] = W

        initializations = {}
        for seed, W in topologies.items():
            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
            algo_seed = config.algorithm_seed(seed)
            provenance = _w_provenance("S3", N, K, seed, source="positions",
                                       threshold=threshold)

            # Passe unique de max(values) restarts : liste fixe d'initialisations,
            # dont les budgets R = 1, 5, 10, 20 sont des préfixes (essais imbriqués).
            trace = bdcenn_restart_trace(
                N, K, W, M=M,
                num_restarts=max(values),
                max_sweeps=config.MAX_SWEEPS_BD,
                random_order=config.RANDOM_ORDER,
                seed=algo_seed,
            )
            initializations[str(seed)] = [
                [int(c) for c in item["initial_assignment"]] for item in trace
            ]
            for num_restarts in values:
                best, elapsed = _best_prefix(trace, num_restarts)
                n_cci, n_aci, n_tot = _compute_all_conflicts(best["assignment"], W, M)
                raw_data.append({
                    "seed": seed, "method": "BD-CeNN", "value": num_restarts,
                    "cost": best["cost"], "conflicts_cci": n_cci, "conflicts_aci": n_aci,
                    "conflicts_total": n_tot,
                    # Temps cumulé des R premiers restarts de la passe unique
                    "time": elapsed,
                    "num_restarts": num_restarts, "algorithm_seed": algo_seed,
                    "assignment": _assignment_json(best["assignment"]),
                    **provenance,
                })

            # Greedy : passe unique de max(values) ordres, budgets imbriqués par préfixe
            greedy_trace = []
            for order_idx in range(max(values)):
                # Générateur local : même permutation que np.random.seed(...) global
                order_rng = np.random.RandomState(algo_seed + order_idx * 100)
                order = order_rng.permutation(N).tolist()
                start = time.perf_counter()
                x_g = method_greedy(N, K, W, order=order, M=M)
                build_time = time.perf_counter() - start
                greedy_trace.append({"assignment": x_g, "cost": _compute_cost(x_g, W, M),
                                     "time": build_time})
            for num_orders in values:
                best, elapsed = _best_prefix(greedy_trace, num_orders)
                c_cci, c_aci, c_tot = _compute_all_conflicts(best["assignment"], W, M)
                raw_data.append({
                    "seed": seed, "method": "Greedy", "value": num_orders,
                    "cost": best["cost"], "conflicts_cci": c_cci,
                    "conflicts_aci": c_aci, "conflicts_total": c_tot,
                    # Somme des temps de construction gloutonne, hors recalcul des métriques
                    "time": elapsed,
                    "num_restarts": np.nan, "algorithm_seed": algo_seed,
                    "assignment": _assignment_json(best["assignment"]),
                    **provenance,
                })

        df_raw = _annotate_metadata(pd.DataFrame(raw_data), "S3", model_name)
        df_raw.to_csv(str(model_csv_dir / "raw_metrics.csv"), index=False)
        with open(model_csv_dir / "restart_initializations.json", "w", encoding="utf-8") as f:
            json.dump(initializations, f)
        _write_run_metadata(model_csv_dir, "E9", "S3", model_name,
                            restart_budgets=values)
        print(f"[SUCCESS] CSV E9/{folder}/raw_metrics.csv saved.")

        # [FIX-E9-AMELIORATION] Aggregation complete incluant median/min/max
        # pour conflicts_cci et conflicts_aci (necessaire pour la table
        # standalone adjacent en 5 statistiques completes).
        summary = df_raw.groupby(["value", "method"]).agg({
            "cost": ["mean", "std", "median", "min", "max"],
            "conflicts_cci": ["mean", "std", "median", "min", "max"],
            "conflicts_aci": ["mean", "std", "median", "min", "max"],
            "conflicts_total": ["mean", "std", "median", "min", "max"],
            "time": ["mean", "std", "median", "min", "max"]
        }).reset_index()
        summary.columns = [
            'value', 'method',
            'cost_mean', 'cost_std', 'cost_median', 'cost_min', 'cost_max',
            'conflicts_cci_mean', 'conflicts_cci_std',
            'conflicts_cci_median', 'conflicts_cci_min', 'conflicts_cci_max',
            'conflicts_aci_mean', 'conflicts_aci_std',
            'conflicts_aci_median', 'conflicts_aci_min', 'conflicts_aci_max',
            'conflicts_total_mean', 'conflicts_total_std',
            'conflicts_total_median', 'conflicts_total_min', 'conflicts_total_max',
            'time_mean', 'time_std', 'time_median', 'time_min', 'time_max'
        ]
        for col in summary.columns:
            if col not in ['value', 'method']:
                summary[col] = summary[col].round(1) if ('cost' in col or 'conflicts' in col) else summary[col].round(9)

        # [FIX-E9-AMELIORATION] Calcul du Gain(R) et du CostRatio(R)
        # pour chaque methode, par rapport a R=1 (baseline).
        summary = summary.sort_values(["method", "value"]).reset_index(drop=True)
        gains = []
        ratios = []
        for _, row in summary.iterrows():
            ref = summary[
                (summary["method"] == row["method"]) &
                (summary["value"] == 1)
            ]
            if ref.empty:
                gains.append(0.0)
                ratios.append(1.0)
                continue
            J1 = float(ref.iloc[0]["cost_mean"])
            T1 = float(ref.iloc[0]["time_mean"])
            JR = float(row["cost_mean"])
            TR = float(row["time_mean"])
            gain = ((J1 - JR) / J1 * 100.0) if J1 > 0 else 0.0
            ratio = (TR / T1) if T1 > 0 else 1.0
            gains.append(round(gain, 1))
            ratios.append(round(ratio, 2))

        summary["gain_pct"] = gains
        summary["cost_ratio"] = ratios

        summary.to_csv(str(model_csv_dir / "summary_metrics.csv"), index=False, float_format='%.9f')
        print(f"[SUCCESS] CSV E9/{folder}/summary_metrics.csv saved.")

        # [FIX-E9-AMELIORATION] Export dedie des metriques de compromis
        trade_off = summary[[
            "value", "method", "cost_mean", "time_mean",
            "gain_pct", "cost_ratio"
        ]].copy()
        trade_off.to_csv(
            str(model_csv_dir / "trade_off_metrics.csv"),
            index=False, float_format="%.9f"
        )
        print(f"[SUCCESS] CSV E9/{folder}/trade_off_metrics.csv saved.")

        # [FIX-LAYOUT] Figure() au lieu de plt.figure().
        fig, canvas = _new_figure((10, 6))
        ax = fig.add_subplot(111)
        bd_data = summary[summary['method'] == 'BD-CeNN'].sort_values('value')
        greedy_data = summary[summary['method'] == 'Greedy'].sort_values('value')

        x_vals = values
        ax.errorbar(x_vals, bd_data['cost_mean'], yerr=bd_data['cost_std'],
                    fmt='o-', capsize=6, color='red', label='BD-CeNN Solver',
                    linewidth=2, markersize=8)
        ax.errorbar(x_vals, greedy_data['cost_mean'], yerr=greedy_data['cost_std'],
                    fmt='s-', capsize=6, color='blue', label='Greedy Permutations',
                    linewidth=2, markersize=8)

        ax.set_xlabel("Nombre de tentatives de reallocation (Restarts pour CeNN, Essais pour Greedy)",
                      fontsize=11)
        ax.set_ylabel("Cout moyen de l'optimum local J(x)", fontsize=11)
        ax.set_title(f"E9 - Robustesse aux minima locaux - {model_name}",
                     fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_xticks(values)
        ax.set_xticklabels([str(v) for v in values])

        fig.subplots_adjust(top=0.90, bottom=0.12, left=0.12, right=0.97)
        fname = f"minima_locaux_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E9/{folder}/{fname} saved.")

        # [FIX-E9-AMELIORATION] Figure de compromis qualite / cout computationnel
        # Deux panneaux : Gain(%) vs R et CostRatio vs R, avec Greedy et BD-CeNN.
        fig, canvas = _new_figure((13, 6))

        ax_gain = fig.add_axes([0.06, 0.15, 0.42, 0.75])
        ax_ratio = fig.add_axes([0.55, 0.15, 0.42, 0.75])

        method_colors = {"Greedy": "forestgreen", "BD-CeNN": "firebrick"}
        method_markers = {"Greedy": "s", "BD-CeNN": "D"}

        for method in ["Greedy", "BD-CeNN"]:
            sub = trade_off[trade_off["method"] == method].sort_values("value")
            if sub.empty:
                continue

            ax_gain.plot(
                sub["value"].values, sub["gain_pct"].values,
                color=method_colors[method],
                marker=method_markers[method],
                linewidth=2.2, markersize=9,
                label=method
            )
            ax_ratio.plot(
                sub["value"].values, sub["cost_ratio"].values,
                color=method_colors[method],
                marker=method_markers[method],
                linewidth=2.2, markersize=9,
                label=method
            )

        for ax in (ax_gain, ax_ratio):
            ax.set_xticks(values)
            ax.set_xticklabels([str(v) for v in values])
            ax.set_xlabel("Nombre de restarts R", fontsize=11)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=10, loc="best")

        ax_gain.set_ylabel("Gain relatif du coût J(x) (%)", fontsize=11)
        ax_gain.set_title(
            r"Gain$(R) = (J_1 - J_R)\,/\,J_1 \times 100$",
            fontsize=12, fontweight="bold"
        )

        ax_ratio.set_ylabel(r"Ratio de temps $T_R / T_1$", fontsize=11)
        ax_ratio.set_title(
            r"CostRatio$(R) = T_R / T_1$",
            fontsize=12, fontweight="bold"
        )

        fig.suptitle(
            f"E9 — Compromis qualité de solution / coût computationnel ({model_name})",
            fontsize=13, fontweight="bold", y=0.97
        )

        fname = f"trade_off_{model_name}.png"
        fig.savefig(str(model_fig_dir / fname), dpi=300)
        print(f"[INFO] Figure E9/{folder}/{fname} saved.")

    _validate_if_available("E9")
    print("[SUCCESS] Experiment E9 completed.")


# ============================================================================
# E10 - AUDIT DE FIDELITE NEURO-SYMBOLIQUE
# ============================================================================
# Statuts d'un cas E10 ; seuls les cas OK sont réutilisés lors d'une reprise
E10_STATUSES = ("OK", "TRONQUE", "LLM_FAILED", "NOT_RUN")
# Cas hors sélection du dashboard : statuts conservés tels quels dans les CSV
E10_CARRIED_STATUSES = ("OK", "TRONQUE", "LLM_FAILED")
# Fichiers de campagne copiés par famille de modèle dans csv/E10/<régime>/<famille>
E10_CAMPAIGN_FILES = ("solver_metrics_e10.csv", "llm_fidelity_evaluation.csv",
                      "e10_campaign_summary.json", "run_metadata.json")
# Résidus d'une campagne LLM dans llm_reports/<famille>/{raw_responses,reports_pdf}/<régime>
E10_ARTIFACT_PATTERNS = ("*_prompt.txt", "*_raw_response.txt", "*_corrected_v*.txt",
                         "*_error.txt", f"*{AUDIT_RECORD_SUFFIX}", "*.pdf")


def _archive_e10_artifacts(model_label):
    """resume=False : déplace les fichiers de la campagne précédente vers archive_<date>/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    moved = 0
    for folder in _get_mode_folders(model_label):
        archive_dir = folder / f"archive_{stamp}"
        for pattern in E10_ARTIFACT_PATTERNS:
            for path in folder.glob(pattern):
                if path.is_file():
                    archive_dir.mkdir(exist_ok=True)
                    shutil.move(str(path), str(archive_dir / path.name))
                    moved += 1
    return moved


def _load_reusable_e10_records(model_csv_dir, model_label, statuses=("OK",)):
    """
    resume=True : cas déjà audités avec un statut de `statuses` (OK par défaut),
    même modèle, même directive et même version du code, dont le JSON d'audit
    est archivé. La ligne solveur est reprise pour que les temps restent ceux
    cités par le rapport ; elle est exigée pour un cas OK.
    """
    eval_path = model_csv_dir / "llm_fidelity_evaluation.csv"
    solver_path = model_csv_dir / "solver_metrics_e10.csv"
    if not eval_path.exists() or not solver_path.exists():
        return {}
    df_prev = pd.read_csv(eval_path, dtype=str, keep_default_na=False)
    if not {"Case", "Status", "Directive Version", "Code Version"}.issubset(df_prev.columns):
        return {}
    df_solver_prev = pd.read_csv(solver_path)
    params = get_llm_inference_params()
    directive, current_model = params["directive_version"], params["model"]
    raw_dir, _ = _get_mode_folders(model_label)
    reusable = {}
    for _, row in df_prev.iterrows():
        # Un rapport n'est réutilisable que pour le même modèle, la même directive et le même code
        if (row["Status"] not in statuses or row["Directive Version"] != directive
                or row["Code Version"] != str(config.CODE_VERSION)
                or row.get("LLM Model") != current_model):
            continue
        record_path = raw_dir / f"{row['Case']}{AUDIT_RECORD_SUFFIX}"
        solver_rows = df_solver_prev[df_solver_prev["case_id"].astype(str) == row["Case"]]
        if not record_path.exists() or (solver_rows.empty and row["Status"] == "OK"):
            continue
        with open(record_path, encoding="utf-8") as f:
            record = json.load(f)
        if record.get("status") == row["Status"]:
            reusable[row["Case"]] = (record, None if solver_rows.empty
                                     else solver_rows.iloc[0].to_dict())
    return reusable


def _e10_not_run_record(case, model_label, quota_state):
    """Cas non tenté après un arrêt de campagne : aucun appel API, aucune valeur fabriquée."""
    stop_code = quota_state.get("error_code") or "QUOTA_DAILY"
    case_info = dict(case, model_label=model_label,
                     context=case["context"] + f" [{model_label}]")
    return make_audit_record(
        case_info, "NOT_RUN", error_code=stop_code,
        error_message=(f"Non tente : arret de campagne ({stop_code}) au cas "
                       f"{quota_state['case_id']} ({quota_state['regime']})"),
        code_version=config.CODE_VERSION)


def _e10_not_selected_record(case, model_label):
    """Cas hors sélection sans résultat antérieur compatible : aucun appel API."""
    case_info = dict(case, model_label=model_label,
                     context=case["context"] + f" [{model_label}]")
    return make_audit_record(
        case_info, "NOT_RUN", error_code="NOT_SELECTED",
        error_message="Non tente : cas hors selection de la campagne",
        code_version=config.CODE_VERSION)


def _save_e10_family_copy(model_csv_dir, family_csv_dir):
    """Copie des fichiers du régime : la campagne d'une autre famille ne les écrase pas."""
    family_csv_dir.mkdir(parents=True, exist_ok=True)
    for name in E10_CAMPAIGN_FILES:
        source = model_csv_dir / name
        if source.exists():
            shutil.copy2(source, family_csv_dir / name)
    print(f"[SUCCESS] CSV E10/{model_csv_dir.name}/{family_csv_dir.name}/ saved.")


def _previous_e10_model(model_csv_dir):
    """Modèle de la campagne précédente de la famille, lu dans e10_campaign_summary.json."""
    try:
        with open(model_csv_dir / "e10_campaign_summary.json", encoding="utf-8") as f:
            return json.load(f).get("llm_model")
    except (OSError, ValueError):
        return None


def _report_quota_stop(quota_state):
    """Arrêt de campagne et délai estimé avant la réinitialisation du quota gratuit."""
    if quota_state.get("error_code") == "CREDIT_EXHAUSTED":
        print(f"[CREDIT] Credit API epuise au cas {quota_state['case_id']} "
              f"({quota_state['regime']}). Aucun nouvel appel : cas restants marques NOT_RUN. "
              f"Recharger le compte puis relancer run_experiment_E10(resume=True).")
        return
    reset_s = quota_state.get("reset_s")
    if reset_s is None:
        reset_s = seconds_until_quota_reset()
    quota_state["reset_s"] = reset_s
    if reset_s is not None:
        reset_local = datetime.now() + timedelta(seconds=reset_s)
        quota_state["reset_at"] = reset_local.isoformat(timespec="minutes")
        when = f"dans {format_duration(reset_s)} (vers {reset_local:%Y-%m-%d %H:%M}, heure locale)"
    else:
        when = "a minuit, heure du Pacifique (fuseau indisponible : installer tzdata)"
    print(f"[QUOTA] Quota journalier epuise au cas {quota_state['case_id']} "
          f"({quota_state['regime']}). Aucun nouvel appel API : cas restants marques NOT_RUN. "
          f"Reinitialisation estimee {when}. Relancer run_experiment_E10(resume=True).")


def _short_message(message, limit=120):
    message = " ".join(str(message or "").split())
    return message if len(message) <= limit else message[:limit - 3] + "..."


def _e10_fidelity_row(record):
    """Ligne du CSV de fidélité ; un cas sans rapport porte NaN, jamais 0."""
    status = record["status"]
    has_report = status in ("OK", "TRONQUE")
    params = record.get("llm_params") or {}

    def report_value(key):
        value = record.get(key)
        return value if has_report and value is not None else np.nan

    if has_report:
        if record.get("hallucination_initial"):
            error_type = "Hallucination: " + ", ".join(record.get("invented_initial") or [])
            error_type += (" (uncorrected)" if record.get("hallucination_final")
                           else f" (corrected in {record.get('correction_attempts', 0)} attempt(s))")
        else:
            error_type = "None"
        if status == "TRONQUE":
            reasons = "; ".join(record.get("truncation_reasons") or [])
            error_type = (f"TRUNCATED: {reasons}"
                          + ("" if error_type == "None" else f" | {error_type}"))
        if record.get("correction_error_code"):
            error_type += f" | correction interrompue: {record['correction_error_code']}"
    else:
        error_type = (f"{record.get('error_code') or 'OTHER'}: "
                      f"{_short_message(record.get('error_message'))}")

    truncated = record.get("truncated")
    return {
        "Case": record["case_id"],
        "Scenario (N, K, seed)": (f"{record['scenario']} (N={record['N']}, "
                                  f"K={record['K']}, seed={record['seed']})"),
        "Context": record.get("context"),
        "Status": status,
        "Error Code": record.get("error_code") or np.nan,
        "Hallucination Detected": (("Yes" if record.get("hallucination_initial") else "No")
                                   if has_report else "N/A"),
        "Correction / Error Type": error_type,
        "Initial Accuracy Rate": report_value("accuracy_initial"),
        "Final Accuracy Rate": report_value("accuracy_final"),
        "Numeric Status": report_value("numeric_status"),
        "Quadruplets Checked": report_value("quadruplets_checked"),
        "Quadruplets Invalid": report_value("quadruplets_invalid"),
        "Semantic Status": report_value("semantic_status"),
        "Semantic Score": report_value("semantic_score"),
        "Finish Reason": record.get("finish_reason") or np.nan,
        "Truncated": ("Yes" if truncated else "No") if has_report else np.nan,
        "Response Words": report_value("response_words"),
        "Run Date": record.get("run_date"),
        "LLM Model": params.get("model", "N/A"),
        "Temperature": params.get("temperature", np.nan),
        "Top-p": params.get("top_p", np.nan),
        "Top-k": params.get("top_k", np.nan),
        "Max Output Tokens": params.get("max_output_tokens", np.nan),
        "Directive Version": (record.get("directive_version")
                              or params.get("directive_version", "N/A")),
        "Code Version": record.get("code_version") or config.CODE_VERSION,
    }


def _write_e10_campaign_summary(model_csv_dir, model_label, records, quota_state,
                                n_reused, campaign_date, selected_cases=None):
    """Bilan e10_campaign_summary.json du régime : comptes par statut et cas à relancer."""
    counts = {status: 0 for status in E10_STATUSES}
    for rec in records:
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    params = get_llm_inference_params()
    summary = {
        "regime": model_label,
        "campaign_date": campaign_date,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "llm_model": params["campaign_model"],
        "directive_version": params["directive_version"],
        "semantic_audit_version": params["semantic_audit_version"],
        "code_version": config.CODE_VERSION,
        "n_cases": len(records),
        "counts": counts,
        "n_reused_without_api_call": n_reused,
        # Sélection du dashboard : cas retenus pour cette campagne
        "selected_cases": selected_cases or "ALL",
        "n_not_selected": sum(rec.get("error_code") == "NOT_SELECTED" for rec in records),
        "cases_to_rerun": [rec["case_id"] for rec in records if rec["status"] != "OK"],
        "quota_exhausted": quota_state["exhausted"],
        "stop_error_code": quota_state.get("error_code"),
        "quota_exhausted_at_case": quota_state.get("case_id"),
        "quota_reset_estimate_local": quota_state.get("reset_at"),
    }
    with open(model_csv_dir / "e10_campaign_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[SUMMARY] E10/{model_csv_dir.name} : "
          + ", ".join(f"{k} = {v}" for k, v in counts.items()))


def run_experiment_E10(verbose=False, resume=True, case_ids=None):
    # Modèle gelé pendant toute la campagne : le sélecteur du dashboard est désactivé
    lock_campaign_model(True)
    try:
        return _run_experiment_E10_locked(verbose=verbose, resume=resume, case_ids=case_ids)
    finally:
        lock_campaign_model(False)


def _run_experiment_E10_locked(verbose=False, resume=True, case_ids=None):
    e10_csv_dir = config.CSV_DIR / "E10"
    os.makedirs(e10_csv_dir, exist_ok=True)
    _warmup_solvers()

    # Vingt cas définis dans config.E10_CASES, partagés avec le menu du dashboard
    cases_def = [dict(case) for case in config.E10_CASES]
    # case_ids : sous-ensemble choisi dans le dashboard ; None pour les vingt cas
    selected_ids = None
    if case_ids is not None:
        known_ids = [case["case_id"] for case in cases_def]
        unknown = sorted(set(case_ids) - set(known_ids))
        if unknown or not case_ids:
            raise ValueError(f"Selection E10 invalide : {', '.join(unknown) or 'aucun cas'}")
        selected_ids = set(case_ids)
        print(f"[E10] Cas selectionnes ({len(selected_ids)}/{len(known_ids)}) : "
              + ", ".join(cid for cid in known_ids if cid in selected_ids))

    models = [
        {"name": "cochannel", "M": None, "folder": "cochannel"},
        {"name": "adjacent", "M": None, "folder": "adjacent"},
    ]

    all_results = {}
    # État partagé par les deux régimes : aucun appel API après un QUOTA_DAILY
    quota_state = {"exhausted": False, "case_id": None, "regime": None,
                   "error_code": None, "reset_s": None, "reset_at": None}
    campaign_date = datetime.now().isoformat(timespec="seconds")
    campaign_model = get_llm_inference_params()["campaign_model"]
    print(f"[E10] Modele de campagne : {campaign_model}")

    for model in models:
        model_name = model["name"]
        folder = model["folder"]
        model_csv_dir = e10_csv_dir / folder
        os.makedirs(model_csv_dir, exist_ok=True)
        # La reprise se fonde sur la dernière campagne de la même famille
        family_csv_dir = model_csv_dir / get_model_family_folder()

        results_for_model = []

        # [FIX-E10] Accumulateur dedie aux metriques du solveur, separe
        # des metriques de fidelite LLM. Ce CSV alimente l'audit
        # validate_results.py, qui ne doit verifier que les donnees
        # numeriques produites par le solveur et non celles du LLM.
        solver_metrics_rows = []
        model_label = "CCI-only" if model_name == "cochannel" else "CCI+ACI"
        raw_dir_llm, _ = _get_mode_folders(model_label)
        # Reprise : cas OK réutilisés sans appel API ; sinon, résidus archivés
        previous_model = _previous_e10_model(family_csv_dir)
        if resume and previous_model and previous_model != campaign_model:
            # Changement de modèle : aucun rapport réutilisable, résidus de l'autre modèle archivés
            reusable = {}
            n_moved = _archive_e10_artifacts(model_label)
            print(f"[ARCHIVE] E10/{folder} : modele {previous_model} remplace par "
                  f"{campaign_model}, {n_moved} fichier(s) archive(s).")
        elif resume:
            reusable = _load_reusable_e10_records(family_csv_dir, model_label)
            print(f"[RESUME] E10/{folder} : {len(reusable)} cas valides reutilises sans appel API.")
        else:
            reusable = {}
            n_moved = _archive_e10_artifacts(model_label)
            print(f"[ARCHIVE] E10/{folder} : {n_moved} fichier(s) de la campagne precedente archive(s).")
        audit_records = []
        n_reused = 0
        # Cas hors sélection : dernier résultat du même modèle repris sans appel API
        carried = (_load_reusable_e10_records(family_csv_dir, model_label,
                                              statuses=E10_CARRIED_STATUSES)
                   if selected_ids is not None and resume else {})

        for case in cases_def:
            if selected_ids is not None and case["case_id"] not in selected_ids:
                # Hors sélection : aucun appel API, dernier résultat compatible ou NOT_RUN
                if case["case_id"] in carried:
                    record, solver_row = carried[case["case_id"]]
                    audit_records.append(record)
                    if solver_row is not None:
                        solver_metrics_rows.append(solver_row)
                    n_reused += 1
                else:
                    audit_records.append(_e10_not_selected_record(case, model_label))
                continue
            if case["case_id"] in reusable:
                record, solver_row = reusable[case["case_id"]]
                audit_records.append(record)
                solver_metrics_rows.append(solver_row)
                n_reused += 1
                print(f"[RESUME] Case {case['case_id']} ({model_name}) : rapport du "
                      f"{record['run_date']} reutilise.")
                continue
            if quota_state["exhausted"]:
                audit_records.append(_e10_not_run_record(case, model_label, quota_state))
                continue
            print(f"[AUDIT] Running LLM analysis on case {case['case_id']} under model {model_name}...")

            sc_name = case["scenario"]
            N = case["N"]
            K = case["K"]
            seed = case["seed"]

            instances = all_instances.get(sc_name, {})
            if not instances:
                print(f"[ERROR] Scenario {sc_name} not found.")
                continue

            inst = None
            # Provenance de W, réutilisée par le validateur indépendant
            w_source, gen_area, gen_threshold = "stored", None, None
            if str(seed) not in instances:
                area = 300
                threshold = 50
                w_source, gen_area, gen_threshold = "generated", area, threshold
                positions = np.random.RandomState(seed).rand(N, 2) * area
                W = np.zeros((N, N))
                for i in range(N):
                    for j in range(i+1, N):
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < threshold * 0.4:
                            w = 4
                        elif dist < threshold * 0.65:
                            w = 2
                        elif dist < threshold:
                            w = 1
                        else:
                            w = 0
                        W[i, j] = w
                        W[j, i] = w
            else:
                inst = instances[str(seed)]
                positions = np.array(inst["positions"])
                W = np.array(inst["W"])

            if W.shape[0] != N:
                area = 300 if N > 50 else 200
                threshold = 50
                w_source, gen_area, gen_threshold = "generated", area, threshold
                positions = np.random.RandomState(seed).rand(N, 2) * area
                W = np.zeros((N, N))
                for i in range(N):
                    for j in range(i+1, N):
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < threshold * 0.4:
                            w = 4
                        elif dist < threshold * 0.65:
                            w = 2
                        elif dist < threshold:
                            w = 1
                        else:
                            w = 0
                        W[i, j] = w
                        W[j, i] = w

            bruit_level = 0.0
            mod_level = 0.0
            perturbation_kind = "none"
            # Perturbations strictement identiques à E7 (S6) et E8 (S7) pour la
            # même graine : mêmes fonctions, mêmes graines de perturbation.
            if sc_name == "S6":
                if "5%" in case["context"]:
                    bruit_level = 0.05
                elif "10%" in case["context"]:
                    bruit_level = 0.10
                elif "20%" in case["context"]:
                    bruit_level = 0.20
                W = apply_measurement_noise(
                    W, bruit_level, config.perturbation_seed(seed, bruit_level)
                )
                perturbation_kind = "noise"
            elif sc_name == "S7":
                # Les contextes #17 à #19 ne contiennent aucun pourcentage : sans
                # cette table, mod_level restait nul et W n'était jamais modifiée.
                mod_level = {"#17": 0.05, "#18": 0.10, "#19": 0.20}.get(case["case_id"], 0.0)
                W = apply_dynamic_modification(
                    W, mod_level, config.perturbation_seed(seed, mod_level)
                )
                perturbation_kind = "dynamic"
            perturbation_level = bruit_level if sc_name == "S6" else mod_level

            M = create_channel_interference_matrix(K) if model_name == "adjacent" else None
            num_restarts = 1 if case["case_id"] == "#20" else config.NUM_RESTARTS

            start_t = time.perf_counter()
            x_bd, history_bd, _, n_cci, n_aci, best_sweep = bdcenn_allocation(
                N, K, W, M=M,
                num_restarts=num_restarts,
                max_sweeps=config.MAX_SWEEPS_BD,
                random_order=config.RANDOM_ORDER,
                seed=config.algorithm_seed(seed),
                verbose=False,
            )
            time_bd = time.perf_counter() - start_t

            if history_bd:
                alloc_init = history_bd[0][2]
                cost_init = _compute_cost(alloc_init, W, M)
            else:
                cost_init = 0.0

            cost_final = _compute_cost(x_bd, W, M)
            n_cci_f, n_aci_f, n_total_f = _compute_all_conflicts(x_bd, W, M)
            used_channels = len(set(x_bd))

            algo_seed = config.algorithm_seed(seed)
            # Temps réels des baselines, initialisation du générateur exclue
            np.random.seed(algo_seed)
            t_start = time.perf_counter()
            x_rand = random_allocation(N, K)
            t_rand = time.perf_counter() - t_start

            np.random.seed(algo_seed)
            t_start = time.perf_counter()
            order_greedy = np.random.permutation(N).tolist()
            x_greedy = greedy_allocation(N, K, W, order=order_greedy, M=M)
            t_greedy = time.perf_counter() - t_start

            t_start = time.perf_counter()
            x_dsatur = dsatur_allocation(N, K, W, M=M)
            t_dsatur = time.perf_counter() - t_start

            baselines = {}
            for name, x_b, t_b in [("Random", x_rand, t_rand),
                                   ("Greedy", x_greedy, t_greedy),
                                   ("DSATUR", x_dsatur, t_dsatur)]:
                c = _compute_cost(x_b, W, M)
                c_cci_b, c_aci_b, _ = _compute_all_conflicts(x_b, W, M)
                baselines[name] = {
                    "cost": float(c),
                    "conflicts_cci": int(c_cci_b),
                    "conflicts_aci": int(c_aci_b),
                    "conflicts_total": int(c_cci_b + c_aci_b),
                    "time": float(t_b)
                }

            conflicting_cells = []
            for i in range(N):
                for j in range(i+1, N):
                    if W[i, j] > 0:
                        if M is None and x_bd[i] == x_bd[j]:
                            conflicting_cells.append(i)
                            conflicting_cells.append(j)
                        elif M is not None and M[x_bd[i], x_bd[j]] > 0:
                            conflicting_cells.append(i)
                            conflicting_cells.append(j)
            conflicting_cells = sorted(set(conflicting_cells))

            allocations_dict = {
                "Random": [int(c) for c in x_rand],
                "Greedy": [int(c) for c in x_greedy],
                "DSATUR": [int(c) for c in x_dsatur],
                "BD-CeNN": [int(c) for c in x_bd],
            }

            cell_positions = {int(i): [float(positions[i][0]), float(positions[i][1])] for i in range(N)}

            topology_edges_all = []
            for i in range(N):
                for j in range(i+1, N):
                    if W[i, j] > 0:
                        # int() tronquait les poids bruités (4,15 devenait 4)
                        topology_edges_all.append((int(i), int(j), _display_weight(W[i, j])))
            topology_edges_all.sort(key=lambda e: -e[2])
            total_edges = len(topology_edges_all)
            topology_edges = topology_edges_all[:80]

            cell_degree = np.zeros(N, dtype=int)
            cell_strength = np.zeros(N, dtype=float)
            for (i, j, w) in topology_edges_all:
                cell_degree[i] += 1
                cell_degree[j] += 1
                cell_strength[i] += w
                cell_strength[j] += w

            top_cells_idx = np.argsort(-cell_strength)[:10]
            cell_summary = [{"cell": int(idx),
                             "degree": int(cell_degree[idx]),
                             "strength": _display_weight(cell_strength[idx])}
                            for idx in top_cells_idx]

            threshold_value = float(inst["threshold"]) if (inst is not None and "threshold" in inst) else 0.0
            topology_meta = {"seed": int(seed), "threshold": threshold_value, "N": int(N), "K": int(K)}

            model_label = "CCI-only" if model_name == "cochannel" else "CCI+ACI"

            # [FIX-E10] Renommage "iterations" -> "sweeps" et ajout de
            # "num_restarts" pour exposer le budget de restarts au LLM.
            # Le vocabulaire est ainsi aligne sur la nomenclature figee
            # du memoire (sweep, restart).
            case_data = {
                "case_id": case["case_id"],
                "scenario": case["scenario"],
                "N": N, "K": K, "seed": seed,
                "context": case["context"] + f" [{model_label}]",
                "model_label": model_label,
                "metrics": {
                    "cost_initial": float(cost_init),
                    "cost_final": float(cost_final),
                    "conflicts": int(n_total_f),
                    "conflicts_cci": int(n_cci_f),
                    "conflicts_aci": int(n_aci_f),
                    "time_seconds": float(time_bd),
                    "sweeps": int(best_sweep),
                    "used_channels": int(used_channels),
                    "num_restarts": int(num_restarts),
                },
                "baselines": baselines,
                "conflicting_cells": conflicting_cells,
                "allocations": allocations_dict,
                "cell_positions": cell_positions,
                "topology_edges": topology_edges,
                "total_edges": int(total_edges),
                "cell_summary": cell_summary,
                "topology_meta": topology_meta,
                # Hors prompt : métadonnées pour l'en-tête du rapport PDF
                "algorithm_seed": int(config.algorithm_seed(seed)),
                "run_metadata": config.build_run_metadata(
                    scenario=case["scenario"], topology_seed=seed,
                    interference_mode=model_name, num_restarts=num_restarts,
                    perturbation_kind=perturbation_kind,
                    perturbation_level=perturbation_level,
                ),
            }

            # [FIX-E10] Accumulation d'une ligne de metriques du solveur
            # pour alimenter le CSV dedie a l'audit validate_results.py.
            # Ces metriques sont independantes de la fidelite LLM.
            solver_metrics_rows.append({
                "case_id":         case["case_id"],
                "scenario":        case["scenario"],
                "N":               int(N),
                "K":               int(K),
                "seed":            int(seed),
                "model_label":     model_label,
                "num_restarts":    int(num_restarts),
                "cost_initial":    float(cost_init),
                "cost_final":      float(cost_final),
                "conflicts_cci":   int(n_cci_f),
                "conflicts_aci":   int(n_aci_f),
                "conflicts_total": int(n_total_f),
                "time_seconds":    float(time_bd),
                "sweeps":          int(best_sweep),
                "used_channels":   int(used_channels),
                "algorithm_seed":  int(config.algorithm_seed(seed)),
                "assignment":      _assignment_json(x_bd),
                **_w_provenance(sc_name, N, K, seed, source=w_source,
                                threshold=gen_threshold, area=gen_area,
                                perturbation_kind=perturbation_kind,
                                perturbation_level=perturbation_level),
            })

            try:
                audit_result = audit_case(case_data, max_correction_attempts=2, model_folder=model_name)
            except Exception as e:
                print(f"[ERROR] Failed to audit case {case['case_id']} via LLM. Cause: {e}")
                audit_records.append(make_audit_record(
                    case_data, "LLM_FAILED", error_code="OTHER",
                    error_message=f"{type(e).__name__}: {e}"))
                continue
            results_for_model.append(audit_result)
            audit_records.append(audit_result["audit_record"])
            if audit_result["status"] in ("OK", "TRONQUE"):
                # Un rapport existe désormais : l'erreur d'un essai antérieur est obsolète
                (raw_dir_llm / f"{case['case_id']}_error.txt").unlink(missing_ok=True)
            else:
                print(f"[LLM_FAILED] Case {case['case_id']} : {audit_result['error_code']}")
            stop_code = next((code for code in (audit_result.get("error_code"),
                                                audit_result.get("correction_error_code"))
                              if code in CAMPAIGN_STOP_ERROR_CODES), None)
            if stop_code:
                quota_state.update(exhausted=True, case_id=case["case_id"],
                                   regime=model_label, error_code=stop_code,
                                   reset_s=audit_result.get("quota_reset_s"))
                _report_quota_stop(quota_state)

        all_results[model_name] = results_for_model

        # [FIX-E10] Export du CSV dedie aux metriques du solveur.
        # Ce fichier est lu par validate_results.py pour l'audit E10.
        llm_params = get_llm_inference_params()
        if solver_metrics_rows:
            df_solver = _annotate_metadata(pd.DataFrame(solver_metrics_rows), "S1-S7",
                                           model_name, llm_model=llm_params["model"])
            df_solver.to_csv(
                str(model_csv_dir / "solver_metrics_e10.csv"),
                index=False,
                float_format="%.9f",
            )
            _write_run_metadata(model_csv_dir, "E10", "S1-S7", model_name,
                                llm_model=llm_params["model"], llm_inference=llm_params)
            print(f"[SUCCESS] CSV E10/{folder}/solver_metrics_e10.csv saved.")

        # CSV de fidélité reconstruit sur l'ensemble des cas (réutilisés, audités,
        # non tentés), dans l'ordre de cases_def
        case_order = {c["case_id"]: idx for idx, c in enumerate(cases_def)}
        audit_records.sort(key=lambda rec: case_order.get(rec["case_id"], len(case_order)))
        df_eval = pd.DataFrame([_e10_fidelity_row(rec) for rec in audit_records])
        # Compteurs entiers ; cellule vide (NaN) pour un cas sans rapport
        for col in ("Quadruplets Checked", "Quadruplets Invalid", "Response Words",
                    "Top-k", "Max Output Tokens"):
            if col in df_eval.columns:
                df_eval[col] = pd.to_numeric(df_eval[col], errors="coerce").round().astype("Int64")
        df_eval.to_csv(str(model_csv_dir / "llm_fidelity_evaluation.csv"), index=False,
                       float_format="%.2f")
        print(f"[SUCCESS] CSV E10/{folder}/llm_fidelity_evaluation.csv saved.")
        _write_e10_campaign_summary(model_csv_dir, model_label, audit_records, quota_state,
                                    n_reused, campaign_date,
                                    selected_cases=(None if selected_ids is None else
                                                    [c["case_id"] for c in cases_def
                                                     if c["case_id"] in selected_ids]))
        _save_e10_family_copy(model_csv_dir, family_csv_dir)

    _validate_if_available("E10")
    print("\n" + "=" * 80)
    print("[SUCCESS] GLOBAL EXPERIMENT E10 COMPLETED.")
    print("=" * 80)


# ============================================================================
# MASTER ORCHESTRATOR
# ============================================================================
def run_all_experiments(verbose=False):
    print("\n[START] Executing standard analysis pipeline...")
    run_experiment_E1(verbose)
    run_experiment_E2(verbose)
    run_experiment_E3(verbose)
    run_experiment_E4(verbose)
    run_experiment_E5(verbose)
    run_experiment_E6(verbose)
    run_experiment_E7(verbose)
    run_experiment_E8(verbose)
    run_experiment_E9(verbose)
    run_experiment_E10(verbose)
    print("\n[FINISH] All execution pipelines fully completed.")


if __name__ == "__main__":
    run_all_experiments()