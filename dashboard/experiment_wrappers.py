"""
Wrappers around the batch experiment functions defined in experiments.py.

Each wrapper:
    1. Lazy-imports experiments.py (avoids crashing when scenarios_data.json is missing)
    2. Captures stdout via ThreadSafeLogBuffer
    3. Reports success/failure via structured return dict
    4. Preserves all 30-seed logic and reproducibility

None of these wrappers modify the underlying run_experiment_EX() logic.
"""

from pathlib import Path
from typing import Optional

from dashboard.log_capture import ThreadSafeLogBuffer, capture_stdout


# ---------------------------------------------------------------------------
# Metadata for each experiment
# ---------------------------------------------------------------------------

EXPERIMENTS_METADATA = {
    "E1": {
        "code": "E1",
        "title": "Vérification visuelle et référence exacte",
        "description": (
            "Colorie le graphe d'une topologie du scénario S1 (N = 8, K = 3) pour chaque "
            "méthode. Calcule aussi l'optimum exact des 30 topologies par énumération et "
            "l'écart de chaque méthode à cet optimum."
        ),
        "scenario": "S1",
        "seeds_used": "1 pour les figures, 30 pour la référence exacte",
        "estimated_time": "moins d'1 min",
        "outputs_dir": "`results/figures/E1/` et `results/csv/E1/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E2": {
        "code": "E2",
        "title": "Comparaison globale",
        "description": (
            'Compare les quatre méthodes en croisant N (30, 50), K (4, 6) et trois '
            'densités. Produit les figures du coût, des conflits, des canaux utilisés et du '
            'temps.'
        ),
        "scenario": "S2 et S3",
        "seeds_used": "1 à 30",
        "estimated_time": "5 à 10 min",
        "outputs_dir": "`results/figures/E2/` et `results/csv/E2/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E3": {
        "code": "E3",
        "title": "Impact du nombre de canaux K",
        "description": (
            'Mesure le coût et les conflits pour K = 2, 3, 4, 6 et 8, avec N = 50.'
        ),
        "scenario": "S4",
        "seeds_used": "1 à 30",
        "estimated_time": "5 à 10 min",
        "outputs_dir": "`results/figures/E3/` et `results/csv/E3/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E4": {
        "code": "E4",
        "title": "Impact de la densité",
        "description": (
            'Fait varier le seuil de portée (30, 50, 70) pour N = 50 et K = 6, soit trois '
            'niveaux de densité.'
        ),
        "scenario": "S3",
        "seeds_used": "1 à 30",
        "estimated_time": "5 à 8 min",
        "outputs_dir": "`results/figures/E4/` et `results/csv/E4/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E5": {
        "code": "E5",
        "title": "Convergence du BD-CeNN",
        "description": (
            'Suit le coût J(x) au fil des sweeps sur S2 et S3. Calcule la courbe moyenne, '
            "l'écart-type et l'histogramme des sweeps."
        ),
        "scenario": "S2 et S3",
        "seeds_used": "1 à 30",
        "estimated_time": "3 à 6 min",
        "outputs_dir": "`results/figures/E5/` et `results/csv/E5/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E6": {
        "code": "E6",
        "title": "Passage à l'échelle",
        "description": (
            'Fait varier N (8, 30, 50, 100, 200) avec K = 8 et mesure le temps, le coût et '
            "les sweeps. N = 200 occupe l'essentiel de la durée."
        ),
        "scenario": "topologies générées pour l'expérience",
        "seeds_used": "1 à 30",
        "estimated_time": "15 à 30 min",
        "outputs_dir": "`results/figures/E6/` et `results/csv/E6/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E7": {
        "code": "E7",
        "title": "Robustesse au bruit",
        "description": (
            'Bruite la matrice W à 5, 10 et 20 % pour N = 50 et K = 4, puis mesure le coût '
            'et les réaffectations. Un témoin sans bruit, avec une autre graine '
            'algorithmique, donne la variabilité propre au solveur.'
        ),
        "scenario": "S6",
        "seeds_used": "1 à 30",
        "estimated_time": "8 à 12 min",
        "outputs_dir": "`results/figures/E7/` et `results/csv/E7/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E8": {
        "code": "E8",
        "title": "Réseau dynamique",
        "description": (
            'Modifie 5, 10 et 20 % du réseau pour N = 45 et K = 5. Compare la reprise '
            "depuis l'allocation précédente (warm start) au départ aléatoire (cold start)."
        ),
        "scenario": "S7",
        "seeds_used": "1 à 30",
        "estimated_time": "10 à 15 min",
        "outputs_dir": "`results/figures/E8/` et `results/csv/E8/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E9": {
        "code": "E9",
        "title": "Minima locaux et restarts",
        "description": (
            "Compare le BD-CeNN avec 1, 5, 10 et 20 restarts à Greedy avec autant d'ordres "
            'de visite, pour N = 50 et K = 6.'
        ),
        "scenario": "S3",
        "seeds_used": "1 à 30",
        "estimated_time": "12 à 20 min",
        "outputs_dir": "`results/figures/E9/` et `results/csv/E9/`",
        "supports_cci": True,
        "supports_aci": True,
    },
    "E10": {
        "code": "E10",
        "title": "Audit du LLM sur 20 cas",
        "description": (
            'Fait rédiger un rapport par le LLM sur 20 cas tirés de S1 à S7, puis contrôle '
            'chaque chiffre et chaque comparaison. Produit un PDF par cas et un CSV de '
            'synthèse. Le modèle choisi reste gelé pendant la campagne.'
        ),
        "scenario": "20 cas, de S1 à S7",
        "seeds_used": "propres à chaque cas",
        "estimated_time": "20 à 40 min",
        "outputs_dir": "`results/csv/E10/` et `results/llm_reports/`",
        "supports_cci": True,
        "supports_aci": True,
    },
}


def get_experiment_metadata(code: str) -> dict:
    """Returns metadata dict for an experiment code (E1..E10)."""
    return EXPERIMENTS_METADATA.get(code, {})


def list_experiments() -> list:
    """Returns the ordered list of available experiment codes."""
    return list(EXPERIMENTS_METADATA.keys())


def list_e10_cases() -> list:
    """Cas de l'expérience E10 (identifiant, scénario, N, K, seed, contexte)."""
    import config
    return [dict(case) for case in config.E10_CASES]


# ---------------------------------------------------------------------------
# Lazy import of experiments module
# ---------------------------------------------------------------------------

_experiments_module = None


def _load_experiments_module():
    """
    Lazily imports the experiments module.
    Raises RuntimeError with a clear message if the underlying data is missing.
    """
    global _experiments_module
    if _experiments_module is not None:
        return _experiments_module

    import config
    if not Path(config.SCENARIOS_FILE).exists():
        raise RuntimeError(
            f"Fichier {config.SCENARIOS_FILE.name} introuvable. "
            f"Régénérez les topologies depuis la barre latérale."
        )

    try:
        import experiments
        _experiments_module = experiments
        return experiments
    except Exception as e:
        raise RuntimeError(
            f"Impossible de charger le module experiments : "
            f"{type(e).__name__}: {e}"
        )


# ---------------------------------------------------------------------------
# Individual experiment runners with log capture
# ---------------------------------------------------------------------------

def run_experiment(code: str, log_buffer: ThreadSafeLogBuffer,
                    also_print: bool = True, options: Optional[dict] = None) -> dict:
    """
    Runs a single experiment by code (E1..E10) with stdout capture.

    Args:
        code: Experiment identifier (e.g., "E3")
        log_buffer: Buffer to capture stdout into
        also_print: If True, also prints to real stdout for debugging
        options: Keyword arguments forwarded to run_experiment_<code> (case_ids for E10)

    Returns:
        Result dict with keys: code, success, error, duration_seconds
    """
    import time
    start = time.perf_counter()
    result = {
        "code": code,
        "success": False,
        "error": None,
        "duration_seconds": 0.0,
    }

    try:
        exp_mod = _load_experiments_module()
        func_name = f"run_experiment_{code}"
        func = getattr(exp_mod, func_name, None)
        if func is None:
            raise AttributeError(
                f"Fonction {func_name}() introuvable dans experiments.py"
            )

        with capture_stdout(log_buffer, also_print=also_print):
            print(f"===== Debut {code} =====")
            func(verbose=False, **(options or {}))
            print(f"===== Fin {code} =====")

        result["success"] = True
    except Exception as e:
        import traceback
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        log_buffer.write(f"\n[ERREUR] {result['error']}\n{result['traceback']}\n")
    finally:
        result["duration_seconds"] = time.perf_counter() - start

    return result


def run_multiple_experiments(codes: list, log_buffer: ThreadSafeLogBuffer,
                              stop_flag=None, also_print: bool = True,
                              options_by_code: Optional[dict] = None) -> dict:
    """
    Runs a sequence of experiments serially (never in parallel to preserve
    reproducibility of np.random.seed calls).

    Args:
        codes: List of experiment codes to run
        log_buffer: Shared log buffer
        stop_flag: Optional threading.Event; if set(), aborts before the next experiment
        also_print: If True, also prints to real stdout

    Returns:
        Summary dict with per-experiment results
    """
    import time
    summary = {
        "total": len(codes),
        "completed": 0,
        "succeeded": 0,
        "failed": 0,
        "aborted": False,
        "per_experiment": [],
        "total_duration_seconds": 0.0,
    }

    global_start = time.perf_counter()

    for i, code in enumerate(codes):
        if stop_flag is not None and stop_flag.is_set():
            log_buffer.write(f"\n[ANNULATION] Arret demande par l'utilisateur.\n")
            summary["aborted"] = True
            break

        log_buffer.write(f"\n{'='*70}\n")
        log_buffer.write(f"EXPERIENCE {i+1}/{len(codes)} : {code}\n")
        log_buffer.write(f"{'='*70}\n")

        res = run_experiment(code, log_buffer, also_print=also_print,
                             options=(options_by_code or {}).get(code))
        summary["per_experiment"].append(res)
        summary["completed"] += 1
        if res["success"]:
            summary["succeeded"] += 1
        else:
            summary["failed"] += 1

    summary["total_duration_seconds"] = time.perf_counter() - global_start
    return summary