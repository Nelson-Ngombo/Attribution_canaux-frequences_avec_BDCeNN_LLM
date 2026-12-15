"""
Reconstitution du meilleur restart du BD-CeNN, cellule par cellule.

Le solveur conserve l'allocation obtenue à la fin de chaque sweep, mais pas
l'ordre de visite des cellules. Cet ordre est retrouvé avec les graines du
solveur, puis la règle locale est rejouée. Chaque fin de sweep est comparée à
l'historique enregistré : un écart fait revenir à une lecture sweep par sweep.
Le solveur n'est ni modifié ni relancé, et aucun temps n'est mesuré ici.
"""

import numpy as np

import config
from bdcenn_solver import _ENERGY_TOL, restart_seed_sequence
from metrics import (compute_cost_cci, compute_cost_cci_aci, count_conflicts_aci,
                     count_conflicts_cci, create_channel_interference_matrix)


def _replay_sweeps(history, W, spectral, seed):
    """Changements de canal du restart de graine seed, ou None s'il diffère de l'historique."""
    n_cells, n_channels = len(W), len(spectral)
    rng = np.random.RandomState(seed)
    x = rng.randint(0, n_channels, size=n_cells)
    if not np.array_equal(x, history[0][2]):
        return None
    moves = []
    for sweep, _, expected in history[1:]:
        order = rng.permutation(n_cells) if config.RANDOM_ORDER else np.arange(n_cells)
        for rank, cell in enumerate(order):
            energies = spectral[:, x] @ W[cell]
            lowest = energies.min() + _ENERGY_TOL
            if energies[x[cell]] > lowest:
                x[cell] = int(np.flatnonzero(energies <= lowest)[0])
                moves.append((sweep - 1 + (rank + 1) / n_cells, sweep, int(cell), int(x[cell])))
        if not np.array_equal(x, expected):
            return None
    return moves


def _sweep_differences(history):
    """Repli : changements relevés entre deux fins de sweep."""
    moves = []
    for (_, _, before), (sweep, _, after) in zip(history, history[1:]):
        moves += [(float(sweep), sweep, int(cell), int(after[cell]))
                  for cell in np.flatnonzero(np.asarray(before) != np.asarray(after))]
    return moves


def build_replay(topology, result) -> dict:
    """Données de l'animation : état initial, changements de canal et coût après chacun."""
    mode = result.interference_mode
    history = result.energy_history
    W = np.asarray(topology.W, dtype=float)
    M = (create_channel_interference_matrix(topology.K, decay=config.ALPHA, cutoff=config.CUTOFF)
         if mode == "cci_aci" else None)
    spectral = np.asarray(M) if M is not None else np.eye(topology.K)
    np.fill_diagonal(W, 0)

    moves = None
    seed = result.metadata.get("algorithm_seed")
    if seed is not None:
        restarts = result.metadata.get("num_restarts", config.NUM_RESTARTS)
        for restart_seed in restart_seed_sequence(seed, restarts):
            moves = _replay_sweeps(history, W, spectral, restart_seed)
            if moves is not None:
                break
    exact = moves is not None
    if not exact:
        moves = _sweep_differences(history)

    def measure(x):
        cost = compute_cost_cci_aci(x, W, M) if M is not None else compute_cost_cci(x, W)
        return [round(float(cost), 4), int(count_conflicts_cci(x, W)),
                int(count_conflicts_aci(x, W, cutoff=config.CUTOFF)) if M is not None else 0]

    x = np.array(history[0][2], dtype=int, copy=True)
    start = [int(c) for c in x]
    start_values = measure(x)
    steps = []
    for time, sweep, cell, channel in moves:
        x[cell] = channel
        steps.append([round(time, 3), sweep, cell, channel] + measure(x))
    rows, cols = np.nonzero(np.triu(W, 1))
    return {
        "exact": exact,
        "area": float(topology.area),
        "positions": [[round(float(px), 2), round(float(py), 2)] for px, py in topology.positions],
        "edges": [[int(i), int(j)] for i, j in zip(rows, cols)],
        "cutoff": config.CUTOFF if M is not None else 0,
        "channels": int(topology.K),
        "sweeps": len(history) - 1,
        "start": start,
        "startValues": start_values,
        "steps": steps,
    }
