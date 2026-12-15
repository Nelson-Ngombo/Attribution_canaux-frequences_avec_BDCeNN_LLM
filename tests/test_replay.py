"""La reconstitution doit aboutir exactement au résultat du solveur."""

import numpy as np
import pytest

from dashboard.replay import build_replay
from experiment_runner import ExperimentRunner, build_topology


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_replay_matches_solver(seed):
    topology = build_topology(30, 4, 150, 45, seed)
    record = ExperimentRunner(num_restarts=4).run_single(topology, modes=["cci", "cci_aci"])
    for result in record.solver_results["BD-CeNN"].values():
        replay = build_replay(topology, result)
        assert replay["exact"]
        x = list(replay["start"])
        costs = [replay["startValues"][0]]
        for _, _, cell, channel, cost, _, _ in replay["steps"]:
            x[cell] = channel
            costs.append(cost)
        assert x == [int(c) for c in result.assignment]
        assert costs[-1] == pytest.approx(result.cost)
        # La règle locale n'accepte que des baisses strictes du coût
        assert all(np.diff(costs) < 0)
        assert replay["steps"][-1][5] == result.n_conflicts_cci
        assert replay["steps"][-1][6] == result.n_conflicts_aci
