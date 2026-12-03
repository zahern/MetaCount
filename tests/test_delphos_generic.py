"""Generic Delphos environment for multivariate / pavement genomes."""

from __future__ import annotations

import numpy as np

from metacountregressor.copilot.delphos.generic import (
    GenericSearchSpace,
    run_generic_delphos,
)


def test_generic_delphos_runs_one_episode():
    space = GenericSearchSpace([[0, 1, 2]] * 3, family="test")

    def fitness(decision):
        x = np.asarray(decision, dtype=float)
        return float(np.sum((x - 1.0) ** 2) + 10.0)

    result = run_generic_delphos(
        space,
        fitness,
        n_episodes=1,
        seed=0,
        max_steps=4,
        family="test",
    )
    assert result["episodes"] == 1
    assert len(result["best_solution"]) == 3
    assert np.isfinite(result["best_score"])
