"""A10 / P0.3: strong heredity rejects and repairs orphan interactions.

Uses the production count search evaluator, SA repair and NSGA2 repair.
"""

import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.Solvers_METAJAX import (
    AdvancedSimulatedAnnealing,
    NSGA2Engine,
)


def _frame():
    rng = np.random.default_rng(7)
    n = 24
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(1.5, n),
            "OFFSET": np.zeros(n),
            "x": x,
            "z": z,
            "x_z": x * z,
        }
    )


def test_a10_strong_heredity_rejects_orphan_and_repair_enforces_parents():
    builder = ExperimentBuilder(
        df=_frame(), id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    evaluator = builder.build_search(
        model_family="count",
        variables=["x", "z", "x_z"],
        strong_heredity={"x_z": ["x", "z"]},
        default_roles=[0, 1],
        max_latent_classes=1,
        R=3,
    )
    assert evaluator.strong_heredity == {"x_z": ("x", "z")}

    orphan = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)
    assert evaluator.build_spec(orphan) is None
    assert "strong heredity" in evaluator.last_rejection_reason

    full = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    full_spec = evaluator.build_spec(full)
    assert full_spec is not None
    assert set(full_spec["fixed_terms"]) == {"x", "z", "x_z"}

    sa_solver = AdvancedSimulatedAnnealing(
        evaluator=evaluator, dimension=7, max_iter=1
    )
    sa_repaired = sa_solver.repair(orphan.copy())
    assert sa_repaired[:3].tolist() == [0, 0, 0]
    assert sa_solver.repair(full.copy())[:3].tolist() == [1, 1, 1]

    nsga = NSGA2Engine(
        evaluator=evaluator,
        operator=None,
        dimension=7,
        pop_size=4,
        max_iter=1,
    )
    assert nsga.constraint_violation(orphan) == 1.0
    nsga_repaired = nsga.repair(orphan.copy())
    assert nsga_repaired[:3].tolist() == [0, 0, 0]
    assert nsga.repair(full.copy())[:3].tolist() == [1, 1, 1]
