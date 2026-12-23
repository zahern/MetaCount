"""A08 / P0.3: search moves cover add, remove and stepwise replacement.

Exercises the production neighbour generator with a production evaluator and
checks that every generated neighbour decodes to a valid model specification.
"""

import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing


def test_a08_neighbour_generator_covers_add_remove_stepwise_and_valid_specs():
    rng = np.random.default_rng(3)
    n = 40
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(1.5, size=n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "w": rng.normal(size=n),
            "v": rng.normal(size=n),
        }
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")
    constraints = ModelConstraints()
    for variable in ("x", "z", "w", "v"):
        constraints.set_roles(variable, [0, 1])
    evaluator = builder.build_evaluator(
        variables=["x", "z", "w", "v"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=3,
    )
    solver = AdvancedSimulatedAnnealing(
        evaluator=evaluator, dimension=9, max_iter=1
    )
    start = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)
    assert evaluator.build_spec(start) is not None

    counts = {"add": 0, "remove": 0, "stepwise": 0, "other": 0}
    np.random.seed(123)
    for _ in range(300):
        neighbor = solver.generate_neighbor(start.copy(), T=1.0, min_active=1)
        assert neighbor.shape == start.shape
        added = (start[:4] == 0) & (neighbor[:4] != 0)
        removed = (start[:4] != 0) & (neighbor[:4] == 0)
        if added.any() and removed.any():
            counts["stepwise"] += 1
        elif added.any():
            counts["add"] += 1
        elif removed.any():
            counts["remove"] += 1
        else:
            counts["other"] += 1

        spec = evaluator.build_spec(neighbor)
        assert spec is not None
        active = set(spec["fixed_terms"]) | set(spec["rdm_terms"])
        assert active
        assert active.issubset({"x", "z", "w", "v"})

    assert counts["add"] > 0
    assert counts["remove"] > 0
    assert counts["stepwise"] > 0
