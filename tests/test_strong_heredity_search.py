"""Focused strong-heredity search tests that do not fit a model."""

import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.Solvers_METAJAX import NSGA2Engine


def _make_frame():
    rng = np.random.default_rng(7)
    n = 24
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    return pd.DataFrame({
        "ID": np.arange(n),
        "Y": rng.poisson(1.5, n),
        "OFFSET": np.zeros(n),
        "x": x,
        "z": z,
        "x_z": x * z,
    })


def test_build_search_passes_strong_heredity_to_evaluator():
    builder = ExperimentBuilder(
        df=_make_frame(), id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    constraints = ModelConstraints().strong_heredity(("x_z", "x", "z"))
    orphan = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)

    paths = [
        {"constraints": constraints},
        {"strong_heredity": {"x_z": ["x", "z"]}},
    ]
    for extra in paths:
        evaluator = builder.build_search(
            model_family="count",
            variables=["x", "z", "x_z"],
            max_latent_classes=1,
            R=3,
            default_roles=[0, 1],
            **extra,
        )
        assert evaluator.strong_heredity == {"x_z": ("x", "z")}
        assert evaluator.build_spec(orphan) is None
        assert "strong heredity" in evaluator.last_rejection_reason
        full = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
        full_spec = evaluator.build_spec(full)
        assert full_spec is not None
        assert set(full_spec["fixed_terms"]) == {"x", "z", "x_z"}


def test_nsga_repair_drops_orphan_child_without_fit():
    class FakeEvaluator:
        vars = ["x", "z", "x_z"]
        allowed_roles = {name: [0, 1] for name in vars}
        mutual_exclusion = None
        strong_heredity = {"x_z": ("x", "z")}
        max_latent_classes = 1

    engine = NSGA2Engine(
        evaluator=FakeEvaluator(),
        operator=None,
        dimension=7,
        pop_size=4,
        max_iter=1,
    )
    orphan = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)
    assert engine.constraint_violation(orphan) == 1.0
    repaired = engine.repair(orphan.copy())
    assert repaired[:3].tolist() == [0, 0, 0]

    full = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    assert engine.repair(full.copy())[:3].tolist() == [1, 1, 1]
