"""A12 / P0.4: rank-deficient candidates are rejected before selection.

Exercises the production screening helpers, the structure evaluator and the
temporal design rank check.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    ExperimentBuilder,
    ModelConstraints,
    TemporalSpec,
    build_temporal_design,
    check_identifiability,
)
from metacountregressor.main_hpc import CountModel, check_identification
from metacountregressor.search_errors import InvalidSpecificationError


def test_a12_rank_deficiency_screening_and_temporal_drops():
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [2.0, 4.0, 6.0, 8.0],
            "constant": [1.0, 1.0, 1.0, 1.0],
        }
    )
    report = check_identifiability(frame, ["a", "b", "constant"])
    assert report.ok is False
    assert report.constant == ("constant",)
    assert "b" in report.dependent

    rows = 24
    train = pd.DataFrame(
        {
            "hour_of_day": (8.0 + np.arange(rows) * 0.7) % 24.0,
            "weekday": np.arange(rows) % 7,
            "relative_hour": np.array([-1.0, 0.5, 3.0, 2.5])[
                np.arange(rows) % 4
            ],
            "stadium_distance": 1.0,
        }
    )
    spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="distance_phase",
    )
    design = build_temporal_design(train, spec)
    assert design.dropped
    assert design.dropped["distance_pre"] in {"dependent", "constant"}
    assert design.dropped["distance_post"] in {"dependent", "constant"}
    assert design.metadata["dropped"] == design.dropped
    assert "distance_pre" not in design.columns
    assert "distance_post" not in design.columns
    assert "interaction" not in design.groups
    assert set(design.features.columns) - set(design.columns) == set(
        design.dropped
    )
    matrix = design.features[design.columns].to_numpy(dtype=float)
    assert design.columns == list(dict.fromkeys(design.columns))
    assert np.linalg.matrix_rank(
        np.column_stack([np.ones(len(matrix)), matrix])
    ) == matrix.shape[1] + 1


def test_a12_collinear_candidate_rejected_before_estimator(monkeypatch):
    rng = np.random.default_rng(4)
    n = 60
    x = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "x": x,
            "x2": 2.0 * x,
            "x3": -x,
            "Y": rng.poisson(np.exp(0.3 + 0.4 * x)),
        }
    )
    frame["constant"] = 1.0
    bad_vars, reasons = check_identification(
        frame, "ID", ["x", "x2", "x3", "constant"]
    )
    assert "constant" in bad_vars
    assert reasons["constant"] == "only one unique value"
    collinear_bad = bad_vars - {"constant"}
    assert collinear_bad
    assert all("collinearity" in reasons[name] for name in collinear_bad)

    builder = ExperimentBuilder(
        df=frame, id_col="ID", y_col="Y"
    )
    constraints = ModelConstraints()
    for variable in ("x", "x2", "x3"):
        constraints.set_roles(variable, [0, 1])
    evaluator = builder.build_evaluator(
        variables=["x", "x2", "x3"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=4,
    )

    calls = []
    monkeypatch.setattr(
        CountModel,
        "fit",
        lambda self, *args, **kwargs: calls.append(1),
    )
    decision = np.array([1, 1, 0, 0, 0, 0, 0], dtype=int)
    assert evaluator.build_spec(decision) is None
    assert "unidentifiable" in evaluator.last_rejection_reason
    assert "collinearity" in evaluator.last_rejection_reason
    with pytest.raises(
        InvalidSpecificationError, match="unidentifiable|collinearity"
    ):
        evaluator.fitness(decision)
    assert calls == []
    assert evaluator.cache == {}
