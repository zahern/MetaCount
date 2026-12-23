"""A07 / P0.3: an optional predictor can be removed and the reduced model fit.

Uses the production SA search with a fixed seed and the production manual
fit for the reduced specification.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints


def test_a07_search_removes_optional_predictor_and_estimates_reduced_model(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(21)
    n = 80
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = rng.poisson(np.exp(0.4 + 0.5 * x + 0.35 * z))
    frame = pd.DataFrame(
        {"ID": np.arange(n), "Y": y, "x": x, "z": z, "noise": noise}
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")
    constraints = ModelConstraints()
    for variable in ("x", "z", "noise"):
        constraints.set_roles(variable, [0, 1])
    constraints.force_include("x", "z")
    evaluator = builder.build_evaluator(
        variables=["x", "z", "noise"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=5,
    )

    full_decision = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    full_score = float(evaluator.fitness(full_decision))
    assert np.isfinite(full_score)

    monkeypatch.chdir(tmp_path)
    result = builder.run(
        evaluator,
        algo="sa",
        max_iter=6,
        n_starts=1,
        seed=0,
        refit=False,
        init_solutions=[full_decision.copy()],
        T0=1.0,
    )

    best = np.asarray(result["best_solution"], dtype=int)
    assert best[:3].tolist() == [1, 1, 0]
    assert result["best_score"] < full_score
    assert result["model_spec"] is not None
    assert result["model_spec"]["fixed_terms"] == ["x", "z"]

    # Estimate the reduced specification with the production manual fit and
    # confirm the removed variable is absent from the fitted parameter table.
    manual_spec = builder.make_manual_spec(fixed_terms=["x", "z"])
    reduced_fit = builder.fit_manual_model(
        manual_spec=manual_spec, model="poisson", R=5, print_report=False
    )
    parameter_names = reduced_fit["coef_table"]["Parameter"].tolist()
    assert parameter_names == ["__INTERCEPT__", "x", "z"]
    assert reduced_fit["spec"].fixed_names == ("__INTERCEPT__", "x", "z")
    reduced_bic = float(reduced_fit["summary"]["bic"])
    assert reduced_bic < full_score
    assert reduced_bic == pytest.approx(float(result["best_score"]), abs=0.05)
