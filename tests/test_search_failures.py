"""A13 / P0.4: a failed candidate fit is recorded without corrupting search.

Uses the real production evaluator and SA search.  The optimizer hook is
patched to return a non-converged state after the valid incumbent is cached.
"""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from metacountregressor import ExperimentBuilder, ModelConstraints, main_hpc


def test_a13_failed_fit_is_recorded_and_incumbent_is_kept(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(21)
    n = 80
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    noise = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(np.exp(0.4 + 0.5 * x + 0.35 * z)),
            "x": x,
            "z": z,
            "noise": noise,
        }
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")
    constraints = ModelConstraints()
    for variable in ("x", "z", "noise"):
        constraints.set_roles(variable, [0, 1])
    evaluator = builder.build_evaluator(
        variables=["x", "z", "noise"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=5,
    )
    incumbent = np.array([1, 1, 0, 0, 0, 0, 0], dtype=int)
    incumbent_score = float(evaluator.fitness(incumbent))
    assert np.isfinite(incumbent_score)

    calls = {"count": 0}

    def failing_optimizer(solver, init, label=None):
        calls["count"] += 1
        return (
            SimpleNamespace(
                params=np.zeros_like(np.asarray(init, dtype=float)),
                state=SimpleNamespace(
                    success=False, error=0.0, iter_num=1, value=1.0
                ),
            ),
            None,
        )

    monkeypatch.setattr(main_hpc, "run_lbfgs_with_trace", failing_optimizer)
    monkeypatch.chdir(tmp_path)
    result = builder.run(
        evaluator,
        algo="sa",
        max_iter=4,
        n_starts=1,
        seed=0,
        refit=False,
        init_solutions=[incumbent.copy()],
        T0=1.0,
    )

    assert calls["count"] >= 1
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert any(
        failure["category"] == "numerical_estimation"
        and "converge" in failure["short_message"].lower()
        for failure in result["failures"]
    )
    assert result["best_solution"].tolist() == incumbent.tolist()
    assert result["best_score"] == pytest.approx(incumbent_score, abs=1e-9)
    assert result["model_spec"] is not None
    assert result["model_spec"]["fixed_terms"] == ["x", "z"]

    # The failed candidate is not cached as a penalty score.
    assert set(evaluator.cache) == {tuple(incumbent)}
    assert evaluator.cache[tuple(incumbent)] == pytest.approx(
        incumbent_score, abs=1e-9
    )
    assert all(
        np.isfinite(float(value)) and float(value) < 1e12
        for value in evaluator.cache.values()
    )
