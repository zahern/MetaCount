"""A16 / P0.4: failed candidates leave the incumbent and state usable.

Runs a real SA search with a patched failing optimizer after caching a valid
incumbent, then restores the optimizer and evaluates a new valid candidate.
"""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from metacountregressor import ExperimentBuilder, ModelConstraints, main_hpc


def test_a16_incumbent_and_cache_survive_failed_candidate(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(23)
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
    incumbent_spec = evaluator.build_spec(incumbent)
    assert incumbent_spec is not None

    original_optimizer = main_hpc.run_lbfgs_with_trace

    def failing_optimizer(solver, init, label=None):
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

    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["best_solution"].tolist() == incumbent.tolist()
    assert result["best_score"] == pytest.approx(incumbent_score, abs=1e-9)
    assert result["model_spec"] is not None
    assert result["model_spec"]["fixed_terms"] == incumbent_spec["fixed_terms"]
    assert np.array_equal(
        evaluator._last_successful_decision, incumbent
    )
    assert set(evaluator.cache) == {tuple(incumbent)}
    assert all(
        np.isfinite(float(value)) and float(value) < 1e12
        for value in evaluator.cache.values()
    )

    # Restore the real optimizer.  A new valid candidate must fit and cache
    # normally, while the earlier result stays intact.
    monkeypatch.setattr(main_hpc, "run_lbfgs_with_trace", original_optimizer)
    # The evaluator blacklists structures that failed estimation (search
    # failure handling, #49/#50); real failures are deterministic, so that is
    # correct. The failure injected above is transient by construction, so
    # forget it before checking that a candidate the SA may already have
    # tried now fits and caches normally.
    evaluator._failed_structures.clear()
    # Also drop the "same structure as the previous request" guard, which
    # would otherwise return the historic 1e12 penalty if the SA's last
    # (failed) request was this structure.
    evaluator.structure_cache.clear()
    new_decision = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    new_score = float(evaluator.fitness(new_decision))
    assert np.isfinite(new_score)
    assert new_score < 1e12
    assert set(evaluator.cache) == {
        tuple(incumbent),
        tuple(new_decision),
    }
    assert evaluator.cache[tuple(incumbent)] == pytest.approx(
        incumbent_score, abs=1e-9
    )
    assert all(
        np.isfinite(float(value)) and float(value) < 1e12
        for value in evaluator.cache.values()
    )
    assert result["best_solution"].tolist() == incumbent.tolist()
    assert result["best_score"] == pytest.approx(incumbent_score, abs=1e-9)
