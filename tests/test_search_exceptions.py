"""A15 / P0.4: unexpected estimator exceptions keep the original traceback.

Patches the optimizer hook inside the production CountModel.fit call to raise
an unexpected AttributeError during a real SA search.
"""

import traceback

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints, main_hpc


def test_a15_unexpected_exception_propagates_with_original_traceback(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(22)
    n = 80
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(1.5, size=n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")
    constraints = ModelConstraints()
    for variable in ("x", "z"):
        constraints.set_roles(variable, [0, 1])
    evaluator = builder.build_evaluator(
        variables=["x", "z"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=3,
    )
    incumbent = np.array([1, 1, 0, 0, 0], dtype=int)
    incumbent_score = float(evaluator.fitness(incumbent))
    assert np.isfinite(incumbent_score)

    def sudden_optimizer_bug(solver, init, label=None):
        raise AttributeError("unexpected optimizer attribute failure")

    monkeypatch.setattr(main_hpc, "run_lbfgs_with_trace", sudden_optimizer_bug)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        AttributeError, match="unexpected optimizer attribute failure"
    ) as excinfo:
        builder.run(
            evaluator,
            algo="sa",
            max_iter=2,
            n_starts=1,
            seed=0,
            refit=False,
            init_solutions=[incumbent.copy()],
            T0=1.0,
        )

    frames = [item.name for item in traceback.extract_tb(excinfo.tb)]
    assert "sudden_optimizer_bug" in frames
    assert "fit" in frames
    assert "fitness" in frames
    # The failure is not recorded as an expected search failure or cached.
    tracker = getattr(evaluator, "failure_tracker", None)
    if tracker is not None:
        assert tracker.counts() == {}
    assert set(evaluator.cache) == {tuple(incumbent)}
    assert evaluator.cache[tuple(incumbent)] == pytest.approx(
        incumbent_score, abs=1e-9
    )
