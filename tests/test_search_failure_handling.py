"""Production search entry-point tests for issue #49 failure handling."""
import traceback

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.main_hpc import CountModel
from metacountregressor.search_errors import (
    EnvironmentDependencyError,
    InvalidSpecificationError,
    NumericalEstimationError,
    SearchFailureTracker,
    evaluate_safely,
)


def _toy(n=240, seed=0):
    rng = np.random.default_rng(seed)
    aadt = rng.uniform(2000, 60000, n)
    x = rng.normal(size=n)
    mu = np.exp(-9.0 + 0.6 * np.log(aadt) + 0.3 * x)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(mu),
            "AADT": aadt,
            "X": x,
            "OFFSET": 0.0,
        }
    )


def _evaluator(df=None, seed=0, n_vars=2):
    df = _toy(seed=seed) if df is None else df
    if n_vars == 3 and "Z" not in df.columns:
        rng = np.random.default_rng(seed + 1000)
        df = df.assign(Z=rng.normal(size=len(df)))
    variables = ["AADT", "X", "Z"][:n_vars]
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    for var in variables:
        c.set_roles(var, [0, 1])
    c.force_include("AADT")
    ev = builder.build_evaluator(
        variables=variables,
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=30,
    )
    return builder, ev


def test_sa_search_records_numerical_failure_and_continues(monkeypatch, capsys):
    builder, ev = _evaluator(seed=1)
    original_fit = CountModel.fit
    calls = {"n": 0}

    def flaky_fit(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(CountModel, "fit", flaky_fit)

    result = builder.run(
        ev, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
    )

    assert calls["n"] >= 2
    assert np.isfinite(result["best_score"])
    assert result["best_score"] < 1e12
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert any(
        f["category"] == "numerical_estimation"
        and "converge" in f["short_message"].lower()
        for f in result["failures"]
    )
    assert result["failure_diagnostics"]["total_failures"] >= 1

    # Failed candidates are never cached as successful penalty values.
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )

    printed = capsys.readouterr().out
    assert "[search failures]" in printed
    assert "numerical_estimation" in printed


@pytest.mark.parametrize(
    "exc_type, message",
    [
        (AttributeError, "missing search attribute"),
        (TypeError, "bad search type"),
        (IndexError, "bad search index"),
    ],
)
def test_unexpected_exceptions_propagate_through_sa(monkeypatch, exc_type, message):
    builder, ev = _evaluator()

    def boom(decision):
        raise exc_type(message)

    monkeypatch.setattr(ev, "fitness", boom)

    with pytest.raises(exc_type, match=message) as excinfo:
        builder.run(ev, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False)

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "boom" in frames


def test_environment_dependency_failure_is_fatal_in_search(monkeypatch):
    builder, ev = _evaluator()

    def broken_import(decision):
        raise ImportError("No module named 'jax'")

    monkeypatch.setattr(ev, "fitness", broken_import)

    with pytest.raises(EnvironmentDependencyError, match="pip install jax"):
        builder.run(ev, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False)


def test_invalid_specification_penalised_and_recorded_not_cached():
    class FakeEval:
        mode = "single"

        def __init__(self):
            self.failure_tracker = SearchFailureTracker()
            self.cache = {}

        def fitness(self, decision):
            if decision == "bad":
                raise InvalidSpecificationError("unknown model 'nope'")
            return 42.0

    ev = FakeEval()
    assert evaluate_safely(ev, "bad") == 1e12
    assert "bad" not in ev.cache
    assert ev.failure_tracker.counts() == {"invalid_specification": 1}
    assert evaluate_safely(ev, "good") == 42.0


def test_expected_numerical_failure_penalty_matches_mode():
    class FakeEval:
        def __init__(self, mode):
            self.mode = mode
            self.failure_tracker = SearchFailureTracker()

        def fitness(self, decision):
            raise NumericalEstimationError("non-finite log-likelihood")

    single = FakeEval("single")
    assert evaluate_safely(single, [1]) == 1e12
    multi = FakeEval("multi")
    penalty = evaluate_safely(multi, [1])
    assert np.allclose(penalty, [1e12, 1e12])


def test_valid_fixed_seed_search_is_unchanged_and_has_no_failures():
    builder_a, ev_a = _evaluator(seed=3)
    result_a = builder_a.run(
        ev_a, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
    )
    builder_b, ev_b = _evaluator(seed=3)
    result_b = builder_b.run(
        ev_b, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
    )

    assert result_a["failure_counts"] == result_b["failure_counts"]
    assert np.isfinite(result_a["best_score"])
    assert result_a["best_score"] < 1e12
    assert result_a["best_score"] == result_b["best_score"]
    assert np.array_equal(result_a["best_solution"], result_b["best_solution"])


def test_ga_search_records_numerical_failure_and_continues(monkeypatch):
    from metacountregressor.genetic_algorithm import MultiStartGA

    _, ev = _evaluator(seed=2, n_vars=3)
    original_fit = CountModel.fit
    calls = {"n": 0}

    def flaky_fit(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(CountModel, "fit", flaky_fit)

    solver = MultiStartGA(
        evaluator=ev,
        dimension=2 * len(ev.vars) + 1,
        n_starts=1,
        population_size=4,
        max_iter=1,
        min_active=3,
    )
    solutions, scores = solver.optimize()
    result = solver.results[0]

    assert calls["n"] >= 2
    assert np.isfinite(result["best_score"])
    assert result["best_score"] < 1e12
    assert np.isclose(float(np.min(scores)), result["best_score"])
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert all(
        f["category"] == "numerical_estimation" for f in result["failures"]
    )
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )
