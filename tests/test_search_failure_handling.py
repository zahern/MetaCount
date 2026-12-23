"""Production search entry-point tests for issue #49 failure handling."""
import traceback
from types import SimpleNamespace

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


def _install_fake_count_model(monkeypatch, mode="flaky"):
    calls = {"n": 0}

    def fake_fit(self, *args, **kwargs):
        calls["n"] += 1
        if mode == "flaky" and calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        if mode == "propagate":
            raise AttributeError("boom count fit")
        return SimpleNamespace(params=np.ones(200, dtype=float))

    monkeypatch.setattr(CountModel, "fit", fake_fit)
    monkeypatch.setattr(CountModel, "bic", lambda self: 10.0)
    monkeypatch.setattr(CountModel, "loglik", lambda self: -5.0)
    return calls


def _normalise_decision_key(decision):
    return tuple(
        int(round(float(x))) for x in np.asarray(decision).ravel().tolist()
    )


def _instrument_evaluator(monkeypatch, ev):
    records = {"failed_keys": []}
    original_fitness = ev.fitness

    def fitness(decision):
        try:
            return original_fitness(decision)
        except NumericalEstimationError:
            records["failed_keys"].append(
                _normalise_decision_key(decision)
            )
            raise

    monkeypatch.setattr(ev, "fitness", fitness)
    return records


def _disable_nsga_output(monkeypatch):
    from metacountregressor.Solvers_METAJAX import NSGA2Engine

    for name in (
        "save_search_stats_txt",
        "save_search_stats_csv",
        "finalize_plots",
    ):
        monkeypatch.setattr(NSGA2Engine, name, lambda *a, **k: None)


@pytest.mark.parametrize("algo", ["de", "hs"])
def test_de_hs_search_rejects_invalid_specs_before_estimator(
    monkeypatch, algo, tmp_path
):
    from metacountregressor.Solvers_METAJAX import NSGA2Engine

    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    builder, ev = _evaluator(seed=1)
    calls = _install_fake_count_model(monkeypatch, mode="ok")
    original_init_pop = NSGA2Engine._initialise_start_pop
    bad_keys = []

    def init_with_invalid(self):
        pop = np.asarray(original_init_pop(self)).copy()
        pop[0, 0] = 99
        bad_keys.append(_normalise_decision_key(pop[0]))
        return pop

    monkeypatch.setattr(
        NSGA2Engine, "_initialise_start_pop", init_with_invalid
    )

    result = builder.run(
        ev,
        algo=algo,
        population_size=4,
        max_iter=1,
        n_jobs=1,
        seed=0,
        refit=False,
    )

    assert calls["n"] >= 1
    assert bad_keys
    assert result["best_score"] == pytest.approx(10.0)
    assert result["failure_counts"].get("invalid_specification", 0) >= 1
    assert any(
        f["category"] == "invalid_specification"
        and "99" in f["short_message"]
        for f in result["failures"]
    )
    cached = {_normalise_decision_key(k) for k in ev.cache}
    assert all(key not in cached for key in bad_keys)
    assert all(99 not in key[:2] for key in cached)
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )


@pytest.mark.parametrize("algo", ["de", "hs"])
def test_de_hs_search_records_numerical_failure_without_caching(
    monkeypatch, algo, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    builder, ev = _evaluator(seed=1)
    calls = _install_fake_count_model(monkeypatch, mode="flaky")
    records = _instrument_evaluator(monkeypatch, ev)

    result = builder.run(
        ev,
        algo=algo,
        population_size=4,
        max_iter=1,
        n_jobs=1,
        seed=0,
        refit=False,
    )

    assert calls["n"] >= 2
    assert records["failed_keys"]
    assert result["best_score"] == pytest.approx(10.0)
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    assert any(
        f["category"] == "numerical_estimation"
        and "converge" in f["short_message"].lower()
        for f in result["failures"]
    )
    cached = {
        _normalise_decision_key(k)
        for k in ev.cache
    }
    assert all(key not in cached for key in records["failed_keys"])
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )


@pytest.mark.parametrize("algo", ["de", "hs"])
def test_de_hs_search_propagates_unexpected_traceback(
    monkeypatch, algo, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    builder, ev = _evaluator(seed=1)
    _install_fake_count_model(monkeypatch, mode="propagate")

    with pytest.raises(AttributeError, match="boom count fit") as excinfo:
        builder.run(
            ev,
            algo=algo,
            population_size=2,
            max_iter=1,
            n_jobs=1,
            seed=0,
            refit=False,
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "fake_fit" in frames
    assert "fitness" in frames
    assert ev.cache == {}


def _capture_agds_objective(monkeypatch):
    import metacountregressor.experiment_package as experiment_package

    objectives = []
    original_init = experiment_package._AGDSEvaluatorObjective.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        objectives.append(self)

    monkeypatch.setattr(
        experiment_package._AGDSEvaluatorObjective, "__init__", init
    )
    return objectives


def test_agds_search_rejects_invalid_specs_before_estimator(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    builder, ev = _evaluator(seed=1)
    objectives = _capture_agds_objective(monkeypatch)
    fit_calls = {"n": 0}

    def no_fit(self, *args, **kwargs):
        fit_calls["n"] += 1
        raise AssertionError("estimator must not be called for an invalid spec")

    monkeypatch.setattr(CountModel, "fit", no_fit)
    monkeypatch.setattr(ev, "build_spec", lambda decision: None)

    with pytest.raises(RuntimeError, match="AGDS found no feasible structure"):
        builder.run(
            ev,
            algo="agds",
            pop_size=2,
            max_iter=1,
            seed=0,
            refit=False,
        )

    assert fit_calls["n"] == 0
    assert objectives and objectives[0].cache == {}
    assert objectives[0].failure_tracker.counts().get(
        "invalid_specification", 0
    ) >= 1
    assert ev.cache == {}


class _ParallelFlakyEvaluator:
    mode = "single"

    def __init__(self):
        self.failure_tracker = SearchFailureTracker()
        self.vars = ["AADT", "X"]
        self.allowed_roles = {"AADT": [1], "X": [0, 1]}
        self.allowed_distributions = {"AADT": ["normal"], "X": ["normal"]}
        self.max_latent_classes = 1
        self._force_included_vars = {"AADT"}
        self._banned_variables = set()
        self.mutual_exclusion = None
        self.strong_heredity = None
        self.cache = {}

    def build_spec(self, decision):
        # Distinct genotypes decode to distinct effective specs in this fake
        # evaluator so parallel failure aggregation exercises several unique
        # evaluations instead of one cached fingerprint.
        return {
            "fixed_terms": ["AADT"],
            "model": "poisson",
            "signature": [int(v) for v in decision],
        }

    def structural_signature(self, spec):
        return ("parallel-flaky", tuple(spec.get("fixed_terms", [])))

    def fitness(self, decision):
        raise NumericalEstimationError("optimizer did not converge")


@pytest.mark.parametrize("algo", ["de", "hs"])
def test_de_hs_parallel_search_merges_failure_counts(
    monkeypatch, algo, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    builder = ExperimentBuilder(
        df=_toy(), id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    ev = _ParallelFlakyEvaluator()

    result = builder.run(
        ev,
        algo=algo,
        population_size=4,
        max_iter=1,
        n_jobs=2,
        seed=0,
        refit=False,
    )

    assert result["failure_counts"].get("numerical_estimation") == 8
    assert result["failure_diagnostics"]["total_failures"] == 8
    assert len(result["failures"]) == 1
    record = result["failures"][0]
    assert record["category"] == "numerical_estimation"
    assert record["exception_type"] == "NumericalEstimationError"
    assert record["short_message"] == "optimizer did not converge"
    assert record["count"] == 8
    assert ev.failure_tracker.counts().get("numerical_estimation") == 8
    assert ev.cache == {}


class _ParallelUnexpectedEvaluator(_ParallelFlakyEvaluator):
    def structural_signature(self, spec):
        return ("parallel-unexpected", tuple(spec.get("fixed_terms", [])))

    def fitness(self, decision):
        if int(decision[0]) == 99:
            raise AttributeError("boom parallel worker")
        return super().fitness(decision)


@pytest.mark.parametrize("algo", ["de", "hs"])
def test_de_hs_parallel_search_keeps_failures_when_worker_raises(
    monkeypatch, algo, tmp_path
):
    from metacountregressor.Solvers_METAJAX import NSGA2Engine

    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    builder = ExperimentBuilder(
        df=_toy(), id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    ev = _ParallelUnexpectedEvaluator()

    def fixed_population(self):
        pop = np.zeros((self.pop_size, self.dim), dtype=int)
        pop[:, 0] = 1
        # Give each individual its own effective spec so the parallel batch
        # exercises separate evaluations (and failure records).
        for row in range(self.pop_size):
            pop[row, 2] = row
        pop[2, 0] = 99
        return pop

    monkeypatch.setattr(NSGA2Engine, "_initialise_start_pop", fixed_population)

    with pytest.raises(AttributeError, match="boom parallel worker") as excinfo:
        builder.run(
            ev,
            algo=algo,
            population_size=4,
            max_iter=1,
            n_jobs=2,
            seed=0,
            refit=False,
        )

    assert ev.failure_tracker.counts().get("numerical_estimation") == 3
    assert ev.failure_tracker.total == 3
    record = ev.failure_tracker.records()[0]
    assert record.category == "numerical_estimation"
    assert record.short_message == "optimizer did not converge"
    assert record.count == 3
    assert ev.cache == {}
    formatted = "".join(
        traceback.format_exception(
            type(excinfo.value), excinfo.value, excinfo.tb
        )
    )
    assert "fitness" in formatted


def test_parallel_worker_wraps_unpicklable_unexpected_error():
    from metacountregressor.Solvers_METAJAX import NSGA2Engine

    class UnpicklableError(Exception):
        def __reduce__(self):
            raise TypeError("cannot pickle this error")

    class UnpicklableEvaluator:
        mode = "single"

        def __init__(self):
            self.failure_tracker = SearchFailureTracker()
            self.cache = {}

        def build_spec(self, decision):
            return {"fixed_terms": ["AADT"]}

        def fitness(self, decision):
            raise UnpicklableError("unpicklable boom")

    ev = UnpicklableEvaluator()
    score, failures, error = NSGA2Engine._evaluate_worker(
        ev, np.zeros(5, dtype=int)
    )

    assert score is None
    assert failures == []
    assert error is not None
    exc, worker_tb = error
    assert isinstance(exc, RuntimeError)
    assert "UnpicklableError: unpicklable boom" in str(exc)
    assert "fitness" in worker_tb


def test_agds_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    builder, ev = _evaluator(seed=1)
    objectives = _capture_agds_objective(monkeypatch)
    calls = _install_fake_count_model(monkeypatch, mode="flaky")
    records = _instrument_evaluator(monkeypatch, ev)

    result = builder.run(
        ev,
        algo="agds",
        pop_size=4,
        max_iter=1,
        seed=0,
        refit=False,
    )

    assert calls["n"] >= 2
    assert records["failed_keys"]
    assert result["best_score"] == pytest.approx(10.0)
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    assert objectives and objectives[0].cache
    assert all(float(v) < 1e9 for v in objectives[0].cache.values())
    cached = {
        _normalise_decision_key(k)
        for k in ev.cache
    }
    assert all(key not in cached for key in records["failed_keys"])
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )


def test_agds_search_propagates_unexpected_traceback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    builder, ev = _evaluator(seed=1)
    _install_fake_count_model(monkeypatch, mode="propagate")

    with pytest.raises(AttributeError, match="boom count fit") as excinfo:
        builder.run(
            ev,
            algo="agds",
            pop_size=2,
            max_iter=1,
            seed=0,
            refit=False,
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "fake_fit" in frames
    assert "fitness" in frames
    assert ev.cache == {}


def _survival_problem():
    rng = np.random.default_rng(5)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    e = rng.exponential(size=n)
    t = np.exp(
        (np.log(e) + 1.0 - (0.5 * x1 - 0.3 * x2 + 0.15 * x3)) / 1.3
    )
    cen = 6.0
    df = pd.DataFrame(
        {
            "ID": np.arange(n),
            "dur": np.minimum(t, cen),
            "evt": (t <= cen).astype(int),
            "x1": x1,
            "x2": x2,
            "x3": x3,
        }
    )
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="dur", event_col="evt"
    )
    return builder.build_search(
        variables=["x1", "x2", "x3"],
        model_family="survival",
        family="weibull_ph",
        R=4,
        default_roles=[0, 1],
    )


def test_survival_search_rejects_invalid_specs_before_estimator(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    from metacountregressor.survival_models import SurvivalModel

    problem = _survival_problem()
    ev = problem.evaluator
    events = []

    def fake_fit(self, *args, **kwargs):
        events.append("fit")
        self.params = np.ones(200, dtype=float)
        return self

    monkeypatch.setattr(SurvivalModel, "fit", fake_fit)
    monkeypatch.setattr(SurvivalModel, "bic", lambda self: 3.0)
    original_build = ev.build_spec
    reject = {"remaining": 2}

    def build_spec(decision):
        if reject["remaining"] > 0:
            reject["remaining"] -= 1
            ev.last_rejection_reason = "forced invalid survival spec"
            events.append("invalid")
            return None
        return original_build(decision)

    monkeypatch.setattr(ev, "build_spec", build_spec)

    result = problem.run(
        algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
    )

    assert events and events[0] == "invalid"
    assert "fit" in events
    assert events.index("fit") > 0
    assert result["failure_counts"].get("invalid_specification", 0) >= 1
    assert result["best_score"] == pytest.approx(3.0)
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )


def test_survival_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    from metacountregressor.survival_models import SurvivalModel

    problem = _survival_problem()
    ev = problem.evaluator
    calls = {"n": 0}

    def flaky_fit(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        self.params = np.ones(200, dtype=float)
        return self

    monkeypatch.setattr(SurvivalModel, "fit", flaky_fit)
    monkeypatch.setattr(SurvivalModel, "bic", lambda self: 3.0)
    records = _instrument_evaluator(monkeypatch, ev)

    result = problem.run(
        algo="sa", max_iter=2, n_starts=1, seed=0, refit=False
    )

    assert calls["n"] >= 2
    assert records["failed_keys"]
    assert result["best_score"] == pytest.approx(3.0)
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    cached = {
        _normalise_decision_key(k)
        for k in ev.cache
    }
    assert all(key not in cached for key in records["failed_keys"])
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in ev.cache.values()
    )


def test_survival_search_propagates_unexpected_traceback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from metacountregressor.survival_models import SurvivalModel

    problem = _survival_problem()
    ev = problem.evaluator

    def boom_survival_fit(self, *args, **kwargs):
        raise AttributeError("boom survival fit")

    monkeypatch.setattr(SurvivalModel, "fit", boom_survival_fit)

    with pytest.raises(AttributeError, match="boom survival fit") as excinfo:
        problem.run(
            algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "boom_survival_fit" in frames
    assert "_fit_survival_single" in frames
    assert ev.cache == {}


def _cmf_frame(include_logl=False):
    rng = np.random.default_rng(7)
    n = 60
    aadt = rng.uniform(1000, 20000, n)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    mu = np.exp(-8.0 + 0.5 * x + (0.9 + 0.2 * z) * np.log(aadt))
    data = {
        "ID": np.arange(n),
        "FREQ": rng.poisson(mu),
        "AADT": aadt,
        "LENGTH": rng.uniform(0.1, 2.0, n),
        "X": x,
        "Z": z,
    }
    if include_logl:
        data["LOGL"] = np.log(rng.uniform(0.1, 2.0, n))
    return pd.DataFrame(data)


def _capture_cmf_objective(monkeypatch):
    import metacountregressor.family_search as family_search

    objectives = []
    original_init = family_search.CMFMetaheuristicObjective.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        objectives.append(self)

    monkeypatch.setattr(
        family_search.CMFMetaheuristicObjective, "__init__", init
    )
    return objectives


def test_cmf_family_search_rejects_invalid_spec_before_estimator(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.GA_CMF_AADT_JAX as G
    import metacountregressor.family_search as family_search

    df = _cmf_frame(include_logl=True)
    builder = family_search.CMFExperimentBuilder(
        df=df,
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["LOGL", "X"],
        local_vars=["Z"],
    )
    problem = family_search.CMFFamilySearchProblem(builder=builder)
    calls = {"n": 0}

    def fake_eval(solution, data, baseline_vars, local_vars, **kwargs):
        assert int(solution[0]) == 0, "invalid spec reached estimator"
        calls["n"] += 1
        return 5.0 - 0.1 * calls["n"], {"n_insig": 0}

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    objectives = _capture_cmf_objective(monkeypatch)
    original_get = family_search.CMFMetaheuristicObjective.get_fitness
    failed_on_return = []

    def tracked_get(self, vector, *args, **kwargs):
        result = original_get(self, vector, *args, **kwargs)
        key = tuple(int(v) for v in np.asarray(vector, dtype=int).tolist())
        if float(result.get("bic", 0.0)) >= 1e12:
            assert key not in self._cache
            failed_on_return.append(key)
        return result

    monkeypatch.setattr(
        family_search.CMFMetaheuristicObjective, "get_fitness", tracked_get
    )

    invalid = [1, 0, 1, 0, 0, 0, 0, 0]
    valid_one = [0, 1, 1, 0, 0, 0, 0, 0]
    valid_two = [0, 1, 1, 1, 0, 0, 0, 0]
    result = problem.run(
        algo="sa",
        R=4,
        legacy_cmf_objective=True,
        initial_slns=[invalid, valid_one, valid_two],
        _num_intl_slns=3,
        MAX_ITERATIONS=1,
        STEPS_PER_TEMP=1,
        _max_time=10,
        WIC=1,
    )

    assert calls["n"] >= 2
    assert failed_on_return
    assert tuple(invalid) not in objectives[0]._cache
    assert result["failure_counts"].get("invalid_specification", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    assert all(
        np.isfinite(float(v["bic"])) and float(v["bic"]) < 1e12
        for v in objectives[0]._cache.values()
    )


def test_cmf_family_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.GA_CMF_AADT_JAX as G
    import metacountregressor.family_search as family_search

    builder = family_search.CMFExperimentBuilder(
        df=_cmf_frame(),
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["X"],
        local_vars=["Z"],
    )
    problem = family_search.CMFFamilySearchProblem(builder=builder)
    calls = {"n": 0}

    def flaky_eval(solution, data, baseline_vars, local_vars, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        return 5.0 - 0.1 * calls["n"], {"n_insig": 0}

    monkeypatch.setattr(G, "evaluate_model", flaky_eval)
    objectives = _capture_cmf_objective(monkeypatch)
    original_get = family_search.CMFMetaheuristicObjective.get_fitness
    failed_on_return = []

    def tracked_get(self, vector, *args, **kwargs):
        result = original_get(self, vector, *args, **kwargs)
        key = tuple(int(v) for v in np.asarray(vector, dtype=int).tolist())
        if float(result.get("bic", 0.0)) >= 1e12:
            assert key not in self._cache
            failed_on_return.append(key)
        return result

    monkeypatch.setattr(
        family_search.CMFMetaheuristicObjective, "get_fitness", tracked_get
    )

    result = problem.run(
        algo="sa",
        R=4,
        legacy_cmf_objective=True,
        initial_slns=[
            [1, 1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ],
        _num_intl_slns=3,
        MAX_ITERATIONS=1,
        STEPS_PER_TEMP=1,
        _max_time=10,
        WIC=1,
    )

    assert calls["n"] >= 3
    assert failed_on_return
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    assert all(
        np.isfinite(float(v["bic"])) and float(v["bic"]) < 1e12
        for v in objectives[0]._cache.values()
    )


def test_cmf_family_search_propagates_unexpected_traceback(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.GA_CMF_AADT_JAX as G
    import metacountregressor.family_search as family_search

    builder = family_search.CMFExperimentBuilder(
        df=_cmf_frame(),
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["X"],
        local_vars=["Z"],
    )
    problem = family_search.CMFFamilySearchProblem(builder=builder)

    def boom_cmf_eval(solution, data, baseline_vars, local_vars, **kwargs):
        raise AttributeError("boom cmf family eval")

    monkeypatch.setattr(G, "evaluate_model", boom_cmf_eval)

    with pytest.raises(
        AttributeError, match="boom cmf family eval"
    ) as excinfo:
        problem.run(
            algo="sa",
            R=4,
            legacy_cmf_objective=True,
            initial_slns=[[1, 1, 0, 0, 0, 0]],
            _num_intl_slns=1,
            MAX_ITERATIONS=1,
            STEPS_PER_TEMP=1,
            _max_time=10,
            WIC=1,
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "boom_cmf_eval" in frames


def _capture_cmf_agds_objective(monkeypatch):
    import metacountregressor.cmf_agds_search as cmf_agds

    objectives = []
    original_init = cmf_agds.CMFAGDSObjective.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        objectives.append(self)

    monkeypatch.setattr(cmf_agds.CMFAGDSObjective, "__init__", init)
    return objectives


def _force_first_agds_layout_zero(monkeypatch):
    from metacountregressor.metaheuristics import SparseEA_AGDS

    original = SparseEA_AGDS._random_selection
    state = {"first": True}

    def random_selection(self, sln, i):
        original(self, sln, i)
        if state["first"]:
            for index in range(len(sln)):
                sln[index] = 0
            if len(sln) == self._obj_fun.get_num_parameters():
                state["first"] = False

    monkeypatch.setattr(SparseEA_AGDS, "_random_selection", random_selection)


def test_cmf_agds_search_rejects_invalid_spec_before_estimator(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.cmf_agds_search as cmf_agds

    data = _cmf_frame()
    objectives = _capture_cmf_agds_objective(monkeypatch)
    _force_first_agds_layout_zero(monkeypatch)
    calls = {"n": 0}

    def fake_eval(sol, data, baseline_vars, local_vars, **kwargs):
        k = len(baseline_vars)
        assert int(np.sum(sol[:k]) + np.sum(sol[k:])) > 0
        calls["n"] += 1
        return 5.0, {"n_insig": 0}

    monkeypatch.setattr(cmf_agds.G, "evaluate_model", fake_eval)

    out = cmf_agds.run_agds_search(
        data,
        ["X", "Z"],
        seeds=[0],
        pop_size=6,
        generations=1,
        R=4,
        n_hops=0,
        min_terms=1,
        allow_models=("poisson",),
        allow_dists=("normal",),
    )

    assert calls["n"] >= 1
    assert out[0]["failure_counts"].get("invalid_specification", 0) >= 1
    assert out[0]["failure_diagnostics"]["total_failures"] >= 1
    assert objectives and objectives[0].cache
    assert all(
        float(v["bic"]) < 1e12 for v in objectives[0].cache.values()
    )


def test_cmf_agds_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.cmf_agds_search as cmf_agds

    data = _cmf_frame()
    objectives = _capture_cmf_agds_objective(monkeypatch)
    calls = {"n": 0}

    def flaky_eval(sol, data, baseline_vars, local_vars, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        return 5.0, {"n_insig": 0}

    monkeypatch.setattr(cmf_agds.G, "evaluate_model", flaky_eval)
    original_get = cmf_agds.CMFAGDSObjective.get_fitness
    failed_on_return = []

    def tracked_get(self, layout, *args, **kwargs):
        result = original_get(self, layout, *args, **kwargs)
        spec = self.spec(layout)
        key = (
            tuple(spec["upper"]),
            tuple(spec["lower"]),
            tuple(spec["rand_upper"]),
            tuple(spec["rand_lower"]),
            tuple(
                d
                for d, r in zip(spec["dist_upper"], spec["rand_upper"])
                if r
            ),
            tuple(
                d
                for d, r in zip(spec["dist_lower"], spec["rand_lower"])
                if r
            ),
            spec["model"],
            spec["rho"],
        )
        if float(result.get("bic", 0.0)) >= 1e12:
            assert key not in self.cache
            failed_on_return.append(key)
        return result

    monkeypatch.setattr(cmf_agds.CMFAGDSObjective, "get_fitness", tracked_get)

    out = cmf_agds.run_agds_search(
        data,
        ["X", "Z"],
        seeds=[0],
        pop_size=6,
        generations=1,
        R=4,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
    )

    assert calls["n"] >= 2
    assert failed_on_return
    assert out[0]["failure_counts"].get("numerical_estimation", 0) >= 1
    assert out[0]["failure_diagnostics"]["total_failures"] >= 1
    assert objectives and objectives[0].cache
    assert all(
        float(v["bic"]) < 1e12 for v in objectives[0].cache.values()
    )


def test_cmf_agds_search_does_not_cache_rule_rejected_penalties(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.cmf_agds_search as cmf_agds

    data = _cmf_frame()
    objectives = _capture_cmf_agds_objective(monkeypatch)
    calls = {"n": 0}

    def low_spread_eval(sol, data, baseline_vars, local_vars, **kwargs):
        calls["n"] += 1
        return 5.0, {"n_insig": 0, "elasticity_spread": 0.0}

    monkeypatch.setattr(cmf_agds.G, "evaluate_model", low_spread_eval)

    out = cmf_agds.run_agds_search(
        data,
        ["X", "Z"],
        seeds=[0],
        pop_size=4,
        generations=1,
        R=4,
        n_hops=0,
        min_elasticity_spread=5.0,
        allow_models=("poisson",),
        allow_dists=("normal",),
    )

    assert calls["n"] >= 1
    assert float(out[0]["fitness"]) >= 1e12
    assert objectives and objectives[0].cache == {}


def test_cmf_agds_search_propagates_unexpected_traceback(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.cmf_agds_search as cmf_agds

    data = _cmf_frame()

    def boom_cmf_agds_eval(sol, data, baseline_vars, local_vars, **kwargs):
        raise AttributeError("boom cmf agds eval")

    monkeypatch.setattr(cmf_agds.G, "evaluate_model", boom_cmf_agds_eval)

    with pytest.raises(
        AttributeError, match="boom cmf agds eval"
    ) as excinfo:
        cmf_agds.run_agds_search(
            data,
            ["X", "Z"],
            seeds=[0],
            pop_size=2,
            generations=1,
            R=4,
            n_hops=0,
            allow_models=("poisson",),
            allow_dists=("normal",),
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "boom_cmf_agds_eval" in frames


def test_cmf_jax_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _disable_nsga_output(monkeypatch)
    import metacountregressor.family_search as family_search
    from metacountregressor.cmf_package import CMFExperimentBuilder

    cmf_builder = CMFExperimentBuilder(
        df=_cmf_frame(),
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["X"],
        local_vars=["Z"],
    )
    general_builder, evaluator, metadata = (
        cmf_builder.build_jax_count_evaluator(
            id_col="ID", R=4, default_roles=[0, 1]
        )
    )
    problem = family_search.UnifiedCMFSearchProblem(
        builder=general_builder, evaluator=evaluator, metadata=metadata
    )
    calls = _install_fake_count_model(monkeypatch, mode="flaky")
    records = _instrument_evaluator(monkeypatch, evaluator)

    result = problem.run(
        algo="de",
        population_size=4,
        max_iter=1,
        n_jobs=1,
        seed=0,
        refit=False,
    )

    assert calls["n"] >= 2
    assert records["failed_keys"]
    assert result["family"] == "cmf"
    assert result["best_score"] == pytest.approx(10.0)
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    cached = {_normalise_decision_key(k) for k in evaluator.cache}
    assert all(key not in cached for key in records["failed_keys"])
    assert all(
        np.isfinite(float(v)) and float(v) < 1e12
        for v in evaluator.cache.values()
    )


def _multivariate_problem():
    from metacountregressor.family_search import MultivariateSearchProblem

    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame(
        {
            "Y1": rng.poisson(1.0, n),
            "Y2": rng.poisson(2.0, n),
            "X": rng.normal(size=n),
            "Z": rng.normal(size=n),
        }
    )
    return MultivariateSearchProblem(
        df=df,
        activity_cols=["Y1", "Y2"],
        covariate_cols=["X", "Z"],
        min_vars_per_activity=1,
    )


def test_multivariate_search_records_numerical_failure_without_caching(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.family_search as family_search
    import metacountregressor.multivariate_count_regressor as mv

    problem = _multivariate_problem()
    calls = {"n": 0}

    def flaky_fit(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("optimizer did not converge")
        return SimpleNamespace(bic=20.0, aic=25.0)

    monkeypatch.setattr(
        mv, "fit_multivariate_activity_model", flaky_fit
    )
    objectives = []
    original_init = family_search.MultivariateCountObjective.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        objectives.append(self)

    monkeypatch.setattr(
        family_search.MultivariateCountObjective, "__init__", init
    )
    original_get = family_search.MultivariateCountObjective.get_fitness
    failed_on_return = []

    def tracked_get(self, vector, *args, **kwargs):
        result = original_get(self, vector, *args, **kwargs)
        key = tuple(int(v) for v in np.asarray(vector, dtype=int).ravel())
        if float(result.get("bic", 0.0)) >= 1e20:
            assert key not in self._cache
            failed_on_return.append(key)
        return result

    monkeypatch.setattr(
        family_search.MultivariateCountObjective, "get_fitness", tracked_get
    )

    result = problem.run(
        algo="sa",
        _num_intl_slns=3,
        MAX_ITERATIONS=1,
        STEPS_PER_TEMP=1,
        _max_time=10,
        termination_iter=1,
    )

    assert calls["n"] >= 2
    assert failed_on_return
    assert result["failure_counts"].get("numerical_estimation", 0) >= 1
    assert result["failure_diagnostics"]["total_failures"] >= 1
    assert all(
        np.isfinite(float(v["bic"])) and float(v["bic"]) < 1e20
        for v in objectives[0]._cache.values()
    )


def test_multivariate_search_propagates_unexpected_traceback(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    import metacountregressor.multivariate_count_regressor as mv

    problem = _multivariate_problem()

    def boom_mv_fit(**kwargs):
        raise AttributeError("boom multivariate fit")

    monkeypatch.setattr(
        mv, "fit_multivariate_activity_model", boom_mv_fit
    )

    with pytest.raises(
        AttributeError, match="boom multivariate fit"
    ) as excinfo:
        problem.run(
            algo="sa",
            _num_intl_slns=1,
            MAX_ITERATIONS=1,
            STEPS_PER_TEMP=1,
            _max_time=10,
        )

    frames = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
    assert "boom_mv_fit" in frames
