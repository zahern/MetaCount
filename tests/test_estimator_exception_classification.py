"""Classification tests for estimator/evaluator failure handling (issue #49)."""
import re
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.experiment_package import StructureEvaluatorLC
from metacountregressor.main_hpc import CountModel
from metacountregressor.search_errors import (
    EnvironmentDependencyError,
    InvalidSpecificationError,
    NumericalEstimationError,
    SearchFailureTracker,
    evaluate_safely,
    translate_estimation_exception,
    validate_specification,
)
import metacountregressor.main_hpc as main_hpc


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


def _evaluator(df=None, *, allow_grouped=False):
    df = _toy() if df is None else df
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    c.set_roles("AADT", [1, 4] if allow_grouped else [0, 1])
    c.set_roles("X", [0, 1])
    c.force_include("AADT")
    ev = builder.build_evaluator(
        variables=["AADT", "X"],
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=20,
    )
    return builder, ev


def _valid_decision():
    # roles [AADT fixed, X fixed] + dists + dispersion bit (Poisson)
    return np.array([1, 1, 0, 0, 0], dtype=int)


def test_invalid_specification_raises_before_estimator(monkeypatch):
    _, ev = _evaluator()
    decision = np.array([99, 0, 0, 0, 0], dtype=int)

    calls = []
    monkeypatch.setattr(
        CountModel,
        "fit",
        lambda self, *a, **k: calls.append(1) or (_ for _ in ()).throw(
            AssertionError("estimator must not be called")
        ),
    )

    with pytest.raises(InvalidSpecificationError):
        ev.fitness(decision)

    assert calls == []
    assert tuple(decision.tolist()) not in ev.cache


def test_grouped_spec_without_group_column_is_invalid_before_estimator(monkeypatch):
    _, ev = _evaluator(allow_grouped=True)
    decision = np.array([4, 0, 0, 0, 0], dtype=int)

    calls = []
    monkeypatch.setattr(
        CountModel,
        "fit",
        lambda self, *a, **k: calls.append(1),
    )

    with pytest.raises(InvalidSpecificationError, match="group_id_col"):
        ev.fitness(decision)

    assert calls == []


def test_validate_specification_reports_multiple_roles_and_unknown_model():
    with pytest.raises(InvalidSpecificationError, match="multiple roles"):
        validate_specification(
            {
                "fixed_terms": ["X"],
                "rdm_terms": ["X:normal"],
                "rdm_cor_terms": [],
                "grouped_terms": [],
            }
        )
    with pytest.raises(InvalidSpecificationError, match="unknown model"):
        validate_specification(
            {
                "fixed_terms": ["X"],
                "rdm_terms": [],
                "rdm_cor_terms": [],
                "grouped_terms": [],
                "model": "not-a-real-model",
            }
        )
    with pytest.raises(InvalidSpecificationError, match="group_id_col"):
        validate_specification(
            {
                "fixed_terms": [],
                "rdm_terms": [],
                "rdm_cor_terms": [],
                "grouped_terms": ["X:normal"],
            }
        )


def test_nonfinite_bic_and_loglik_raise_numerical_error(monkeypatch):
    decision = _valid_decision()

    _, ev1 = _evaluator()
    monkeypatch.setattr(CountModel, "fit", lambda self, *a, **k: None)
    monkeypatch.setattr(CountModel, "bic", lambda self: np.nan)
    with pytest.raises(NumericalEstimationError, match="non-finite BIC"):
        ev1.fitness(decision)
    assert tuple(decision.tolist()) not in ev1.cache

    _, ev2 = _evaluator()
    monkeypatch.setattr(CountModel, "fit", lambda self, *a, **k: None)
    monkeypatch.setattr(CountModel, "bic", lambda self: 10.0)
    monkeypatch.setattr(CountModel, "loglik", lambda self: -np.inf)
    with pytest.raises(NumericalEstimationError, match="non-finite log-likelihood"):
        ev2.fitness(decision)
    assert tuple(decision.tolist()) not in ev2.cache


def test_nonconvergence_and_singular_hessian_become_numerical_errors(monkeypatch):
    decision = _valid_decision()

    def _raise_runtime(self, *a, **k):
        raise RuntimeError("optimizer did not converge")

    _, ev1 = _evaluator()
    monkeypatch.setattr(CountModel, "fit", _raise_runtime)
    with pytest.raises(NumericalEstimationError, match="converge"):
        ev1.fitness(decision)

    def _raise_linalg(self, *a, **k):
        raise np.linalg.LinAlgError("singular matrix")

    _, ev2 = _evaluator()
    monkeypatch.setattr(CountModel, "fit", _raise_linalg)
    with pytest.raises(NumericalEstimationError, match="Singular"):
        ev2.fitness(decision)


def test_programming_errors_propagate_with_original_traceback(monkeypatch):
    decision = _valid_decision()
    for exc_type, message in (
        (AttributeError, "missing attribute"),
        (TypeError, "bad operand type"),
        (IndexError, "index out of range"),
        (ValueError, "Incompatible shapes for broadcast: (3,) (4,)"),
    ):
        def _raise_expected(self, *a, _cls=exc_type, _msg=message, **k):
            raise _cls(_msg)

        _, ev = _evaluator()
        monkeypatch.setattr(CountModel, "fit", _raise_expected)
        with pytest.raises(exc_type, match=re.escape(message)) as excinfo:
            ev.fitness(decision)
        names = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
        assert "_raise_expected" in names
        assert "fitness" in names
        assert tuple(decision.tolist()) not in ev.cache


def test_count_model_fit_validates_nonfinite_and_nonconvergence(monkeypatch):
    _, ev = _evaluator()
    decision = _valid_decision()
    spec_dict = ev.build_spec(decision)
    data, spec = ev.build_data(ev.df_train, spec_dict, ev.master_halton_train)

    model = CountModel(spec, data)
    n_params = model.param_index["total_params"]
    fake_result = SimpleNamespace(
        params=np.zeros(n_params),
        state=SimpleNamespace(success=False, error=0.0, iter_num=1),
    )
    monkeypatch.setattr(
        main_hpc,
        "run_lbfgs_with_trace",
        lambda solver, init, label=None: (fake_result, None),
    )
    model.objective = lambda p: 1.0
    with pytest.raises(NumericalEstimationError, match="non-convergence"):
        model.fit(use_prefit=False)

    fake_result.state.success = True
    model.objective = lambda p: float("nan")
    with pytest.raises(NumericalEstimationError, match="non-finite"):
        model.fit(use_prefit=False)


class _FakeEvaluator:
    mode = "single"

    def __init__(self):
        self.failure_tracker = SearchFailureTracker()

    def fitness(self, decision):
        if decision == "import":
            raise ImportError("No module named 'jax'")
        if decision == "dll":
            raise OSError("DLL load failed while importing jaxlib")
        if decision == "attr":
            raise AttributeError("boom attr")
        if decision == "type":
            raise TypeError("boom type")
        if decision == "index":
            raise IndexError("boom index")
        if decision == "shape":
            raise ValueError("Incompatible shapes for broadcast: (3,) (4,)")
        if decision == "num":
            raise RuntimeError("optimizer did not converge")
        if decision == "bad":
            raise InvalidSpecificationError("unknown model 'x'")
        return 1.0


def test_environment_errors_are_actionable():
    fake = _FakeEvaluator()
    for decision, match in (
        ("import", "pip install jax"),
        ("dll", "Native dependency failure"),
    ):
        with pytest.raises(EnvironmentDependencyError, match=match) as excinfo:
            evaluate_safely(fake, decision)
        assert "pip install" in str(excinfo.value)

    assert fake.failure_tracker.counts() == {}


def test_evaluate_safely_records_expected_failures_and_propagates_unexpected():
    fake = _FakeEvaluator()
    assert evaluate_safely(fake, "num") == 1e12
    assert evaluate_safely(fake, "bad") == 1e12
    assert fake.failure_tracker.counts() == {
        "numerical_estimation": 1,
        "invalid_specification": 1,
    }

    for decision, exc_type, message in (
        ("attr", AttributeError, "boom attr"),
        ("type", TypeError, "boom type"),
        ("index", IndexError, "boom index"),
        ("shape", ValueError, "Incompatible shapes"),
    ):
        with pytest.raises(exc_type, match=re.escape(message)) as excinfo:
            evaluate_safely(fake, decision)
        names = [frame.name for frame in traceback.extract_tb(excinfo.tb)]
        assert "fitness" in names

    assert fake.failure_tracker.counts() == {
        "numerical_estimation": 1,
        "invalid_specification": 1,
    }


def test_translate_estimation_exception_maps_known_types_only():
    assert isinstance(
        translate_estimation_exception(np.linalg.LinAlgError("singular matrix")),
        NumericalEstimationError,
    )
    assert isinstance(
        translate_estimation_exception(RuntimeError("failed to converge")),
        NumericalEstimationError,
    )
    assert isinstance(
        translate_estimation_exception(ImportError("No module named 'jax'")),
        EnvironmentDependencyError,
    )
    err = IndexError("shape mismatch")
    assert translate_estimation_exception(err) is err
