"""Additional NB2 SLSQP coverage: statistical validation and failure paths.

These tests complement ``test_temporal_slsqp_fallback_nb2.py`` by using an
explicitly NB2-generated fixture (known dispersion) and independent SciPy
quantile calculations, and by covering failed SLSQP recovery and normal
first-attempt convergence.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import jaxopt
import numpy as np
import pytest
from scipy.stats import nbinom

import metacountregressor.experiment_package as experiment_package
import metacountregressor.main_hpc as main_hpc
from metacountregressor.nb_parameterization import nb2_dispersion
from metacountregressor.temporal_families import (
    TemporalModelHistory,
    TemporalSpec,
    fit_temporal_model,
)
from test_temporal_slsqp_fallback_nb2 import ALPHA_TRUE, make_nb2_panel


def _spec() -> TemporalSpec:
    return TemporalSpec("fourier", order=1, calendar="none", event="none")


def _fit_kwargs() -> dict[str, object]:
    return dict(
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="nb",
        R=3,
    )


def _alpha_from_model(model) -> float:
    dispersion_index = model.state.param_index["dispersion"]
    assert dispersion_index is not None
    return float(
        nb2_dispersion(float(model.params[int(dispersion_index)]))
    )


@pytest.fixture(scope="module")
def nb2_panel():
    return make_nb2_panel()


@pytest.fixture(scope="module")
def nb2_models(nb2_panel):
    """Fit one normal baseline and one forced two-LBFGS-failure fallback."""
    spec = _spec()
    kwargs = _fit_kwargs()

    # Baseline: first real LBFGS fit must succeed without any fallback flag.
    mp = pytest.MonkeyPatch()
    baseline_flags: list[bool] = []
    original_manual = experiment_package.ExperimentBuilder.fit_manual_model

    def spy_baseline_manual(self, *args, **fit_kwargs):
        baseline_flags.append(bool(fit_kwargs.get("_fallback_slsqp", False)))
        return original_manual(self, *args, **fit_kwargs)

    mp.setattr(
        experiment_package.ExperimentBuilder,
        "fit_manual_model",
        spy_baseline_manual,
    )
    baseline_history = TemporalModelHistory()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            baseline = fit_temporal_model(
                nb2_panel,
                "speeding",
                spec,
                history=baseline_history,
                **kwargs,
            )
    finally:
        mp.undo()

    # Forced fallback: give the first two real LBFGS attempts maxiter=1 so
    # they fail the production convergence check; attempt 3 uses SLSQP.
    mp = pytest.MonkeyPatch()
    attempt_flags: list[bool] = []
    failures: list[str] = []
    checks: list[tuple[bool, str]] = []
    successful: list[dict[str, object]] = []
    original_count_fit = main_hpc.CountModel.fit

    def limit_lbfgs(self, *args, **fit_kwargs):
        fit_kwargs.setdefault("lbfgs_maxiter", 1)
        return original_count_fit(self, *args, **fit_kwargs)

    def spy_manual(self, *args, **fit_kwargs):
        attempt_flags.append(bool(fit_kwargs.get("_fallback_slsqp", False)))
        try:
            result = original_manual(self, *args, **fit_kwargs)
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
            raise
        successful.append(result)
        return result

    original_check = main_hpc.check_optimizer_convergence

    def spy_check(result, **check_kwargs):
        check_maxiter = bool(check_kwargs.get("check_maxiter", True))
        try:
            outcome = original_check(result, **check_kwargs)
        except Exception:
            checks.append((check_maxiter, "raised"))
            raise
        checks.append((check_maxiter, "ok"))
        return outcome

    mp.setattr(main_hpc.CountModel, "fit", limit_lbfgs)
    mp.setattr(
        experiment_package.ExperimentBuilder,
        "fit_manual_model",
        spy_manual,
    )
    mp.setattr(main_hpc, "check_optimizer_convergence", spy_check)
    history = TemporalModelHistory()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            recovered = fit_temporal_model(
                nb2_panel,
                "speeding",
                spec,
                history=history,
                **kwargs,
            )
    finally:
        mp.undo()

    return SimpleNamespace(
        panel=nb2_panel,
        baseline=baseline,
        recovered=recovered,
        baseline_flags=baseline_flags,
        baseline_history=baseline_history,
        attempt_flags=attempt_flags,
        failures=failures,
        checks=checks,
        successful=successful,
        history=history,
    )


def test_nb2_01_synthetic_nb2_dispersion_recovery(nb2_models):
    panel = nb2_models.panel
    # The generated data are overdispersed relative to Poisson, and both the
    # unforced LBFGS baseline and the SLSQP-recovered fallback estimate alpha
    # close to the generating value.  For n=1440, SE(alpha_hat) is roughly
    # sqrt(2) * alpha / sqrt(n) ~= 0.022, so abs=0.15 is a generous ~7 SE.
    assert float(panel["speeding"].var()) > float(panel["speeding"].mean())
    baseline_alpha = _alpha_from_model(nb2_models.baseline)
    recovered_alpha = _alpha_from_model(nb2_models.recovered)
    for alpha in (baseline_alpha, recovered_alpha):
        assert np.isfinite(alpha)
        assert alpha > 0.0
        assert alpha == pytest.approx(ALPHA_TRUE, abs=0.15)
    assert recovered_alpha == pytest.approx(
        baseline_alpha, rel=1e-3, abs=1e-3
    )
    assert nb2_models.attempt_flags == [False, False, True]


def test_nb2_02_independent_nb2_prediction_intervals(nb2_models):
    model = nb2_models.recovered
    frame = nb2_models.panel.iloc[:24].copy()
    # Raise exposure so the lower NB2 quantile is positive for several rows.
    frame["exposure"] = 10.0
    predicted = model.predict(frame)
    lower, upper = model.predict_interval(frame, level=0.90)
    assert np.isfinite(predicted).all()
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()
    assert (lower >= 0.0).all()
    assert (lower <= upper).all()
    assert (lower > 0.0).any()

    alpha = _alpha_from_model(model)
    size = 1.0 / alpha
    probability = size / (size + predicted)
    expected_lower = nbinom.ppf(0.05, size, probability)
    expected_upper = nbinom.ppf(0.95, size, probability)
    np.testing.assert_allclose(lower, expected_lower, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(upper, expected_upper, rtol=0.0, atol=1e-12)


def test_nb2_03_failed_slsqp_recovery_records_failed_fit(nb2_panel, monkeypatch):
    flags: list[bool] = []
    errors: list[str] = []
    successful: list[dict[str, object]] = []
    original_count_fit = main_hpc.CountModel.fit
    original_manual = experiment_package.ExperimentBuilder.fit_manual_model
    original_scipy_minimize = jaxopt.ScipyMinimize

    def limit_lbfgs(self, *args, **fit_kwargs):
        fit_kwargs.setdefault("lbfgs_maxiter", 1)
        return original_count_fit(self, *args, **fit_kwargs)

    def zero_iteration_slsqp(*args, **kwargs):
        kwargs["maxiter"] = 0
        return original_scipy_minimize(*args, **kwargs)

    def spy_manual(self, *args, **fit_kwargs):
        flags.append(bool(fit_kwargs.get("_fallback_slsqp", False)))
        try:
            result = original_manual(self, *args, **fit_kwargs)
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
            raise
        successful.append(result)
        return result

    monkeypatch.setattr(main_hpc.CountModel, "fit", limit_lbfgs)
    monkeypatch.setattr(jaxopt, "ScipyMinimize", zero_iteration_slsqp)
    monkeypatch.setattr(
        experiment_package.ExperimentBuilder,
        "fit_manual_model",
        spy_manual,
    )

    history = TemporalModelHistory()
    with pytest.raises(RuntimeError, match="Temporal model fit failed"):
        with contextlib.redirect_stdout(io.StringIO()):
            fit_temporal_model(
                nb2_panel,
                "speeding",
                _spec(),
                history=history,
                **_fit_kwargs(),
            )

    assert flags == [False, False, True]
    assert len(errors) == 3
    assert successful == []
    assert "max iterations" in errors[0].lower()
    assert "max iterations" in errors[1].lower()
    assert "non-convergence" in errors[2].lower() or "success=false" in errors[2].lower()
    assert len(history.records) == 1
    record = history.records[-1]
    assert record["fit_status"] == "failed"
    assert record["error"] is not None
    assert "NumericalEstimationError" in record["error"]
    cache_key = str(record["cache_key"])
    assert history.get(cache_key) is None
    assert history.get_state(cache_key) is None
    assert history.get_predictions(cache_key) is None


def test_nb2_04_normal_lbfgs_convergence_without_fallback(nb2_models):
    assert nb2_models.baseline_flags == [False]
    record = nb2_models.baseline_history.records[-1]
    assert record["fit_status"] == "ok"
    assert record["error"] is None
    assert record["fit_attempts"] == 1
    assert record["retry_used"] is False
    assert np.isfinite(float(record["loglik"]))
    assert np.isfinite(float(record["bic"]))
    assert np.isfinite(_alpha_from_model(nb2_models.baseline))
