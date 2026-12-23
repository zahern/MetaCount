"""Numerical integration regression for the bounded temporal SLSQP fallback.

Unlike the scripted-estimator acceptance tests, this exercises the real
production temporal-fitting path: two real LBFGS fits are given a tiny
iteration budget so they genuinely fail the real convergence check, then the
third real fit uses SLSQP and must recover the same likelihood, BIC, estimates
and prediction bounds as an unforced LBFGS baseline.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
from test_temporal_families import _synthetic_panel

import metacountregressor.experiment_package as experiment_package
import metacountregressor.main_hpc as main_hpc
from metacountregressor.temporal_families import (
    TemporalModelHistory,
    TemporalSpec,
    fit_temporal_model,
)


def test_real_temporal_fit_slsqp_fallback_recovers_lbfgs_baseline(monkeypatch):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    spec = TemporalSpec(
        "fourier", order=1, calendar="none", event="none"
    )
    fit_kwargs = dict(
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=3,
    )

    with contextlib.redirect_stdout(io.StringIO()):
        baseline = fit_temporal_model(small, "speeding", spec, **fit_kwargs)

    assert baseline.fit_summary["loglik"] is not None
    assert np.isfinite(baseline.fit_summary["loglik"])
    assert baseline.params.shape == (4,)
    assert np.isfinite(baseline.params).all()
    baseline_prediction = baseline.predict(small)
    assert np.isfinite(baseline_prediction).all()
    assert (baseline_prediction > 0.0).all()
    baseline_lower, baseline_upper = baseline.predict_interval(
        small.iloc[:8], level=0.90
    )

    original_fit_manual = experiment_package.ExperimentBuilder.fit_manual_model
    original_count_fit = main_hpc.CountModel.fit
    original_check = main_hpc.check_optimizer_convergence
    attempt_flags: list[bool] = []
    convergence_checks: list[tuple[bool, object, str]] = []
    attempt_errors: list[str] = []
    successful_fits: list[dict[str, object]] = []

    def bounded_lbfgs_fit(self, *args, **kwargs):
        # Give the first two real LBFGS attempts an intentionally tiny
        # iteration budget so they genuinely hit maxiter and fail the real
        # convergence check.  The SLSQP branch ignores this L-BFGS budget.
        kwargs.setdefault("lbfgs_maxiter", 1)
        return original_count_fit(self, *args, **kwargs)

    def spy_fit_manual(self, *args, **kwargs):
        attempt_flags.append(bool(kwargs.get("_fallback_slsqp", False)))
        try:
            fit = original_fit_manual(self, *args, **kwargs)
        except Exception as exc:
            attempt_errors.append(f"{type(exc).__name__}: {exc}")
            raise
        successful_fits.append(fit)
        return fit

    def spy_check_optimizer_convergence(result, **kwargs):
        check_maxiter = bool(kwargs.get("check_maxiter", True))
        context = kwargs.get("context")
        try:
            outcome = original_check(result, **kwargs)
        except Exception:
            convergence_checks.append((check_maxiter, context, "raised"))
            raise
        convergence_checks.append((check_maxiter, context, "ok"))
        return outcome

    monkeypatch.setattr(
        main_hpc.CountModel,
        "fit",
        bounded_lbfgs_fit,
    )
    monkeypatch.setattr(
        experiment_package.ExperimentBuilder,
        "fit_manual_model",
        spy_fit_manual,
    )
    monkeypatch.setattr(
        main_hpc,
        "check_optimizer_convergence",
        spy_check_optimizer_convergence,
    )

    history = TemporalModelHistory()
    with contextlib.redirect_stdout(io.StringIO()):
        recovered = fit_temporal_model(
            small,
            "speeding",
            spec,
            history=history,
            **fit_kwargs,
        )

    # Two real LBFGS attempts genuinely hit their iteration budget and fail;
    # only the third fit enables SLSQP, and its convergence check passes.
    assert attempt_flags == [False, False, True]
    assert len(attempt_errors) == 2
    assert all(
        "NumericalEstimationError" in error and "max iterations" in error
        for error in attempt_errors
    )
    assert convergence_checks == [
        (True, "fit", "raised"),
        (True, "fit", "raised"),
        (False, "fit", "ok"),
    ]
    assert len(successful_fits) == 1
    final_fit = successful_fits[0]
    diagnostics = final_fit["random_parameter_diagnostics"]
    assert isinstance(diagnostics, dict)
    assert diagnostics["warnings"] == []
    assert final_fit["random_parameter_identified"] is True
    assert final_fit["random_parameter_identification_reason"] == ""
    assert final_fit["optimization_trace"] is None  # SLSQP has no L-BFGS trace

    record = history.records[-1]
    assert record["fit_status"] == "ok"
    assert record["error"] is None
    assert record["fit_attempts"] == 3
    assert record["retry_used"] is True

    recovered_summary = recovered.fit_summary
    baseline_summary = baseline.fit_summary
    assert np.isfinite(recovered_summary["loglik"])
    assert np.isfinite(recovered_summary["aic"])
    assert np.isfinite(recovered_summary["bic"])
    assert recovered_summary["loglik"] == pytest.approx(
        baseline_summary["loglik"], abs=1e-3
    )
    assert recovered_summary["aic"] == pytest.approx(
        baseline_summary["aic"], abs=2e-3
    )
    assert recovered_summary["bic"] == pytest.approx(
        baseline_summary["bic"], abs=2e-3
    )
    assert int(recovered_summary["num_parm"]) == int(
        baseline_summary["num_parm"]
    )
    assert int(recovered_summary["n_obs"]) == int(baseline_summary["n_obs"])

    # Coefficient estimates stay finite and match the LBFGS optima closely.
    recovered_params = np.asarray(recovered.params, dtype=float)
    assert np.isfinite(recovered_params).all()
    np.testing.assert_allclose(
        recovered_params,
        baseline.params,
        rtol=1e-3,
        atol=1e-3,
    )
    assert np.all(np.abs(recovered_params) < 100.0)

    recovered_prediction = recovered.predict(small)
    assert np.isfinite(recovered_prediction).all()
    assert (recovered_prediction > 0.0).all()
    np.testing.assert_allclose(
        recovered_prediction,
        baseline_prediction,
        rtol=1e-4,
        atol=1e-4,
    )

    # Predictive interval bounds remain finite, non-negative and ordered, and
    # match the baseline bound surface.
    lower, upper = recovered.predict_interval(small.iloc[:8], level=0.90)
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()
    assert (lower >= 0.0).all()
    assert (lower <= upper).all()
    np.testing.assert_allclose(lower, baseline_lower, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(upper, baseline_upper, rtol=1e-4, atol=1e-4)
