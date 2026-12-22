"""Real NB2 temporal SLSQP fallback regression.

The existing Poisson regression does not exercise NB2 dispersion or NB2
predictive intervals. This test forces two genuine LBFGS maxiter failures,
then compares the recovered NB2 fit with an unconstrained NB2 baseline.
"""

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
from metacountregressor.nb_parameterization import nb2_dispersion


def test_nb2_temporal_slsqp_recovers_dispersion_and_predictions(monkeypatch):
    panel = _synthetic_panel(with_event_effect=True)
    frame = panel[panel["fixture_id"].isin(["F0", "F1", "F2"])].reset_index(drop=True)
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    kwargs = dict(
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="nb",
        R=3,
    )

    with contextlib.redirect_stdout(io.StringIO()):
        baseline = fit_temporal_model(frame, "speeding", spec, **kwargs)
    assert baseline.model_spec.model == "nb"
    assert np.isfinite(baseline.params).all()
    baseline_summary = baseline.fit_summary
    assert np.isfinite(float(baseline_summary["loglik"]))

    original_count_fit = main_hpc.CountModel.fit
    original_manual_fit = experiment_package.ExperimentBuilder.fit_manual_model
    original_check = main_hpc.check_optimizer_convergence
    flags = []
    failures = []
    checks = []
    successful = []

    def limit_lbfgs(self, *args, **fit_kwargs):
        fit_kwargs.setdefault("lbfgs_maxiter", 1)
        return original_count_fit(self, *args, **fit_kwargs)

    def spy_manual(self, *args, **fit_kwargs):
        flags.append(bool(fit_kwargs.get("_fallback_slsqp", False)))
        try:
            result = original_manual_fit(self, *args, **fit_kwargs)
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
            raise
        successful.append(result)
        return result

    def spy_check(result, **check_kwargs):
        try:
            outcome = original_check(result, **check_kwargs)
        except Exception:
            checks.append((check_kwargs.get("check_maxiter", True), "raised"))
            raise
        checks.append((check_kwargs.get("check_maxiter", True), "ok"))
        return outcome

    monkeypatch.setattr(main_hpc.CountModel, "fit", limit_lbfgs)
    monkeypatch.setattr(experiment_package.ExperimentBuilder, "fit_manual_model", spy_manual)
    monkeypatch.setattr(main_hpc, "check_optimizer_convergence", spy_check)

    history = TemporalModelHistory()
    with contextlib.redirect_stdout(io.StringIO()):
        recovered = fit_temporal_model(frame, "speeding", spec, history=history, **kwargs)

    assert flags == [False, False, True]
    assert len(failures) == 2
    assert all("max iterations" in error.lower() for error in failures)
    assert checks == [(True, "raised"), (True, "raised"), (False, "ok")]
    assert len(successful) == 1
    record = history.records[-1]
    assert record["fit_status"] == "ok"
    assert record["error"] is None
    assert record["fit_attempts"] == 3
    assert record["retry_used"] is True

    summary = recovered.fit_summary
    for key, atol in (("loglik", 1e-3), ("aic", 2e-3), ("bic", 2e-3)):
        assert np.isfinite(float(summary[key]))
        assert float(summary[key]) == pytest.approx(float(baseline_summary[key]), abs=atol)
    assert int(summary["num_parm"]) == int(baseline_summary["num_parm"])
    assert int(summary["n_obs"]) == int(baseline_summary["n_obs"])
    np.testing.assert_allclose(recovered.params, baseline.params, rtol=1e-3, atol=1e-3)

    dispersion_index = recovered.state.param_index["dispersion"]
    baseline_dispersion_index = baseline.state.param_index["dispersion"]
    assert dispersion_index is not None
    assert baseline_dispersion_index is not None
    alpha = float(nb2_dispersion(float(recovered.params[int(dispersion_index)])))
    baseline_alpha = float(nb2_dispersion(float(baseline.params[int(baseline_dispersion_index)])))
    assert np.isfinite(alpha) and alpha > 0
    assert alpha == pytest.approx(baseline_alpha, rel=1e-3, abs=1e-3)

    predicted = recovered.predict(frame)
    reference = baseline.predict(frame)
    assert np.isfinite(predicted).all()
    assert (predicted > 0).all()
    np.testing.assert_allclose(predicted, reference, rtol=1e-4, atol=1e-4)
    low, high = recovered.predict_interval(frame.iloc[:8], level=0.90)
    base_low, base_high = baseline.predict_interval(frame.iloc[:8], level=0.90)
    assert np.isfinite(low).all() and np.isfinite(high).all()
    assert (low >= 0).all() and (low <= high).all()
    np.testing.assert_allclose(low, base_low, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(high, base_high, rtol=1e-4, atol=1e-4)
