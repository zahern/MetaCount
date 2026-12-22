"""Remaining NB2 SLSQP acceptance coverage.

Covers the follow-up items from PR #70 review:
- independent finite-difference stationarity residual for a recovered NB2 fit;
- NB2 random-coefficient and grouped-heterogeneity SLSQP fallback;
- multi-seed numerical stability across fixed seeds.

These tests keep the release tree's production optimizer and likelihood
unchanged; they only validate the production fitting path.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom

import metacountregressor.experiment_package as experiment_package
import metacountregressor.main_hpc as main_hpc
from metacountregressor.nb_parameterization import nb2_dispersion
from metacountregressor.temporal_design import (
    TemporalDesignConfig,
    TemporalSpec,
    build_temporal_design,
)
from metacountregressor.temporal_families import (
    TemporalModelHistory,
    fit_temporal_model,
)
from test_temporal_slsqp_fallback_nb2 import ALPHA_TRUE, make_nb2_panel


def _fit_kwargs(*, R: int = 2) -> dict[str, object]:
    return dict(
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="nb",
        R=R,
    )


def _alpha_from_model(model) -> float:
    dispersion_index = model.state.param_index["dispersion"]
    assert dispersion_index is not None
    return float(
        nb2_dispersion(float(model.params[int(dispersion_index)]))
    )


def _fit_baseline(panel: pd.DataFrame, spec: TemporalSpec, *, R: int = 2):
    with contextlib.redirect_stdout(io.StringIO()):
        return fit_temporal_model(
            panel,
            "speeding",
            spec,
            **_fit_kwargs(R=R),
        )


def _fit_forced_fallback(
    panel: pd.DataFrame,
    spec: TemporalSpec,
    *,
    R: int = 2,
) -> SimpleNamespace:
    """Run fit_temporal_model with first two real LBFGS attempts failing."""
    mp = pytest.MonkeyPatch()
    flags: list[bool] = []
    errors: list[str] = []
    checks: list[tuple[bool, object, str]] = []
    successful: list[dict[str, object]] = []
    original_count_fit = main_hpc.CountModel.fit
    original_manual = experiment_package.ExperimentBuilder.fit_manual_model
    original_check = main_hpc.check_optimizer_convergence

    def limited_lbfgs(self, *args, **fit_kwargs):
        fit_kwargs.setdefault("lbfgs_maxiter", 1)
        return original_count_fit(self, *args, **fit_kwargs)

    def spy_manual(self, *args, **fit_kwargs):
        flags.append(bool(fit_kwargs.get("_fallback_slsqp", False)))
        try:
            result = original_manual(self, *args, **fit_kwargs)
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
            raise
        successful.append(result)
        return result

    def spy_check(result, **check_kwargs):
        check_maxiter = bool(check_kwargs.get("check_maxiter", True))
        context = check_kwargs.get("context")
        try:
            outcome = original_check(result, **check_kwargs)
        except Exception:
            checks.append((check_maxiter, context, "raised"))
            raise
        checks.append((check_maxiter, context, "ok"))
        return outcome

    mp.setattr(main_hpc.CountModel, "fit", limited_lbfgs)
    mp.setattr(
        experiment_package.ExperimentBuilder,
        "fit_manual_model",
        spy_manual,
    )
    mp.setattr(
        main_hpc,
        "check_optimizer_convergence",
        spy_check,
    )
    history = TemporalModelHistory()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = fit_temporal_model(
                panel,
                "speeding",
                spec,
                history=history,
                **_fit_kwargs(R=R),
            )
    finally:
        mp.undo()

    return SimpleNamespace(
        model=model,
        history=history,
        flags=flags,
        errors=errors,
        checks=checks,
        successful=successful,
    )


def _assert_forced_fallback_contract(forced: SimpleNamespace) -> dict[str, object]:
    assert forced.flags == [False, False, True]
    assert len(forced.errors) == 2
    assert all("max iterations" in error.lower() for error in forced.errors)
    assert forced.checks == [
        (True, "fit", "raised"),
        (True, "fit", "raised"),
        (False, "fit", "ok"),
    ]
    assert len(forced.successful) == 1
    final_fit = forced.successful[0]
    state = getattr(final_fit["result"], "state", None)
    assert state is not None
    assert bool(getattr(state, "success", False)) is True
    assert int(getattr(state, "status", -1)) == 0
    assert int(getattr(state, "iter_num", 3000)) < 3000
    assert np.isfinite(float(getattr(state, "fun_val", np.nan)))
    assert final_fit["optimization_trace"] is None

    record = forced.history.records[-1]
    assert record["fit_status"] == "ok"
    assert record["error"] is None
    assert record["fit_attempts"] == 3
    assert record["retry_used"] is True
    return final_fit


def _assert_recovered_matches_baseline(
    baseline,
    recovered,
    final_fit: dict[str, object],
    *,
    loglik_atol: float = 1e-3,
    bic_atol: float = 2e-3,
    param_rtol: float = 1e-2,
    param_atol: float = 1e-2,
) -> None:
    baseline_summary = baseline.fit_summary
    recovered_summary = recovered.fit_summary
    for key in ("loglik", "aic", "bic"):
        assert np.isfinite(float(recovered_summary[key]))
    assert float(recovered_summary["loglik"]) == pytest.approx(
        float(baseline_summary["loglik"]), abs=loglik_atol
    )
    assert float(recovered_summary["aic"]) == pytest.approx(
        float(baseline_summary["aic"]), abs=max(bic_atol, 2.0 * loglik_atol)
    )
    assert float(recovered_summary["bic"]) == pytest.approx(
        float(baseline_summary["bic"]), abs=bic_atol
    )
    assert int(recovered_summary["num_parm"]) == int(
        baseline_summary["num_parm"]
    )
    assert int(recovered_summary["n_obs"]) == int(baseline_summary["n_obs"])
    np.testing.assert_allclose(
        np.asarray(recovered.params, dtype=float),
        np.asarray(baseline.params, dtype=float),
        rtol=param_rtol,
        atol=param_atol,
    )
    assert final_fit["random_parameter_identified"] is True
    diagnostics = final_fit["random_parameter_diagnostics"]
    assert diagnostics["warnings"] == []


def _make_heterogeneous_nb2_panel(
    *,
    mode: str,
    design_spec: TemporalSpec,
    n_fixtures: int,
    n_segments: int,
    n_bins: int,
    effect_sd: float,
    seed: int = 20261222,
    alpha: float = ALPHA_TRUE,
    means: tuple[float, ...] = (0.3, 0.2),
) -> tuple[pd.DataFrame, list[str]]:
    """Generate NB2 counts with random row- or fixture-level time slopes."""
    rng = np.random.default_rng(seed)
    records = []
    fixtures = [f"F{i}" for i in range(n_fixtures)]
    segments = [f"S{i}" for i in range(1, n_segments + 1)]
    for fixture_index, fixture in enumerate(fixtures):
        for segment_index, segment in enumerate(segments):
            for bin_index in range(n_bins):
                hour = (
                    fixture_index * 0.75
                    + segment_index * 3.0
                    + bin_index * 24.0 / n_bins
                ) % 24.0
                relative_hour = -2.0 + 6.0 * bin_index / max(1, n_bins - 1)
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": int(bin_index),
                        "hour_of_day": float(hour),
                        "weekday": int((fixture_index + bin_index) % 7),
                        "relative_hour": float(relative_hour),
                        "stadium_distance": float(1 + (bin_index % 6) * 0.5),
                        "lanes": float(2 + (segment_index % 3)),
                        "road_class": float(1 + (segment_index % 3)),
                        "speed_limit": float(50 + 10 * (segment_index % 3)),
                        "spatial_x": float(rng.normal()),
                        "exposure": float(rng.uniform(0.8, 2.0)),
                    }
                )
    panel = pd.DataFrame(records)
    design = build_temporal_design(
        panel,
        design_spec,
        TemporalDesignConfig(),
        baseline=None,
        drop_constant=False,
        check_rank=False,
    )
    columns = list(design.columns)
    eta = 0.3 + 0.25 * panel["spatial_x"].to_numpy(dtype=float)
    if mode == "random":
        for index, column in enumerate(columns):
            mean = means[index % len(means)]
            beta = mean + rng.normal(0.0, effect_sd, len(panel))
            eta = eta + beta * design.features[column].to_numpy(dtype=float)
    elif mode == "grouped":
        fixture_values = list(dict.fromkeys(panel["fixture_id"]))
        for index, column in enumerate(columns):
            mean = means[index % len(means)]
            draws = rng.normal(0.0, 1.0, len(fixture_values))
            draws = draws - draws.mean()
            draw_sd = float(np.std(draws))
            if draw_sd > 0.0:
                draws = draws * (effect_sd / draw_sd)
            effects = {
                fixture: mean + float(offset)
                for fixture, offset in zip(fixture_values, draws)
            }
            gamma = panel["fixture_id"].map(effects).to_numpy(dtype=float)
            eta = eta + gamma * design.features[column].to_numpy(dtype=float)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown heterogeneity mode: {mode}")

    mu = panel["exposure"].to_numpy(dtype=float) * np.exp(eta)
    size = 1.0 / float(alpha)
    probability = size / (size + mu)
    panel["speeding"] = nbinom.rvs(size, probability, random_state=rng)
    return panel, columns


def _central_difference_gradient(objective, params: np.ndarray, step: float = 1e-5):
    gradient = np.zeros_like(params, dtype=float)
    for index in range(len(params)):
        delta = np.zeros_like(params, dtype=float)
        delta[index] = step
        plus = float(objective(jnp.asarray(params + delta, dtype=float)))
        minus = float(objective(jnp.asarray(params - delta, dtype=float)))
        gradient[index] = (plus - minus) / (2.0 * step)
    return gradient


def test_nb2_05_independent_slsqp_stationarity_residual():
    panel = make_nb2_panel()
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    forced = _fit_forced_fallback(panel, spec, R=2)
    final_fit = _assert_forced_fallback_contract(forced)
    recovered = forced.model

    params = np.asarray(final_fit["result"].params, dtype=float)
    assert np.isfinite(params).all()
    # CountModel.fit calls SLSQP without box bounds. The variance barrier is
    # inactive at these recovered NB2 parameters, so the appropriate first-
    # order condition is the unconstrained stationarity residual.
    fitted_spec = final_fit["spec"]
    dispersion_index = int(recovered.state.param_index["dispersion"])
    raw_dispersion = float(params[dispersion_index])
    floor = float(getattr(fitted_spec, "variance_floor", 1e-3))
    cap = float(getattr(fitted_spec, "variance_cap", 50.0))
    assert np.log(floor) + 1e-6 < raw_dispersion < np.log(cap) - 1e-6

    count_model = main_hpc.CountModel(fitted_spec, final_fit["data"])
    objective_value = float(count_model.objective(jnp.asarray(params, dtype=float)))
    assert np.isfinite(objective_value)
    gradient = _central_difference_gradient(count_model.objective, params)
    assert np.isfinite(gradient).all()
    max_abs_gradient = float(np.max(np.abs(gradient)))
    relative_gradient = float(
        np.linalg.norm(gradient) / max(1.0, abs(objective_value))
    )
    assert max_abs_gradient < 2e-3
    assert relative_gradient < 2e-6


def test_nb2_06_random_coefficient_nb2_slsqp_recovery():
    design_spec = TemporalSpec(
        "none",
        calendar="none",
        event="phases",
        heterogeneity="none",
    )
    panel, columns = _make_heterogeneous_nb2_panel(
        mode="random",
        design_spec=design_spec,
        n_fixtures=12,
        n_segments=3,
        n_bins=12,
        effect_sd=0.6,
    )
    assert columns == ["pre_game", "post_game"]
    spec = TemporalSpec(
        "none",
        calendar="none",
        event="phases",
        heterogeneity="random_coefficients",
    )
    baseline = _fit_baseline(panel, spec, R=2)
    forced = _fit_forced_fallback(panel, spec, R=2)
    final_fit = _assert_forced_fallback_contract(forced)
    recovered = forced.model
    _assert_recovered_matches_baseline(baseline, recovered, final_fit)

    diagnostics = final_fit["random_parameter_diagnostics"]
    assert diagnostics["has_random_parameters"] is True
    assert diagnostics["warnings"] == []
    assert final_fit["random_parameter_identified"] is True
    scales = diagnostics["scales"]
    assert set(scales) == {"sd(pre_game)", "sd(post_game)"}
    floor = float(getattr(final_fit["spec"], "variance_floor", 1e-3))
    assert all(
        np.isfinite(value) and value > floor * 1.05
        for value in scales.values()
    )
    baseline_alpha = _alpha_from_model(baseline)
    recovered_alpha = _alpha_from_model(recovered)
    assert np.isfinite(recovered_alpha) and recovered_alpha > 0.0
    assert recovered_alpha == pytest.approx(
        baseline_alpha, rel=1e-3, abs=1e-3
    )
    assert recovered_alpha == pytest.approx(ALPHA_TRUE, abs=0.2)
    np.testing.assert_allclose(
        recovered.predict(panel.iloc[:24]),
        baseline.predict(panel.iloc[:24]),
        rtol=1e-3,
        atol=1e-3,
    )


def test_nb2_07_grouped_heterogeneity_nb2_slsqp_recovery():
    design_spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="none",
        heterogeneity="none",
    )
    panel, columns = _make_heterogeneous_nb2_panel(
        mode="grouped",
        design_spec=design_spec,
        n_fixtures=8,
        n_segments=3,
        n_bins=12,
        effect_sd=0.5,
    )
    assert columns == ["clock_sin_1", "clock_cos_1"]
    spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="none",
        heterogeneity="grouped",
    )
    baseline = _fit_baseline(panel, spec, R=2)
    forced = _fit_forced_fallback(panel, spec, R=2)
    final_fit = _assert_forced_fallback_contract(forced)
    recovered = forced.model
    _assert_recovered_matches_baseline(baseline, recovered, final_fit)

    diagnostics = final_fit["random_parameter_diagnostics"]
    assert diagnostics["has_random_parameters"] is True
    assert diagnostics["warnings"] == []
    assert final_fit["random_parameter_identified"] is True
    scales = diagnostics["scales"]
    assert set(scales) == {
        "group_sd(clock_sin_1)",
        "group_sd(clock_cos_1)",
    }
    floor = float(getattr(final_fit["spec"], "variance_floor", 1e-3))
    assert all(
        np.isfinite(value) and value > floor * 1.05
        for value in scales.values()
    )
    baseline_alpha = _alpha_from_model(baseline)
    recovered_alpha = _alpha_from_model(recovered)
    assert np.isfinite(recovered_alpha) and recovered_alpha > 0.0
    assert recovered_alpha == pytest.approx(
        baseline_alpha, rel=1e-3, abs=1e-3
    )
    assert recovered_alpha == pytest.approx(ALPHA_TRUE, abs=0.25)
    np.testing.assert_allclose(
        recovered.predict(panel.iloc[:24]),
        baseline.predict(panel.iloc[:24]),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "seed",
    [20261222, 20261223, 20261224],
)
def test_nb2_08_multi_seed_nb2_slsqp_stability(seed):
    panel = make_nb2_panel(
        n_fixtures=6,
        n_segments=3,
        n_bins=12,
        seed=seed,
    )
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    baseline = _fit_baseline(panel, spec, R=2)
    forced = _fit_forced_fallback(panel, spec, R=2)
    final_fit = _assert_forced_fallback_contract(forced)
    recovered = forced.model
    _assert_recovered_matches_baseline(
        baseline,
        recovered,
        final_fit,
        param_rtol=1e-2,
        param_atol=1e-2,
    )

    baseline_alpha = _alpha_from_model(baseline)
    recovered_alpha = _alpha_from_model(recovered)
    assert np.isfinite(baseline_alpha) and baseline_alpha > 0.0
    assert np.isfinite(recovered_alpha) and recovered_alpha > 0.0
    assert recovered_alpha == pytest.approx(
        baseline_alpha, rel=1e-3, abs=1e-3
    )
    # n=216 gives SE(alpha_hat) ~ sqrt(2) * alpha / sqrt(n) ~= 0.058;
    # abs=0.30 is a generous ~5 SE stability band across seeds.
    assert recovered_alpha == pytest.approx(ALPHA_TRUE, abs=0.30)
    predictions = recovered.predict(panel.iloc[:8])
    assert np.isfinite(predictions).all()
    assert (predictions > 0.0).all()
    lower, upper = recovered.predict_interval(panel.iloc[:8], level=0.90)
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()
    assert (lower >= 0.0).all()
    assert (lower <= upper).all()
