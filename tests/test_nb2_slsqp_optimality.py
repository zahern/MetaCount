"""Final-fit evidence for the temporal NB2 SLSQP fallback.

- #71: a fit that SLSQP reports as successful is rejected when it is not an
  optimum, and is never cached.
- #72: near-boundary, at-boundary and failed random/grouped heterogeneity.
- #73: ten fixed seeds, every one recorded whether or not it fits.
"""

from __future__ import annotations

import contextlib
import io
import json
import time

import jax
import jax.numpy as jnp
import jaxopt
import numpy as np
import pytest

import metacountregressor.main_hpc as main_hpc
from metacountregressor.temporal_design import TemporalSpec
from metacountregressor.temporal_families import (
    TemporalModelHistory,
    fit_temporal_model,
)
from test_nb2_slsqp_extended_acceptance import (
    _alpha_from_model,
    _assert_forced_fallback_contract,
    _assert_recovered_matches_baseline,
    _fit_baseline,
    _fit_forced_fallback,
    _fit_kwargs,
    _make_heterogeneous_nb2_panel,
)
from test_temporal_slsqp_fallback_nb2 import ALPHA_TRUE, make_nb2_panel

FIXED_SPEC = TemporalSpec("fourier", order=1, calendar="none", event="none")
SEEDS = tuple(range(20261222, 20261232))


def _heterogeneous_case(mode: str, *, effect_sd: float, seed: int):
    """Return an NB2 panel and the matching heterogeneous specification."""
    if mode == "random":
        args, kwargs = ("none",), dict(calendar="none", event="phases")
        fixtures, heterogeneity = 12, "random_coefficients"
    else:
        args, kwargs = ("fourier",), dict(order=1, calendar="none", event="none")
        fixtures, heterogeneity = 8, "grouped"
    panel, columns = _make_heterogeneous_nb2_panel(
        mode=mode,
        design_spec=TemporalSpec(*args, heterogeneity="none", **kwargs),
        n_fixtures=fixtures,
        n_segments=3,
        n_bins=12,
        effect_sd=effect_sd,
        seed=seed,
    )
    return panel, columns, TemporalSpec(
        *args, heterogeneity=heterogeneity, **kwargs
    )


def _patch_slsqp(monkeypatch, **overrides):
    original = jaxopt.ScipyMinimize
    monkeypatch.setattr(
        jaxopt,
        "ScipyMinimize",
        lambda *args, **kwargs: original(*args, **{**kwargs, **overrides}),
    )


def _fit_with_failing_lbfgs(monkeypatch, panel, spec):
    """Fit with one-iteration LBFGS; return history and the SLSQP flags."""
    flags: list[bool] = []
    original_fit = main_hpc.CountModel.fit

    def limited(self, *args, **kwargs):
        flags.append(bool(getattr(self, "_use_slsqp", False)))
        kwargs.setdefault("lbfgs_maxiter", 1)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(main_hpc.CountModel, "fit", limited)
    history = TemporalModelHistory()
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(RuntimeError, match="Temporal model fit failed") as info:
            fit_temporal_model(
                panel, "speeding", spec, history=history, **_fit_kwargs()
            )
    return history, flags, str(info.value)


def _assert_failed_and_not_cached(history):
    assert len(history.records) == 1
    record = history.records[0]
    assert record["fit_status"] == "failed"
    assert "NumericalEstimationError" in record["error"]
    key = str(record["cache_key"])
    assert history.get(key) is None
    assert history.get_state(key) is None
    assert history.get_predictions(key) is None


# --------------------------------------------------------------------- #71


def test_false_slsqp_success_is_rejected_and_not_cached(monkeypatch):
    # A loose objective-change tolerance makes the real solver stop after one
    # iteration and report success, 2.4 log-likelihood units short.
    _patch_slsqp(monkeypatch, tol=1.0)
    states = []
    original_check = main_hpc.check_optimizer_convergence

    def spy(result, **kwargs):
        states.append(result.state)
        return original_check(result, **kwargs)

    monkeypatch.setattr(main_hpc, "check_optimizer_convergence", spy)
    panel = make_nb2_panel(n_fixtures=6, n_segments=3, n_bins=12)
    history, flags, message = _fit_with_failing_lbfgs(
        monkeypatch, panel, FIXED_SPEC
    )
    assert flags == [False, False, True]
    assert bool(states[-1].success) is True
    assert "reported success without convergence" in message
    _assert_failed_and_not_cached(history)


def test_reachable_gain_ignores_covariate_scaling():
    # Raw gradient 10, but only 5e-9 of objective left to gain.
    scale = 1e10

    def objective(p):
        return 0.5 * scale * p[0] ** 2 + 0.5 * p[1] ** 2 + 1.0

    params = np.array([1e-9, 0.0])
    gradient = np.asarray(jax.grad(objective)(jnp.asarray(params)))
    assert np.max(np.abs(gradient)) == pytest.approx(10.0, rel=1e-6)
    gain = main_hpc._reachable_objective_gain(params, objective)
    assert 0.0 <= gain < main_hpc.SLSQP_OPTIMALITY_TOL


def test_reachable_gain_detects_descent_and_reports_unusable_input():
    def saddle(p):
        return p[0] ** 2 - p[1] ** 2 + 0.25 * p[1] ** 4

    assert main_hpc._reachable_objective_gain([0.0, 0.1], saddle) > 0.01
    assert main_hpc._reachable_objective_gain([np.nan, 0.0], saddle) is None


# --------------------------------------------------------------------- #72


@pytest.mark.parametrize("mode", ["random", "grouped"])
def test_near_boundary_variance_recovers_the_baseline(mode):
    # No true heterogeneity: the SDs are estimated close to, not at, the floor.
    panel, columns, spec = _heterogeneous_case(mode, effect_sd=0.0, seed=20261222)
    baseline = _fit_baseline(panel, spec)
    forced = _fit_forced_fallback(panel, spec)
    final_fit = _assert_forced_fallback_contract(forced)
    recovered = forced.model
    _assert_recovered_matches_baseline(
        baseline, recovered, final_fit, param_atol=5e-2
    )

    floor = float(getattr(final_fit["spec"], "variance_floor", 1e-3))
    scales = final_fit["random_parameter_diagnostics"]["scales"]
    assert len(scales) == len(columns)
    assert all(floor * 1.05 < value < 0.15 for value in scales.values())

    # Coefficient blocks and dispersion index disjoint, in-range parameters.
    index = recovered.state.param_index
    names = ("ind_mean", "ind_sd") if mode == "random" else ("group_mean", "group_sd")
    blocks = [list(range(*index[name])) for name in names]
    assert [len(block) for block in blocks] == [len(columns)] * 2
    used = blocks[0] + blocks[1] + [int(index["dispersion"])]
    assert len(set(used)) == len(used)
    assert max(used) < len(recovered.params)
    np.testing.assert_allclose(
        np.exp(np.asarray(recovered.params)[blocks[1]]),
        list(scales.values()),
        rtol=1e-6,
    )
    assert _alpha_from_model(recovered) == pytest.approx(ALPHA_TRUE, abs=0.25)


def test_variance_at_floor_is_flagged_not_failed():
    panel, _, spec = _heterogeneous_case("grouped", effect_sd=0.0, seed=1)
    baseline = _fit_baseline(panel, spec)
    forced = _fit_forced_fallback(panel, spec)
    final_fit = _assert_forced_fallback_contract(forced)

    diagnostics = final_fit["random_parameter_diagnostics"]
    assert diagnostics["boundary_parameters"]
    assert final_fit["random_parameter_identified"] is False
    assert any("variance boundary" in text for text in diagnostics["warnings"])
    # The barrier can stop SLSQP slightly short, so this is looser than the
    # interior comparisons.
    assert float(forced.model.fit_summary["loglik"]) == pytest.approx(
        float(baseline.fit_summary["loglik"]), abs=0.25
    )
    predictions = forced.model.predict(panel.iloc[:24])
    assert np.isfinite(predictions).all() and (predictions > 0.0).all()


@pytest.mark.parametrize("mode", ["random", "grouped"])
def test_failed_heterogeneous_fit_is_bounded_and_not_cached(monkeypatch, mode):
    _patch_slsqp(monkeypatch, maxiter=0)
    panel, _, spec = _heterogeneous_case(mode, effect_sd=0.5, seed=20261222)
    history, flags, _ = _fit_with_failing_lbfgs(monkeypatch, panel, spec)
    assert flags == [False, False, True]
    _assert_failed_and_not_cached(history)


# --------------------------------------------------------------------- #73


def _seed_record(seed: int) -> dict[str, object]:
    """Compare the LBFGS and forced-SLSQP fits for one seed; never raises."""
    record: dict[str, object] = {"seed": seed, "error": None}
    try:
        panel = make_nb2_panel(n_fixtures=6, n_segments=3, n_bins=12, seed=seed)
        history = TemporalModelHistory()
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            baseline = fit_temporal_model(
                panel, "speeding", FIXED_SPEC, history=history, **_fit_kwargs()
            )
        record["lbfgs_seconds"] = round(time.perf_counter() - start, 2)
        record["lbfgs_attempts"] = int(history.records[-1]["fit_attempts"])

        start = time.perf_counter()
        forced = _fit_forced_fallback(panel, FIXED_SPEC)
        record["slsqp_seconds"] = round(time.perf_counter() - start, 2)
        final_fit = _assert_forced_fallback_contract(forced)
        state = final_fit["result"].state
        record["slsqp_status"] = int(state.status)
        record["slsqp_iterations"] = int(state.iter_num)

        for name, model in (("lbfgs", baseline), ("slsqp", forced.model)):
            record[f"{name}_loglik"] = float(model.fit_summary["loglik"])
            record[f"{name}_bic"] = float(model.fit_summary["bic"])
            record[f"{name}_alpha"] = _alpha_from_model(model)
            record[f"{name}_params"] = np.asarray(model.params, float).tolist()
        model = main_hpc.CountModel(final_fit["spec"], final_fit["data"])
        hessian = np.asarray(jax.hessian(model.objective)(jnp.asarray(baseline.params)))
        record["hessian_condition"] = float(np.linalg.cond(hessian))
        record["max_prediction_rel_diff"] = float(
            np.max(np.abs(forced.model.predict(panel) / baseline.predict(panel) - 1.0))
        )
    except Exception as error:  # a failed seed is a result, not a skip
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def test_ten_seed_stability(record_testsuite_property):
    records = [_seed_record(seed) for seed in SEEDS]
    report = json.dumps(records, indent=1)
    # Kept in the JUnit report that CI uploads, on success as well as failure.
    record_testsuite_property("nb2_slsqp_seed_records", report)
    print(report)

    assert [record["seed"] for record in records] == list(SEEDS)
    failed = {r["seed"]: r["error"] for r in records if r["error"]}
    assert not failed, failed
    # Thresholds follow a 12-seed pilot: Hessian condition ~8e3, |dLL| <= 5e-9,
    # parameter differences <= 4e-4 and alpha between 0.39 and 0.86.
    for r in records:
        assert r["lbfgs_attempts"] == 1, r
        assert r["hessian_condition"] < 1e6, r
        assert r["slsqp_loglik"] == pytest.approx(r["lbfgs_loglik"], abs=1e-4), r
        assert r["slsqp_bic"] == pytest.approx(r["lbfgs_bic"], abs=2e-4), r
        np.testing.assert_allclose(r["slsqp_params"], r["lbfgs_params"], atol=5e-3)
        assert r["max_prediction_rel_diff"] < 5e-3, r
        assert r["slsqp_alpha"] == pytest.approx(ALPHA_TRUE, abs=0.35), r
    assert np.mean([r["slsqp_alpha"] for r in records]) == pytest.approx(
        ALPHA_TRUE, abs=0.12
    )
