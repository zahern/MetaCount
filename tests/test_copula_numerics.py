"""Numerical-health tests for the bivariate copula fitter (issue #29).

These tests cover the public health audit and deterministic multistart.
All fixtures are synthetic; they make no empirical claim.
"""
import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

from metacountregressor import bivariate_copula as bc


def _synthetic(seed=7, n=400):
    rng = np.random.default_rng(seed)
    frailty = rng.gamma(2.0, 0.5, n)
    x = np.c_[np.ones(n), rng.standard_normal(n)]
    y1 = rng.poisson(np.exp(0.3 + 0.4 * x[:, 1]) * frailty)
    y2 = rng.poisson(np.exp(0.2 + 0.3 * x[:, 1]) * frailty)
    return y1.astype(float), y2.astype(float), x, np.zeros(n)


def test_supported_copula_list_matches_registry():
    assert bc.SUPPORTED_COPULAS == (
        "frank", "normal", "kimeldorf", "joe", "gumbel",
    )
    assert set(bc.SUPPORTED_COPULAS) <= set(bc.COPULA_LOGS)


@pytest.mark.parametrize("copula", ["frank", "joe"])
def test_health_report_and_independence_baseline(copula):
    y1, y2, x, off = _synthetic()
    fit = bc.fit_copula_bivariate_nb(
        y1, y2, x, x, off, off, copula=copula, n_iter=200,
    )
    health = fit.numerical_health
    assert health["n_cells"] == len(y1)
    assert health["nonpositive_cell_mass"] >= 0
    assert health["floored_cell_mass"] >= 0
    assert np.isfinite(health["min_cell_mass"])
    assert np.isfinite(health["independence_loglik"])
    assert health["independence_loglik"] < 0.0
    assert np.isclose(health["loglik"], fit.loglik, rtol=1e-6, atol=1e-4)
    # Independence is nested in every listed family, so the fitted
    # likelihood must not be materially below the independence baseline.
    assert health["independence_gap"] >= -1e-6 * max(
        1.0, abs(health["independence_loglik"])
    )
    assert health["n_starts"] == 1
    assert health["optimizer"] == "scipy-lbfgsb"


def test_multistart_keeps_the_best_run():
    y1, y2, x, off = _synthetic(seed=11)
    single = bc.fit_copula_bivariate_nb(
        y1, y2, x, x, off, off, copula="frank", n_iter=150,
    )
    multi = bc.fit_copula_bivariate_nb(
        y1, y2, x, x, off, off, copula="frank", n_iter=150, n_starts=3,
    )
    health = multi.numerical_health
    assert health["n_starts"] == 3
    assert len(health["start_logliks"]) == 3
    assert multi.loglik >= single.loglik - 1e-6
    assert multi.loglik == pytest.approx(
        max(health["start_logliks"]), rel=1e-9, abs=1e-6,
    )


def test_nonconvergence_can_raise():
    y1, y2, x, off = _synthetic(seed=3, n=120)
    with pytest.raises(RuntimeError, match="did not converge"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, copula="frank", n_iter=1,
            on_nonconvergence="raise",
        )


def test_invalid_options_rejected():
    y1, y2, x, off = _synthetic(n=60)
    with pytest.raises(ValueError, match="n_starts"):
        bc.fit_copula_bivariate_nb(y1, y2, x, x, off, off, n_starts=0)
    with pytest.raises(ValueError, match="on_nonconvergence"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, on_nonconvergence="explode",
        )
