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
    assert health["valid"] is True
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
            on_failure="raise",
        )


def test_invalid_options_rejected():
    y1, y2, x, off = _synthetic(n=60)
    with pytest.raises(ValueError, match="n_starts"):
        bc.fit_copula_bivariate_nb(y1, y2, x, x, off, off, n_starts=0)
    with pytest.raises(ValueError, match="on_failure"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, on_failure="explode",
        )


def test_health_flags_capped_cells_as_invalid():
    n = 10
    y = np.full(n, 1000.0)
    x = np.ones((n, 1))
    off = np.zeros(n)
    params = np.array([-10.0, -10.0, 0.5])
    health = bc.copula_cell_health(
        y, y, x, x, off, off, params,
        copula="frank", alpha_1=1.0, alpha_2=1.0,
    )
    assert health["cdf_overflow_cells"] > 0
    assert health["floored_cell_mass"] > 0
    assert health["valid"] is False
    assert health["independence_nested"] is False


def test_nonconvergence_warns_by_default():
    y1, y2, x, off = _synthetic(seed=3, n=120)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, copula="frank", n_iter=1,
        )


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_health_is_finite_for_every_supported_family(copula):
    y1, y2, x, off = _synthetic(n=40)
    params = np.array([0.2, 0.0, 0.1, 0.0, 0.5])
    health = bc.copula_cell_health(
        y1, y2, x, x, off, off, params,
        copula=copula, alpha_1=0.5, alpha_2=0.5,
    )
    assert health["n_cells"] == 40
    assert np.isfinite(health["loglik"])
    assert health["min_cell_mass"] >= 0.0
