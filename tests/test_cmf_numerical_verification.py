"""Numerical checks of the current implementation, not paper reproduction."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import nbinom, norm

import metacountregressor.experiment_package  # noqa: F401 - apply manual-builder patch
from metacountregressor import main_hpc as hpc
from metacountregressor.GA_CMF_AADT_JAX import (
    _fixed_ll,
    _ghq_draws,
    _mixed_ll,
    check_exposure_terms,
    EXPOSURE_LOG_VAR,
    exposure_offset,
)
from metacountregressor.cmf_catalogue import mixing_mgf
from metacountregressor.cmf_exposure import AADT_BASES, cmf_at, guard_aadt_basis
from metacountregressor.cmf_hierarchy import fit_fixed_cmf, partial_pooling_table


def _nb_logpmf(y, eta, alpha):
    size = 1.0 / alpha
    return nbinom.logpmf(y, size, size / (size + np.exp(eta)))


@pytest.mark.parametrize("gradient", [0.0, 0.35])
def test_fixed_nb2_recovery_and_independent_likelihood(gradient):
    rng = np.random.default_rng(20261208)
    n = 4000
    x = rng.normal(0, 0.65, n)
    treatment = rng.integers(0, 2, n)
    offset = np.log(rng.uniform(0.7, 1.3, n))
    eta = 1.0 + 0.8 * x + treatment * (-0.4 + gradient * x) + offset
    alpha = 0.45
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * np.exp(eta)))
    frame = pd.DataFrame(dict(y=y, aadt=10000 * np.exp(x), treatment=treatment,
                              offset=offset))
    fit = fit_fixed_cmf(frame, y_col="y", aadt_col="aadt",
                        candidate_col="treatment", offset_col="offset",
                        ref=10000, varying=bool(gradient))
    assert fit["level"] == pytest.approx(-0.4, abs=0.09)
    assert fit["params"]["ln_aadt_c"] == pytest.approx(0.8, abs=0.07)
    assert fit["gradient"] == pytest.approx(gradient, abs=0.08)
    fitted_eta = (fit["params"]["Intercept"] + fit["params"]["ln_aadt_c"] * x
                  + treatment * (fit["level"] + fit["gradient"] * x) + offset)
    dispersion = minimize_scalar(
        lambda log_alpha: -_nb_logpmf(y, fitted_eta, np.exp(log_alpha)).sum(),
        bounds=(-4, 2), method="bounded", options={"xatol": 1e-12})
    assert dispersion.success
    assert np.exp(dispersion.x) == pytest.approx(alpha, abs=0.07)
    assert fit["loglik"] == pytest.approx(-dispersion.fun, abs=1e-5)
    for ratio in (0.5, 1.0, 2.0):
        treated = np.exp(fit["level"] + fit["gradient"] * np.log(ratio))
        assert cmf_at(fit["level"], fit["gradient"], 10000 * ratio, 10000) == pytest.approx(treated)


@pytest.mark.xfail(strict=True, reason="fixed fit omits alpha from returned parameters")
def test_fixed_fit_reports_nb2_dispersion():
    rng = np.random.default_rng(20261208)
    n = 500
    aadt = 10000 * np.exp(rng.normal(0, 0.5, n))
    treatment = rng.integers(0, 2, n)
    mu = np.exp(1 + 0.7 * np.log(aadt / 10000) - 0.4 * treatment)
    y = rng.negative_binomial(2, 2 / (2 + mu))
    fit = fit_fixed_cmf(pd.DataFrame(dict(y=y, aadt=aadt, treatment=treatment)),
                        y_col="y", aadt_col="aadt", candidate_col="treatment",
                        ref=10000, varying=False)
    assert np.isfinite(fit["alpha"]) and fit["alpha"] > 0


def test_exposure_basis_and_length_offset_are_separate():
    for basis in AADT_BASES:
        guard_aadt_basis(basis, basis)
    with pytest.raises(ValueError, match="cannot be applied"):
        guard_aadt_basis(AADT_BASES[0], AADT_BASES[1])
    frame = pd.DataFrame({"LENGTH": [2.0, 4.0]})
    np.testing.assert_allclose(exposure_offset(frame), np.log(frame["LENGTH"]))
    check_exposure_terms([], [], "log_length")
    check_exposure_terms([EXPOSURE_LOG_VAR], [], "none")
    with pytest.raises(ValueError, match="enters twice"):
        check_exposure_terms([EXPOSURE_LOG_VAR], [], "log_length")


def test_random_parameter_quadrature_zero_limit_and_gradient():
    y = jnp.array([0.0, 2.0, 5.0])
    aadt = jnp.array([2.0, 3.0, 4.0])
    x = jnp.array([[1.0], [1.0], [1.0]])
    empty = jnp.zeros((3, 0))
    nodes, weights = _ghq_draws(3, 1, points=35)
    # alpha0, random-coefficient mean and SD, AADT elasticity, log NB2 alpha
    params = np.array([0.2, -0.3, 0.45, 0.5, np.log(0.6)])

    def reference(p):
        result = 0.0
        for yi, ai in zip(np.asarray(y), np.asarray(aadt)):
            integrand = lambda z: np.exp(_nb_logpmf(
                yi, p[0] + p[1] + p[2] * z + p[3] * np.log(ai),
                np.exp(p[4]))) * norm.pdf(z)
            result -= np.log(quad(integrand, -10, 10, epsabs=1e-12)[0])
        return result

    def objective(p):
        return _mixed_ll(p, y, aadt, x, empty, (True,), (), nodes, "nb",
                         None, weights)

    assert float(objective(jnp.array(params))) == pytest.approx(reference(params), abs=1e-8)
    step = 1e-5
    grad_ref = np.array([(reference(params + np.eye(5)[i] * step)
                          - reference(params - np.eye(5)[i] * step)) / (2 * step)
                         for i in range(5)])
    np.testing.assert_allclose(jax.grad(objective)(jnp.array(params)), grad_ref,
                               rtol=2e-6, atol=2e-6)
    zero = params.copy()
    zero[2] = 0.0
    fixed = jnp.array([zero[0], zero[1], zero[3], zero[4]])
    assert float(objective(jnp.array(zero))) == pytest.approx(
        float(_fixed_ll(fixed, y, aadt, x, empty, (False,), (), "nb")),
        abs=1e-10)


def _group_case():
    frame = pd.DataFrame({"site": [0, 1, 2, 3], "group": [0, 0, 1, 1],
                          "y": [0, 4, 1, 5], "treatment": [1.0] * 4})
    draws = np.array([[[-1.0, 1.0]], [[-0.5, 0.5]]])
    data, spec = hpc.build_model_from_manual_spec(
        frame, {"group_id_col": "group", "grouped_terms": ["treatment:normal"],
                "dispersion": 1},
        id_col="site", y_col="y", draws_g=draws, standardize=False, R=2)
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["fixed"][0]] = np.log(2.0)
    params[index["group_mean"][0]] = -0.2
    params[index["group_sd"][0]] = np.log(0.8)
    params[index["dispersion"]] = np.log(0.6)
    return frame, data, spec, jnp.array(params)


def _group_references(frame):
    group_draws = np.array([[-1.0, 1.0], [-0.5, 0.5]])
    eta = np.log(2.0) - 0.2 + 0.8 * group_draws[frame["group"].to_numpy()]
    ll = _nb_logpmf(frame["y"].to_numpy()[:, None], eta, 0.6)
    separate = -(logsumexp(ll, axis=1) - np.log(2)).sum()
    joint = -sum(logsumexp(ll[frame["group"].to_numpy() == group].sum(axis=0))
                 - np.log(2) for group in (0, 1))
    return separate, joint


def test_group_draws_shared_but_site_likelihoods_integrated_separately():
    frame, data, spec, params = _group_case()
    eta = np.asarray(hpc.build_eta(params, data, spec))[:, 0, :]
    np.testing.assert_allclose(eta[0], eta[1])
    np.testing.assert_allclose(eta[2], eta[3])
    assert not np.allclose(eta[0], eta[2])
    separate, joint = _group_references(frame)
    assert float(hpc.mixed_model_loglik(params, data, spec)) == pytest.approx(separate)
    assert abs(separate - joint) > 0.1
    table = partial_pooling_table(
        pd.DataFrame({"group": [0, 1], "n": [2, 2], "level": [-0.5, 0.4],
                      "se": [0.3, 0.5]}), tau=0.8, population_level=-0.2)
    np.testing.assert_allclose(table["shrunk_level"],
                               table["weight"] * table["level"]
                               + (1 - table["weight"]) * -0.2)


@pytest.mark.xfail(strict=True, reason="H3 integrates by site, not jointly by group")
def test_group_likelihood_should_integrate_jointly():
    frame, data, spec, params = _group_case()
    _, joint = _group_references(frame)
    assert float(hpc.mixed_model_loglik(params, data, spec)) == pytest.approx(joint)


def test_conditional_and_marginal_mean_ratios():
    level, intercept_sd, treatment_sd = -0.4, 0.7, 0.5
    conditional_at_zero = np.exp(level)
    mean_conditional = conditional_at_zero * mixing_mgf(treatment_sd)
    # One common normal effect loads on baseline and treatment; the ratio of
    # integrated means therefore weights conditional CMFs by baseline risk.
    treated = quad(lambda z: np.exp(intercept_sd * z + level + treatment_sd * z)
                   * norm.pdf(z), -10, 10)[0]
    untreated = quad(lambda z: np.exp(intercept_sd * z) * norm.pdf(z), -10, 10)[0]
    marginal = treated / untreated
    assert marginal == pytest.approx(np.exp(
        level + intercept_sd * treatment_sd + treatment_sd**2 / 2), rel=1e-10)
    assert mean_conditional == pytest.approx(np.exp(level + treatment_sd**2 / 2))
    assert conditional_at_zero < mean_conditional < marginal
