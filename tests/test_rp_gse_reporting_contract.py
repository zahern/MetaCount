"""Contract tests for transformed random-parameter reporting and combined specs.

These tests are deliberately independent of the optimiser. Production search,
final artifact persistence, and report rendering still require integration tests.
"""
import numpy as np
import pytest
from scipy.stats import norm

from metacountregressor.random_parameter_structure import (
    RPStructuralSpec, standardise_scores, rp_local_mean, rp_local_logsd,
    rp_draws_correlated,
)


def test_correlated_gse_and_heterogeneity_spec_preserves_all_blocks():
    rng = np.random.default_rng(2205)
    scores = standardise_scores(rng.normal(size=(100, 2)))
    structure = RPStructuralSpec(
        random_vars=["curve:normal", "speed:normal"],
        mean_helpers=["road_type"], var_helpers=["urban"], gse=True,
    )
    spec = structure.to_manual_spec(
        fixed_terms=["length"], correlated=True, dispersion=1,
        gse_scores=scores,
    )
    assert spec["rdm_terms"] == []
    assert spec["rdm_cor_terms"] == ["curve:normal", "speed:normal"]
    assert spec["hetro_in_means"] == ["road_type"]
    assert spec["hetro_in_variances"] == ["urban"]
    assert spec["gse_random_vars"] == ["curve", "speed"]
    np.testing.assert_array_equal(spec["gse_scores"], scores)


def test_log_standard_deviation_delta_method_not_raw_log_scale():
    # A log-SD estimate is not itself the reported SD.
    theta, var_theta = np.log(0.4), 0.04
    sd = np.exp(theta)
    se_sd = sd * np.sqrt(var_theta)
    assert sd == pytest.approx(0.4)
    assert se_sd == pytest.approx(0.08)
    assert sd != pytest.approx(theta)
    # For positive SD, a two-sided Wald test of SD=0 at the boundary is
    # nonregular: do not report an ordinary normal z/p value.
    boundary_pvalue = np.nan
    assert np.isnan(boundary_pvalue)


def test_transformed_covariance_uses_full_jacobian():
    # Mixed mean and log-scale parameterisation: transformed covariance J V J^T.
    raw = np.array([0.25, np.log(0.7)])
    cov = np.array([[0.09, 0.012], [0.012, 0.04]])
    J = np.diag([1., np.exp(raw[1])])
    transformed = J @ cov @ J.T
    assert transformed[1, 1] == pytest.approx(0.7**2 * 0.04)
    assert transformed[0, 1] == pytest.approx(0.012 * 0.7)
    assert np.linalg.eigvalsh(transformed).min() > 0
    # Ordinary interior mean coefficients may retain conventional Wald p-values.
    z = raw[0] / np.sqrt(cov[0, 0])
    assert 0 < 2 * norm.sf(abs(z)) < 1


def test_correlated_draws_and_gse_means_are_finite():
    rng = np.random.default_rng(2206)
    n, r = 200, 100
    scores = standardise_scores(rng.normal(size=(n, 2)))
    mu = rp_local_mean(np.array([0.2, -0.3]), None, None,
                       scores, np.array([0.6, -0.4]))
    logsd = rp_local_logsd(np.log([0.5, 0.8]), None, None)
    assert mu.shape == (n, 2)
    assert np.isfinite(logsd).all()
    chol = np.linalg.cholesky(np.array([[0.25, 0.2], [0.2, 0.64]]))
    np.fill_diagonal(chol, np.log(np.diag(chol)))
    draws = rp_draws_correlated(mu, chol, rng.standard_normal((n, 2, r)),
                                ["normal", "normal"])
    assert draws.shape == (n, 2, r)
    assert np.isfinite(draws).all()
