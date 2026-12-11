"""Prediction-level tests for the classic JAX engine.

These tests pin the parts of prediction that are easy to get wrong when a
model moves above fixed effects:

* one-sided random parameters must be averaged in outcome space;
* correlated random parameters must keep the same marginal distribution as
  independent ones when the correlation is zero;
* triangular is not uniform;
* zero inflation multiplies the conditional mean by (1 - pi);
* latent classes are a weighted mixture, not the reference class;
* lognormal durations include exp(sigma^2 / 2);
* Tobit predictions average the censored conditional mean over draws;
* predictive quantiles include observation noise.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

import metacountregressor.main_hpc as hpc
from metacountregressor.random_parameter_structure import (
    rp_draws_correlated,
    rp_draws_independent,
)


def _frame(n=80, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(2.0, n),
            "X": rng.normal(size=n),
            "Z": rng.normal(size=n),
        }
    )


def _data_and_spec(manual_spec, frame=None, R=1):
    frame = _frame() if frame is None else frame
    return hpc.build_model_from_manual_spec(
        df=frame,
        manual_spec=manual_spec,
        id_col="ID",
        y_col="Y",
        standardize=False,
        R=R,
    )


def test_triangular_is_not_uniform():
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((120_000, 1, 1))
    mean = np.zeros(1)
    logsd = np.log(np.array([0.5]))

    tri = rp_draws_independent(mean, logsd, draws, ["triangular"])[:, 0, 0]
    uni = rp_draws_independent(mean, logsd, draws, ["uniform"])[:, 0, 0]

    assert not np.allclose(tri, uni)
    # Symmetric triangular on [-s, s] has variance s^2 / 6; uniform s^2 / 3.
    assert tri.std() == pytest.approx(0.5 / np.sqrt(6.0), rel=0.02)
    assert uni.std() == pytest.approx(0.5 / np.sqrt(3.0), rel=0.02)
    assert tri.min() == pytest.approx(-0.5, abs=0.01)
    assert tri.max() == pytest.approx(0.5, abs=0.01)


def test_correlated_transform_matches_independent_marginal():
    rng = np.random.default_rng(1)
    draws = rng.standard_normal((20_000, 2, 1))
    mean = np.zeros(2)
    scales = np.array([0.4, 0.7])
    # Diagonal Cholesky: zero correlation.  Each marginal must match the
    # independent path exactly (same draws, same transform).
    chol = np.diag(np.log(scales))

    for distribution in ("normal", "lognormal", "neglognormal", "triangular", "uniform"):
        correlated = rp_draws_correlated(mean, chol, draws, [distribution] * 2)
        for k in range(2):
            independent = rp_draws_independent(
                np.array([mean[k]]),
                np.array([np.log(scales[k])]),
                draws[:, k : k + 1, :],
                [distribution],
            )[:, 0, 0]
            assert np.allclose(correlated[:, k, 0], independent), distribution


def test_lognormal_random_parameter_is_jensen_corrected():
    frame = _frame(n=200, seed=2)
    # Negative covariate keeps exp(x * beta) bounded for a lognormal beta;
    # the mean exists and can be compared with a high-draw reference.
    frame["X"] = -0.5
    data, spec = _data_and_spec(
        {"rdm_terms": ["X:lognormal"], "model": "poisson"},
        frame=frame,
        R=2000,
    )
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["ind_mean"][0]] = -2.0
    params[index["ind_sd"][0]] = np.log(0.8)

    pred = hpc.predict_model(params, data, spec)
    # Independent high-draw reference.
    big = hpc._prediction_resample_draws(data, spec, 200_000, seed=999)
    eta = np.asarray(hpc.build_eta(params, big, spec))
    reference = np.exp(eta).mean()

    assert pred.mean() == pytest.approx(reference, rel=0.02)
    # The plug-in exp(E[beta] x) is not the same object for a one-sided
    # distribution; make sure the test would catch that regression.
    plug_in = np.exp(-2.0 * -0.5)
    assert abs(pred.mean() - plug_in) > 0.1 * plug_in


def test_zero_inflation_multiplies_the_mean():
    data, spec = _data_and_spec(
        {"fixed_terms": [], "zi_terms": ["Z"], "model": "poisson"},
        R=1,
    )
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])  # pi = sigmoid(0) = 0.5

    pred = hpc.predict_model(params, data, spec)
    assert np.allclose(pred, 0.5)


def test_latent_classes_are_a_weighted_mixture():
    frame = _frame(n=50, seed=3)
    data, spec = _data_and_spec({"fixed_terms": []}, frame=frame, R=1)
    spec = replace(spec, latent_classes=2)

    layout = hpc.build_param_index(spec)
    K_base = layout["K_base"]
    params = np.array([0.0, np.log(4.0), 0.0])

    pred = hpc.predict_model(params, data, spec)
    assert np.allclose(pred, 0.5 * 1.0 + 0.5 * 4.0)

    components = hpc.predict_model(params, data, spec, level="components")
    assert np.allclose(components["class_weight"], 0.5)
    assert np.allclose(components["class_mean"][:, 0, 0], [1.0, 4.0])

    # Posterior weights are accepted as an override.
    posterior = np.tile(np.array([[0.1, 0.9]]), (len(frame), 1))
    pred_post = hpc.predict_model(
        params, data, spec, class_probabilities=posterior
    )
    assert np.allclose(pred_post, 0.1 * 1.0 + 0.9 * 4.0)


def test_lognormal_duration_mean_includes_sigma_squared():
    frame = _frame(n=30, seed=4)
    frame["Y"] = np.exp(np.random.default_rng(4).normal(size=len(frame))) + 0.1
    data, spec = _data_and_spec(
        {"fixed_terms": [], "model": "lognormal"}, frame=frame, R=1
    )
    index = hpc.build_base_index(spec)
    sigma_raw = np.log(np.exp(1.0) - 1.0)
    params = np.array([0.0, sigma_raw])

    pred = hpc.predict_model(params, data, spec)
    assert np.allclose(pred, np.exp(0.5))


def test_tobit_averages_the_censored_conditional_mean():
    frame = _frame(n=200, seed=5)
    frame["Y"] = np.abs(np.random.default_rng(5).normal(2.0, 1.0, len(frame))) + 0.01
    data, spec = _data_and_spec(
        {"rdm_terms": ["X:normal"], "model": "tobit"},
        frame=frame,
        R=5000,
    )
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["ind_sd"][0]] = 1.0
    params[index["sigma"]] = np.log(np.exp(1.0) - 1.0)

    pred = hpc.predict_model(params, data, spec)
    eta = np.asarray(hpc.build_eta(params, data, spec))
    sigma = 1.0
    z = eta / sigma
    expected = (ndtr(z) * eta + sigma * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)).mean(axis=-1)
    assert np.allclose(pred, expected)

    # The old code averaged eta first; that is a materially different number.
    eta_mean = eta.mean(axis=-1)
    z_mean = eta_mean / sigma
    plug_in = ndtr(z_mean) * eta_mean + sigma * np.exp(-0.5 * z_mean ** 2) / np.sqrt(2.0 * np.pi)
    assert np.mean(np.abs(plug_in - pred)) > 0.05


def test_predictive_quantiles_include_observation_noise():
    frame = _frame(n=40, seed=6)
    data, spec = _data_and_spec({"fixed_terms": []}, frame=frame, R=1)
    index = hpc.build_base_index(spec)
    params = np.array([np.log(2.0)])

    result = hpc.predict_model(
        params, data, spec, quantiles=[0.1, 0.5, 0.9], n_draws=5000
    )
    q = result["quantiles"][0, 0]
    assert q.shape == (3,)
    # Poisson(2) quantiles are approximately (0, 2, 4); allow the usual
    # sampling error of a finite predictive sample.
    assert np.allclose(q, [0.0, 2.0, 4.0], atol=1.0)
    assert result["mean"][0, 0] == pytest.approx(2.0)


def test_one_sided_mean_warns_and_median_is_finite():
    frame = _frame(n=60, seed=8)
    frame["X"] = 0.1  # positive covariate on a lognormal coefficient
    data, spec = _data_and_spec(
        {"rdm_terms": ["X:lognormal"], "model": "poisson"},
        frame=frame,
        R=10,
    )
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["ind_mean"][0]] = -1.0
    params[index["ind_sd"][0]] = np.log(1.5)

    with pytest.warns(RuntimeWarning, match="does not exist"):
        mean_pred = hpc.predict_model(params, data, spec)
    median_pred = hpc.predict_model(params, data, spec, level="median")

    assert np.all(np.isfinite(mean_pred))
    assert np.all(np.isfinite(median_pred))
    # The mean is Monte-Carlo-unstable; the median is a finite target.
    assert median_pred.shape == mean_pred.shape
    assert median_pred.mean() < mean_pred.mean()


def test_heterogeneity_in_means_shifts_each_draw():
    frame = _frame(n=200, seed=7)
    data, spec = _data_and_spec(
        {"rdm_terms": ["X:normal"], "hetro_in_means": ["Z"], "model": "poisson"},
        frame=frame,
        R=5000,
    )
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["ind_sd"][0]] = np.log(0.05)
    params[index["hetro"][0]] = 1.0

    pred = hpc.predict_model(params, data, spec, n_draws=5000, seed=11)
    eta = np.asarray(hpc.build_eta(params, data, spec))
    reference = np.exp(eta).mean(axis=-1)
    assert np.allclose(pred, reference, rtol=1e-5, atol=1e-5)
