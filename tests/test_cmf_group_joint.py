"""Joint NB2 group likelihood checks for the legacy H3 engine."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtri
from scipy.stats import nbinom, norm

from metacountregressor import main_hpc_lc_patch as engine
from metacountregressor import main_hpc as hpc


def _case():
    frame = pd.DataFrame({
        "site": [2, 0, 0, 1, 2, 3],
        "group": ["b", "a", "a", "a", "b", "b"],
        "y": [4, 0, 2, 3, 5, 1],
        "treatment": [1, 1, 1, 0, 1, 1],
        "offset": [0.2, 0.0, 0.3, -0.1, 0.1, 0.0],
    })
    n_draws = 4096
    z = ndtri((np.arange(n_draws) + 0.5) / n_draws)
    draws = np.stack([z, z[::-1]])[:, None, :]
    data, spec = engine.build_model_from_manual_spec(
        frame, {"group_id_col": "group", "grouped_terms": ["treatment:normal"],
                "model": "nb"},
        id_col="site", y_col="y", offset_col="offset",
        draws_g=draws, standardize=False, R=n_draws)
    spec = replace(spec, variance_reg=0.0)
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    params[index["fixed"][0]] = 0.4
    params[index["group_mean"][0]] = -0.3
    params[index["group_sd"][0]] = np.log(0.6)
    params[index["dispersion"]] = np.log(0.5)
    return frame, data, spec, jnp.asarray(params), index


def _reference(frame, params, index):
    intercept = params[index["fixed"][0]]
    level = params[index["group_mean"][0]]
    sd = np.exp(params[index["group_sd"][0]])
    alpha = np.exp(params[index["dispersion"]])
    total = 0.0
    for _, group in frame.groupby("group"):
        def integrand(z):
            eta = intercept + group["offset"].to_numpy() + (
                level + sd * z) * group["treatment"].to_numpy()
            ll = nbinom.logpmf(group["y"], 1 / alpha,
                               1 / (1 + alpha * np.exp(eta))).sum()
            return np.exp(ll) * norm.pdf(z)
        total -= np.log(quad(integrand, -10, 10, epsabs=1e-12)[0])
    return total


def test_joint_nb2_panel_likelihood_and_gradient_against_quadrature():
    frame, data, spec, params, index = _case()
    objective = lambda p: engine.mixed_model_loglik(p, data, spec)
    expected = _reference(frame, np.asarray(params), index)
    assert float(objective(params)) == pytest.approx(expected, abs=2e-5)
    step = 1e-5
    eye = np.eye(len(params))
    expected_grad = np.array([
        (_reference(frame, np.asarray(params) + step * direction, index)
         - _reference(frame, np.asarray(params) - step * direction, index))
        / (2 * step) for direction in eye
    ])
    np.testing.assert_allclose(jax.grad(objective)(params), expected_grad,
                               rtol=2e-4, atol=2e-4)


def test_group_sd_zero_limit_and_panel_group_validation():
    frame, data, spec, params, index = _case()
    params = params.at[index["group_sd"][0]].set(-12.0)
    value = float(engine.mixed_model_loglik(params, data, spec))
    expected = _reference(frame, np.asarray(params), index)
    assert value == pytest.approx(expected, abs=1e-8)
    frame.loc[frame["site"] == 0, "group"] = ["a", "b"]
    with pytest.raises(ValueError, match="constant within each panel"):
        engine.build_model_from_manual_spec(
            frame, {"group_id_col": "group", "grouped_terms": ["treatment:normal"]},
            id_col="site", y_col="y", standardize=False, R=4)

