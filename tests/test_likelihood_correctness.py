"""A01 / P0.1: production NB2 log-likelihood matches an independent formula.

Uses the production ExperimentBuilder NB fit on clearly synthetic data and
compares the production summary log-likelihood and row log-PMF values with
SciPy's negative-binomial PMF.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from metacountregressor import ExperimentBuilder
from metacountregressor.main_hpc import (
    mixed_model_loglik,
    nb2_logpmf_from_mean,
)


def test_a01_nb2_loglik_matches_independent_scipy():
    rng = np.random.default_rng(5)
    n = 60
    x = rng.normal(size=n)
    mu_true = np.exp(0.3 + 0.4 * x)
    y = rng.poisson(mu_true)
    frame = pd.DataFrame({"ID": np.arange(n), "Y": y, "x": x})
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")

    spec = builder.make_manual_spec(fixed_terms=["x"], dispersion=1)
    fit = builder.fit_manual_model(
        manual_spec=spec, model="nb", R=2, print_report=False
    )

    data = fit["data"]
    params = np.asarray(fit["result"].params, dtype=float)
    index = fit["param_index"]
    fixed_start, fixed_end = index["fixed"]
    dispersion_index = index["dispersion"]
    assert fixed_end - fixed_start == 2

    xf = np.asarray(data["Xf"], dtype=float)
    assert xf.shape[-1] == fixed_end - fixed_start
    eta = (
        xf[:, 0, :] @ params[fixed_start:fixed_end]
        + np.asarray(data["offset"], dtype=float).reshape(-1)
    )
    observed = np.asarray(data["y"], dtype=float).reshape(-1)
    mu = np.exp(eta)
    log_alpha = float(params[dispersion_index])
    alpha = float(np.exp(log_alpha))
    r = 1.0 / alpha
    expected_rows = scipy_stats.nbinom.logpmf(
        observed, r, r / (r + mu)
    )

    # Production row log-PMF and likelihood agree with the independent PMF.
    production_rows = np.asarray(
        nb2_logpmf_from_mean(observed, mu, log_alpha), dtype=float
    )
    np.testing.assert_allclose(production_rows, expected_rows, rtol=0, atol=1e-8)
    production_loglik = -float(mixed_model_loglik(params, data, fit["spec"]))
    summary = fit["summary"]
    assert summary["loglik"] == pytest.approx(float(expected_rows.sum()), abs=1e-8)
    assert summary["loglik"] == pytest.approx(production_loglik, abs=1e-8)

    k = int(summary["num_parm"])
    n_obs = int(summary["n_obs"])
    assert k == len(params)
    assert n_obs == n
    assert summary["aic"] == pytest.approx(-2.0 * summary["loglik"] + 2.0 * k)
    assert summary["bic"] == pytest.approx(
        -2.0 * summary["loglik"] + k * np.log(n_obs)
    )
