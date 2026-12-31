"""EMA11: real-package two- and three-class NB2 multi-start integration."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from metacountregressor import main_hpc_lc_patch as lc


def _make_nb2_fixture(*, latent_classes, n=32, seed=51, membership=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x1": rng.normal(size=n),
            "z1": rng.normal(size=n),
        }
    )
    latent = rng.integers(0, latent_classes, size=n)
    shifts = np.linspace(-0.35, 0.55, latent_classes)
    eta = shifts[latent] + (0.35 - 0.15 * latent) * df["x1"].to_numpy()
    mu = np.exp(eta)
    df["y"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    manual_spec = {
        "fixed_terms": ["x1"],
        "dispersion": 1,
        "latent_classes": int(latent_classes),
    }
    if membership:
        manual_spec["membership_terms"] = ["z1"]
    data, spec = lc.build_model_from_manual_spec(
        df, manual_spec, id_col="id", y_col="y", R=1
    )
    return df, data, spec


def test_ema11_two_class_nb2_builder_em_posterior_and_multistart():
    df, data, spec = _make_nb2_fixture(
        latent_classes=2, seed=52, membership=True
    )
    assert spec.model == "nb"
    assert spec.latent_classes == 2
    assert spec.models == ("nb", "nb")
    k = int(lc.build_param_index(spec)["total_params"])
    init = np.zeros(k, dtype=float)

    params, trace = lc.fit_em(
        init.copy(),
        data,
        spec,
        max_iter=1,
        tol=1e-4,
        verbose=False,
        return_trace=True,
    )
    params = np.asarray(params, dtype=float)
    assert params.shape == (k,)
    assert np.isfinite(params).all()
    assert len(trace) == 1
    ll = -float(lc.mixed_model_loglik(lc.jnp.array(params), data, spec))
    assert np.isfinite(ll)

    posterior, log_pi, log_l = lc.compute_lc_posteriors(params, data, spec)
    assert posterior.shape == (len(df), 2)
    assert log_pi.shape == (len(df), 2)
    assert log_l.shape == (len(df), 2)
    assert np.isfinite(posterior).all()
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-12)
    assert (posterior >= 0.0).all() and (posterior <= 1.0).all()

    starts = lc.generate_em_starts(
        init,
        seeds=(61, 62),
        strategy="cluster_initialisation",
        scale=0.05,
    )
    result = lc.fit_em_multistart(
        data,
        spec,
        starts,
        max_iter=1,
        tol=1e-4,
        min_effective_share=0.05,
        return_diagnostics=True,
    )
    assert result["params"].shape == (k,)
    assert np.isfinite(result["params"]).all()
    assert len(result["attempts"]) == 2
    assert result["diagnostics"]["selected_start_id"] == result["selected_start_id"]
    assert result["diagnostics"]["model_spec"]["latent_classes"] == 2
    assert result["diagnostics"]["model_spec"]["model"] == "nb"
    assert all(
        a["posterior_valid"] is True
        and len(a["effective_class_sizes"]) == 2
        and sum(a["effective_class_sizes"]) == pytest.approx(
            len(df), rel=1e-8, abs=1e-8
        )
        for a in result["attempts"]
    )
    assert json.dumps(result["diagnostics"], allow_nan=False)


def test_ema11_three_class_nb2_builder_em_and_posterior():
    df, data, spec = _make_nb2_fixture(
        latent_classes=3, seed=53, membership=False
    )
    assert spec.model == "nb"
    assert spec.latent_classes == 3
    assert spec.models == ("nb", "nb", "nb")
    k = int(lc.build_param_index(spec)["total_params"])
    init = np.zeros(k, dtype=float)

    params, trace = lc.fit_em(
        init.copy(),
        data,
        spec,
        max_iter=1,
        tol=1e-4,
        verbose=False,
        return_trace=True,
    )
    params = np.asarray(params, dtype=float)
    assert params.shape == (k,)
    assert np.isfinite(params).all()
    assert len(trace) == 1
    ll = -float(lc.mixed_model_loglik(lc.jnp.array(params), data, spec))
    assert np.isfinite(ll)

    posterior, log_pi, log_l = lc.compute_lc_posteriors(params, data, spec)
    assert posterior.shape == (len(df), 3)
    assert log_pi.shape == (len(df), 3)
    assert log_l.shape == (len(df), 3)
    assert np.isfinite(posterior).all()
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-12)
    assert (posterior >= 0.0).all() and (posterior <= 1.0).all()
