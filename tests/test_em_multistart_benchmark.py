"""EMA12: matched baseline versus multi-start diagnostic benchmark."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from metacountregressor import main_hpc_lc_patch as lc


@pytest.mark.slow
def test_ema12_matched_baseline_vs_multistart_diagnostics():
    rng = np.random.default_rng(61)
    n = 32
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x1": rng.normal(size=n),
            "z1": rng.normal(size=n),
        }
    )
    latent = rng.integers(0, 2, size=n)
    eta = np.where(
        latent == 0,
        -0.25 + 0.4 * df["x1"].to_numpy(),
        0.4 - 0.25 * df["x1"].to_numpy(),
    )
    mu = np.exp(eta)
    df["y"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    data, spec = lc.build_model_from_manual_spec(
        df,
        {
            "fixed_terms": ["x1"],
            "membership_terms": ["z1"],
            "dispersion": 1,
            "latent_classes": 2,
        },
        id_col="id",
        y_col="y",
        R=1,
    )
    k = int(lc.build_param_index(spec)["total_params"])
    init = np.zeros(k, dtype=float)

    started = time.perf_counter()
    baseline_params, baseline_trace = lc.fit_em(
        init.copy(),
        data,
        spec,
        max_iter=1,
        tol=1e-4,
        verbose=False,
        return_trace=True,
    )
    baseline_wall = time.perf_counter() - started
    baseline_ll = -float(
        lc.mixed_model_loglik(lc.jnp.array(baseline_params), data, spec)
    )
    assert np.isfinite(baseline_ll)
    assert baseline_wall > 0.0

    starts = [
        (61, init.copy(), "baseline"),
        *lc.generate_em_starts(
            init,
            seeds=(62,),
            strategy="restart",
            scale=0.05,
        ),
    ]
    result = lc.fit_em_multistart(
        data,
        spec,
        starts,
        max_iter=1,
        tol=1e-4,
        min_effective_share=0.05,
    )
    diag = result["diagnostics"]
    assert len(diag["attempts"]) == 2
    assert diag["selected_training_loglik"] >= baseline_ll - 1e-6
    assert diag["best_training_loglik"] == pytest.approx(
        diag["selected_training_loglik"]
    )
    assert 0.0 <= diag["convergence_rate"] <= 1.0
    assert 0.0 <= diag["max_iter_rate"] <= 1.0
    assert 0.0 <= diag["failure_rate"] <= 1.0
    assert 0.0 <= diag["class_collapse_rate"] <= 1.0
    assert diag["runtime_seconds"] > 0.0
    assert diag["failure_rate"] == 0.0
    assert all(
        np.isfinite(a["training_loglik"]) for a in diag["attempts"]
    )
