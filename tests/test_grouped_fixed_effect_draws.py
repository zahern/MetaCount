"""A grouped, fixed-effect fit has nothing to draw and must not try.

A specification with no random terms has no draws, so the draw helper returns
``None``.  With a pooling group set (``group_col``), both draw sites used to
shape and expand that ``None`` and crash before anything was estimated::

    TypeError: 'NoneType' object is not subscriptable

The two calls below are the two sites -- ``evaluate_model``, which is how the
specification search scores a candidate, and ``fit_final_model``, which refits
the reported model.  Without the guard they raise; they do not fit poorly, they
raise.  That is what makes this a regression test rather than a smoke test.
"""

import numpy as np
import pandas as pd

import metacountregressor.GA_CMF_AADT_JAX as G


def _grouped_data(seed=7, n=120, n_groups=12):
    """Poisson counts on a pooling group, with no random term anywhere."""
    rng = np.random.default_rng(seed)
    group = np.arange(n) % n_groups
    aadt = rng.lognormal(9.0, 0.6, n)
    length = rng.uniform(0.05, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.integers(0, 2, n).astype(float)
    eta = 0.5 + 0.20 * x1 + (0.56 + 0.12 * x2) * (np.log(aadt) - 9.0)
    mu = length * np.exp(eta)
    return pd.DataFrame({
        "FREQ": rng.poisson(mu), "AADT": aadt, "LENGTH": length,
        "X1": x1, "X2": x2, "group": group,
    })


def test_group_draws_are_empty_without_random_terms():
    """The precondition the guard exists for: nothing to draw, and None."""
    assert G.get_group_draws(12, 20, 0) is None
    assert G.shape_draws(None, ["normal", "normal"], 0.0) is None


def test_search_scores_a_grouped_fixed_spec():
    """The specification search's scoring path runs with group_col set."""
    data = _grouped_data()
    gidx, n_groups = G.group_rows(data, "group")
    assert gidx is not None and n_groups == 12

    fit, info = G.evaluate_model(
        np.array([True, True]), data, ["X1"], ["X2"],
        model="poisson",
        rand_baseline_all=[False], rand_local_all=[False],
        R=12, integration="halton", n_hops=2,
        dists_all=["normal", "normal"], rho=0.0,
        offset_mode="log_length", group_col="group",
    )
    assert np.isfinite(fit)
    assert "alpha[X1]" in info["coefficients"]
    assert "beta[X2]" in info["coefficients"]


def test_final_refit_of_a_grouped_fixed_spec():
    """The reported refit runs with group_col set and no random terms."""
    data = _grouped_data()
    res, _y, _A, _B, _L, draws, _x, _off = G.fit_final_model(
        data, ["X1"], ["X2"], [False], [False],
        model="poisson", R=12, integration="halton",
        dists=[], rho=0.0, offset_mode="log_length",
        group_col="group",
    )
    assert draws is None
    assert np.all(np.isfinite(np.asarray(res.params, dtype=float)))
