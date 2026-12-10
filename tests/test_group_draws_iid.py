"""A pooling factor's draws are i.i.d. across groups, at both draw sites.

A grouping column used to leave the draw helper at ``get_cached_draws(n_groups,
...)``: one stratified Halton block, so inside a replication the group values
are nearly evenly spaced, every group gets close to the same draw, and a
between-group sd cannot be represented at any sigma.  ``get_group_draws`` draws
each group i.i.d. standard normal instead, and both the specification search and
``fit_final_model`` use it when a grouping column is set.

The call-site tests spy on ``get_group_draws``: the fit has to arrive at a
finite estimate through that helper, with the group count, not the row count.
"""

import numpy as np
import pandas as pd

import metacountregressor.GA_CMF_AADT_JAX as G


def _grouped_data(seed=7, n=120, n_groups=12):
    """Poisson counts on a pooling group, with one random local coefficient."""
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


def _spy(monkeypatch, calls):
    """Record each group-draw call and still draw for real."""
    real = G.get_group_draws

    def spy(n_groups, R, n_rand, seed=42, dtype=None, max_cache=3):
        calls.append((n_groups, R, n_rand))
        return real(n_groups, R, n_rand, seed=seed, dtype=dtype,
                    max_cache=max_cache)

    monkeypatch.setattr(G, "get_group_draws", spy)


def test_group_draws_are_iid_across_groups():
    """Group values vary within a replication with an sd of about one."""
    G.clear_draw_cache()
    R, n_groups = 64, 40

    draws = np.asarray(G.get_group_draws(n_groups, R, 1))
    assert draws.shape == (R, n_groups, 1)

    # The spread across groups in one replication is what sigma describes.  A
    # stratified block gives close to one value per group, so this is far below
    # one; i.i.d. draws give a sample sd of about one.
    sd = draws[:, :, 0].std(axis=1, ddof=1)
    assert 0.85 < sd.mean() < 1.15
    # No two groups share a draw inside a replication.
    for r in range(R):
        assert len(np.unique(draws[r, :, 0])) == n_groups

    # Same seed, same draws; another seed, other draws.
    again = np.asarray(G.get_group_draws(n_groups, R, 1))
    assert np.array_equal(draws, again)
    other = np.asarray(G.get_group_draws(n_groups, R, 1, seed=43))
    assert not np.allclose(draws, other)


def test_group_draws_follow_the_shape_rules():
    """No random term means no draw, and the cache is cleared with the rest."""
    G.clear_draw_cache()
    assert G.get_group_draws(10, 8, 0) is None

    G.get_group_draws(10, 8, 2)
    assert G._GROUP_DRAW_CACHE
    G.clear_draw_cache()
    assert not G._GROUP_DRAW_CACHE


def test_search_draws_a_grouping_factor_iid(monkeypatch):
    """The specification search draws per group, not per row."""
    data = _grouped_data()
    calls = []
    _spy(monkeypatch, calls)

    fit, info = G.evaluate_model(
        np.array([True, True]), data, ["X1"], ["X2"],
        model="poisson",
        rand_baseline_all=[False], rand_local_all=[True],
        R=8, integration="halton", n_hops=2,
        dists_all=["normal", "normal"], rho=0.0,
        offset_mode="log_length", group_col="group",
    )
    assert calls == [(12, 8, 1)]
    assert np.isfinite(fit)
    assert "alpha[X1]" in info["coefficients"]


def test_final_refit_draws_a_grouping_factor_iid(monkeypatch):
    """The reported refit shares one draw inside a group, not across all rows."""
    data = _grouped_data()
    calls = []
    _spy(monkeypatch, calls)

    _res, _y, _A, _B, _L, draws, _x, _off = G.fit_final_model(
        data, ["X1"], ["X2"], [False], [True],
        model="poisson", R=8, integration="halton",
        dists=["normal"], rho=0.0, offset_mode="log_length",
        group_col="group",
    )
    assert calls == [(12, 8, 1)]

    d = np.asarray(draws)
    assert d.shape == (8, len(data), 1)
    gidx, _ = G.group_rows(data, "group")
    for g in (0, 1):
        block = d[:, gidx == g, 0]
        assert np.allclose(block, block[:, :1])
    # Two groups do not get the same draw.
    assert not np.allclose(d[:, 0, 0], d[:, 1, 0])
