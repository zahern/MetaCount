"""Regression test: ``ExperimentBuilder.run(algo='agds')`` dispatches.

The package advertised ``algo='agds'`` in its deprecation message for the
legacy ``sparse_ea_agds`` entry point, but ``run()``'s dispatch only knew
sa/hc/de/hs/ga and raised ``ValueError: Unknown algo 'agds'``.  This pins the
sparse-EA-AGDS path to a working objective adapter.
"""
import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder, ModelConstraints


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    aadt = rng.uniform(2000, 60000, n)
    x = rng.normal(size=n)
    mu = np.exp(-9.0 + 0.6 * np.log(aadt) + 0.3 * x)
    return pd.DataFrame({"ID": np.arange(n), "Y": rng.poisson(mu),
                         "AADT": aadt, "X": x, "OFFSET": 0.0})


def _evaluator(df):
    builder = ExperimentBuilder(df=df, id_col="ID", y_col="Y",
                               offset_col="OFFSET")
    # NB: set_roles is documented as a direct escape hatch and replaces the
    # allowed set, so force_include must come last or it is silently undone.
    c = ModelConstraints()
    c.set_roles("AADT", [0, 1])
    c.set_roles("X", [0, 1])
    c.force_include("AADT")
    ev = builder.build_evaluator(variables=["AADT", "X"], constraints=c,
                                 default_roles=[0, 1], max_latent_classes=1,
                                 R=30)
    return builder, ev


def test_agds_returns_feasible_spec():
    builder, ev = _evaluator(_toy())
    res = builder.run(ev, algo="agds", max_iter=2, seed=0, pop_size=4,
                      refit=False)
    assert np.isfinite(res["best_score"])
    assert res["best_score"] < 1e9
    assert "AADT" in res["model_spec"]["fixed_terms"]


def test_forced_variable_cannot_be_dropped_by_the_search():
    builder, ev = _evaluator(_toy(seed=3))
    res = builder.run(ev, algo="agds", max_iter=2, seed=1, pop_size=4,
                      refit=False)
    assert "AADT" in res["model_spec"]["fixed_terms"]


def test_unknown_algo_lists_agds():
    builder, ev = _evaluator(_toy(seed=5))
    try:
        builder.run(ev, algo="not-an-algo", max_iter=1, refit=False)
    except ValueError as exc:
        assert "agds" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for an unknown algorithm")
