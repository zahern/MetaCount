"""Severity-specific CMF forms inside one joint count model."""
import numpy as np
import pandas as pd
import pytest

from metacountregressor.cmf_multivariate import (CMF_FORMS, cmf_design,
                                                 cmf_table, fit_multivariate_cmf,
                                                 search_multivariate_cmf)

OUTCOMES = {"total": "total", "fi": "fi", "ksi": "ksi"}


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    aadt = rng.uniform(2_000, 40_000, n)
    x = rng.normal(size=n)
    ln_a = np.log(aadt)
    u = rng.normal(size=n)                       # shared site effect -> correlation
    # Intercepts are set so each severity has counts at these sample sizes:
    # with b = -9 the expected count is ~0.002, so a 200-row draw is all
    # zeros and the copula likelihood is not identified.
    m = {k: np.exp(b + 0.30 * ln_a + c * x + 0.45 * u)
         for k, b, c in (("total", -2.5, 0.40), ("fi", -3.4, 0.30),
                         ("ksi", -4.4, 0.20))}
    return pd.DataFrame({"AADT": aadt, "X": x,
                         **{k: rng.poisson(v) for k, v in m.items()}})


def test_design_is_the_cmf_written_as_a_linear_predictor():
    df = _data(50)
    X, names = cmf_design(df, {"upper": ["X"], "lower": []})
    assert names == ["intercept", "ln_aadt", "X"]
    assert X.shape == (50, 3)
    X2, names2 = cmf_design(df, {"upper": ["X"], "lower": ["X"]})
    assert names2[-1] == "X:ln_aadt"
    assert np.allclose(X2[:, -1], df["X"] * np.log(df["AADT"]))


def test_design_rejects_a_bad_aadt():
    df = _data(20)
    df.loc[0, "AADT"] = np.nan
    with pytest.raises(ValueError, match="AADT"):
        cmf_design(df, {"upper": [], "lower": []})


def test_missing_count_column_is_named():
    with pytest.raises(ValueError, match="count columns"):
        fit_multivariate_cmf(_data(30), {"total": "total", "ksi": "nope"},
                             {"total": {"upper": [], "lower": []},
                              "ksi": {"upper": [], "lower": []}})


def test_outcomes_and_specs_must_match():
    with pytest.raises(ValueError, match="same severities"):
        fit_multivariate_cmf(_data(30), OUTCOMES,
                             {"total": {"upper": [], "lower": []}})


def test_joint_fit_returns_one_model_for_all_severities():
    df = _data()
    specs = {"total": {"upper": ["X"], "lower": ["X"]},
             "fi": {"upper": ["X"], "lower": []},
             "ksi": {"upper": ["X"], "lower": []}}
    res = fit_multivariate_cmf(df, OUTCOMES, specs)
    assert res.names == ["total", "fi", "ksi"]
    assert np.isfinite(res.bic)          # count log-likelihoods make BIC negative here
    assert res.correlation.shape == (3, 3)
    assert np.allclose(np.diag(res.correlation), 1.0, atol=1e-6)
    assert set(res.tables) == set(OUTCOMES)


def test_form_is_kept_per_severity():
    """The KSI block stays constant even though total has a gradient."""
    res = fit_multivariate_cmf(_data(), OUTCOMES,
                               {"total": {"upper": ["X"], "lower": ["X"]},
                                "fi": {"upper": ["X"], "lower": []},
                                "ksi": {"upper": ["X"], "lower": []}})
    assert "X:ln_aadt" in res.design_names["total"]
    assert "X:ln_aadt" not in res.design_names["fi"]
    assert "X:ln_aadt" not in res.design_names["ksi"]


def test_cmf_table_evaluates_the_fitted_form():
    spec = {"upper": ["X"], "lower": ["X"]}
    fn = ["intercept", "ln_aadt", "X", "X:ln_aadt"]
    coef = [0.0, 0.0, np.log(2.0), 0.5]          # 2x at 1 AADT, growing
    rows = cmf_table(spec, fn, coef, (5_000, 50_000))
    row = rows[0]
    assert row["tier"] == "both"
    assert row["cmf@5000"] == pytest.approx(2.0 * 5_000 ** 0.5)
    assert row["cmf@50000"] > row["cmf@5000"]
    assert rows[0]["variable"] == "X"


def test_search_takes_a_form_per_severity():
    df = _data(n=200)
    res = search_multivariate_cmf(df, OUTCOMES, ["X"], seeds=[0], pop_size=4,
                                  generations=2, R=10, max_terms=2,
                                  cmf_forms={"total": "auto", "ksi": "constant"})
    assert set(res.specs) == set(OUTCOMES)
    assert res.specs["ksi"]["lower"] == []
    assert np.isfinite(res.bic)


def test_search_rejects_an_unknown_severity_in_forms():
    with pytest.raises(ValueError, match="not outcomes"):
        search_multivariate_cmf(_data(n=40), OUTCOMES, ["X"], seeds=[0],
                                pop_size=2, generations=1, R=5,
                                cmf_forms={"fatal": "constant"})


def test_search_rejects_an_unknown_form():
    with pytest.raises(ValueError, match="cmf_form for"):
        search_multivariate_cmf(_data(n=40), OUTCOMES, ["X"], seeds=[0],
                                pop_size=2, generations=1, R=5,
                                cmf_forms={"total": "hierarchical"})
    assert "hierarchical" not in CMF_FORMS
