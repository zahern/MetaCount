"""The CMF search must be able to return a plain (constant) CMF, an AADT-scaled
CMF, or either — and must fit point facilities that have no LENGTH column.

Before `cmf_form` and `offset_mode="point"` existed, a caller who wanted the
non-hierarchical answer had to reach for max_lower/min_lower by hand, and a
caller with intersection data had no offset mode that accepted it.
"""
import numpy as np
import pandas as pd
import pytest

from metacountregressor.cmf_agds_search import CMFAGDSObjective, run_agds_search


def _data(n=240, seed=0, drop=None):
    rng = np.random.default_rng(seed)
    aadt = rng.uniform(2_000, 40_000, n)
    x = rng.normal(size=n)
    mu = np.exp(-9.0 + 0.25 * np.log(aadt) + 0.40 * x)
    df = pd.DataFrame({"FREQ": rng.poisson(mu), "AADT": aadt,
                       "X": x, "W": rng.normal(size=n)})
    return df.drop(columns=drop) if drop else df


def _search(df, **kwargs):
    return run_agds_search(df, ["X", "W"], seeds=[0], pop_size=4,
                           generations=3, R=15, offset_mode="point", **kwargs)


def test_point_exposure_needs_no_length_column():
    """Intersection data: AADT carries the exposure, there is no LENGTH."""
    df = _data()
    assert "LENGTH" not in df.columns
    out = _search(df, cmf_form="auto")
    assert out and "spec" in out[0]
    assert np.isfinite(out[0]["fitness"])


def test_point_exposure_rejects_a_length_column_as_covariate():
    from metacountregressor.cmf_agds_search import FREE_LENGTH_VAR
    df = _data()
    df[FREE_LENGTH_VAR] = np.log(df["AADT"] / 1000.0)
    with pytest.raises(ValueError, match="AADT as the exposure"):
        CMFAGDSObjective(df, ["X", FREE_LENGTH_VAR], R=10,
                         offset_mode="point")


def test_point_exposure_needs_an_aadt_column():
    with pytest.raises(ValueError, match="needs an AADT column"):
        CMFAGDSObjective(_data(drop="AADT"), ["X"], R=10, offset_mode="point")


def test_cmf_form_constant_forbids_lower_tier():
    """Constant CMF: every selected covariate is a level shift."""
    out = _search(_data(), cmf_form="constant")
    assert out[0]["spec"]["lower"] == [], out[0]["spec"]


def test_cmf_form_varying_requires_a_lower_term():
    """Varying CMF: at least one covariate modifies the AADT elasticity."""
    out = _search(_data(), cmf_form="varying")
    assert len(out[0]["spec"]["lower"]) >= 1, out[0]["spec"]


def test_cmf_form_auto_is_the_default():
    df = _data()
    default = CMFAGDSObjective(df, ["X", "W"], R=10, offset_mode="point")
    assert default.cmf_form == "auto"


def test_cmf_form_rejects_unknown_value():
    with pytest.raises(ValueError, match="cmf_form must be"):
        CMFAGDSObjective(_data(), ["X"], R=10, cmf_form="hierarchical")


def _layout(K, inc, upper, lower=None, model=1, rho=0):
    lower = [0] * K if lower is None else lower
    return list(inc) + list(upper) + list(lower) + [model, rho]


def test_a_covariate_can_sit_in_both_tiers():
    """A CMF with a level and an AADT gradient: exp(a*x + c*x*logAADT)."""
    obj = CMFAGDSObjective(_data(), ["X", "W"], R=10, offset_mode="point")
    spec = obj.spec(_layout(2, [1, 1], [1, 1], [1, 0]))
    assert spec["upper"] == ["X", "W"], spec
    assert spec["lower"] == ["X"], spec


def test_allow_both_false_keeps_a_term_in_one_tier():
    obj = CMFAGDSObjective(_data(), ["X"], R=10, offset_mode="point",
                           allow_both=False)
    spec = obj.spec(_layout(1, [1], [1], [1]))
    assert spec["upper"] == ["X"], spec
    assert spec["lower"] == [], spec


def test_constant_form_keeps_the_lower_tier_empty():
    obj = CMFAGDSObjective(_data(), ["X"], R=10, offset_mode="point",
                           cmf_form="constant")
    assert obj.allow_both is False
    spec = obj.spec(_layout(1, [1], [1], [1]))
    assert spec["upper"] == ["X"], spec
    assert spec["lower"] == [], spec


def test_both_tier_spec_refits():
    from metacountregressor.cmf_agds_search import refit_and_report
    df = _data()
    spec = {"upper": ["X"], "lower": ["X"], "rand_upper": [False],
            "rand_lower": [False], "dist_upper": ["normal"],
            "dist_lower": ["normal"], "model": "nb", "rho": 0.0}
    rep = refit_and_report(df, spec, R=30, offset_mode="point")
    tiers = list(rep.catalogue["tier"]) if hasattr(rep, "catalogue") else []
    assert tiers.count("upper") >= 1 and tiers.count("lower") >= 1, tiers
