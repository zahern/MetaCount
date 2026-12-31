"""Candidate search and estimator integration for spatial-temporal specs (issue #67).

Acceptance tests:
* different canonical specifications produce different candidate sets;
* capability validation rejects incompatible candidates before estimation;
* meaningfully different specifications produce different fitted models and
  predictions;
* significance-aware selection controls or excludes insignificant terms;
* segment-time predictions are reproducible and validated on held-out data.
Plus family adapter recovery (Poisson, NB2, NB1, Gaussian) and boundary
dispersion handling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import metacountregressor.spatial_temporal.search as search_mod
from metacountregressor.significance import RankingPolicy, evaluate
from metacountregressor.spatial_temporal import (
    CandidateSpace,
    EventSpec,
    EventWindow,
    FittedSpatialTemporalModel,
    HarmonicTerm,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    SpecificationError,
    StochasticDependenceSpec,
    TemporalSpec,
    UnsupportedCapabilityError,
    check_family_capabilities,
    fit_spatial_temporal,
    search_spatial_temporal,
)


def panel(seed=1, days=21, overdispersed=False, gaussian=False):
    rng = np.random.default_rng(seed)
    rows = []
    for u, lanes in (("a", 2.0), ("b", 3.0), ("c", 4.0), ("d", 2.0)):
        for ts in pd.date_range("2024-01-01", periods=days * 24, freq="h"):
            eta = 0.1 + 0.2 * lanes + 0.7 * (17 <= ts.hour <= 19)   # no weekend, no trend
            exposure = 1.0 + 0.5 * (u == "b")
            if gaussian:
                y = 5.0 + 0.8 * lanes + 2.0 * (17 <= ts.hour <= 19) + rng.normal(0, 1.0)
            else:
                mu = np.exp(eta) * exposure
                lam = rng.gamma(2.0, mu / 2.0) if overdispersed else mu
                y = float(rng.poisson(lam))
            rows.append({"unit_id": u, "timestamp": ts, "lanes": lanes,
                         "exposure": exposure, "shift": 0.0, "y": y})
    return pd.DataFrame(rows)


def temporal(**kw):
    base = dict(time_unit="hours", frequency="hourly", reference_origin="2024-01-01")
    base.update(kw)
    return TemporalSpec(**base)


def base_spec(**kw):
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)),
        temporal=temporal(trend="linear", cyclic=("hour_of_day", "weekend"),
                          reference_levels={"hour_of_day": 0, "weekend": 0}),
        exposure_col="exposure", **kw)


def split(df, cut="2024-01-18"):
    return df[df.timestamp < cut], df[df.timestamp >= cut]


# ---------------------------------------------------------------------------
# candidate generation
# ---------------------------------------------------------------------------
def test_different_canonical_specs_produce_different_candidate_sets():
    a = CandidateSpace(base_spec())
    b = CandidateSpace(SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)),
        temporal=temporal(harmonics=(HarmonicTerm(24.0, 2),)),
        exposure_col="exposure"))
    fa, fb = a.candidate_fingerprints(), b.candidate_fingerprints()
    assert len(fa) == a.size() == 16
    assert len(fb) == 6                      # lanes in/out x harmonic order 0..2
    assert fa != fb and fa - fb and fb - fa


def test_candidate_space_respects_hierarchy():
    s = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)),
        temporal=temporal(),
        event=EventSpec(windows=(EventWindow("during", 0.0, 2.0),), relative_time="linear"),
        interactions=(InteractionTerm("lanes", "during"),))
    space = CandidateSpace(s)
    for genome in space.enumerate():
        spec = space.decode(genome)
        if spec.interactions:                 # interaction only with both main effects
            assert "lanes" in spec.spatial.fixed_effects and spec.event is not None
        if spec.event is None:
            values = space.describe(genome)
            assert values["relative_time"] == "none"
    assert space.decode(space.full_genome).fingerprint() == s.fingerprint()


# ---------------------------------------------------------------------------
# capability validation before estimation
# ---------------------------------------------------------------------------
def test_capability_validation_rejects_before_estimation(monkeypatch):
    calls = []
    real = search_mod.fit_spatial_temporal

    def counting(spec, frame, y_col, family, **kw):
        calls.append(family)
        return real(spec, frame, y_col, family, **kw)

    monkeypatch.setattr(search_mod, "fit_spatial_temporal", counting)
    train, _ = split(panel())
    r = search_spatial_temporal(base_spec(), train, "y",
                                families=("poisson", "gaussian"), ranking_policy="bic")
    assert len(r.rejected) == 16 and set(r.rejected["family"]) == {"gaussian"}
    assert r.rejected["reason"].str.contains("offset:log_exposure").all()
    assert "gaussian" not in calls                    # never estimated
    with pytest.raises(UnsupportedCapabilityError):
        check_family_capabilities(base_spec(), "gaussian")


def test_declared_dependence_is_rejected_for_every_family():
    s = base_spec(dependence=StochasticDependenceSpec(temporal="ar1"))
    for fam in ("poisson", "nb2", "nb1", "gaussian"):
        with pytest.raises(UnsupportedCapabilityError, match="dependence:ar1"):
            check_family_capabilities(s, fam)
    train, _ = split(panel())
    r = search_spatial_temporal(s, train, "y", families=("poisson",), ranking_policy="bic")
    assert r.winner is None and r.n_fitted == 0 and len(r.rejected) == 16


# ---------------------------------------------------------------------------
# family adapters
# ---------------------------------------------------------------------------
def simple_spec(exposure=True):
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)),
        temporal=temporal(cyclic=("hour_of_day",), reference_levels={"hour_of_day": 0}),
        exposure_col="exposure" if exposure else None)


def test_poisson_and_nb2_recover_parameters_and_dispersion():
    pois = fit_spatial_temporal(simple_spec(), panel(seed=3), "y", "poisson")
    s = pois.summary()
    assert s.loc["spatial:lanes", "estimate"] == pytest.approx(0.2, abs=3 * s.loc["spatial:lanes", "std_err"])
    nb = fit_spatial_temporal(simple_spec(), panel(seed=3, overdispersed=True), "y", "nb2")
    assert nb.dispersion == pytest.approx(0.5, abs=0.12)       # gamma shape 2 -> alpha 0.5
    assert not nb.dispersion_at_boundary
    pois_od = fit_spatial_temporal(simple_spec(), panel(seed=3, overdispersed=True), "y", "poisson")
    assert nb.bic < pois_od.bic                                # NB preferred when overdispersed


def test_nb_on_equidispersed_counts_is_a_flagged_boundary_fit():
    df = panel(seed=4)
    pois = fit_spatial_temporal(simple_spec(), df, "y", "poisson")
    for fam in ("nb2", "nb1"):
        nb = fit_spatial_temporal(simple_spec(), df, "y", fam)
        assert nb.dispersion_at_boundary
        assert nb.loglik == pytest.approx(pois.loglik, abs=1e-3)
        assert nb.bic > pois.bic                               # one extra parameter


def test_gaussian_adapter_with_identity_offset():
    df = panel(seed=5, gaussian=True)
    s = SpatialTemporalSpec(spatial=SpatialSpec(fixed_effects=("lanes",)),
                            temporal=temporal(cyclic=("hour_of_day",),
                                              reference_levels={"hour_of_day": 0}),
                            offset_col="shift")
    m = fit_spatial_temporal(s, df, "y", "gaussian")
    assert m.coefficients["spatial:lanes"] == pytest.approx(0.8, abs=0.1)
    assert m.sigma == pytest.approx(1.0, abs=0.05)


def test_count_families_reject_invalid_responses():
    df = panel()
    df.loc[0, "y"] = -1
    with pytest.raises(SpecificationError, match="non-negative integer"):
        fit_spatial_temporal(simple_spec(), df, "y", "poisson")


# ---------------------------------------------------------------------------
# different specs -> different fits and predictions
# ---------------------------------------------------------------------------
def test_meaningfully_different_specs_give_different_fits_and_predictions():
    train, test = split(panel())
    with_hour = fit_spatial_temporal(simple_spec(), train, "y", "poisson")
    no_hour = fit_spatial_temporal(SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)), temporal=temporal(),
        exposure_col="exposure"), train, "y", "poisson")
    assert set(with_hour.coefficients.index) != set(no_hour.coefficients.index)
    p1, p2 = with_hour.predict(test)["mu"], no_hour.predict(test)["mu"]
    assert not np.allclose(p1, p2)
    assert with_hour.score(test)["loglik"] > no_hour.score(test)["loglik"]


# ---------------------------------------------------------------------------
# significance-aware selection
# ---------------------------------------------------------------------------
def test_significance_aware_selection_excludes_insignificant_terms():
    train, _ = split(panel())
    r = search_spatial_temporal(base_spec(), train, "y", families=("poisson",),
                                ranking_policy="significance_constrained")
    chosen = r.table.loc[r.table.selected, "genome"].iloc[0]
    assert chosen["cyclic:weekend"] is False and chosen["trend"] == "none"
    assert chosen["cyclic:hour_of_day"] is True and chosen["fixed:lanes"] is True
    # every term group of the winner is significant
    tests = r.winner.term_tests()
    assert (tests["p_value"] < 0.05).all()
    # a candidate carrying the (null) weekend term is not eligible under the
    # constrained policy, and pays a penalty under the penalized policy
    with_weekend = [cid for cid, m in r.models.items()
                    if any(g == "temporal:weekend" for g in m.groups)]
    assert with_weekend
    weekend_model = r.models[with_weekend[0]]
    cand = weekend_model.to_candidate(with_weekend[0])
    p_weekend = [t.p_value for t in cand.terms if t.name == "temporal:weekend"][0]
    assert p_weekend >= 0.05                       # the null term is insignificant
    assert not evaluate(cand, RankingPolicy(mode="significance_constrained")).eligible
    pen = evaluate(cand, RankingPolicy(mode="significance_penalized", penalty_per_term=7.0))
    assert pen.score >= cand.bic + 7.0


def test_backward_search_matches_exhaustive_on_a_small_space():
    train, _ = split(panel())
    ex = search_spatial_temporal(base_spec(), train, "y", families=("poisson",),
                                 ranking_policy="significance_penalized", strategy="exhaustive")
    bw = search_spatial_temporal(base_spec(), train, "y", families=("poisson",),
                                 ranking_policy="significance_penalized", strategy="backward")
    assert bw.winner_id == ex.winner_id
    assert bw.n_fitted < ex.n_fitted


# ---------------------------------------------------------------------------
# segment-time predictions: reproducible and validated on held-out data
# ---------------------------------------------------------------------------
def test_segment_time_predictions_are_reproducible_and_validated():
    train, test = split(panel())
    r = search_spatial_temporal(base_spec(), train, "y", families=("poisson", "nb2"),
                                validation_frame=test)
    p1 = r.predict(test)
    p2 = r.predict(test.sample(frac=1.0, random_state=3))
    assert list(p1.columns[:2]) == ["unit_id", "timestamp"]
    pd.testing.assert_frame_equal(p1.sort_index(), p2.sort_index())
    reloaded = FittedSpatialTemporalModel.from_json(r.winner.to_json())
    np.testing.assert_array_equal(reloaded.predict(test)["mu"].to_numpy(), p1["mu"].to_numpy())
    val = r.validation
    assert val["winner"]["n"] == len(test)
    assert val["winner"]["rmse"] < val["intercept_only"]["rmse"]
    assert val["winner"]["loglik"] > val["intercept_only"]["loglik"]
    # held-out predictions track the truth: peak-hour mean ratio near exp(0.7)
    peak = test.loc[p1.index, "timestamp"].dt.hour.between(17, 19).to_numpy()
    ratio = p1["mu"][peak].mean() / p1["mu"][~peak].mean()
    assert ratio == pytest.approx(np.exp(0.7), rel=0.2)


def test_issue_time_prediction_passes_through_the_leakage_guard():
    df = panel()
    issue = pd.Timestamp("2024-01-17 23:00")
    train, test = df[df.timestamp <= issue], df[df.timestamp > issue]
    m = fit_spatial_temporal(simple_spec(), train, "y", "poisson")
    prov = {"lanes": {"source_type": "static"},
            "exposure": {"source_type": "forecast", "available_at": "2024-01-10"}}
    pred = m.predict(test, forecast_issue_time=issue, provenance=prov)
    assert pred.attrs["issue_time"]["forecast_issue_time"].startswith("2024-01-17")
    from metacountregressor.spatial_temporal import TemporalLeakageError
    with pytest.raises(TemporalLeakageError):
        m.predict(test, forecast_issue_time=issue,
                  provenance={**prov, "exposure": {"source_type": "observed",
                                                   "available_at": "timestamp"}})
