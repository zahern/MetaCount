"""Prediction transforms never re-fit (issue #64).

ST-A06: a validation/deployment frame with a different distribution does not
change the training-fitted mapping, and prediction matrices are identical
before and after a reload. Also: imputation and scaling use training values,
unseen categories and unseen segments follow explicit policies, the rank
policy is a fit-time decision (single-row prediction works), row identity and
offsets are preserved, DST is handled, and schema mismatches fail loudly.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalSpec,
    UnseenCategoryError,
)


def frame(units=("a", "b", "c"), hours=8, lanes_shift=0.0, seed=0, start="2024-03-04",
          road_by_hour=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i, u in enumerate(units):
        for h in range(hours):
            rows.append({"unit_id": u,
                         "timestamp": pd.Timestamp(start) + pd.Timedelta(hours=h),
                         "lanes": 2.0 + i + (h % 2) + lanes_shift + rng.normal(0, 0.1),
                         "road": ("art", "loc", "col")[(i + h) % 3 if road_by_hour else i % 3],
                         "exposure": 0.5 + rng.random()})
    return pd.DataFrame(rows)


def spec(unit_fe=False, cyclic=()):
    fixed = ("lanes", "road") + (("unit_id",) if unit_fe else ())
    cats = ("road",) + (("unit_id",) if unit_fe else ())
    refs = {"road": "art", **({"unit_id": "a"} if unit_fe else {})}
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=fixed, categorical_terms=cats, reference_levels=refs),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-03-04", trend="linear", cyclic=cyclic,
                              reference_levels={c: 0 for c in cyclic}),
        exposure_col="exposure")


def state_of(comp):
    return copy.deepcopy((comp.vocabulary_, comp.impute_values_, comp.scaling_,
                          comp.columns_, comp.dropped_columns_, comp.schema_fingerprint_,
                          comp.effective_spec_fingerprint))


# ---------------------------------------------------------------------------
# ST-A06
# ---------------------------------------------------------------------------
def test_st_a06_validation_distribution_does_not_change_the_fitted_mapping():
    train = frame()
    comp = SpatialTemporalCompiler(spec(), impute="mean", scale_numeric=True).fit(train)
    fitted = state_of(comp)
    train_X = np.array(comp.transform(train).X)
    shifted = frame(lanes_shift=25.0, seed=9, start="2024-06-01")   # very different
    shifted.loc[shifted.index[:3], "lanes"] = np.nan
    comp.transform(shifted)
    assert state_of(comp) == fitted                                  # nothing re-learned
    np.testing.assert_array_equal(comp.transform(train).X, train_X)


def test_st_a06_prediction_matrices_match_before_and_after_reload():
    comp = SpatialTemporalCompiler(spec(), impute="median", scale_numeric=True).fit(frame())
    new = frame(lanes_shift=3.0, seed=4, start="2024-07-01")
    before = comp.transform(new)
    reloaded = SpatialTemporalCompiler.from_json(comp.to_json())
    after = reloaded.transform(new)
    np.testing.assert_array_equal(after.X, before.X)
    assert after.columns == before.columns == comp.columns_
    assert after.schema_fingerprint == before.schema_fingerprint


def test_imputation_and_scaling_use_training_values_only():
    train = frame()
    comp = SpatialTemporalCompiler(spec(), impute="mean", scale_numeric=True).fit(train)
    mu_train = train["lanes"].mean()
    sd_train = train["lanes"].std(ddof=1)
    assert comp.impute_values_["lanes"] == pytest.approx(mu_train)
    assert comp.scaling_["lanes"] == pytest.approx((mu_train, sd_train))
    new = frame(lanes_shift=10.0, seed=3)
    new.loc[new.index[0], "lanes"] = np.nan
    d = comp.transform(new).to_frame()
    row0 = d.loc[new.index[0], "spatial:lanes"]
    assert row0 == pytest.approx((mu_train - mu_train) / sd_train)   # imputed with train mean
    other = d.loc[new.index[1], "spatial:lanes"]
    assert other == pytest.approx((new.loc[new.index[1], "lanes"] - mu_train) / sd_train)


def test_missing_numeric_without_imputation_fails():
    comp = SpatialTemporalCompiler(spec()).fit(frame())
    new = frame()
    new.loc[new.index[2], "lanes"] = np.nan
    with pytest.raises(SpecificationError, match="missing"):
        comp.transform(new)


# ---------------------------------------------------------------------------
# unseen categories and segments
# ---------------------------------------------------------------------------
def test_unseen_segment_policy_is_explicit_and_separate():
    train = frame(road_by_hour=True)                      # road varies within units
    deploy = frame(units=("a", "b", "z"), road_by_hour=True)   # z: a new segment
    strict = SpatialTemporalCompiler(spec(unit_fe=True)).fit(train)
    with pytest.raises(UnseenCategoryError, match="segment"):
        strict.transform(deploy)
    lenient = SpatialTemporalCompiler(spec(unit_fe=True), unseen_unit_policy="reference").fit(train)
    d = lenient.transform(deploy)
    X = d.to_frame()
    z = d.keys["unit_id"].to_numpy() == "z"
    unit_cols = [c for c in d.columns if c.startswith("spatial:unit_id")]
    assert (X.loc[z, unit_cols].to_numpy() == 0).all()     # coded at the reference unit
    # other categoricals still follow the strict default policy
    bad_road = frame(road_by_hour=True)
    bad_road.loc[bad_road.index[0], "road"] = "freeway"
    with pytest.raises(UnseenCategoryError, match="freeway"):
        lenient.transform(bad_road)


def test_unseen_level_without_a_reference_cannot_be_mapped():
    s = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("road",), categorical_terms=("road",),
                            include_intercept=False),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-03-04"))
    comp = SpatialTemporalCompiler(s, unseen_policy="reference").fit(frame())
    new = frame()
    new.loc[new.index[0], "road"] = "freeway"
    with pytest.raises(UnseenCategoryError, match="no reference"):
        comp.transform(new)


# ---------------------------------------------------------------------------
# rank policy is a fit-time decision
# ---------------------------------------------------------------------------
def test_single_row_prediction_uses_fitted_columns():
    comp = SpatialTemporalCompiler(spec(cyclic=("weekend",))).fit(
        pd.concat([frame(), frame(start="2024-03-09")]))      # weekday + weekend rows
    one = frame().iloc[[5]]
    d = comp.transform(one)
    assert d.n_rows == 1 and d.columns == comp.columns_
    assert d.diagnostics["rank_policy_applied"] is False


def test_dropped_columns_stay_dropped_at_prediction():
    train = frame()                                    # weekday rows only
    comp = SpatialTemporalCompiler(spec(cyclic=("weekend",)), rank_policy="drop").fit(train)
    assert comp.dropped_columns_ == ("temporal:weekend[1]",)
    weekend = frame(start="2024-03-09")                # Saturday: column would vary now
    d = comp.transform(weekend)
    assert "temporal:weekend[1]" not in d.columns
    assert d.columns == comp.columns_


# ---------------------------------------------------------------------------
# identity, offsets, time zones and schema mismatches
# ---------------------------------------------------------------------------
def test_row_identity_and_offsets_survive_prediction():
    comp = SpatialTemporalCompiler(spec()).fit(frame())
    new = frame(seed=5).sample(frac=1.0, random_state=1)
    d = comp.transform(new)
    np.testing.assert_allclose(d.exposure.values, new.loc[list(d.row_index), "exposure"])
    assert d.keys["unit_id"].tolist() == new.loc[list(d.row_index), "unit_id"].tolist()
    np.testing.assert_allclose(d.linear_offset("log"), np.log(d.exposure.values))


def test_dst_fall_back_is_not_a_false_duplicate_and_uses_local_hours():
    # Australia/Sydney leaves DST at 03:00 local on 2024-04-07 (02:00-03:00 repeats)
    utc = pd.date_range("2024-04-06T13:00:00Z", periods=6, freq="h")
    df = pd.DataFrame({"unit_id": "a", "timestamp": utc, "lanes": 2.0, "road": "art",
                       "exposure": 1.0})
    s = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",), include_intercept=False),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-04-06", time_zone="Australia/Sydney",
                              cyclic=("hour_of_day",), reference_levels={"hour_of_day": 0}))
    comp = SpatialTemporalCompiler(s, rank_policy="drop").fit(df)
    d = comp.transform(df)
    assert d.n_rows == 6                                   # no false duplicate error
    local = utc.tz_convert("Australia/Sydney").hour.tolist()
    assert local == [0, 1, 2, 2, 3, 4]                     # 02:00 local occurs twice
    # rows stay in absolute-time order
    assert pd.to_datetime(d.keys["timestamp"]).tolist() == list(utc)


def test_naive_repeated_wall_time_is_ambiguous_and_rejected():
    df = pd.DataFrame({"unit_id": "a", "timestamp": pd.to_datetime(
        ["2024-04-07 02:00", "2024-04-07 02:00"]), "lanes": [2.0, 3.0]})
    s = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes",)),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-04-06", time_zone="Australia/Sydney"))
    with pytest.raises(SpecificationError, match="duplicate"):
        SpatialTemporalCompiler(s).fit(df)


def test_schema_mismatch_failures_at_transform():
    comp = SpatialTemporalCompiler(spec()).fit(frame())
    with pytest.raises(SpecificationError):
        comp.transform(frame().drop(columns=["lanes"]))       # required column gone
    new = frame()
    new["road"] = new["road"].map({"art": 1, "loc": 2, "col": 3})   # recoded levels
    with pytest.raises(UnseenCategoryError):
        comp.transform(new)
    with pytest.raises(SpecificationError, match="not fitted"):
        SpatialTemporalCompiler(spec()).transform(frame())
