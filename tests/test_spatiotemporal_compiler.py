"""Tests for the spatial-temporal feature compiler (issue #62).

Hand-calculated harmonic, weekday, segment and offset fixtures; ST-A01
(deterministic, row-order invariant compilation) and ST-A02 (spatial-only and
temporal-only terms compile independently and concatenate in a defined
order); rank-deficiency and unseen-category policies.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    CompiledDesign,
    EventSpec,
    HarmonicTerm,
    InteractionTerm,
    RankDeficiencyError,
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    SpecificationError,
    StochasticDependenceSpec,
    TemporalSpec,
    UnseenCategoryError,
    UnsupportedCapabilityError,
    compile_design,
)

ORIGIN = "2024-01-01T00:00:00"          # a Monday


def panel(n_units=3, hours=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        for h in range(hours):
            rows.append({
                "unit_id": f"seg{u}",
                "timestamp": pd.Timestamp(ORIGIN) + pd.Timedelta(hours=h + 5 * u),
                "lanes": float(2 + u + (h % 2)),      # varies within unit
                "road": ["art", "col", "loc"][u % 3],
                "exposure": 1.0 + rng.random(),
                "base": rng.normal(),
            })
    return pd.DataFrame(rows)


def temporal(**kw):
    base = dict(time_unit="hours", frequency="hourly", reference_origin=ORIGIN)
    base.update(kw)
    return TemporalSpec(**base)


# ---------------------------------------------------------------------------
# hand-calculated fixtures
# ---------------------------------------------------------------------------
def test_harmonic_columns_match_hand_calculation():
    df = panel(n_units=1, hours=7)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(include_intercept=False),
        temporal=temporal(harmonics=(HarmonicTerm(period=24.0, order=2),)))
    d = compile_design(spec, df)
    assert d.columns == (
        "temporal:harmonic[P=24,k=1]:sin", "temporal:harmonic[P=24,k=1]:cos",
        "temporal:harmonic[P=24,k=2]:sin", "temporal:harmonic[P=24,k=2]:cos")
    t = np.arange(7.0)                                  # hours since origin
    expected = np.column_stack([
        np.sin(2 * math.pi * t / 24), np.cos(2 * math.pi * t / 24),
        np.sin(4 * math.pi * t / 24), np.cos(4 * math.pi * t / 24)])
    np.testing.assert_allclose(d.X, expected, atol=1e-12)
    # hour 6 is a quarter cycle: sin = 1, cos = 0
    np.testing.assert_allclose(d.X[6, :2], [1.0, 0.0], atol=1e-12)
    assert d.column_info["temporal:harmonic[P=24,k=2]:cos"]["order"] == 2


def test_weekday_and_weekend_indicators_match_calendar():
    dates = pd.date_range("2024-01-01", periods=7, freq="D")   # Mon..Sun
    df = pd.DataFrame({"unit_id": "u", "timestamp": dates})
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(include_intercept=True),
        temporal=TemporalSpec(time_unit="days", frequency="daily", reference_origin=ORIGIN,
                              cyclic=("weekday", "weekend"),
                              reference_levels={"weekday": 0, "weekend": 0}))
    d = compile_design(spec, df, rank_policy="warn")
    wk = [f"temporal:weekday[{k}]" for k in range(1, 7)]
    assert [c for c in d.columns if c.startswith("temporal:weekday")] == wk
    X = d.to_frame()
    # Monday (reference) has no weekday indicator; Tuesday..Sunday one each
    np.testing.assert_array_equal(X[wk].to_numpy(), np.vstack([np.zeros(6), np.eye(6)]))
    np.testing.assert_array_equal(X["temporal:weekend[1]"].to_numpy(),
                                  [0, 0, 0, 0, 0, 1, 1])


def test_segment_indicators_and_numeric_fixed_effects():
    df = panel(n_units=3, hours=2)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("unit_id", "lanes"), categorical_terms=("unit_id",),
                            reference_levels={"unit_id": "seg0"}),
        temporal=temporal())
    d = compile_design(spec, df)
    assert d.columns == ("intercept", "spatial:unit_id[seg1]", "spatial:unit_id[seg2]",
                         "spatial:lanes")
    X = d.to_frame()
    units = d.keys["unit_id"].to_numpy()
    np.testing.assert_array_equal(X["spatial:unit_id[seg1]"].to_numpy(), (units == "seg1"))
    np.testing.assert_array_equal(X["spatial:unit_id[seg2]"].to_numpy(), (units == "seg2"))
    assert d.groups["spatial:unit_id"] == ("spatial:unit_id[seg1]", "spatial:unit_id[seg2]")


def test_offsets_are_typed_vectors_not_columns():
    df = panel()
    df["shift"] = 0.25
    spec = SpatialTemporalSpec(spatial=SpatialSpec(), temporal=temporal(trend="linear"),
                               exposure_col="exposure")
    d = compile_design(spec, df)
    assert all("exposure" not in c for c in d.columns)
    assert d.exposure.kind == "log_exposure" and d.offset is None
    aligned = df.loc[list(d.row_index), "exposure"].to_numpy()
    np.testing.assert_allclose(d.exposure.values, aligned)
    np.testing.assert_allclose(d.linear_offset("log"), np.log(aligned))
    with pytest.raises(SpecificationError, match="identity link"):
        d.linear_offset("identity")
    assert not d.exposure.values.flags.writeable
    # an additive identity offset is its own typed vector
    off = compile_design(SpatialTemporalSpec(spatial=SpatialSpec(), temporal=temporal(trend="linear"),
                                             offset_col="shift"), df)
    assert all("shift" not in c for c in off.columns)
    assert off.offset.kind == "identity_offset" and off.exposure is None
    np.testing.assert_allclose(off.linear_offset("log"), 0.25)
    np.testing.assert_allclose(off.linear_offset("identity"), 0.25)
    np.testing.assert_array_equal(off.X, d.X)


def test_identity_exposure_semantics_and_positive_log_exposure():
    df = panel()
    spec = SpatialTemporalSpec(spatial=SpatialSpec(), temporal=temporal(),
                               exposure_col="exposure", exposure_transform="identity")
    d = compile_design(spec, df)
    assert d.exposure.kind == "identity_exposure"
    assert d.linear_offset("identity") is None            # exposure is not additive
    with pytest.raises(SpecificationError, match="log-link"):
        d.linear_offset("log")
    bad = df.copy()
    bad.loc[0, "exposure"] = 0.0
    with pytest.raises(SpecificationError, match="strictly positive"):
        compile_design(SpatialTemporalSpec(spatial=SpatialSpec(), temporal=temporal(),
                                           exposure_col="exposure"), bad)


def test_trend_in_time_units_from_origin():
    df = panel(n_units=1, hours=4)
    spec = SpatialTemporalSpec(spatial=SpatialSpec(include_intercept=False),
                               temporal=temporal(trend="quadratic", time_unit="minutes",
                                                 frequency="hourly"))
    d = compile_design(spec, df)
    t = np.arange(4.0) * 60.0
    np.testing.assert_allclose(d.to_frame()["temporal:trend"], t)
    np.testing.assert_allclose(d.to_frame()["temporal:trend^2"], t ** 2)


def test_timezone_aware_times_use_local_wall_clock():
    utc = pd.to_datetime(["2024-01-01T14:00:00Z", "2024-01-01T15:00:00Z"])
    df = pd.DataFrame({"unit_id": "u", "timestamp": utc})
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(include_intercept=False),
        temporal=temporal(time_zone="Australia/Brisbane", cyclic=("hour_of_day",)))
    d = compile_design(spec, df, rank_policy="drop")    # only two hours observed
    X = d.to_frame()
    # 14:00 UTC is midnight in Brisbane (UTC+10, no DST) on the next day
    assert X["temporal:hour_of_day[0]"].tolist() == [1.0, 0.0]
    assert X["temporal:hour_of_day[1]"].tolist() == [0.0, 1.0]


def test_cyclic_columns_use_full_domain_regardless_of_sample():
    df = panel(n_units=1, hours=3)                     # hours 0..2 only
    spec = SpatialTemporalSpec(spatial=SpatialSpec(),
                               temporal=temporal(cyclic=("hour_of_day",),
                                                 reference_levels={"hour_of_day": 0}))
    d = compile_design(spec, df, rank_policy="drop")
    info = d.schema["column_info"]
    assert d.diagnostics["dropped_columns"]            # unobserved hours alias
    # the fitted schema still enumerates the fixed domain deterministically
    full = SpatialTemporalCompiler(spec, rank_policy="warn")
    with pytest.warns(RuntimeWarning):
        full_d = full.compile(df)
    assert [c for c in full_d.columns if c.startswith("temporal:hour")] == \
        [f"temporal:hour_of_day[{h}]" for h in range(1, 24)]
    assert set(info) <= set(full_d.columns)


# ---------------------------------------------------------------------------
# ST-A01: deterministic and row-order invariant
# ---------------------------------------------------------------------------
def _rich_spec():
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes", "road"), categorical_terms=("road",),
                            reference_levels={"road": "art"}),
        temporal=temporal(trend="linear", harmonics=(HarmonicTerm(24.0, 1),)),
        exposure_col="exposure")


def test_st_a01_repeated_compilation_is_identical():
    df = panel(n_units=4, hours=12)
    a = compile_design(_rich_spec(), df)
    b = compile_design(_rich_spec(), df)
    assert a.columns == b.columns
    np.testing.assert_array_equal(a.X, b.X)
    assert a.schema_fingerprint == b.schema_fingerprint
    assert a.spec_fingerprint == b.spec_fingerprint


def test_st_a01_invariant_to_input_row_order():
    df = panel(n_units=4, hours=12)
    shuffled = df.sample(frac=1.0, random_state=7)
    a = compile_design(_rich_spec(), df)
    b = compile_design(_rich_spec(), shuffled)
    np.testing.assert_array_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.keys.reset_index(drop=True), b.keys.reset_index(drop=True))
    assert a.schema_fingerprint == b.schema_fingerprint
    np.testing.assert_array_equal(a.exposure.values, b.exposure.values)
    # row_index points back at the same input rows
    assert sorted(a.row_index) == sorted(b.row_index)
    assert df.loc[list(b.row_index), "unit_id"].tolist() == a.keys["unit_id"].tolist()


def test_duplicate_unit_time_keys_are_rejected():
    df = panel()
    with pytest.raises(SpecificationError, match="duplicate"):
        compile_design(_rich_spec(), pd.concat([df, df.iloc[:1]]))


# ---------------------------------------------------------------------------
# ST-A02: independent spatial / temporal compilation and defined ordering
# ---------------------------------------------------------------------------
def test_st_a02_spatial_and_temporal_compile_independently_and_concatenate():
    df = panel(n_units=4, hours=12)
    sp = SpatialSpec(fixed_effects=("lanes", "road"), categorical_terms=("road",),
                     reference_levels={"road": "art"})
    tp = temporal(trend="linear", harmonics=(HarmonicTerm(24.0, 1),))
    spatial_only = compile_design(SpatialTemporalSpec(spatial=sp, temporal=temporal()), df)
    temporal_only = compile_design(
        SpatialTemporalSpec(spatial=SpatialSpec(include_intercept=False), temporal=tp), df)
    both = compile_design(SpatialTemporalSpec(spatial=sp, temporal=tp), df)
    # ordering: intercept, spatial (spec order), then temporal
    assert both.columns == spatial_only.columns + temporal_only.columns
    np.testing.assert_array_equal(both.X, np.hstack([spatial_only.X, temporal_only.X]))
    assert all(not c.startswith("temporal:") for c in spatial_only.columns)
    assert all(c.startswith("temporal:") for c in temporal_only.columns)


# ---------------------------------------------------------------------------
# rank deficiency and reference constraints
# ---------------------------------------------------------------------------
def test_rank_deficiency_policies():
    df = panel(n_units=3, hours=4)
    df["lanes_copy"] = 2.0 * df["lanes"]                # exactly collinear
    spec = SpatialTemporalSpec(spatial=SpatialSpec(fixed_effects=("lanes", "lanes_copy")),
                               temporal=temporal())
    with pytest.raises(RankDeficiencyError, match="spatial:lanes_copy"):
        compile_design(spec, df)
    with pytest.warns(RuntimeWarning, match="rank deficient"):
        warned = compile_design(spec, df, rank_policy="warn")
    assert warned.diagnostics["aliased_columns"] == ("spatial:lanes_copy",)
    assert "spatial:lanes_copy" in warned.columns
    dropped = compile_design(spec, df, rank_policy="drop")
    assert dropped.columns == ("intercept", "spatial:lanes")
    assert dropped.diagnostics["dropped_columns"] == ("spatial:lanes_copy",)
    assert dropped.diagnostics["rank_after_drop"] == 2


def test_constant_categorical_level_is_reported_as_aliased():
    df = panel(n_units=2, hours=3)
    df["road"] = "art"                                   # only the reference level
    df.loc[df.unit_id == "seg1", "road"] = "loc"
    df["const"] = 1.0
    spec = SpatialTemporalSpec(spatial=SpatialSpec(fixed_effects=("const",)), temporal=temporal())
    with pytest.raises(RankDeficiencyError, match="spatial:const"):
        compile_design(spec, df)


def test_reference_levels_required_with_intercept():
    with pytest.raises(SpecificationError, match="hour_of_day"):
        SpatialTemporalCompiler(SpatialTemporalSpec(
            spatial=SpatialSpec(), temporal=temporal(cyclic=("hour_of_day",))))


def test_no_intercept_first_categorical_keeps_all_levels():
    df = panel(n_units=3, hours=2)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("road",), categorical_terms=("road",),
                            include_intercept=False),
        temporal=temporal())
    d = compile_design(spec, df)
    assert d.columns == ("spatial:road[art]", "spatial:road[col]", "spatial:road[loc]")
    np.testing.assert_array_equal(d.X.sum(axis=1), np.ones(d.n_rows))


# ---------------------------------------------------------------------------
# unseen categories, fitted vocabulary and schema fingerprints
# ---------------------------------------------------------------------------
def test_unseen_category_policy():
    train = panel(n_units=3, hours=3)
    new = panel(n_units=3, hours=3)
    new.loc[new.unit_id == "seg2", "road"] = "motorway"
    spec = _rich_spec()
    comp = SpatialTemporalCompiler(spec).fit(train)
    with pytest.raises(UnseenCategoryError, match="motorway"):
        comp.transform(new)
    lenient = SpatialTemporalCompiler(spec, unseen_policy="reference").fit(train)
    # Recoding seg2 (the only 'loc' unit) to the reference empties road[loc]
    # in these rows. That is reported, but the fit-time column set is kept:
    # the rank policy is never re-applied to prediction rows.
    d = lenient.transform(new)
    assert d.columns == lenient.columns_
    assert "spatial:road[loc]" in d.diagnostics["aliased_columns"]
    assert d.diagnostics["rank_policy_applied"] is False
    X = d.to_frame()
    rows = d.keys["unit_id"].to_numpy() == "seg2"
    road_cols = [c for c in d.columns if c.startswith("spatial:road")]
    assert (X.loc[rows, road_cols].to_numpy() == 0).all()   # coded at reference
    # the fitted vocabulary is not refit at transform time
    assert lenient.vocabulary_["road"] == ("art", "col", "loc")


def test_transform_reuses_fitted_schema():
    train = panel(n_units=3, hours=6, seed=1)
    later = panel(n_units=3, hours=6, seed=2)
    later["timestamp"] = later["timestamp"] + pd.Timedelta(days=3)
    comp = SpatialTemporalCompiler(_rich_spec()).fit(train)
    a, b = comp.transform(train), comp.transform(later)
    assert a.columns == b.columns
    assert a.schema_fingerprint == b.schema_fingerprint     # same definitions + vocab
    other = SpatialTemporalCompiler(_rich_spec()).fit(train[train.road != "loc"])
    assert other.transform(train[train.road != "loc"]).schema_fingerprint != a.schema_fingerprint


def test_not_fitted_and_input_validation():
    comp = SpatialTemporalCompiler(_rich_spec())
    with pytest.raises(SpecificationError, match="not fitted"):
        comp.transform(panel())
    with pytest.raises(SpecificationError):
        comp.fit(panel().drop(columns=["lanes"]))


# ---------------------------------------------------------------------------
# dependence metadata and scope
# ---------------------------------------------------------------------------
def test_dependence_is_metadata_only():
    df = panel()
    plain = compile_design(_rich_spec(), df)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes", "road"), categorical_terms=("road",),
                            reference_levels={"road": "art"}, adjacency_ref="adj_v1"),
        temporal=temporal(trend="linear", harmonics=(HarmonicTerm(24.0, 1),)),
        exposure_col="exposure",
        dependence=StochasticDependenceSpec(temporal="ar1", spatial="car"))
    d = compile_design(spec, df)
    assert d.columns == plain.columns                       # no dependence dummies
    np.testing.assert_array_equal(d.X, plain.X)
    assert d.dependence["compiled_as_columns"] is False
    assert d.dependence["adjacency_ref"] == "adj_v1"
    assert d.schema_fingerprint != plain.schema_fingerprint  # metadata is in the schema


def test_unsupported_capabilities_are_refused_not_dropped(monkeypatch):
    import metacountregressor.spatial_temporal.compiler as C
    restricted = C.EstimatorCapabilities(
        name="no_harmonics",
        supported=C.COMPILER_CAPABILITIES.supported - {C.TEMPORAL_HARMONICS})
    monkeypatch.setattr(C, "COMPILER_CAPABILITIES", restricted)
    with pytest.raises(UnsupportedCapabilityError, match="temporal_harmonics"):
        SpatialTemporalCompiler(_rich_spec())


def test_compiled_design_is_read_only_and_family_neutral():
    d = compile_design(_rich_spec(), panel())
    assert isinstance(d, CompiledDesign)
    assert not d.X.flags.writeable
    for word in ("poisson", "nb", "gaussian", "link", "dispersion"):
        assert word not in str(dict(d.schema)).lower().split("'")
