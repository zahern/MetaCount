"""Event-relative terms and spatial-temporal interactions (issue #63).

Hand-calculated kickoff-relative bins for two fixtures on two segments;
outside-window zeros; half-open boundaries; overlap policies; event
covariates and missing-metadata policy; interaction naming, hierarchy and
reference constraints; term provenance; and ST-A03 (fixture uplift and
general time-of-day terms are separate and identifiable).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    EventSpec,
    EventWindow,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalSpec,
    compile_design,
)

WINDOWS = (EventWindow("pre", -2.0, 0.0), EventWindow("during", 0.0, 2.0),
           EventWindow("post", 2.0, 4.0))
K1 = pd.Timestamp("2024-01-06 19:00")      # Saturday evening fixture
K2 = pd.Timestamp("2024-01-13 15:00")      # Saturday afternoon fixture


def match_days(attendance=(30000.0, 45000.0)):
    """Two segments, hourly 12:00-23:00 on the two match days."""
    rows = []
    for kick, eid, att in ((K1, "E1", attendance[0]), (K2, "E2", attendance[1])):
        day = kick.normalize()
        for seg in ("A", "B"):
            for h in range(12, 24):
                rows.append({
                    "unit_id": seg, "timestamp": day + pd.Timedelta(hours=h),
                    "lanes": 2.0 if seg == "A" else 3.0,
                    "event_id": eid, "event_start": kick,
                    "event_end": kick + pd.Timedelta(hours=2), "attendance": att,
                })
    return pd.DataFrame(rows)


def ev_spec(**kw):
    base = dict(windows=WINDOWS)
    base.update(kw)
    return EventSpec(**base)


def spec(event=None, fixed=(), cats=(), refs=None, interactions=(), intercept=True, **tkw):
    tbase = dict(time_unit="hours", frequency="hourly", reference_origin="2024-01-01")
    tbase.update(tkw)
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=tuple(fixed), categorical_terms=tuple(cats),
                            reference_levels=refs or {}, include_intercept=intercept),
        temporal=TemporalSpec(**tbase), event=event, interactions=tuple(interactions))


def frame_of(d):
    out = d.to_frame().reset_index(drop=True)
    out["unit_id"] = d.keys["unit_id"].to_numpy()
    out["timestamp"] = pd.to_datetime(d.keys["timestamp"].to_numpy())
    return out


# ---------------------------------------------------------------------------
# hand-calculated kickoff-relative bins: two fixtures x two segments
# ---------------------------------------------------------------------------
def test_kickoff_relative_bins_for_two_fixtures_and_two_segments():
    d = compile_design(spec(ev_spec(relative_time="linear")), match_days())
    f = frame_of(d)
    expected_window = {}
    for kick in (K1, K2):
        for off, name in ((-2, "pre"), (-1, "pre"), (0, "during"), (1, "during"),
                          (2, "post"), (3, "post")):
            expected_window[kick + pd.Timedelta(hours=off)] = (name, float(off))
    for _, row in f.iterrows():
        win, t = expected_window.get(row["timestamp"], (None, 0.0))
        for w in ("pre", "during", "post"):
            assert row[f"event:window[{w}]"] == (1.0 if w == win else 0.0), (row["timestamp"], w)
            assert row[f"event:relative_time[{w}]"] == (t if w == win else 0.0)
    # both segments get identical event terms (events apply network-wide)
    ev_cols = [c for c in d.columns if c.startswith("event:")]
    a = f.loc[f.unit_id == "A", ev_cols].to_numpy()
    b = f.loc[f.unit_id == "B", ev_cols].to_numpy()
    np.testing.assert_array_equal(a, b)
    assert d.diagnostics["events"]["n_events"] == 2
    # 6 window hours per fixture, 2 fixtures, 2 segments
    assert d.diagnostics["events"]["rows_in_any_window"] == 24


def test_outside_window_rows_are_exactly_zero_and_boundaries_are_half_open():
    # each 2-hour window holds only two relative times, so indicator + slope +
    # quadratic are aliased within a window; this test is about zeros/boundaries
    d = compile_design(spec(ev_spec(relative_time="quadratic")), match_days(),
                       rank_policy="warn")
    f = frame_of(d)
    ev_cols = [c for c in d.columns if c.startswith("event:")]
    t = (f["timestamp"] - f["timestamp"].dt.normalize()).dt.total_seconds() / 3600
    kick_h = np.where(f["timestamp"].dt.day == K1.day, 19, 15)
    rel = t - kick_h
    outside = (rel < -2) | (rel >= 4)
    assert (f.loc[outside, ev_cols].to_numpy() == 0).all()
    # t = 0 starts 'during' (not 'pre'); t = 4 is outside 'post' [2, 4)
    at0 = rel == 0
    assert (f.loc[at0, "event:window[during]"] == 1).all()
    assert (f.loc[at0, "event:window[pre]"] == 0).all()
    assert (f.loc[rel == 4, ev_cols].to_numpy() == 0).all()
    np.testing.assert_allclose(f.loc[rel == -2, "event:relative_time^2[pre]"], 4.0)


def test_windows_covering_the_whole_axis_need_a_reference():
    with pytest.raises(SpecificationError, match="whole relative-time axis"):
        SpatialTemporalCompiler(spec(EventSpec()))          # default pre/during/post
    # without an intercept the full partition is allowed
    SpatialTemporalCompiler(spec(EventSpec(), intercept=False))


# ---------------------------------------------------------------------------
# overlapping events
# ---------------------------------------------------------------------------
def overlapping_frame():
    """Two events three hours apart: 17:00 (E1, priority 2) and 20:00 (E2, priority 1)."""
    k1, k2 = pd.Timestamp("2024-01-06 17:00"), pd.Timestamp("2024-01-06 20:00")
    rows = []
    for h in range(14, 24):
        ts = pd.Timestamp("2024-01-06") + pd.Timedelta(hours=h)
        eid, ks, pr = ("E1", k1, 2) if h < 19 else ("E2", k2, 1)
        rows.append({"unit_id": "A", "timestamp": ts, "event_id": eid, "event_start": ks,
                     "event_end": ks + pd.Timedelta(hours=2), "prio": pr})
    return pd.DataFrame(rows)


def rows_by_hour(d):
    f = frame_of(d)
    f.index = f["timestamp"].dt.hour
    return f


def test_overlap_error_is_the_default():
    with pytest.raises(SpecificationError, match="more than one event"):
        compile_design(spec(ev_spec()), overlapping_frame())


def test_overlap_sum_adds_contributions():
    f = rows_by_hour(compile_design(spec(ev_spec(overlap_policy="sum")), overlapping_frame()))
    # 18:00 is 'during' E1 (t=1) and 'pre' E2 (t=-2); 19:00 is 'post' E1 and 'pre' E2
    assert f.loc[18, "event:window[during]"] == 1 and f.loc[18, "event:window[pre]"] == 1
    assert f.loc[19, "event:window[post]"] == 1 and f.loc[19, "event:window[pre]"] == 1
    # 20:00: 'post' E1 (t=3) and 'during' E2 (t=0)
    assert f.loc[20, "event:window[post]"] == 1 and f.loc[20, "event:window[during]"] == 1


@pytest.mark.parametrize("policy,expected_19", [
    ("nearest", "pre"),     # 19:00: t=+2 to E1, t=-1 to E2 -> E2 is nearer
    ("first", "post"),      # earliest start (E1)
    ("last", "pre"),        # latest start (E2)
    ("priority", "pre"),    # lowest priority value: E2 (1)
    ("highest_priority", "post"),   # highest priority value: E1 (2)
])
def test_single_attribution_overlap_policies(policy, expected_19):
    kw = {"overlap_policy": policy}
    if "priority" in policy:
        kw["priority_col"] = "prio"
    f = rows_by_hour(compile_design(spec(ev_spec(**kw)), overlapping_frame()))
    windows = ["pre", "during", "post"]
    row = f.loc[19, [f"event:window[{w}]" for w in windows]].to_numpy()
    assert row.sum() == 1                               # exactly one event attributed
    assert windows[int(np.argmax(row))] == expected_19


# ---------------------------------------------------------------------------
# event covariates and missing metadata
# ---------------------------------------------------------------------------
def test_event_covariates_follow_the_attributed_event_and_are_zero_outside():
    d = compile_design(spec(ev_spec(covariates=("attendance",))), match_days())
    f = frame_of(d)
    inside = f[[c for c in d.columns if c.startswith("event:window")]].sum(axis=1) > 0
    e1 = f["timestamp"].dt.day == K1.day
    np.testing.assert_allclose(f.loc[inside & e1, "event:attendance"], 30000.0)
    np.testing.assert_allclose(f.loc[inside & ~e1, "event:attendance"], 45000.0)
    assert (f.loc[~inside, "event:attendance"] == 0).all()


def test_missing_and_inconsistent_event_metadata_policies():
    df = match_days()
    df.loc[df.event_id == "E2", "attendance"] = np.nan
    s = spec(ev_spec(covariates=("attendance",)))
    with pytest.raises(SpecificationError, match="missing for event"):
        compile_design(s, df)
    d = SpatialTemporalCompiler(s, missing_event_metadata="zero").compile(df)
    assert d.diagnostics["events"]["missing_event_metadata"] == {"attendance": ["E2"]}
    bad = match_days()
    bad.loc[bad.index[0], "event_start"] = K1 + pd.Timedelta(hours=1)
    with pytest.raises(SpecificationError, match="inconsistent"):
        compile_design(spec(ev_spec()), bad)
    reversed_ = match_days()
    reversed_["event_end"] = reversed_["event_start"] - pd.Timedelta(hours=1)
    with pytest.raises(SpecificationError, match="end precedes start"):
        compile_design(spec(ev_spec()), reversed_)


def test_rows_without_event_ids_carry_no_schedule():
    df = match_days()
    df.loc[df["timestamp"].dt.day == K2.day, ["event_id", "event_start", "event_end"]] = None
    d = compile_design(spec(ev_spec()), df)
    assert d.diagnostics["events"]["n_events"] == 1
    f = frame_of(d)
    ev_cols = [c for c in d.columns if c.startswith("event:")]
    assert (f.loc[f["timestamp"].dt.day == K2.day, ev_cols].to_numpy() == 0).all()


# ---------------------------------------------------------------------------
# interactions: naming, hierarchy, references, provenance
# ---------------------------------------------------------------------------
def test_segment_by_event_interactions_are_named_deterministically():
    s = spec(ev_spec(), fixed=("unit_id",), cats=("unit_id",), refs={"unit_id": "A"},
             interactions=(InteractionTerm("unit_id", "event"),))
    d = compile_design(s, match_days())
    inter = [c for c in d.columns if "__x__" in c]
    assert inter == [f"spatial:unit_id[B]__x__event:window[{w}]" for w in ("pre", "during", "post")]
    f = frame_of(d)
    for w in ("pre", "during", "post"):
        np.testing.assert_array_equal(
            f[f"spatial:unit_id[B]__x__event:window[{w}]"],
            (f.unit_id == "B").astype(float) * f[f"event:window[{w}]"])
    assert d.groups["interaction:unit_id__x__event"] == tuple(inter)


def test_interaction_with_a_single_window_and_with_a_cyclic_term():
    df = match_days()
    df["lanes"] = df["lanes"] + (df["timestamp"].dt.hour % 3)      # varies in time
    s = spec(ev_spec(), fixed=("lanes",), interactions=(
        InteractionTerm("lanes", "during"), InteractionTerm("weekend", "lanes")),
        cyclic=("weekend",), reference_levels={"weekend": 0})
    d = compile_design(s, df, rank_policy="warn")
    inter = [c for c in d.columns if "__x__" in c]
    assert inter == ["spatial:lanes__x__event:window[during]",
                     "spatial:lanes__x__temporal:weekend[1]"]


def test_interactions_enforce_main_effect_hierarchy_and_references():
    with pytest.raises(SpecificationError, match="main-effect hierarchy"):
        SpatialTemporalCompiler(spec(ev_spec(), interactions=(
            InteractionTerm("unit_id", "event"),)))
    with pytest.raises(SpecificationError, match="reference level"):
        SpatialTemporalCompiler(spec(ev_spec(), fixed=("unit_id",), cats=("unit_id",),
                                     intercept=False,
                                     interactions=(InteractionTerm("unit_id", "event"),)))


def test_every_column_records_its_provenance():
    s = spec(ev_spec(relative_time="linear", covariates=("attendance",)),
             fixed=("unit_id",), cats=("unit_id",), refs={"unit_id": "A"},
             interactions=(InteractionTerm("unit_id", "during"),),
             cyclic=("weekend",), reference_levels={"weekend": 0}, trend="linear")
    d = compile_design(s, match_days(), rank_policy="warn")
    prov = {c: d.column_info[c]["provenance"] for c in d.columns}
    assert prov["intercept"] == "intercept"
    assert prov["spatial:unit_id[B]"] == "spatial"
    assert prov["temporal:trend"] == "general_temporal"
    assert prov["temporal:weekend[1]"] == "general_temporal"
    assert prov["event:window[pre]"] == "event"
    assert prov["event:relative_time[during]"] == "event"
    assert prov["event:attendance"] == "event"
    assert prov["spatial:unit_id[B]__x__event:window[during]"] == "interaction"
    assert set(prov.values()) == {"intercept", "spatial", "general_temporal", "event",
                                  "interaction"}


# ---------------------------------------------------------------------------
# ST-A03: general time-of-day and fixture uplift are separate and identifiable
# ---------------------------------------------------------------------------
def test_st_a03_fixture_uplift_and_time_of_day_are_separately_identified():
    rng = np.random.default_rng(3)
    kicks = [pd.Timestamp("2024-01-03 19:00"), pd.Timestamp("2024-01-06 15:00"),
             pd.Timestamp("2024-01-09 13:00"), pd.Timestamp("2024-01-12 20:00")]
    times = pd.date_range("2024-01-01", "2024-01-14 23:00", freq="h")
    rows = []
    for seg in ("A", "B"):
        for ts in times:
            day_kick = [k for k in kicks if k.normalize() == ts.normalize()]
            k = day_kick[0] if day_kick else None
            rows.append({"unit_id": seg, "timestamp": ts,
                         "event_id": None if k is None else f"E{kicks.index(k)}",
                         "event_start": k, "event_end": None if k is None else k + pd.Timedelta(hours=2)})
    df = pd.DataFrame(rows)
    s = spec(ev_spec(), cyclic=("hour_of_day", "weekday"),
             reference_levels={"hour_of_day": 0, "weekday": 0})
    d = compile_design(s, df)                       # rank_policy='error': full rank
    assert d.diagnostics["rank"] == d.n_columns
    beta = rng.normal(0, 0.5, d.n_columns)
    y = d.X @ beta                                   # noise-free
    est, *_ = np.linalg.lstsq(d.X, y, rcond=None)
    np.testing.assert_allclose(est, beta, atol=1e-8)
    hour_cols = [i for i, c in enumerate(d.columns) if c.startswith("temporal:hour_of_day")]
    event_cols = [i for i, c in enumerate(d.columns) if c.startswith("event:")]
    assert hour_cols and event_cols and not set(hour_cols) & set(event_cols)
    assert all(d.column_info[d.columns[i]]["provenance"] == "event" for i in event_cols)
