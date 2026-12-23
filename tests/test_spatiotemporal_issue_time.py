"""Issue-time leakage guard for the spatial-temporal compiler (issue #65).

ST-A08: features compiled for a forecast issued at T are invariant to any
information that was not available at T (future outcomes, late-announced
events, unused post-issue measurements; rtol=0, atol=1e-10), and every
deliberately leaking input is rejected with TemporalLeakageError. The check
reuses the production contract in metacountregressor.temporal_validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    EventSpec,
    EventWindow,
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalLeakageError,
    TemporalSpec,
)
from metacountregressor.temporal_validation import (
    TemporalFeatureProvenance,
    TemporalLeakageError as ProductionLeakageError,
)

ISSUE = pd.Timestamp("2024-01-07 23:00")           # end of day 2 (local)
F0 = pd.Timestamp("2024-01-06 18:00")              # historical fixture (training)
F1 = pd.Timestamp("2024-01-08 19:00")              # scheduled on day 1
F2 = pd.Timestamp("2024-01-08 21:00")              # announced on day 3 (late)


def panel():
    rows = []
    for day in range(3):
        for seg, lanes in (("s1", 2.0), ("s2", 3.0)):
            for h in range(24):
                ts = pd.Timestamp("2024-01-06") + pd.Timedelta(days=day, hours=h)
                if ts.normalize() == F0.normalize():
                    eid, start, sched, att_fc, att_act = (
                        "F0", F0, pd.Timestamp("2024-01-01 09:00"), 30000.0, 30500.0)
                elif ts.normalize() == F1.normalize() and h >= 20:
                    eid, start, sched, att_fc, att_act = (
                        "F2", F2, pd.Timestamp("2024-01-08 12:00"), 20000.0, 21800.0)
                elif ts.normalize() == F1.normalize():
                    eid, start, sched, att_fc, att_act = (
                        "F1", F1, pd.Timestamp("2024-01-06 09:00"), 40000.0, 38211.0)
                else:
                    eid = start = sched = att_fc = att_act = None
                rows.append({
                    "unit_id": seg, "timestamp": ts, "lanes": lanes,
                    "aadt_obs": 1000.0 + 50 * h + 7 * day,            # measured live
                    "aadt_fc": 1000.0 + 48 * h,                       # pre-issued forecast
                    "aadt_fc_issued": pd.Timestamp("2024-01-07 18:00"),
                    "event_id": eid, "event_start": start,
                    "event_end": None if start is None else start + pd.Timedelta(hours=2),
                    "scheduled_at": sched, "attendance_fc": att_fc,
                    "attendance_actual": att_act,
                    "y": float(day * 24 + h),
                })
    return pd.DataFrame(rows)


def history(df):
    return df[df.timestamp <= ISSUE]


def future(df):
    return df[df.timestamp > ISSUE]


def spec(covariate="aadt_fc", attendance="attendance_fc", events=True):
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes", covariate)),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-01-01", time_zone="Australia/Brisbane",
                              trend="linear", cyclic=("hour_of_day",),
                              reference_levels={"hour_of_day": 0}),
        event=(EventSpec(windows=(EventWindow("pre", -2.0, 0.0),
                                  EventWindow("during", 0.0, 2.0)),
                         covariates=(attendance,), overlap_policy="nearest")
               if events else None))


GOOD = {
    "lanes": {"source_type": "static"},
    "aadt_fc": {"source_type": "forecast", "available_at": "aadt_fc_issued"},
    "event_start": {"source_type": "scheduled", "available_at": "scheduled_at"},
    "attendance_fc": {"source_type": "forecast", "available_at": "scheduled_at"},
}


def fitted(s=None, df=None):
    df = panel() if df is None else df
    hist = history(df).copy()
    # history rows need attendance too for the schedule columns they carry
    return SpatialTemporalCompiler(s or spec(), rank_policy="drop").fit(hist)


def compile_forecast(comp, df, **kw):
    kw.setdefault("provenance", GOOD)
    kw.setdefault("unavailable_events", "exclude")
    return comp.transform(future(df), forecast_issue_time=ISSUE, **kw)


# ---------------------------------------------------------------------------
# ST-A08: invariance to information unavailable at issue time
# ---------------------------------------------------------------------------
def test_st_a08_features_are_invariant_to_unavailable_information():
    df = panel()
    comp = fitted(df=df)
    base = compile_forecast(comp, df)
    mutated = df.copy()
    fut = mutated.timestamp > ISSUE
    mutated.loc[fut, "y"] = -999.0                                   # future outcomes
    mutated.loc[fut, "aadt_obs"] *= 7.0                              # unused live measurement
    mutated.loc[fut, "attendance_actual"] = 1.0                      # unused post-event actual
    late = mutated.event_id == "F2"                                  # announced after T
    mutated.loc[late, "event_start"] = F2 - pd.Timedelta(hours=1)
    mutated.loc[late, "event_end"] = F2 + pd.Timedelta(hours=1)
    mutated.loc[late, "attendance_fc"] = 99999.0
    after = compile_forecast(comp, mutated)
    assert after.columns == base.columns
    np.testing.assert_allclose(after.X, base.X, rtol=0, atol=1e-10)
    assert base.diagnostics["issue_time"]["excluded_events"] == ["F2"]
    assert (after.diagnostics["issue_time"]["snapshot_fingerprint"]
            == base.diagnostics["issue_time"]["snapshot_fingerprint"])


def test_scheduled_fixture_and_pre_issued_forecast_are_allowed():
    df = panel()
    d = compile_forecast(fitted(df=df), df)
    feats = {f["feature_name"]: f for f in d.diagnostics["issue_time"]["validated_features"]}
    assert feats["aadt_fc"]["source_type"] == "forecast"
    assert feats["event_start"]["source_type"] == "scheduled"
    f = d.to_frame()
    assert f["event:window[during]"].sum() > 0                      # F1 is in the design


def test_available_exactly_at_issue_time_is_allowed():
    df = panel()
    df["aadt_fc_issued"] = ISSUE
    compile_forecast(fitted(df=df), df)


# ---------------------------------------------------------------------------
# deliberate leakage is rejected
# ---------------------------------------------------------------------------
def test_post_issue_measurement_is_rejected():
    df = panel()
    comp = fitted(spec(covariate="aadt_obs"), df)
    prov = {**{k: v for k, v in GOOD.items() if k != "aadt_fc"},
            "aadt_obs": {"source_type": "observed", "available_at": "timestamp"}}
    with pytest.raises(TemporalLeakageError, match="aadt_obs"):
        compile_forecast(comp, df, provenance=prov)


def test_actual_event_outcome_is_rejected():
    df = panel()
    comp = fitted(spec(attendance="attendance_actual"), df)
    prov = {**{k: v for k, v in GOOD.items() if k != "attendance_fc"},
            "attendance_actual": {"source_type": "observed", "available_at": "event_end"}}
    with pytest.raises(TemporalLeakageError, match="attendance_actual"):
        compile_forecast(comp, df, provenance=prov)


def test_late_announced_event_errors_by_default():
    df = panel()
    with pytest.raises(TemporalLeakageError, match="F2"):
        compile_forecast(fitted(df=df), df, unavailable_events="error")


def test_mapping_fitted_after_the_issue_time_is_rejected():
    df = panel()
    comp = SpatialTemporalCompiler(spec(), rank_policy="drop").fit(df)   # includes day 3
    with pytest.raises(TemporalLeakageError, match="fitted on rows up to"):
        compile_forecast(comp, df)


def test_undeclared_and_misdeclared_provenance_is_rejected():
    df = panel()
    comp = fitted(df=df)
    with pytest.raises(TemporalLeakageError, match="declare issue-time provenance for: aadt_fc"):
        compile_forecast(comp, df, provenance={k: v for k, v in GOOD.items() if k != "aadt_fc"})
    with pytest.raises(SpecificationError, match="source_type"):
        compile_forecast(comp, df, provenance={**GOOD, "lanes": {"source_type": "magic"}})
    with pytest.raises(SpecificationError, match="does not use"):
        compile_forecast(comp, df, provenance={**GOOD, "y": {"source_type": "static"}})
    with pytest.raises(TemporalLeakageError, match="needs available_at"):
        compile_forecast(comp, df, provenance={**GOOD, "aadt_fc": {"source_type": "forecast"}})


def test_static_columns_must_not_vary_over_time():
    df = panel()
    # changes within the forecast window, where the check can see it
    df.loc[(df.unit_id == "s1") & (df.timestamp > ISSUE + pd.Timedelta(hours=12)), "lanes"] = 4.0
    comp = fitted(df=df)
    with pytest.raises(TemporalLeakageError, match="declared static but varies"):
        compile_forecast(comp, df)


def test_leakage_error_is_the_production_contract():
    assert TemporalLeakageError is ProductionLeakageError
    df = panel()
    comp = fitted(df=df)
    prov = dict(GOOD)
    prov["aadt_fc"] = TemporalFeatureProvenance(
        feature_name="aadt_fc", observation_time="timestamp",
        available_at="aadt_fc_issued", source_type="forecast")
    compile_forecast(comp, df, provenance=prov)                       # record objects accepted


# ---------------------------------------------------------------------------
# cache keys, calendar-only specs and time zones
# ---------------------------------------------------------------------------
def test_snapshot_fingerprint_keys_issue_time_and_provenance():
    df = panel()
    comp = fitted(df=df)
    a = compile_forecast(comp, df).diagnostics["issue_time"]["snapshot_fingerprint"]
    b = comp.transform(future(df), forecast_issue_time=ISSUE + pd.Timedelta(minutes=30),
                       provenance=GOOD, unavailable_events="exclude"
                       ).diagnostics["issue_time"]["snapshot_fingerprint"]
    alt = {**GOOD, "aadt_fc": {"source_type": "observed", "available_at": "aadt_fc_issued"}}
    c = compile_forecast(comp, df, provenance=alt).diagnostics["issue_time"]["snapshot_fingerprint"]
    assert len({a, b, c}) == 3
    assert a != comp.schema_fingerprint_


def test_calendar_only_specs_need_no_provenance():
    df = panel()
    s = SpatialTemporalSpec(spatial=SpatialSpec(),
                            temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                                                  reference_origin="2024-01-01",
                                                  time_zone="Australia/Brisbane", trend="linear"))
    comp = SpatialTemporalCompiler(s).fit(history(df))
    d = comp.transform(future(df), forecast_issue_time=ISSUE)
    assert d.diagnostics["issue_time"]["validated_features"] == []


def test_aware_and_naive_issue_times_are_equivalent():
    df = panel()
    comp = fitted(df=df)
    naive = compile_forecast(comp, df)
    aware = comp.transform(future(df),
                           forecast_issue_time=ISSUE.tz_localize("Australia/Brisbane"),
                           provenance=GOOD, unavailable_events="exclude")
    np.testing.assert_array_equal(naive.X, aware.X)
    assert naive.diagnostics["issue_time"]["forecast_issue_time"] == \
        aware.diagnostics["issue_time"]["forecast_issue_time"] == "2024-01-07T13:00:00"


def test_provenance_requires_an_issue_time():
    df = panel()
    with pytest.raises(SpecificationError, match="without forecast_issue_time"):
        fitted(df=df).transform(future(df), provenance=GOOD)


def test_fitted_through_survives_serialisation():
    df = panel()
    comp = fitted(df=df)
    reloaded = SpatialTemporalCompiler.from_json(comp.to_json())
    assert reloaded.fitted_through_ == comp.fitted_through_ == "2024-01-07T13:00:00"
    np.testing.assert_array_equal(compile_forecast(reloaded, df).X, compile_forecast(comp, df).X)
