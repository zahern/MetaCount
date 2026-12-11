"""Tests for searchable, non-spline temporal functional forms.

The tests use synthetic panels with known phase, harmonic, lag and directed
neighbour effects.  They check recovery, reference coding, rank, strong
heredity, causal feature construction and exposure denominators.  Every result
here is synthetic; no empirical claim is made.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor.temporal_forms import (
    PHASE_LEVELS,
    TEMPORAL_STAGES,
    ExposureReport,
    IdentifiabilityReport,
    TemporalDesign,
    TemporalFormsConfig,
    build_temporal_forms,
    check_identifiability,
    enforce_strong_heredity,
    lagged_features,
    phase_contrasts,
    predicted_profile,
    spatial_lag_features,
    time_of_day_features,
    validate_exposure_counts,
)


def _panel(n_units=30, n_times=40, start=150, end=300, step=15):
    records = []
    for unit in range(n_units):
        for index in range(n_times):
            records.append({
                "unit": unit,
                "time": index * step,
                "event_start": start,
                "event_end": end,
                "issue_time": 10_000,
            })
    return pd.DataFrame(records)


def _poisson_fit(X, y, max_iter=100):
    beta = np.zeros(X.shape[1], dtype=float)
    beta[0] = np.log(max(float(np.mean(y)), 1e-6))
    for _ in range(max_iter):
        eta = X @ beta
        mu = np.exp(np.clip(eta, -30.0, 30.0))
        weight = np.maximum(mu, 1e-9)
        z = eta + (y - mu) / weight
        root = np.sqrt(weight)
        updated, *_ = np.linalg.lstsq(X * root[:, None], z * root, rcond=None)
        if float(np.max(np.abs(updated - beta))) < 1e-10:
            beta = updated
            break
        beta = updated
    return beta


# ---------------------------------------------------------------------------
# Event phase and reference coding
# ---------------------------------------------------------------------------

def test_phase_design_is_reference_coded_and_identifiable():
    frame = _panel(n_units=4, n_times=30)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    assert design.columns == ["phase_during", "phase_post"]
    assert design.rank == 3
    assert design.references["phase_reference"] == "pre"

    matrix = design.matrix()
    assert matrix.shape == (len(frame), 3)
    phase = design.frame["event_phase"].to_numpy()
    assert np.all(matrix[phase == "pre", 1:] == 0.0)
    assert np.all(matrix[phase == "during", 1] == 1.0)
    assert np.all(matrix[phase == "during", 2] == 0.0)
    assert np.all(matrix[phase == "post", 2] == 1.0)
    assert not any("spline" in column.lower() for column in design.columns)


def test_phase_effects_are_recovered_from_synthetic_counts():
    frame = _panel(n_units=40, n_times=60)
    rng = np.random.default_rng(11)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
    ))
    phase = design.frame["event_phase"].to_numpy()
    linear = 0.3 + 0.6 * (phase == "during") - 0.5 * (phase == "post")
    y = rng.poisson(np.exp(linear))
    beta = _poisson_fit(design.matrix(), y)
    recovered = np.exp(beta[1:])
    np.testing.assert_allclose(recovered, [np.exp(0.6), np.exp(-0.5)], rtol=0.12)

    table = phase_contrasts(design, beta)
    assert table.loc[table["phase"] == "during", "ratio"].iloc[0] == pytest.approx(
        recovered[0]
    )
    assert table.loc[table["phase"] == "post", "ratio"].iloc[0] == pytest.approx(
        recovered[1]
    )


def test_finish_time_must_be_available_at_issue_time():
    frame = pd.DataFrame({
        "time": [0, 100, 200, 300, 400],
        "event_start": [100] * 5,
        "event_end": [300] * 5,
        "issue_time": [200] * 5,
    })
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    assert design.frame["event_phase"].tolist() == [
        "pre", "during", "during", "during", "during"
    ]
    assert design.frame["event_finish_known"].tolist() == [0.0] * 5
    assert design.frame["event_rel_end"].isna().all()
    assert (design.frame["phase_post"] == 0.0).all()

    known = frame.copy()
    known["issue_time"] = 350
    design = build_temporal_forms(known, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    assert design.frame["event_phase"].tolist() == [
        "pre", "during", "during", "post", "post"
    ]
    assert design.frame["event_rel_end"].tolist() == [-300, -200, -100, 0, 100]

    missing_finish = frame.copy()
    missing_finish["event_end"] = np.nan
    design = build_temporal_forms(missing_finish, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
    ))
    assert design.frame["event_phase"].tolist() == [
        "pre", "during", "during", "during", "during"
    ]
    assert (design.frame["phase_post"] == 0.0).all()


def test_linear_relative_event_time_is_in_hours():
    frame = _panel(n_units=2, n_times=10)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        include_linear_event_time=True,
    ))
    column = "event_rel_start_hours"
    assert column in design.columns
    assert design.frame.loc[frame["time"] == frame["event_start"], column].eq(0.0).all()
    assert design.frame[column].min() < 0.0


# ---------------------------------------------------------------------------
# Time of day and harmonics
# ---------------------------------------------------------------------------

def test_fifteen_minute_bins_have_a_reference_and_full_rank():
    minutes = np.tile(np.arange(0, 1440, 15), 3)
    frame = pd.DataFrame({"time": minutes})
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        time_of_day_bins=96,
        time_of_day_reference=0,
    ))
    assert len(design.columns) == 95
    assert "tod_00" not in design.columns
    assert design.rank == 96
    assert design.metadata["time_of_day"]["reference_label"] == "00:00"
    reference_rows = design.frame["time"] == 0
    assert np.all(design.matrix()[reference_rows.to_numpy(), 1:] == 0.0)
    assert design.frame.loc[design.frame["time"] == 15, "tod_01"].eq(1.0).all()
    assert design.frame["tod_01"].sum() == 3


def test_daily_harmonics_recover_amplitude_and_period():
    minutes = np.tile(np.arange(0, 1440, 15), 60)
    frame = pd.DataFrame({"time": minutes})
    rng = np.random.default_rng(7)
    angle = 2.0 * np.pi * minutes / 1440.0
    linear = 0.2 + 0.5 * np.sin(angle) + 0.3 * np.cos(angle)
    y = rng.poisson(np.exp(linear))
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        harmonics=1,
    ))
    assert design.columns == ["harmonic_sin_1", "harmonic_cos_1"]
    assert design.metadata["harmonics"]["period_minutes"] == 1440.0
    beta = _poisson_fit(design.matrix(), y)
    np.testing.assert_allclose(beta[1:], [0.5, 0.3], atol=0.08)
    amplitude = float(np.hypot(beta[1], beta[2]))
    assert amplitude == pytest.approx(float(np.hypot(0.5, 0.3)), abs=0.08)


# ---------------------------------------------------------------------------
# Segment interactions and strong heredity
# ---------------------------------------------------------------------------

def test_segment_interactions_record_and_restore_parent_terms():
    frame = _panel(n_units=30, n_times=40)
    frame["segment"] = np.repeat(["A", "B", "C"], len(frame) // 3)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        segment_col="segment",
        segment_interactions=True,
        interaction_time_columns=("phase_during",),
    ))
    child = "phase_during__x__segment_B"
    assert child in design.columns
    assert design.parents[child] == ("phase_during", "segment_B")
    assert design.with_heredity([child]) == [
        "phase_during", "segment_B", child
    ]
    repaired = design.repair([child])
    assert repaired == ["phase_during", "segment_B", child]
    assert design.repair(["AADT"]) == ["AADT"]
    assert design.repair([child, "AADT"]) == [
        "phase_during", "segment_B", child, "AADT"
    ]
    assert design.rank == len(design.columns) + 1
    assert design.dropped == {}


def test_interaction_with_an_empty_cell_is_dropped():
    records = []
    for unit in range(30):
        for index in range(20):
            records.append({
                "unit": unit,
                "time": index * 15,
                "event_start": 100,
                "event_end": 200,
                "segment": "A" if unit % 2 else "B",
            })
    frame = pd.DataFrame(records)
    extra = frame.copy()
    extra["segment"] = "C"
    extra["time"] = np.tile(np.arange(100, 200, 5), 30)
    frame = pd.concat([frame, extra], ignore_index=True)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        segment_col="segment",
        segment_interactions=True,
        interaction_time_columns=("phase_post",),
    ))
    assert "phase_post__x__segment_C" in design.dropped
    assert design.dropped["phase_post__x__segment_C"] == "constant"
    assert "phase_post__x__segment_C" not in design.columns
    assert design.rank == len(design.columns) + 1


def test_many_segment_levels_collapse_into_other():
    frame = _panel(n_units=60, n_times=12)
    frame["segment"] = np.repeat(list("ABCDEF"), len(frame) // 6)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        segment_col="segment",
        segment_interactions=True,
        interaction_time_columns=("phase_during",),
        max_interaction_levels=3,
    ))
    metadata = design.metadata["segment_interactions"]
    assert metadata["levels"] == ["A", "B", "__other"]
    assert set(metadata["collapsed_levels"]) == {"C", "D", "E", "F"}
    assert "segment_other" in design.columns
    assert design.frame.loc[frame["segment"].isin(list("CDEF")), "segment_other"].eq(1.0).all()


# ---------------------------------------------------------------------------
# Causal lags and directed neighbours
# ---------------------------------------------------------------------------

def _lag_frame():
    rng = np.random.default_rng(3)
    records = []
    for unit in ("U1", "U2"):
        for time in range(10):
            records.append({
                "unit": unit,
                "time": time,
                "y": float(rng.integers(0, 20)),
                "exposure": float(rng.integers(1, 50)),
            })
    return pd.DataFrame(records)


def test_lags_only_use_past_outcomes():
    frame = _lag_frame()
    config = TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        lag_unit_col="unit",
        lag_columns=("y", "exposure"),
        lags=(1, 2),
        rolling_windows=(3,),
    )
    design = build_temporal_forms(frame, config)
    assert "y__lag1" in design.columns
    assert "exposure__roll3" in design.columns
    first_unit = design.frame["unit"] == "U1"
    assert np.isnan(design.frame.loc[first_unit & (design.frame["time"] == 0), "y__lag1"]).all()
    y0 = frame.loc[(frame["unit"] == "U1") & (frame["time"] == 0), "y"].item()
    y1 = frame.loc[(frame["unit"] == "U1") & (frame["time"] == 1), "y"].item()
    y2 = frame.loc[(frame["unit"] == "U1") & (frame["time"] == 2), "y"].item()
    assert design.frame.loc[first_unit & (design.frame["time"] == 1), "y__lag1"].item() == y0
    assert design.frame.loc[first_unit & (design.frame["time"] == 2), "y__lag2"].item() == y0
    assert design.frame.loc[first_unit & (design.frame["time"] == 3), "y__roll3"].item() == (y0 + y1 + y2) / 3.0

    changed = frame.copy()
    changed.loc[changed["time"] == 9, "y"] = 999.0
    changed_design = build_temporal_forms(changed, config)
    assert design.frame["y__lag1"].equals(changed_design.frame["y__lag1"])
    assert design.frame["y__roll3"].equals(changed_design.frame["y__roll3"])

    later = pd.concat([
        changed,
        pd.DataFrame({
            "unit": ["U1", "U2"],
            "time": [10, 10],
            "y": [999.0, 999.0],
            "exposure": [100.0, 100.0],
        }),
    ], ignore_index=True)
    later_design = build_temporal_forms(later, config)
    assert later_design.frame.loc[
        (later_design.frame["unit"] == "U1") & (later_design.frame["time"] == 10),
        "y__lag1",
    ].item() == 999.0


def test_lags_stop_at_issue_time():
    frame = pd.DataFrame({
        "unit": ["U1"] * 6,
        "time": np.arange(6, dtype=float),
        "issue_time": [2.0] * 6,
        "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    out, columns, metadata = lagged_features(
        frame,
        unit_col="unit",
        time_col="time",
        columns=("y",),
        lags=(1, 2),
        rolling_windows=(3,),
        issue_time_col="issue_time",
    )
    assert columns == ["y__lag1", "y__lag2", "y__roll3"]
    by_time = out.set_index("time")
    assert by_time.loc[3.0, "y__lag1"] == 30.0
    assert np.isnan(by_time.loc[4.0, "y__lag1"])
    assert by_time.loc[4.0, "y__lag2"] == 30.0
    assert by_time.loc[3.0, "y__roll3"] == 20.0
    assert np.isnan(by_time.loc[4.0, "y__roll3"])
    assert metadata["issue_time_checked"] is True
    assert metadata["issue_time_missing"] == 0


def test_lags_use_each_rows_issue_time():
    frame = pd.DataFrame({
        "unit": ["U1"] * 6 + ["U2"] * 6,
        "time": list(np.arange(6, dtype=float)) * 2,
        "issue_time": [2.0] * 6 + [3.0] * 6,
        "y": list(np.arange(10.0, 16.0)) + list(np.arange(20.0, 26.0)),
    })
    out, _, _ = lagged_features(
        frame,
        unit_col="unit",
        time_col="time",
        columns=("y",),
        lags=(1,),
        issue_time_col="issue_time",
    )
    u1 = out[out["unit"] == "U1"].set_index("time")
    u2 = out[out["unit"] == "U2"].set_index("time")
    assert u1.loc[3.0, "y__lag1"] == 12.0
    assert np.isnan(u1.loc[4.0, "y__lag1"])
    assert u2.loc[4.0, "y__lag1"] == 23.0


def test_duplicate_unit_time_keys_are_rejected():
    frame = _lag_frame()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate unit-time"):
        lagged_features(
            frame, unit_col="unit", time_col="time", columns=["y"], lags=(1,)
        )


def test_directed_upstream_lag_does_not_read_downstream():
    records = []
    for unit, offset in (("A", 0.0), ("B", 10.0), ("C", 100.0)):
        for time in range(5):
            records.append({"unit": unit, "time": time, "y": offset + time})
    frame = pd.DataFrame(records)
    upstream = {"B": ["A"], "C": ["B"]}
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream=upstream,
        spatial_lags=(1,),
    ))
    column = "y__upstream_lag1"
    assert design.columns == [column]
    value = design.frame.loc[
        (design.frame["unit"] == "B") & (design.frame["time"] == 1), column
    ].item()
    assert value == 0.0
    assert design.frame.loc[design.frame["unit"] == "A", column].isna().all()
    assert design.frame.loc[
        (design.frame["unit"] == "C") & (design.frame["time"] == 1), column
    ].item() == 10.0

    changed = frame.copy()
    changed.loc[changed["unit"] == "C", "y"] = 999.0
    changed_design = build_temporal_forms(changed, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream=upstream,
        spatial_lags=(1,),
    ))
    b_rows = design.frame["unit"] == "B"
    assert design.frame.loc[b_rows, column].equals(changed_design.frame.loc[b_rows, column])

    same_bucket = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream=upstream,
        spatial_lags=(0,),
        include_same_bucket_spatial=True,
    ))
    assert same_bucket.frame.loc[
        (same_bucket.frame["unit"] == "B") & (same_bucket.frame["time"] == 1), "y__upstream"
    ].item() == 1.0


def _relative_clock_panel():
    records = []
    for time in range(6):
        clock = 1000.0 + 10.0 * time
        records.append({
            "unit": "A", "rel": float(time), "clock": clock,
            "issue_time": 1015.0, "y": float(time),
        })
        records.append({
            "unit": "B", "rel": float(time), "clock": clock,
            "issue_time": 1015.0, "y": 100.0 + time,
        })
    return pd.DataFrame(records)


def _two_unit_panel():
    records = []
    for time in range(6):
        records.append({
            "unit": "A", "time": float(time), "issue_time": 2.0, "y": float(time)
        })
        records.append({
            "unit": "B", "time": float(time), "issue_time": 2.0,
            "y": 100.0 + time,
        })
    return pd.DataFrame(records)


def test_spatial_lags_stop_at_issue_time():
    frame = _two_unit_panel()
    out, columns, metadata = spatial_lag_features(
        frame,
        unit_col="unit",
        time_col="time",
        columns=("y",),
        upstream={"B": ["A"]},
        lags=(1,),
        issue_time_col="issue_time",
    )
    assert columns == ["y__upstream_lag1"]
    b_rows = out[out["unit"] == "B"].set_index("time")
    assert b_rows.loc[3.0, "y__upstream_lag1"] == 2.0
    assert np.isnan(b_rows.loc[4.0, "y__upstream_lag1"])
    assert metadata["issue_time_checked"] is True

    same, same_columns, _ = spatial_lag_features(
        frame,
        unit_col="unit",
        time_col="time",
        columns=("y",),
        upstream={"B": ["A"]},
        lags=(0,),
        include_same_bucket=True,
        issue_time_col="issue_time",
    )
    assert same_columns == ["y__upstream"]
    same_b_rows = same[same["unit"] == "B"].set_index("time")
    assert same_b_rows.loc[2.0, "y__upstream"] == 2.0
    assert np.isnan(same_b_rows.loc[3.0, "y__upstream"])


def test_build_temporal_forms_enforces_issue_time_for_causal_features():
    frame = _two_unit_panel()
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_time_col="time",
        lag_issue_time_col="issue_time",
        lag_columns=("y",),
        lags=(1,),
        spatial_unit_col="unit",
        spatial_time_col="time",
        spatial_issue_time_col="issue_time",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    ))
    assert "y__lag1" in design.columns
    assert "y__upstream_lag1" in design.columns
    b_rows = design.frame[design.frame["unit"] == "B"].set_index("time")
    assert b_rows.loc[3.0, "y__lag1"] == 102.0
    assert np.isnan(b_rows.loc[4.0, "y__lag1"])
    assert b_rows.loc[3.0, "y__upstream_lag1"] == 2.0
    assert np.isnan(b_rows.loc[4.0, "y__upstream_lag1"])
    assert design.metadata["lags"]["issue_time_checked"] is True
    assert design.metadata["spatial_lags"]["issue_time_checked"] is True
    assert design.metadata["retrospective"] is False


def test_relative_target_lag_uses_clock_source_axis():
    design = build_temporal_forms(_relative_clock_panel(), TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_time_col="clock",
        lag_issue_time_col="issue_time",
        lag_columns=("y",),
        lags=(1,),
        check_rank=False,
    ))
    b_rows = design.frame[design.frame["unit"] == "B"].set_index("rel")
    assert b_rows.loc[2.0, "y__lag1"] == 101.0
    assert np.isnan(b_rows.loc[3.0, "y__lag1"])


def test_relative_target_spatial_uses_clock_source_axis():
    design = build_temporal_forms(_relative_clock_panel(), TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        spatial_unit_col="unit",
        spatial_time_col="clock",
        spatial_issue_time_col="issue_time",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    ))
    b_rows = design.frame[design.frame["unit"] == "B"].set_index("rel")
    assert b_rows.loc[2.0, "y__upstream_lag1"] == 1.0
    assert np.isnan(b_rows.loc[3.0, "y__upstream_lag1"])


def test_lag_source_axis_without_issue_axis_fails_closed():
    config = TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_time_col="rel",
        lag_columns=("y",),
        lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="lag_issue_time_col"):
        build_temporal_forms(_relative_clock_panel(), config)


def test_untyped_source_axis_fails_closed():
    config = TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_time_col="clock",
        lag_columns=("y",),
        lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="lag_issue_time_col"):
        build_temporal_forms(_relative_clock_panel(), config)


def test_spatial_source_axis_without_issue_axis_fails_closed():
    config = TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        spatial_unit_col="unit",
        spatial_time_col="rel",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="spatial_issue_time_col"):
        build_temporal_forms(_relative_clock_panel(), config)


def test_lag_source_time_is_required_when_issue_time_is_set():
    config = TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_columns=("y",),
        lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="lag_time_col"):
        build_temporal_forms(_relative_clock_panel(), config)


def test_spatial_source_time_is_required_when_issue_time_is_set():
    config = TemporalFormsConfig(
        time_col="rel",
        include_phase=False,
        issue_time_col="issue_time",
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="spatial_time_col"):
        build_temporal_forms(_relative_clock_panel(), config)


def test_time_of_day_column_does_not_set_causal_source_axis():
    frame = _relative_clock_panel().rename(
        columns={"rel": "abs_min", "clock": "tod_min"}
    )
    lag_config = TemporalFormsConfig(
        time_col="abs_min",
        time_of_day_col="tod_min",
        include_phase=False,
        issue_time_col="issue_time",
        lag_unit_col="unit",
        lag_columns=("y",),
        lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="lag_time_col"):
        build_temporal_forms(frame, lag_config)

    spatial_config = TemporalFormsConfig(
        time_col="abs_min",
        time_of_day_col="tod_min",
        include_phase=False,
        issue_time_col="issue_time",
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    )
    with pytest.raises(ValueError, match="spatial_time_col"):
        build_temporal_forms(frame, spatial_config)


def test_causal_build_without_issue_time_is_marked_retrospective():
    design = build_temporal_forms(_two_unit_panel(), TemporalFormsConfig(
        time_col="time",
        include_phase=False,
        lag_unit_col="unit",
        lag_columns=("y",),
        lags=(1,),
        spatial_unit_col="unit",
        spatial_columns=("y",),
        spatial_upstream={"B": ["A"]},
        spatial_lags=(1,),
        check_rank=False,
    ))
    assert design.metadata["retrospective"] is True
    assert design.metadata["forecast_mode"] == "retrospective_causal"
    assert design.metadata["lags"]["issue_time_checked"] is False
    assert design.metadata["spatial_lags"]["issue_time_checked"] is False


def test_spatial_map_rejects_self_loops_and_unknown_units():
    frame = _lag_frame()
    with pytest.raises(ValueError, match="own upstream"):
        spatial_lag_features(
            frame, unit_col="unit", time_col="time", columns=["y"],
            upstream={"U1": ["U1"]},
        )
    with pytest.raises(ValueError, match="not in the data"):
        spatial_lag_features(
            frame, unit_col="unit", time_col="time", columns=["y"],
            upstream={"U1": ["U3"]},
        )


# ---------------------------------------------------------------------------
# Exposure denominators
# ---------------------------------------------------------------------------

def test_exposure_report_distinguishes_missing_from_observed_zero():
    frame = pd.DataFrame({
        "segment": ["A", "A", "B"],
        "time": [0, 1, 0],
        "eligible": [10.0, 0.0, 5.0],
        "speeding": [2.0, 0.0, 0.0],
        "episodes": [1.0, 0.0, 0.0],
    })
    report = validate_exposure_counts(
        frame,
        eligible_col="eligible",
        speeding_col="speeding",
        episode_col="episodes",
        key_cols=("segment", "time"),
    )
    assert isinstance(report, ExposureReport)
    assert report.n_rows == 3
    assert report.eligible_total == 15.0
    assert report.speeding_total == 2.0
    assert report.episode_total == 1.0
    assert report.speeding_rate == pytest.approx(2.0 / 15.0)
    assert report.missing == {"eligible": 0, "speeding": 0, "episodes": 0}
    assert report.observed_zeros["eligible"] == 1
    assert report.observed_zeros["speeding"] == 2

    missing = frame.copy()
    missing.loc[0, "eligible"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        validate_exposure_counts(
            missing, eligible_col="eligible", speeding_col="speeding"
        )
    report = validate_exposure_counts(
        missing, eligible_col="eligible", speeding_col="speeding", strict_missing=False
    )
    assert report.missing["eligible"] == 1


def test_exposure_rejects_speeding_above_eligible_and_duplicate_keys():
    frame = pd.DataFrame({
        "segment": ["A", "A"],
        "time": [0, 1],
        "eligible": [5.0, 4.0],
        "speeding": [6.0, 1.0],
    })
    with pytest.raises(ValueError, match="exceed"):
        validate_exposure_counts(frame, eligible_col="eligible", speeding_col="speeding")
    frame["speeding"] = [1.0, 1.0]
    with pytest.raises(ValueError, match="distinct"):
        validate_exposure_counts(
            frame, eligible_col="eligible", speeding_col="eligible"
        )
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate segment-time"):
        validate_exposure_counts(
            duplicate,
            eligible_col="eligible",
            speeding_col="speeding",
            key_cols=("segment", "time"),
        )


# ---------------------------------------------------------------------------
# Rank and effect summaries
# ---------------------------------------------------------------------------

def test_rank_check_names_constant_and_dependent_columns():
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [2.0, 4.0, 6.0, 8.0],
        "constant": [1.0, 1.0, 1.0, 1.0],
    })
    report = check_identifiability(frame, ["a", "b", "constant"])
    assert isinstance(report, IdentifiabilityReport)
    assert report.constant == ("constant",)
    assert "b" in report.dependent
    assert report.ok is False
    assert report.rank == 2


def test_phase_contrasts_report_ratio_and_interval():
    frame = _panel(n_units=4, n_times=30)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
    ))
    beta = {"phase_during": np.log(2.0), "phase_post": np.log(0.5)}
    covariance = {
        "phase_during": {"phase_during": 0.01},
        "phase_post": {"phase_post": 0.01},
    }
    table = phase_contrasts(design, beta, covariance=covariance)
    during = table.loc[table["phase"] == "during"].iloc[0]
    post = table.loc[table["phase"] == "post"].iloc[0]
    assert during["ratio"] == pytest.approx(2.0)
    assert during["ci_lower"] < 2.0 < during["ci_upper"]
    assert 0.0 <= during["p_value"] <= 1.0
    assert post["ratio"] == pytest.approx(0.5)


def test_predicted_profile_returns_rates_and_ratios():
    frame = _panel(n_units=4, n_times=30)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    beta = {"Intercept": 0.5, "phase_during": 0.4, "phase_post": -0.2}
    profile = predicted_profile(design, beta, link="log")
    assert len(profile) == len(design.frame)
    assert np.all(profile["response"] > 0.0)
    assert profile["ratio"].iloc[0] == pytest.approx(1.0)
    assert set(["eta", "std_error", "ci_lower", "ci_upper", "ratio", "link"]).issubset(
        profile.columns
    )

    probability = predicted_profile(design, beta, link="logit")
    assert np.all((probability["response"] > 0.0) & (probability["response"] < 1.0))

    slope_covariance = np.eye(len(design.columns)) * 0.01
    with_covariance = predicted_profile(design, beta, covariance=slope_covariance)
    assert np.isfinite(with_covariance["std_error"]).all()


def test_no_spline_candidate_is_created():
    frame = _panel(n_units=4, n_times=20)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        time_of_day_bins=4,
        harmonics=2,
        segment_col="unit",
        segment_interactions=True,
    ))
    stage_text = " ".join(TEMPORAL_STAGES.values()).lower()
    assert "spline" not in stage_text
    assert not any("spline" in column.lower() for column in design.columns)
    assert PHASE_LEVELS == ("pre", "during", "post")


def test_package_exports_the_temporal_api():
    import metacountregressor as package

    assert package.build_temporal_forms is build_temporal_forms
    assert package.TemporalFormsConfig is TemporalFormsConfig
    assert package.TemporalDesign is TemporalDesign
    assert package.validate_exposure_counts is validate_exposure_counts
    assert package.check_identifiability is check_identifiability
    assert package.phase_contrasts is phase_contrasts

def test_phase_contrast_maps_the_right_column_when_a_level_is_absent():
    frame = _panel(n_units=10, n_times=30)
    frame = frame[frame["time"] <= 150].copy()
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
    ))
    assert design.columns == ["phase_during"]
    table = phase_contrasts(design, {"phase_during": 0.4})
    assert table["phase"].tolist() == ["during"]
    assert table["ratio"].iloc[0] == pytest.approx(np.exp(0.4))


def test_road_class_interactions_are_available():
    frame = _panel(n_units=20, n_times=30)
    frame["road_class"] = np.where(frame["unit"] % 2 == 0, "R1", "R2")
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        road_class_col="road_class",
        road_class_interactions=True,
        interaction_time_columns=("phase_during",),
    ))
    child = "phase_during__x__road_class_R2"
    assert child in design.parents
    assert design.parents[child] == ("phase_during", "road_class_R2")
    assert design.with_heredity([child]) == [
        "phase_during", "road_class_R2", child
    ]

def test_missing_event_time_is_rejected():
    frame = pd.DataFrame({"time": [0.0, np.nan], "event_start": [0.0, 0.0]})
    with pytest.raises(ValueError, match="time column has 1 missing"):
        build_temporal_forms(frame, TemporalFormsConfig(
            time_col="time",
            event_start_col="event_start",
        ))


def test_interaction_reference_is_deterministic_under_row_shuffle():
    frame = _panel(n_units=30, n_times=20)
    frame["segment"] = np.repeat(["A", "B", "C"], 200)
    config = TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        segment_col="segment",
        segment_interactions=True,
        interaction_time_columns=("phase_during",),
    )
    first = build_temporal_forms(frame, config)
    shuffled = frame.sample(frac=1.0, random_state=42).reset_index(drop=True)
    second = build_temporal_forms(shuffled, config)
    assert first.columns == second.columns
    assert first.references["segment_reference"] == "A"


def test_custom_phase_labels_are_supported():
    frame = _panel(n_units=10, n_times=30)
    design = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        phase_levels=("before", "active", "after"),
        phase_reference="before",
    ))
    assert design.columns == ["phase_active", "phase_after"]
    table = phase_contrasts(design, {"phase_active": 0.2})
    assert table["phase"].tolist() == ["active", "after"]
    active = table.loc[table["phase"] == "active", "ratio"].iloc[0]
    assert active == pytest.approx(np.exp(0.2))


def test_exposure_rate_uses_paired_observed_rows():
    frame = pd.DataFrame({
        "eligible": [0.0, np.nan, 5.0],
        "speeding": [0.0, 1.0, 2.0],
    })
    report = validate_exposure_counts(
        frame,
        eligible_col="eligible",
        speeding_col="speeding",
        strict_missing=False,
    )
    assert report.speeding_rate == pytest.approx(2.0 / 5.0)
    assert report.n_paired_rows == 2


def test_exposure_rejects_repeated_gps_traversals():
    frame = pd.DataFrame({
        "eligible": [5.0, 5.0, 5.0],
        "speeding": [1.0, 1.0, 1.0],
        "traversal_id": [1, 1, 2],
        "vehicle_id": ["V1", "V1", "V2"],
    })
    with pytest.raises(ValueError, match="duplicate traversal"):
        validate_exposure_counts(
            frame,
            eligible_col="eligible",
            speeding_col="speeding",
            traversal_id_col="traversal_id",
        )
    frame["traversal_id"] = [1, 2, 3]
    report = validate_exposure_counts(
        frame,
        eligible_col="eligible",
        speeding_col="speeding",
        traversal_id_col="traversal_id",
        vehicle_id_col="vehicle_id",
    )
    assert report.n_unique_traversals == 3
    assert report.n_unique_vehicles == 2


def test_time_of_day_prediction_grid_can_omit_reference():
    frame = pd.DataFrame({"time": [15.0, 30.0]})
    _, columns, metadata = time_of_day_features(
        frame,
        minute_col="time",
        bins=96,
        reference=0,
        require_reference=False,
    )
    assert metadata["reference_present"] is False
    assert "tod_01" in columns

def test_forecast_mode_distinguishes_pre_event_and_rolling():
    frame = _panel(n_units=4, n_times=20)
    frame["issue_time"] = 0
    pre_event = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    assert pre_event.metadata["forecast_mode"] == "pre_event"
    assert pre_event.metadata["finish_time_checked"] is True

    frame["issue_time"] = 10_000
    rolling = build_temporal_forms(frame, TemporalFormsConfig(
        time_col="time",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
    ))
    assert rolling.metadata["forecast_mode"] == "rolling"

def test_real_search_selection_respects_strong_heredity(tmp_path, monkeypatch):
    """A real ExperimentBuilder search cannot keep an orphan interaction.

    The warm start contains the interaction and both parents, so the selected
    model is expected to keep all three.  The hand-built orphan decision is
    rejected by the evaluator, and the search's repair path drops an active
    child when a parent is missing.
    """
    from metacountregressor import ExperimentBuilder, ModelConstraints
    from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing

    rng = np.random.default_rng(5)
    n = 60
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    interaction = x * z
    linear = 0.2 + 0.4 * x + 0.3 * z + 0.8 * interaction
    y = rng.poisson(np.exp(linear))
    frame = pd.DataFrame({
        "ID": np.arange(n),
        "Y": y,
        "OFFSET": np.zeros(n),
        "x": x,
        "z": z,
        "x_z": interaction,
    })
    builder = ExperimentBuilder(
        df=frame, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    constraints = ModelConstraints().strong_heredity(("x_z", "x", "z"))
    evaluator = builder.build_evaluator(
        variables=["x", "z", "x_z"],
        constraints=constraints,
        max_latent_classes=1,
        R=3,
        default_roles=[0, 1],
    )
    assert evaluator.strong_heredity == {"x_z": ("x", "z")}

    orphan = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)
    assert evaluator.build_spec(orphan) is None
    assert "strong heredity" in evaluator.last_rejection_reason

    solver = AdvancedSimulatedAnnealing(
        evaluator=evaluator,
        dimension=7,
        max_iter=1,
    )
    repaired = solver.repair(orphan.copy())
    assert repaired[0] == 0 and repaired[1] == 0 and repaired[2] == 0

    monkeypatch.chdir(tmp_path)
    full = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    result = builder.run(
        evaluator,
        algo="sa",
        max_iter=1,
        seed=0,
        refit=False,
        n_starts=1,
        init_solutions=[full],
    )
    best = np.asarray(result["best_solution"], dtype=int)
    spec = evaluator.build_spec(best)
    assert spec is not None
    # The selected search result must satisfy the heredity invariant.  The
    # search may drop the interaction, but it must never keep it orphaned.
    assert best[2] == 0 or (best[0] != 0 and best[1] != 0)
    if "x_z" in spec["fixed_terms"]:
        assert "x" in spec["fixed_terms"]
        assert "z" in spec["fixed_terms"]


def test_genetic_algorithm_repair_drops_orphan_interaction():
    from metacountregressor.genetic_algorithm import GeneticAlgorithmSearch

    class _FakeEvaluator:
        vars = ["x", "z", "x_z"]
        allowed_roles = {name: [0, 1] for name in vars}
        max_latent_classes = 1
        mutual_exclusion = None
        strong_heredity = {"x_z": ("x", "z")}

    orphan = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)
    ga = GeneticAlgorithmSearch(
        evaluator=_FakeEvaluator(),
        dimension=7,
        population_size=4,
        max_iter=0,
        min_active=1,
        init_solutions=[orphan],
    )
    assert ga.init_solutions[0][:3].tolist() == [0, 0, 0]
    repaired = ga.repair(orphan)
    assert repaired[:3].tolist() == [0, 0, 0]

    full = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    assert ga.repair(full)[:3].tolist() == [1, 1, 1]
