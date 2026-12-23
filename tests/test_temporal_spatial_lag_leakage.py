"""Causal temporal lag and directed spatial lag leakage tests (issue #53 C/D)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.temporal_families import (
    TemporalFeatureProvenance,
    TemporalSpec,
    fit_temporal_model,
)
from metacountregressor.temporal_forms import (
    lagged_features,
    spatial_lag_features,
)

ISSUE_TIME = 45.0
TIME_STEP = 15.0
EVENT_START = pd.Timestamp("2026-01-03 12:00:00")
ISSUE_TIMESTAMP = EVENT_START + pd.Timedelta(minutes=ISSUE_TIME)


def _lag_frame(values) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit": ["S"] * len(values),
            "time": np.arange(len(values), dtype=float) * TIME_STEP,
            "speeding": np.asarray(values, dtype=float),
            "issue_time": [ISSUE_TIME] * len(values),
        }
    )


def _by_time(out: pd.DataFrame) -> pd.DataFrame:
    return out.set_index("time").sort_index()


def test_causal_lags_stop_at_issue_time_and_ignore_future_outcomes():
    frame = _lag_frame([2, 4, 6, 8, 10, 12])
    kwargs = {
        "unit_col": "unit",
        "time_col": "time",
        "columns": ["speeding"],
        "lags": (1, 2, 3),
        "rolling_windows": (3,),
        "issue_time_col": "issue_time",
    }
    out, columns, metadata = lagged_features(frame, **kwargs)
    assert columns == [
        "speeding__lag1",
        "speeding__lag2",
        "speeding__lag3",
        "speeding__roll3",
    ]
    assert metadata["issue_time_checked"] is True
    assert metadata["issue_time_missing"] == 0
    assert metadata["lags"] == [1, 2, 3]
    assert metadata["rolling_windows"] == [3]

    indexed = _by_time(out)
    # Issue time follows the fourth observation at time 45.  The next bucket
    # at time 60 may use values 8, 6 and 4, but never future values 10 or 12.
    target = indexed.loc[60.0]
    assert target["speeding__lag1"] == 8.0
    assert target["speeding__lag2"] == 6.0
    assert target["speeding__lag3"] == 4.0
    assert target["speeding__roll3"] == pytest.approx(6.0)
    assert target["speeding__lag1"] not in (10.0, 12.0)
    assert target["speeding__lag2"] not in (10.0, 12.0)
    assert target["speeding__lag3"] not in (10.0, 12.0)
    assert target["speeding__roll3"] not in (10.0, 12.0)

    # Multi-step direct target at time 75 has only observed history at the
    # issue time: lag 1 is missing and lags 2/3 use 8 and 6.  Future actuals
    # 10 and 12 are excluded rather than substituted for missing history.
    multi_step = indexed.loc[75.0]
    assert pd.isna(multi_step["speeding__lag1"])
    assert multi_step["speeding__lag2"] == 8.0
    assert multi_step["speeding__lag3"] == 6.0
    assert pd.isna(multi_step["speeding__roll3"])

    # Missing history stays NaN; observed zeros are not used as fill values.
    assert pd.isna(indexed.loc[0.0, "speeding__lag1"])
    assert pd.isna(indexed.loc[15.0, "speeding__lag2"])
    assert pd.isna(indexed.loc[30.0, "speeding__lag3"])
    assert metadata["missing_by_column"] == {
        "speeding__lag1": 2,
        "speeding__lag2": 2,
        "speeding__lag3": 3,
        "speeding__roll3": 4,
    }

    # Perturbing every outcome after the issue time must not change features.
    perturbed = frame.copy()
    late = perturbed["time"] > ISSUE_TIME
    perturbed.loc[late, "speeding"] = [999.0, 1000.0]
    changed_out, changed_columns, changed_metadata = lagged_features(
        perturbed, **kwargs
    )
    assert changed_columns == columns
    assert changed_metadata["missing_by_column"] == metadata[
        "missing_by_column"
    ]
    pd.testing.assert_frame_equal(
        out[columns], changed_out[columns], check_exact=True
    )
    assert (
        _by_time(changed_out).loc[60.0, "speeding__lag1"] == 8.0
    )

    # Non-positive lags are rejected: a contemporaneous lag is not causal.
    for invalid_lags in ((0,), (-1,), (1, 0)):
        with pytest.raises(ValueError, match="positive|causal"):
            lagged_features(
                frame,
                unit_col="unit",
                time_col="time",
                columns=["speeding"],
                lags=invalid_lags,
                issue_time_col="issue_time",
            )
    with pytest.raises(ValueError, match="at least one"):
        lagged_features(
            frame,
            unit_col="unit",
            time_col="time",
            columns=["speeding"],
            lags=(),
            issue_time_col="issue_time",
        )

    # A missing issue time masks all lags and rolling summaries for that row.
    missing_issue = frame.copy()
    missing_issue.loc[missing_issue["time"] == 60.0, "issue_time"] = np.nan
    masked_out, _, masked_metadata = lagged_features(missing_issue, **kwargs)
    assert masked_metadata["issue_time_missing"] == 1
    masked_target = _by_time(masked_out).loc[60.0]
    assert masked_target[columns].isna().all()


def test_recursive_forecast_uses_earlier_predictions_not_future_actuals():
    # At the recursive second step the time-60 value is the h=1 prediction
    # (9.5), not the observed outcome (10.0).  Future actual outcomes live in
    # a separate column and must never enter the lag design.
    recursive_source = pd.DataFrame(
        {
            "unit": ["S"] * 6,
            "time": np.arange(6, dtype=float) * TIME_STEP,
            "speeding": [2.0, 4.0, 6.0, 8.0, 9.5, np.nan],
            "actual_speeding": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "issue_time": [45.0, 45.0, 45.0, 45.0, 45.0, 60.0],
        }
    )
    out, columns, metadata = lagged_features(
        recursive_source,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        lags=(1, 2, 3),
        issue_time_col="issue_time",
    )
    indexed = _by_time(out)
    first_step = indexed.loc[60.0]
    assert first_step["speeding__lag1"] == 8.0
    assert first_step["speeding__lag2"] == 6.0
    assert first_step["speeding__lag3"] == 4.0
    second_step = indexed.loc[75.0]
    assert second_step["speeding__lag1"] == 9.5
    assert second_step["speeding__lag2"] == 8.0
    assert second_step["speeding__lag3"] == 6.0
    assert second_step["speeding__lag1"] not in (10.0, 12.0)
    assert metadata["issue_time_checked"] is True

    # The h=2 feature changes when the earlier h=1 prediction changes, proving
    # the recursive step propagates the prior prediction series.  The later
    # observed outcomes 10 and 12 remain excluded.
    altered_prediction = recursive_source.copy()
    altered_prediction.loc[
        altered_prediction["time"] == 60.0, "speeding"
    ] = 11.5
    altered_out, _, _ = lagged_features(
        altered_prediction,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        lags=(1, 2, 3),
        issue_time_col="issue_time",
    )
    altered_indexed = _by_time(altered_out)
    assert altered_indexed.loc[60.0, "speeding__lag1"] == 8.0
    assert altered_indexed.loc[75.0, "speeding__lag1"] == 11.5
    assert altered_indexed.loc[75.0, "speeding__lag1"] != second_step[
        "speeding__lag1"
    ]


def _network_frame() -> pd.DataFrame:
    values = {
        "A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "B": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "C": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        "D": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
    }
    records: list[dict[str, object]] = []
    for unit, counts in values.items():
        for index, value in enumerate(counts):
            records.append(
                {
                    "unit": unit,
                    "time": index * TIME_STEP,
                    "speeding": value,
                    "issue_time": ISSUE_TIME,
                }
            )
    return pd.DataFrame(records)


def _network_upstream():
    # Directed graph: A -> B -> C and B -> D.
    return {"B": ["A"], "C": ["B"], "D": ["B"]}


def test_directed_spatial_lags_respect_direction_issue_time_and_missingness():
    frame = _network_frame()
    upstream = _network_upstream()
    kwargs = {
        "unit_col": "unit",
        "time_col": "time",
        "columns": ["speeding"],
        "upstream": upstream,
        "lags": (1,),
        "issue_time_col": "issue_time",
    }
    out, columns, metadata = spatial_lag_features(frame, **kwargs)
    assert columns == ["speeding__upstream_lag1"]
    assert metadata["directed_edges"] == 3
    assert metadata["units_with_upstream"] == ["B", "C", "D"]
    assert metadata["issue_time_checked"] is True
    indexed = out.set_index(["unit", "time"])["speeding__upstream_lag1"]

    # At the first future bucket (time 60), B reads A at time 45 (4), C and D
    # read B at time 45 (40).  No downstream or unrelated unit enters.
    assert indexed.loc[("B", 60.0)] == 4.0
    assert indexed.loc[("C", 60.0)] == 40.0
    assert indexed.loc[("D", 60.0)] == 40.0
    assert indexed.loc[("C", 60.0)] not in (400.0, 4000.0)
    assert indexed.loc[("D", 60.0)] not in (400.0, 4000.0)
    assert pd.isna(indexed.loc[("A", 60.0)])
    # Future source buckets at time 60 are unavailable at issue time 45.
    assert pd.isna(indexed.loc[("B", 75.0)])
    assert pd.isna(indexed.loc[("C", 75.0)])
    assert pd.isna(indexed.loc[("D", 75.0)])
    # Missing upstream history stays missing, not zero.
    assert pd.isna(indexed.loc[("B", 0.0)])
    assert pd.isna(indexed.loc[("C", 0.0)])
    assert pd.isna(indexed.loc[("D", 0.0)])
    assert metadata["missing_by_column"] == {
        "speeding__upstream_lag1": 12
    }

    # Repeated construction is deterministic.
    repeated, repeated_columns, repeated_metadata = spatial_lag_features(
        frame, **kwargs
    )
    assert repeated_columns == columns
    assert repeated_metadata == metadata
    pd.testing.assert_frame_equal(out, repeated, check_exact=True)

    # Perturb future upstream observations; causal features are unchanged.
    perturbed = frame.copy()
    late_b = (perturbed["unit"] == "B") & (perturbed["time"] > ISSUE_TIME)
    perturbed.loc[late_b, "speeding"] = [5000.0, 6000.0]
    perturbed_c = (perturbed["unit"] == "C") & (
        perturbed["time"] > ISSUE_TIME
    )
    perturbed.loc[perturbed_c, "speeding"] = [8000.0, 9000.0]
    changed, changed_columns, _ = spatial_lag_features(perturbed, **kwargs)
    assert changed_columns == columns
    pd.testing.assert_frame_equal(
        out[columns], changed[columns], check_exact=True
    )

    # A missing upstream value at the issue bucket produces NaN for C and D.
    missing_neighbour = frame.copy()
    mask = (missing_neighbour["unit"] == "B") & (
        missing_neighbour["time"] == ISSUE_TIME
    )
    missing_neighbour.loc[mask, "speeding"] = np.nan
    missing_out, _, _ = spatial_lag_features(
        missing_neighbour, **kwargs
    )
    missing_indexed = missing_out.set_index(["unit", "time"])[
        "speeding__upstream_lag1"
    ]
    assert pd.isna(missing_indexed.loc[("C", 60.0)])
    assert pd.isna(missing_indexed.loc[("D", 60.0)])
    assert missing_indexed.loc[("B", 60.0)] == 4.0

    # Same-bucket upstream summaries are also blocked when the bucket is
    # after the issue time; at the issue bucket they are allowed.
    same, same_columns, _ = spatial_lag_features(
        frame,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        upstream=upstream,
        include_same_bucket=True,
        issue_time_col="issue_time",
    )
    assert "speeding__upstream" in same_columns
    same_indexed = same.set_index(["unit", "time"])["speeding__upstream"]
    assert same_indexed.loc[("C", 45.0)] == 40.0
    assert pd.isna(same_indexed.loc[("C", 60.0)])
    assert pd.isna(same_indexed.loc[("D", 60.0)])

    # Self-loops and unknown upstream units are rejected.
    with pytest.raises(ValueError, match="own upstream"):
        spatial_lag_features(
            frame,
            unit_col="unit",
            time_col="time",
            columns=["speeding"],
            upstream={"B": ["B"]},
            issue_time_col="issue_time",
        )
    with pytest.raises(ValueError, match="upstream units not in the data"):
        spatial_lag_features(
            frame,
            unit_col="unit",
            time_col="time",
            columns=["speeding"],
            upstream={"B": ["Z"]},
            issue_time_col="issue_time",
        )


def _spatial_model_panel() -> pd.DataFrame:
    rng = np.random.default_rng(2026 + 8)
    segment_values = {
        "A": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "B": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        "C": [20.0, 24.0, 28.0, 32.0, 36.0, 40.0],
        "D": [30.0, 36.0, 42.0, 48.0, 54.0, 60.0],
    }
    records: list[dict[str, object]] = []
    for fixture_index in range(4):
        fixture = f"F{fixture_index}"
        weekday = int(fixture_index % 7)
        for segment in ("A", "B", "C", "D"):
            unit = f"{fixture}:{segment}"
            spatial_x = float(rng.normal())
            for index in range(6):
                time = index * TIME_STEP
                hour = float((12.0 + time / 60.0) % 24.0)
                relative_hour = float((time - ISSUE_TIME) / 60.0)
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "unit": unit,
                        "time": time,
                        "issue_time": ISSUE_TIME,
                        "hour_of_day": hour,
                        "weekday": weekday,
                        "relative_hour": relative_hour,
                        "spatial_x": spatial_x,
                        "exposure": 1.0,
                        "speeding": segment_values[segment][index],
                    }
                )
    return pd.DataFrame(records)


def _combined_upstream(panel: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    mapping: dict[str, tuple[str, ...]] = {}
    for fixture in panel["fixture_id"].unique():
        mapping[f"{fixture}:B"] = (f"{fixture}:A",)
        mapping[f"{fixture}:C"] = (f"{fixture}:B",)
        mapping[f"{fixture}:D"] = (f"{fixture}:B",)
    return mapping


def test_directed_spatial_forecast_is_invariant_to_future_upstream_outcomes():
    panel = _spatial_model_panel()
    upstream = _combined_upstream(panel)
    feature_col = "speeding__upstream_lag1"
    retrospective, columns, _ = spatial_lag_features(
        panel,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        upstream=upstream,
        lags=(1,),
    )
    assert columns == [feature_col]
    train = retrospective[
        retrospective["fixture_id"].isin(["F0", "F1", "F2"])
    ].dropna(subset=[feature_col]).reset_index(drop=True)
    assert len(train) > 20
    spec = TemporalSpec("none", calendar="none", event="none")
    model = fit_temporal_model(
        train,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x", feature_col],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
    )
    assert feature_col in model.base_terms

    at_issue, _, _ = spatial_lag_features(
        panel,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        upstream=upstream,
        lags=(1,),
        issue_time_col="issue_time",
    )
    forecast_mask = (
        (at_issue["fixture_id"] == "F3")
        & (at_issue["time"] == ISSUE_TIME + TIME_STEP)
        & (at_issue["segment_id"].isin(["B", "C", "D"]))
    )
    forecast = at_issue[forecast_mask].reset_index(drop=True)
    assert len(forecast) == 3
    assert forecast[feature_col].notna().all()
    expected_features = {"B": 4.0, "C": 16.0, "D": 16.0}
    for segment, value in expected_features.items():
        assert forecast.loc[
            forecast["segment_id"] == segment, feature_col
        ].iloc[0] == value

    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=ISSUE_TIMESTAMP,
            source_type="static",
        ),
        feature_col: TemporalFeatureProvenance(
            feature_name=feature_col,
            observation_time=ISSUE_TIMESTAMP,
            available_at=ISSUE_TIMESTAMP,
            forecast_issue_time=ISSUE_TIMESTAMP,
            source_type="historical",
        ),
    }
    target_time = pd.Series([ISSUE_TIMESTAMP + pd.Timedelta(minutes=15.0)] * len(forecast))
    original = np.asarray(
        model.predict(
            forecast,
            forecast_issue_time=ISSUE_TIMESTAMP,
            target_time=target_time,
            feature_provenance=provenance,
        ),
        dtype=float,
    )
    assert np.isfinite(original).all()

    perturbed_panel = panel.copy()
    late_b = (
        (perturbed_panel["fixture_id"] == "F3")
        & (perturbed_panel["segment_id"] == "B")
        & (perturbed_panel["time"] > ISSUE_TIME)
    )
    perturbed_panel.loc[late_b, "speeding"] = [5000.0, 6000.0]
    perturbed_at_issue, _, _ = spatial_lag_features(
        perturbed_panel,
        unit_col="unit",
        time_col="time",
        columns=["speeding"],
        upstream=upstream,
        lags=(1,),
        issue_time_col="issue_time",
    )
    pd.testing.assert_frame_equal(
        at_issue[[feature_col]],
        perturbed_at_issue[[feature_col]],
        check_exact=True,
    )
    perturbed_forecast = perturbed_at_issue[forecast_mask].reset_index(
        drop=True
    )
    assert not np.array_equal(
        forecast["speeding"].to_numpy(),
        perturbed_forecast["speeding"].to_numpy(),
    )
    perturbed_prediction = np.asarray(
        model.predict(
            perturbed_forecast,
            forecast_issue_time=ISSUE_TIMESTAMP,
            target_time=target_time,
            feature_provenance=provenance,
        ),
        dtype=float,
    )
    np.testing.assert_allclose(
        original, perturbed_prediction, rtol=0, atol=1e-10
    )
