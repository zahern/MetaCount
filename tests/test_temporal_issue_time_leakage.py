"""End-to-end issue-time leakage tests for the temporal forecast pipeline.

Tests use deterministic synthetic panels and the production temporal design,
fitting, cache and prediction-export code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.temporal_families import (
    TemporalFeatureProvenance,
    TemporalLeakageError,
    TemporalModelHistory,
    TemporalSpec,
    build_temporal_design,
    export_segment_bin_predictions,
    fit_temporal_model,
    fit_temporal_search,
    validate_temporal_features,
)

SEED = 2026
N_FIXTURES = 6
N_SEGMENTS = 20
N_BINS = 24
ISSUE_BIN = 12
HORIZONS = [1, 2, 4]
BIN_MINUTES = 15
FORECAST_BINS = tuple(ISSUE_BIN + horizon for horizon in HORIZONS)
EVENT_START = pd.Timestamp("2026-01-03 12:00:00")
ISSUE_TIME = EVENT_START + pd.Timedelta(minutes=BIN_MINUTES * ISSUE_BIN)


def _issue_time_panel() -> pd.DataFrame:
    """Generate a clearly synthetic panel with 15-minute bins."""
    rng = np.random.default_rng(SEED)
    records: list[dict[str, object]] = []
    for fixture_index in range(N_FIXTURES):
        fixture = f"F{fixture_index}"
        weekday = int(fixture_index % 7)
        for segment_index in range(N_SEGMENTS):
            segment = f"S{segment_index:02d}"
            spatial_x = float(rng.normal())
            distance = float(1.0 + 0.5 * segment_index)
            lanes = float(2 + segment_index % 3)
            road_class = ["A", "B", "C"][segment_index % 3]
            speed_limit = float(50 + 10 * (segment_index % 3))
            for bin_index in range(N_BINS):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float(
                    (bin_index - ISSUE_BIN) * BIN_MINUTES / 60.0
                )
                exposure = float(rng.uniform(0.8, 2.0))
                event_component = (
                    0.4 * (relative_hour >= 2.0)
                    + 0.2 * (relative_hour < 0.0)
                )
                eta_speed = (
                    0.2
                    + 0.25 * spatial_x
                    + 0.25 * np.sin(2 * np.pi * hour / 24.0)
                    + event_component
                )
                eta_brake = (
                    0.1
                    + 0.2 * spatial_x
                    + 0.3 * np.cos(2 * np.pi * hour / 24.0)
                    + event_component
                )
                speeding = int(rng.poisson(exposure * np.exp(eta_speed)))
                braking = int(rng.poisson(exposure * np.exp(eta_brake)))
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": int(bin_index),
                        "hour_of_day": hour,
                        "weekday": weekday,
                        "relative_hour": relative_hour,
                        "stadium_distance": distance,
                        "lanes": lanes,
                        "road_class": road_class,
                        "speed_limit": speed_limit,
                        "spatial_x": spatial_x,
                        "exposure": exposure,
                        "speeding": speeding,
                        "braking": braking,
                    }
                )
    return pd.DataFrame(records)


def _forecast_spec() -> TemporalSpec:
    return TemporalSpec(
        general="fourier",
        order=1,
        calendar="weekday",
        event="phases",
        interaction="distance_phase",
        heterogeneity="none",
    )


def _bin_times(frame: pd.DataFrame) -> pd.Series:
    return EVENT_START + pd.to_timedelta(
        frame["bin"].to_numpy(dtype=int) * BIN_MINUTES, unit="m"
    )


def _issue_provenance() -> dict[str, TemporalFeatureProvenance]:
    return {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=ISSUE_TIME,
            source_type="static",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=EVENT_START,
            available_at=ISSUE_TIME,
            forecast_issue_time=ISSUE_TIME,
            source_type="scheduled",
        ),
    }


def test_future_outcome_perturbation_does_not_change_forecasts():
    panel = _issue_time_panel()
    train_fixtures = [f"F{index}" for index in range(N_FIXTURES - 2)]
    forecast_fixtures = [f"F{index}" for index in range(N_FIXTURES - 2, N_FIXTURES)]
    train = panel[panel["fixture_id"].isin(train_fixtures)].reset_index(drop=True)
    spec = _forecast_spec()
    history = TemporalModelHistory()
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 4,
        "history": history,
    }

    # Fit the production models on the training partition.
    speeding_model = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    braking_model = fit_temporal_model(train, "braking", spec, **fit_kwargs)

    # Exercise the production fit cache with identical training data.
    hits_before = history.hits
    records_before = len(history.records)
    cached_speeding = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    cached_braking = fit_temporal_model(train, "braking", spec, **fit_kwargs)
    assert history.hits == hits_before + 2
    assert len(history.records) == records_before
    np.testing.assert_allclose(
        cached_speeding.params, speeding_model.params, rtol=0, atol=0
    )
    np.testing.assert_allclose(
        cached_braking.params, braking_model.params, rtol=0, atol=0
    )

    # Build forecast information known at bin 12 for bins 13, 14 and 16.
    forecast_mask = panel["fixture_id"].isin(forecast_fixtures) & panel[
        "bin"
    ].isin(FORECAST_BINS)
    forecast = panel[forecast_mask].reset_index(drop=True)
    assert len(forecast) == len(forecast_fixtures) * N_SEGMENTS * len(HORIZONS)
    target_times = _bin_times(forecast)
    provenance = _issue_provenance()

    design = build_temporal_design(
        forecast,
        spec,
        forecast_issue_time=ISSUE_TIME,
        target_time=target_times,
        feature_provenance=provenance,
        required_features=("spatial_x",),
    )
    provenance_metadata = design.metadata["feature_provenance"]
    provenance_names = {
        record["feature_name"] for record in provenance_metadata
    }
    assert {
        "spatial_x",
        "exposure",
        "clock_sin_1",
        "weekday_1",
        "pre_game",
        "post_game",
        "distance_post",
    }.issubset(provenance_names)
    required_metadata_fields = {
        "feature_name",
        "observation_time",
        "available_at",
        "forecast_issue_time",
        "source_type",
    }
    for record in provenance_metadata:
        assert set(record) == required_metadata_fields
        assert record["source_type"]
    round_tripped = validate_temporal_features(
        provenance_metadata,
        forecast_issue_time=ISSUE_TIME,
        n_rows=len(forecast),
    )
    assert {
        record["feature_name"] for record in round_tripped
    } == provenance_names

    export_kwargs = {
        "speeding_model": speeding_model,
        "braking_model": braking_model,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": provenance,
    }
    original = export_segment_bin_predictions(
        forecast, target_time=target_times, **export_kwargs
    )
    assert np.isfinite(
        original[["pred_speeding", "pred_braking"]].to_numpy()
    ).all()
    assert (original[["pred_speeding", "pred_braking"]].to_numpy() >= 0).all()

    # Replace every observed outcome after bin 12 with different values.
    perturbed_panel = panel.copy()
    late_mask = perturbed_panel["bin"] > ISSUE_BIN
    perturbed_panel.loc[late_mask, "speeding"] = (
        perturbed_panel.loc[late_mask, "speeding"] * 50 + 5000
    )
    perturbed_panel.loc[late_mask, "braking"] = (
        perturbed_panel.loc[late_mask, "braking"] * 80 + 7000
    )
    perturbed_forecast = perturbed_panel[forecast_mask].reset_index(drop=True)
    assert not np.array_equal(
        perturbed_forecast["speeding"].to_numpy(),
        forecast["speeding"].to_numpy(),
    )
    assert not np.array_equal(
        perturbed_forecast["braking"].to_numpy(),
        forecast["braking"].to_numpy(),
    )

    perturbed = export_segment_bin_predictions(
        perturbed_forecast,
        target_time=_bin_times(perturbed_forecast),
        **export_kwargs,
    )
    for column in ("pred_speeding", "pred_braking"):
        np.testing.assert_allclose(
            original[column].to_numpy(),
            perturbed[column].to_numpy(),
            rtol=0,
            atol=1e-10,
        )


def test_deliberate_future_feature_is_rejected_by_production_validation():
    panel = _issue_time_panel()
    future_speeding = panel["speeding"].shift(-1)
    leaking = panel.assign(future_speeding=future_speeding)
    forecast_mask = leaking["fixture_id"].isin(["F4", "F5"]) & leaking["bin"].isin(
        FORECAST_BINS
    )
    forecast = leaking[forecast_mask].reset_index(drop=True)
    target_times = _bin_times(forecast)
    # The shifted outcome at row bin b is the observation from bin b + 1.
    observation_times = target_times + pd.Timedelta(minutes=BIN_MINUTES)
    available_times = observation_times
    assert (available_times > ISSUE_TIME).all()
    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=ISSUE_TIME,
            source_type="static",
        ),
        "future_speeding": TemporalFeatureProvenance(
            feature_name="future_speeding",
            observation_time=observation_times,
            available_at=available_times,
            forecast_issue_time=ISSUE_TIME,
            source_type="observed",
        ),
    }
    expected_message = (
        r"Feature future_speeding is unavailable at forecast issue time\."
    )
    spec = _forecast_spec()

    # The production feature builder rejects the unavailable feature.
    with pytest.raises(TemporalLeakageError, match=expected_message):
        build_temporal_design(
            forecast,
            spec,
            forecast_issue_time=ISSUE_TIME,
            target_time=target_times,
            feature_provenance=provenance,
            required_features=("spatial_x", "future_speeding"),
        )

    # Missing provenance for a required feature also fails closed.
    with pytest.raises(TemporalLeakageError, match=expected_message):
        build_temporal_design(
            forecast,
            spec,
            forecast_issue_time=ISSUE_TIME,
            feature_provenance=None,
            required_features=("future_speeding",),
        )

    # Production fitting rejects it before cache insertion or likelihood work.
    fit_history = TemporalModelHistory()
    with pytest.raises(TemporalLeakageError, match=expected_message):
        fit_temporal_model(
            forecast,
            "speeding",
            spec,
            exposure_col="exposure",
            base_terms=["spatial_x", "future_speeding"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
            history=fit_history,
            forecast_issue_time=ISSUE_TIME,
            feature_provenance=provenance,
        )
    assert fit_history.records == []
    assert fit_history.misses == 0

    # Production search also rejects it before splitting or fitting candidates.
    search_history = TemporalModelHistory()
    with pytest.raises(TemporalLeakageError, match=expected_message):
        fit_temporal_search(
            forecast,
            "speeding",
            specs=[spec],
            exposure_col="exposure",
            base_terms=["spatial_x", "future_speeding"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
            n_splits=2,
            history=search_history,
            forecast_issue_time=ISSUE_TIME,
            feature_provenance=provenance,
        )
    assert search_history.records == []

    # A model that was fitted without validation still cannot forecast with
    # the leaking feature once issue-time validation is supplied.
    small = leaking[leaking["fixture_id"] == "F0"].dropna(
        subset=["future_speeding"]
    ).reset_index(drop=True)
    leak_model = fit_temporal_model(
        small,
        "speeding",
        TemporalSpec("none", calendar="none", event="none"),
        exposure_col="exposure",
        base_terms=["spatial_x", "future_speeding"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
    )
    assert "future_speeding" in leak_model.base_terms
    with pytest.raises(TemporalLeakageError, match=expected_message):
        leak_model.predict(
            forecast,
            forecast_issue_time=ISSUE_TIME,
            target_time=target_times,
            feature_provenance=provenance,
        )


def test_search_records_valid_provenance_metadata():
    panel = _issue_time_panel()
    valid = panel[
        panel["fixture_id"].isin(["F0", "F1"])
        & panel["segment_id"].isin([f"S{index:02d}" for index in range(10)])
        & panel["bin"].isin(FORECAST_BINS)
    ].reset_index(drop=True)
    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=ISSUE_TIME,
            source_type="static",
        )
    }
    result = fit_temporal_search(
        valid,
        "speeding",
        specs=[TemporalSpec("none", calendar="none", event="none")],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
        n_splits=2,
        forecast_issue_time=ISSUE_TIME,
        feature_provenance=provenance,
    )
    assert result.fitted_model is not None
    metadata = result.fitted_model.design.metadata["feature_provenance"]
    assert "spatial_x" in {
        record["feature_name"] for record in metadata
    }
    assert result.records[0]["feature_provenance"] == metadata
