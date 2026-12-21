"""Issue-time snapshot and rolling forecast leakage tests (issue #53 Tests B and H)."""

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
    compare_temporal_forecast_surfaces,
    export_segment_bin_predictions,
    fit_temporal_model,
)

SEED = 2026
BIN_MINUTES = 15
EVENT_START = pd.Timestamp("2026-01-03 12:00:00")
COVARIATE_ISSUE_BIN = 8
COVARIATE_TARGET_BINS = (9, 10, 12)
COVARIATE_BASE_TERMS = (
    "spatial_x",
    "forecast_traffic",
    "scheduled_event",
    "historical_traffic",
)
REQUIRED_METADATA_FIELDS = {
    "feature_name",
    "observation_time",
    "available_at",
    "forecast_issue_time",
    "source_type",
}
ROLLING_ISSUE_BINS = (8, 12, 16)
ROLLING_HORIZONS = (1, 2, 4)
ROLLING_BASE_TERMS = ("spatial_x", "upstream_aadt", "scheduled_event")
ROLLING_REQUIRED_COLUMNS = {
    "fixture_id",
    "segment_id",
    "bin",
    "forecast_issue_time",
    "forecast_target_time",
    "forecast_horizon",
    "pred_speeding",
    "pred_braking",
}


def _bin_time(bin_index: int) -> pd.Timestamp:
    return EVENT_START + pd.Timedelta(minutes=BIN_MINUTES * int(bin_index))


def _covariate_panel() -> pd.DataFrame:
    """Synthetic panel for future covariate availability."""
    rng = np.random.default_rng(SEED)
    records: list[dict[str, object]] = []
    for fixture_index in range(3):
        fixture = f"F{fixture_index}"
        weekday = int(fixture_index % 7)
        for segment_index in range(6):
            segment = f"S{segment_index:02d}"
            spatial_x = float(rng.normal())
            historical_traffic = float(40.0 + 5.0 * segment_index + rng.normal())
            for bin_index in range(16):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float(
                    (bin_index - COVARIATE_ISSUE_BIN) * BIN_MINUTES / 60.0
                )
                scheduled_event = float(1 if 8 <= bin_index <= 12 else 0)
                forecast_traffic = float(
                    100.0
                    + 6.0 * segment_index
                    + 2.0 * bin_index
                    + rng.normal(scale=0.5)
                )
                observed_traffic_future = float(
                    70.0 + 4.0 * segment_index + 3.0 * bin_index + rng.normal()
                )
                exposure = float(rng.uniform(0.8, 2.0))
                eta_speed = (
                    0.15
                    + 0.2 * spatial_x
                    + 0.02 * (forecast_traffic - 100.0)
                    + 0.01 * (historical_traffic - 40.0)
                    + 0.25 * scheduled_event
                )
                eta_brake = (
                    0.1
                    + 0.15 * spatial_x
                    + 0.015 * (forecast_traffic - 100.0)
                    + 0.02 * (historical_traffic - 40.0)
                    + 0.2 * scheduled_event
                )
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": int(bin_index),
                        "hour_of_day": hour,
                        "weekday": weekday,
                        "relative_hour": relative_hour,
                        "spatial_x": spatial_x,
                        "exposure": exposure,
                        "forecast_traffic": forecast_traffic,
                        "historical_traffic": historical_traffic,
                        "scheduled_event": scheduled_event,
                        "observed_traffic_future": observed_traffic_future,
                        "speeding": int(rng.poisson(exposure * np.exp(eta_speed))),
                        "braking": int(rng.poisson(exposure * np.exp(eta_brake))),
                    }
                )
    return pd.DataFrame(records)


def _covariate_provenance(
    frame: pd.DataFrame,
    issue_time: pd.Timestamp,
) -> dict[str, TemporalFeatureProvenance]:
    target_times = pd.Series(
        [_bin_time(int(bin_index)) for bin_index in frame["bin"]]
    )
    return {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="static",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=EVENT_START,
            available_at=issue_time,
            forecast_issue_time=issue_time,
            source_type="scheduled",
        ),
        "historical_traffic": TemporalFeatureProvenance(
            feature_name="historical_traffic",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="historical",
        ),
        "forecast_traffic": TemporalFeatureProvenance(
            feature_name="forecast_traffic",
            observation_time=target_times,
            available_at=issue_time,
            forecast_issue_time=issue_time,
            source_type="forecast",
        ),
        "scheduled_event": TemporalFeatureProvenance(
            feature_name="scheduled_event",
            observation_time=target_times,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="scheduled",
        ),
    }


def test_future_covariate_availability_distinguishes_sources_and_records_provenance():
    panel = _covariate_panel()
    issue_time = _bin_time(COVARIATE_ISSUE_BIN)
    train = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(drop=True)
    forecast_mask = (panel["fixture_id"] == "F2") & panel["bin"].isin(
        COVARIATE_TARGET_BINS
    )
    forecast_a = panel[forecast_mask].reset_index(drop=True)
    provenance = _covariate_provenance(forecast_a, issue_time)
    spec = TemporalSpec("none", calendar="none", event="none")
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": list(COVARIATE_BASE_TERMS),
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
    }
    speeding_model = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    braking_model = fit_temporal_model(train, "braking", spec, **fit_kwargs)

    # The allowed issue-time snapshot contains historical, forecast, scheduled
    # and static information.  Record and validate all provenance fields.
    target_times = pd.Series(
        [_bin_time(int(bin_index)) for bin_index in forecast_a["bin"]]
    )
    design = build_temporal_design(
        forecast_a,
        spec,
        forecast_issue_time=issue_time,
        target_time=target_times,
        feature_provenance=provenance,
        required_features=COVARIATE_BASE_TERMS,
    )
    metadata = design.metadata["feature_provenance"]
    by_name = {record["feature_name"]: record for record in metadata}
    for name in (*COVARIATE_BASE_TERMS, "exposure"):
        assert name in by_name
        assert set(by_name[name]) == REQUIRED_METADATA_FIELDS
    assert by_name["spatial_x"]["source_type"] == "static"
    assert by_name["historical_traffic"]["source_type"] == "historical"
    assert by_name["forecast_traffic"]["source_type"] == "forecast"
    assert by_name["scheduled_event"]["source_type"] == "scheduled"
    for record in metadata:
        assert pd.Timestamp(record["available_at"]) <= pd.Timestamp(
            record["forecast_issue_time"]
        )

    # Version B has different actual future traffic measurements, but the same
    # issue-time traffic forecasts and scheduled event information.
    panel_b = panel.copy()
    late = panel_b["bin"] > COVARIATE_ISSUE_BIN
    panel_b.loc[late, "observed_traffic_future"] = (
        panel_b.loc[late, "observed_traffic_future"] * 20.0 + 9000.0
    )
    forecast_b = panel_b[forecast_mask].reset_index(drop=True)
    assert np.allclose(
        forecast_a["forecast_traffic"], forecast_b["forecast_traffic"]
    )
    assert np.allclose(
        forecast_a["scheduled_event"], forecast_b["scheduled_event"]
    )
    assert not np.allclose(
        forecast_a["observed_traffic_future"],
        forecast_b["observed_traffic_future"],
    )
    export_kwargs = {
        "speeding_model": speeding_model,
        "braking_model": braking_model,
        "forecast_issue_time": issue_time,
        "feature_provenance": provenance,
        "target_time": target_times,
        "include_uncertainty": False,
    }
    exported_a = export_segment_bin_predictions(forecast_a, **export_kwargs)
    exported_b = export_segment_bin_predictions(forecast_b, **export_kwargs)
    for column in ("pred_speeding", "pred_braking"):
        assert np.isfinite(exported_a[column].to_numpy()).all()
        assert (exported_a[column].to_numpy() >= 0.0).all()
        np.testing.assert_allclose(
            exported_a[column].to_numpy(),
            exported_b[column].to_numpy(),
            rtol=0,
            atol=1e-10,
        )

    # A future observed measurement is excluded: trying to use it at the
    # forecast issue time fails closed before fitting or cache insertion.
    future_times = pd.Series(
        [
            _bin_time(int(bin_index)) + pd.Timedelta(minutes=BIN_MINUTES)
            for bin_index in forecast_a["bin"]
        ]
    )
    rejecting_provenance = {
        **provenance,
        "observed_traffic_future": TemporalFeatureProvenance(
            feature_name="observed_traffic_future",
            observation_time=target_times,
            available_at=future_times,
            forecast_issue_time=issue_time,
            source_type="observed",
        ),
    }
    history = TemporalModelHistory()
    with pytest.raises(
        TemporalLeakageError,
        match=r"Feature observed_traffic_future is unavailable at forecast issue time\.",
    ):
        fit_temporal_model(
            forecast_a,
            "speeding",
            spec,
            exposure_col="exposure",
            base_terms=[*COVARIATE_BASE_TERMS, "observed_traffic_future"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
            history=history,
            forecast_issue_time=issue_time,
            feature_provenance=rejecting_provenance,
        )
    assert history.records == []
    assert history.misses == 0


def _rolling_panel() -> pd.DataFrame:
    """Synthetic six-fixture, twenty-segment, twenty-four-bin panel."""
    rng = np.random.default_rng(SEED + 1)
    segments = [f"S{index:02d}" for index in range(20)]
    upstream = {
        segment: segments[(index - 1) % len(segments)]
        for index, segment in enumerate(segments)
    }
    downstream = {
        segment: segments[(index + 1) % len(segments)]
        for index, segment in enumerate(segments)
    }
    records: list[dict[str, object]] = []
    for fixture_index in range(6):
        fixture = f"F{fixture_index}"
        weekday = int(fixture_index % 7)
        for segment_index, segment in enumerate(segments):
            spatial_x = float(rng.normal())
            upstream_aadt = float(500.0 + 25.0 * ((segment_index - 1) % 20))
            for bin_index in range(24):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float(
                    (bin_index - ROLLING_ISSUE_BINS[0]) * BIN_MINUTES / 60.0
                )
                scheduled_event = float(1 if 8 <= bin_index <= 20 else 0)
                exposure = float(rng.uniform(0.8, 2.0))
                eta_speed = (
                    0.15
                    + 0.2 * spatial_x
                    + 0.001 * (upstream_aadt - 500.0)
                    + 0.2 * np.sin(2 * np.pi * hour / 24.0)
                    + 0.25 * scheduled_event
                )
                eta_brake = (
                    0.1
                    + 0.15 * spatial_x
                    + 0.001 * (upstream_aadt - 500.0)
                    + 0.25 * np.cos(2 * np.pi * hour / 24.0)
                    + 0.2 * scheduled_event
                )
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": int(bin_index),
                        "hour_of_day": hour,
                        "weekday": weekday,
                        "relative_hour": relative_hour,
                        "spatial_x": spatial_x,
                        "upstream_aadt": upstream_aadt,
                        "upstream_segment_id": upstream[segment],
                        "downstream_segment_id": downstream[segment],
                        "scheduled_event": scheduled_event,
                        "exposure": exposure,
                        "speeding": int(rng.poisson(exposure * np.exp(eta_speed))),
                        "braking": int(rng.poisson(exposure * np.exp(eta_brake))),
                    }
                )
    return pd.DataFrame(records)


def _rolling_provenance(issue_time: pd.Timestamp) -> dict[str, TemporalFeatureProvenance]:
    return {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="static",
        ),
        "upstream_aadt": TemporalFeatureProvenance(
            feature_name="upstream_aadt",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="static",
        ),
        "scheduled_event": TemporalFeatureProvenance(
            feature_name="scheduled_event",
            observation_time=EVENT_START,
            available_at=EVENT_START,
            forecast_issue_time=issue_time,
            source_type="scheduled",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=EVENT_START,
            available_at=issue_time,
            forecast_issue_time=issue_time,
            source_type="scheduled",
        ),
    }


def test_end_to_end_rolling_forecast_records_metadata_and_has_no_future_leakage():
    panel = _rolling_panel()
    assert len(panel) == 6 * 20 * 24
    assert {"upstream_segment_id", "downstream_segment_id"}.issubset(
        panel.columns
    )
    network = (
        panel[["segment_id", "upstream_segment_id", "downstream_segment_id"]]
        .drop_duplicates()
        .set_index("segment_id")
    )
    assert network.loc["S00", "upstream_segment_id"] == "S19"
    assert network.loc["S00", "downstream_segment_id"] == "S01"
    assert (network["upstream_segment_id"] != network.index).all()
    assert (network["downstream_segment_id"] != network.index).all()

    train = panel[panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])].reset_index(
        drop=True
    )
    forecast_fixtures = ["F4", "F5"]
    spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="weekday",
        event="phases",
        interaction="none",
        heterogeneity="none",
    )
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": list(ROLLING_BASE_TERMS),
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 3,
    }
    speeding_model = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    braking_model = fit_temporal_model(train, "braking", spec, **fit_kwargs)

    exported_frames: list[pd.DataFrame] = []
    for issue_bin in ROLLING_ISSUE_BINS:
        issue_time = _bin_time(issue_bin)
        provenance = _rolling_provenance(issue_time)
        perturbed_panel = panel.copy()
        late = perturbed_panel["bin"] > issue_bin
        perturbed_panel.loc[late, "speeding"] = (
            perturbed_panel.loc[late, "speeding"] * 40 + 4000
        )
        perturbed_panel.loc[late, "braking"] = (
            perturbed_panel.loc[late, "braking"] * 60 + 6000
        )
        for horizon in ROLLING_HORIZONS:
            target_bin = issue_bin + horizon
            target_time = _bin_time(target_bin)
            mask = panel["fixture_id"].isin(forecast_fixtures) & (
                panel["bin"] == target_bin
            )
            forecast = panel[mask].reset_index(drop=True)
            perturbed_forecast = perturbed_panel[mask].reset_index(drop=True)
            assert not np.array_equal(
                forecast["speeding"].to_numpy(),
                perturbed_forecast["speeding"].to_numpy(),
            )
            design = build_temporal_design(
                forecast,
                spec,
                forecast_issue_time=issue_time,
                target_time=target_time,
                feature_provenance=provenance,
                required_features=ROLLING_BASE_TERMS,
            )
            metadata = design.metadata["feature_provenance"]
            for record in metadata:
                assert set(record) == REQUIRED_METADATA_FIELDS
                assert pd.Timestamp(record["available_at"]) <= pd.Timestamp(
                    record["forecast_issue_time"]
                )
            export_kwargs = {
                "speeding_model": speeding_model,
                "braking_model": braking_model,
                "forecast_issue_time": issue_time,
                "feature_provenance": provenance,
                "target_time": target_time,
                "forecast_horizon": horizon,
                "include_uncertainty": False,
            }
            exported = export_segment_bin_predictions(forecast, **export_kwargs)
            repeated = export_segment_bin_predictions(forecast, **export_kwargs)
            perturbed = export_segment_bin_predictions(
                perturbed_forecast, **export_kwargs
            )
            assert ROLLING_REQUIRED_COLUMNS.issubset(exported.columns)
            assert len(exported) == len(forecast_fixtures) * 20
            assert (exported["bin"] == target_bin).all()
            assert (
                pd.to_datetime(exported["forecast_issue_time"]) == issue_time
            ).all()
            assert (
                pd.to_datetime(exported["forecast_target_time"]) == target_time
            ).all()
            assert (exported["forecast_horizon"] == horizon).all()
            for column in ("pred_speeding", "pred_braking"):
                values = exported[column].to_numpy()
                assert np.isfinite(values).all()
                assert (values >= 0.0).all()
                np.testing.assert_allclose(
                    values,
                    repeated[column].to_numpy(),
                    rtol=0,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    values,
                    perturbed[column].to_numpy(),
                    rtol=0,
                    atol=1e-10,
                )
            exported_frames.append(exported)

    rolling = pd.concat(exported_frames, ignore_index=True)
    assert len(rolling) == len(ROLLING_ISSUE_BINS) * len(ROLLING_HORIZONS) * 40
    required = ROLLING_REQUIRED_COLUMNS
    assert required.issubset(rolling.columns)
    bin_delta = pd.Timedelta(minutes=BIN_MINUTES)
    issue_bins = (
        (pd.to_datetime(rolling["forecast_issue_time"]) - EVENT_START) / bin_delta
    ).round().astype(int)
    target_bins = (
        (pd.to_datetime(rolling["forecast_target_time"]) - EVENT_START) / bin_delta
    ).round().astype(int)
    assert set(issue_bins) == set(ROLLING_ISSUE_BINS)
    assert set(rolling["forecast_horizon"]) == set(ROLLING_HORIZONS)
    assert (target_bins - issue_bins == rolling["forecast_horizon"]).all()
    assert (rolling["bin"] == target_bins).all()

    # The extended export remains compatible with the downstream comparison
    # helper and with the legacy five-column forecast schema.
    surface = pd.concat(exported_frames[:3], ignore_index=True)
    comparison = compare_temporal_forecast_surfaces(
        {"M1": surface, "M2": surface.copy()},
        shift_bins=1,
        squad_size=2,
    )
    assert comparison["baseline"] == "M1"
    assert comparison["policy"]["post_network_size"] == len(surface)
    comparison_by_surface = comparison["comparison"].set_index("surface")
    assert bool(comparison_by_surface.loc["M2", "same_decision"]) is True
    old_schema_surface = surface[
        [
            "fixture_id",
            "segment_id",
            "bin",
            "pred_speeding",
            "pred_braking",
        ]
    ]
    old_comparison = compare_temporal_forecast_surfaces(
        {"M0": old_schema_surface}, shift_bins=1
    )
    assert old_comparison["policy"]["post_network_size"] == len(surface)
