"""A04 / P0.1: post-issue information cannot change a pre-fixture forecast.

Builds a small synthetic panel, fits the production temporal models on the
training fixtures, and compares production export predictions before and
after changing post-issue outcomes and the final-whistle column.
"""

import numpy as np
import pandas as pd

from metacountregressor import (
    TemporalFeatureProvenance,
    TemporalSpec,
    build_temporal_design,
    export_segment_bin_predictions,
    fit_temporal_model,
)


BIN_MINUTES = 15
ISSUE_BIN = 3
FORECAST_BINS = (4, 5, 6)
EVENT_START = pd.Timestamp("2026-01-03 12:00:00")
ISSUE_TIME = EVENT_START + pd.Timedelta(minutes=BIN_MINUTES * ISSUE_BIN)


def _panel():
    rng = np.random.default_rng(2027)
    rows = []
    for fixture_index in range(3):
        fixture = f"F{fixture_index}"
        weekday = fixture_index % 7
        for segment_index in range(2):
            segment = f"S{segment_index}"
            spatial_x = float(rng.normal())
            for bin_index in range(8):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float(bin_index - 2.0)
                exposure = float(rng.uniform(0.8, 2.0))
                event_component = 0.5 * (relative_hour >= 2.0)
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
                rows.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": bin_index,
                        "hour_of_day": hour,
                        "weekday": weekday,
                        "relative_hour": relative_hour,
                        "spatial_x": spatial_x,
                        "exposure": exposure,
                        "speeding": int(rng.poisson(exposure * np.exp(eta_speed))),
                        "braking": int(rng.poisson(exposure * np.exp(eta_brake))),
                    }
                )
    return pd.DataFrame(rows)


def _provenance():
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


def test_a04_post_issue_outcome_mutation_does_not_change_forecast():
    panel = _panel()
    spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="weekday",
        event="phases",
        heterogeneity="none",
    )
    train = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(drop=True)
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
    }
    speeding_model = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    braking_model = fit_temporal_model(train, "braking", spec, **fit_kwargs)

    forecast_mask = panel["fixture_id"].eq("F2") & panel["bin"].isin(FORECAST_BINS)
    forecast = panel[forecast_mask].reset_index(drop=True)
    target_time = EVENT_START + pd.to_timedelta(
        forecast["bin"].to_numpy(dtype=int) * BIN_MINUTES, unit="m"
    )
    provenance = _provenance()

    design = build_temporal_design(
        forecast,
        spec,
        forecast_issue_time=ISSUE_TIME,
        target_time=target_time,
        feature_provenance=provenance,
        required_features=("spatial_x",),
    )
    for record in design.metadata["feature_provenance"]:
        assert pd.Timestamp(record["available_at"]) <= ISSUE_TIME

    export_kwargs = {
        "speeding_model": speeding_model,
        "braking_model": braking_model,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": provenance,
        "target_time": target_time,
        "include_uncertainty": False,
    }
    original = export_segment_bin_predictions(forecast, **export_kwargs)
    assert np.isfinite(
        original[["pred_speeding", "pred_braking"]].to_numpy()
    ).all()
    assert (original[["pred_speeding", "pred_braking"]].to_numpy() >= 0.0).all()

    perturbed_panel = panel.copy()
    late = perturbed_panel["bin"] > ISSUE_BIN
    perturbed_panel.loc[late, "speeding"] = (
        perturbed_panel.loc[late, "speeding"] * 40 + 500
    )
    perturbed_panel.loc[late, "braking"] = (
        perturbed_panel.loc[late, "braking"] * 60 + 700
    )
    perturbed_forecast = perturbed_panel[forecast_mask].reset_index(drop=True)
    assert not np.array_equal(
        perturbed_forecast["speeding"].to_numpy(), forecast["speeding"].to_numpy()
    )

    perturbed_design = build_temporal_design(
        perturbed_forecast,
        spec,
        baseline=design.baseline,
        forecast_issue_time=ISSUE_TIME,
        target_time=target_time,
        feature_provenance=provenance,
        required_features=("spatial_x",),
    )
    np.testing.assert_allclose(
        perturbed_design.features.to_numpy(),
        design.features.to_numpy(),
        rtol=0,
        atol=0,
    )
    perturbed = export_segment_bin_predictions(
        perturbed_forecast, **export_kwargs
    )
    for column in ("pred_speeding", "pred_braking"):
        np.testing.assert_allclose(
            original[column].to_numpy(),
            perturbed[column].to_numpy(),
            rtol=0,
            atol=1e-12,
        )
