"""Leave-one-event-out validation and training-only preprocessing tests."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from metacountregressor.main_hpc import apply_scaler, compute_scaler
from metacountregressor.temporal_families import (
    TemporalSpec,
    TemporalModelHistory,
    build_temporal_design,
    fit_temporal_search,
)
from metacountregressor.validation import make_folds

SEED = 2026
BIN_MINUTES = 15
N_EVENTS = 6


def _poisson_deviance(y, mu) -> float:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    positive = y > 0
    contribution = np.zeros_like(y, dtype=float)
    contribution[positive] = y[positive] * np.log(y[positive] / mu[positive])
    return float(2.0 * np.sum(contribution - (y - mu)))


def _event_panel() -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 4)
    records: list[dict[str, object]] = []
    for event_index in range(N_EVENTS):
        fixture = f"F{event_index}"
        weekday = int(event_index % 7)
        for segment_index in range(4):
            segment = f"S{segment_index:02d}"
            spatial_x = float(rng.normal())
            lanes = float(2 + segment_index % 2)
            road_class = ["A", "B", "C"][event_index % 3]
            for bin_index in range(6):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float(
                    (bin_index - 3) * BIN_MINUTES / 60.0
                )
                exposure = float(rng.uniform(0.8, 2.0))
                eta_speed = (
                    0.2
                    + 0.22 * spatial_x
                    + 0.2 * np.sin(2 * np.pi * hour / 24.0)
                    + 0.25 * (relative_hour >= 2.0)
                    + 0.05 * event_index
                )
                eta_brake = (
                    0.1
                    + 0.18 * spatial_x
                    + 0.2 * np.cos(2 * np.pi * hour / 24.0)
                    + 0.15 * (relative_hour < 0.0)
                    + 0.04 * event_index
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
                        "lanes": lanes,
                        "road_class": road_class,
                        "exposure": exposure,
                        "speeding": int(rng.poisson(exposure * np.exp(eta_speed))),
                        "braking": int(rng.poisson(exposure * np.exp(eta_brake))),
                    }
                )
    return pd.DataFrame(records)


def test_leave_one_event_out_validation_has_disjoint_events_and_fold_records():
    panel = _event_panel()
    events = sorted(panel["fixture_id"].unique().tolist())
    assert events == [f"F{index}" for index in range(N_EVENTS)]

    folds = make_folds(
        panel,
        groups=panel["fixture_id"],
        n_splits=N_EVENTS,
        random_state=SEED,
    )
    assert len(folds) == N_EVENTS
    held_out_events: list[str] = []
    seen_test_positions: list[int] = []
    for fold in folds:
        train_fixtures = sorted(
            panel.iloc[fold.train_positions]["fixture_id"].unique().tolist()
        )
        validation_fixtures = sorted(
            panel.iloc[fold.test_positions]["fixture_id"].unique().tolist()
        )
        assert set(train_fixtures).isdisjoint(validation_fixtures)
        assert len(validation_fixtures) == 1
        assert len(train_fixtures) == N_EVENTS - 1
        held_out_events.extend(validation_fixtures)
        seen_test_positions.extend(int(pos) for pos in fold.test_positions)
    assert sorted(held_out_events) == events
    assert sorted(seen_test_positions) == list(range(len(panel)))
    assert len(seen_test_positions) == len(set(seen_test_positions))

    # Fit preprocessing on each fold's remaining events.  Validation values
    # are transformed with frozen training statistics and never refit them.
    for fold in folds:
        train_frame = panel.iloc[fold.train_positions]
        validation_frame = panel.iloc[fold.test_positions]
        scaler = compute_scaler(train_frame, ["spatial_x", "exposure"])
        assert scaler["spatial_x"][0] == pytest.approx(
            float(train_frame["spatial_x"].mean())
        )
        assert scaler["spatial_x"][1] == pytest.approx(
            float(train_frame["spatial_x"].std())
        )
        assert scaler["exposure"][0] == pytest.approx(
            float(train_frame["exposure"].mean())
        )
        assert scaler["exposure"][1] == pytest.approx(
            float(train_frame["exposure"].std())
        )
        scaled_validation = apply_scaler(validation_frame, scaler)
        expected_spatial = (
            validation_frame["spatial_x"] - scaler["spatial_x"][0]
        ) / scaler["spatial_x"][1]
        np.testing.assert_allclose(
            scaled_validation["spatial_x"].to_numpy(),
            expected_spatial.to_numpy(),
            rtol=0,
            atol=1e-12,
        )
        shifted_validation = validation_frame.copy()
        shifted_validation["spatial_x"] = (
            shifted_validation["spatial_x"] * 500.0 + 10_000.0
        )
        shifted_scaled = apply_scaler(shifted_validation, scaler)
        expected_shifted = (
            shifted_validation["spatial_x"] - scaler["spatial_x"][0]
        ) / scaler["spatial_x"][1]
        np.testing.assert_allclose(
            shifted_scaled["spatial_x"].to_numpy(),
            expected_shifted.to_numpy(),
            rtol=0,
            atol=1e-12,
        )
        assert compute_scaler(train_frame, ["spatial_x", "exposure"]) == scaler

    # Reference levels and rank reduction are selected from remaining events.
    reference_spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="road_class_phase",
        heterogeneity="none",
    )
    reference_fold = next(
        fold
        for fold in folds
        if set(panel.iloc[fold.test_positions]["fixture_id"]) == {"F1"}
    )
    reference_train = panel.iloc[reference_fold.train_positions]
    reference_validation = panel.iloc[reference_fold.test_positions]
    reference_train_design = build_temporal_design(
        reference_train, reference_spec
    )
    reference_validation_own = build_temporal_design(
        reference_validation, reference_spec
    )
    reference_validation_design = build_temporal_design(
        reference_validation,
        reference_spec,
        baseline=reference_train_design.baseline,
        drop_constant=False,
        check_rank=False,
    )
    assert reference_train_design.baseline.road_class_reference == "A"
    assert reference_validation_own.baseline.road_class_reference != "A"
    assert reference_validation_design.baseline == reference_train_design.baseline

    specs = [
        TemporalSpec("none", calendar="none", event="none"),
        TemporalSpec(
            "fourier",
            order=1,
            calendar="none",
            event="phases",
            heterogeneity="none",
        ),
    ]
    history = TemporalModelHistory()
    result = fit_temporal_search(
        panel,
        "speeding",
        specs=specs,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
        folds=folds,
        history=history,
        refit=False,
    )
    assert result.folds is folds
    assert len(result.records) == len(specs)
    assert {record["fit_status"] for record in result.records} == {"ok"}
    assert len(history.records) == len(specs) * N_EVENTS

    # Each leave-one-event-out fold has held-out predictions for its own
    # validation event only, and every event is predicted exactly once.
    for spec in specs:
        predictions = result.held_out_predictions[spec.canonical_hash()]
        assert len(predictions) == len(panel)
        assert np.isfinite(predictions.to_numpy()).all()
        assert list(predictions.index) == list(panel.index)
        candidate = next(
            record
            for record in result.records
            if record["spec_hash"] == spec.canonical_hash()
        )
        recomputed_deviance = _poisson_deviance(
            panel["speeding"].to_numpy(), predictions.to_numpy()
        )
        assert recomputed_deviance == pytest.approx(
            float(candidate["held_out_deviance"]), rel=1e-9, abs=1e-8
        )

    contexts_by_fold: dict[object, set[str]] = {}
    for candidate in result.records:
        assert len(candidate["folds"]) == N_EVENTS
        total_validation_rows = 0
        for fold_record in candidate["folds"]:
            assert fold_record["fit_status"] == "ok"
            assert fold_record["role"] == "fold"
            assert np.isfinite(float(fold_record["held_out_deviance"]))
            total_validation_rows += int(fold_record["n_test_rows"])
            contexts_by_fold.setdefault(fold_record["fold_id"], set()).add(
                str(fold_record["warm_context"])
            )
        assert total_validation_rows == len(panel)
        # Warm starts come only from the matching training partition.
        if candidate["spec"]["general"] == "fourier":
            assert any(
                bool(fold_record.get("warm_started"))
                for fold_record in candidate["folds"]
            )

    for fold in folds:
        fold_contexts = contexts_by_fold[int(fold.fold_id)]
        assert len(fold_contexts) == 1
    assert len(
        {next(iter(contexts)) for contexts in contexts_by_fold.values()}
    ) == N_EVENTS


def test_training_only_scaler_and_missing_values_do_not_use_validation():
    rng = np.random.default_rng(SEED + 5)
    train = pd.DataFrame(
        {
            "traffic_flow": rng.normal(loc=10.0, scale=2.0, size=24),
            "lanes": rng.integers(1, 4, size=24).astype(float),
            "binary_flag": np.array([0.0, 1.0] * 12),
        }
    )
    train.loc[0, "traffic_flow"] = np.nan
    columns = ["traffic_flow", "lanes", "binary_flag", "absent_column"]
    scaler = compute_scaler(train, columns)
    train_non_missing = train["traffic_flow"].dropna()
    assert scaler["traffic_flow"][0] == pytest.approx(
        float(train_non_missing.mean())
    )
    assert scaler["traffic_flow"][1] == pytest.approx(
        float(train_non_missing.std())
    )
    assert "binary_flag" not in scaler
    assert "absent_column" not in scaler
    scaler_before = deepcopy(scaler)

    validation = pd.DataFrame(
        {
            "traffic_flow": rng.normal(loc=500.0, scale=80.0, size=12),
            "lanes": rng.integers(1, 4, size=12).astype(float),
            "binary_flag": np.array([0.0, 1.0] * 6),
        }
    )
    validation.loc[1, "traffic_flow"] = np.nan
    scaled_train = apply_scaler(train, scaler_before)
    assert scaler_before == scaler
    assert float(scaled_train["traffic_flow"].dropna().mean()) == pytest.approx(
        0.0, abs=1e-12
    )
    assert float(scaled_train["traffic_flow"].dropna().std()) == pytest.approx(
        1.0, abs=1e-12
    )

    scaled_validation = apply_scaler(validation, scaler_before)
    mu, sd = scaler["traffic_flow"]
    expected_validation = (validation["traffic_flow"] - mu) / sd
    np.testing.assert_allclose(
        scaled_validation["traffic_flow"].to_numpy(),
        expected_validation.to_numpy(),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    assert pd.isna(scaled_validation.loc[1, "traffic_flow"])
    assert scaler_before == scaler

    # Changing the validation distribution must not refit preprocessing.
    altered_validation = validation.copy()
    altered_validation["traffic_flow"] = np.linspace(
        5000.0, 9000.0, len(altered_validation)
    )
    altered_scaled = apply_scaler(altered_validation, scaler_before)
    expected_altered = (altered_validation["traffic_flow"] - mu) / sd
    np.testing.assert_allclose(
        altered_scaled["traffic_flow"].to_numpy(),
        expected_altered.to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    assert scaler_before == scaler
    assert compute_scaler(train, columns) == scaler


def test_training_only_reference_levels_rank_reduction_and_interactions():
    train_frame = pd.DataFrame(
        {
            "hour_of_day": [9.0, 10.5, 12.0, 14.25, 16.0, 18.5, 20.0, 22.0],
            "weekday": [0, 1, 2, 3, 4, 5, 6, 0],
            "relative_hour": [-1.5, -0.5, 0.5, 1.0, 2.5, 3.0, -1.0, 2.0],
            "lanes": [2.0] * 8,
            "road_class": ["A", "B", "C", "A", "B", "C", "B", "A"],
            "speeding": [1, 2, 3, 4, 5, 6, 7, 8],
            "braking": [2, 1, 2, 1, 2, 1, 2, 1],
        }
    )
    spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="weekday",
        event="phases",
        interaction="road_class_phase",
        heterogeneity="none",
    )
    train_design = build_temporal_design(train_frame, spec)
    assert train_design.baseline.road_class_reference == "A"
    assert set(train_design.baseline.road_class_levels) == {"A", "B", "C"}
    assert train_design.baseline.weekday_reference == 0

    validation_frame = train_frame.copy()
    validation_frame["road_class"] = "C"
    validation_frame["lanes"] = [2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0, 3.0]
    validation_frame["speeding"] = [900, 800, 700, 600, 500, 400, 300, 200]
    validation_frame["braking"] = [200, 300, 400, 500, 600, 700, 800, 900]
    validation_own = build_temporal_design(validation_frame, spec)
    assert validation_own.baseline.road_class_reference == "C"

    validation_design = build_temporal_design(
        validation_frame,
        spec,
        baseline=train_design.baseline,
        drop_constant=False,
        check_rank=False,
    )
    assert validation_design.baseline == train_design.baseline
    assert validation_design.baseline.road_class_reference == "A"
    assert set(train_design.columns).issubset(
        validation_design.features.columns
    )

    # Rank reduction uses the training design matrix.  A constant training
    # lane value makes the lanes-by-clock terms dependent and drops them.
    rank_spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="lanes_clock",
        heterogeneity="none",
    )
    rank_train_design = build_temporal_design(train_frame, rank_spec)
    assert {
        "lanes_clock_sin_1",
        "lanes_clock_cos_1",
    } == set(rank_train_design.dropped)
    assert not any(
        name.startswith("lanes_clock") for name in rank_train_design.columns
    )
    rank_validation_design = build_temporal_design(
        validation_frame,
        rank_spec,
        baseline=rank_train_design.baseline,
        drop_constant=False,
        check_rank=False,
    )
    assert set(rank_train_design.columns).issubset(
        rank_validation_design.features.columns
    )
    # Validation has varying lanes, but rank reduction is not recomputed
    # from the validation design matrix.
    assert {
        "lanes_clock_sin_1",
        "lanes_clock_cos_1",
    }.issubset(rank_validation_design.features.columns)
    assert rank_validation_design.baseline == rank_train_design.baseline

    # Validation outcomes cannot change design columns, baseline or the
    # selected interaction terms.
    changed_validation = validation_frame.copy()
    changed_validation["speeding"] = -changed_validation["speeding"] + 10_000
    changed_design = build_temporal_design(
        changed_validation,
        spec,
        baseline=train_design.baseline,
        drop_constant=False,
        check_rank=False,
    )
    pd.testing.assert_frame_equal(
        validation_design.features.reset_index(drop=True),
        changed_design.features.reset_index(drop=True),
    )
    assert changed_design.baseline == train_design.baseline
    assert changed_design.groups == validation_design.groups


def test_fitted_model_reuses_training_reference_and_rank_reduction():
    from metacountregressor.temporal_families import fit_temporal_model

    panel = _event_panel()
    train_mask = panel["fixture_id"].isin(["F0", "F1", "F2"])
    validation_mask = panel["fixture_id"].isin(["F3", "F4", "F5"])
    train = panel.loc[train_mask].copy().reset_index(drop=True)
    train["lanes"] = 2.0
    validation = panel.loc[validation_mask].copy().reset_index(drop=True)
    validation["lanes"] = [2.0, 3.0] * (len(validation) // 2)
    validation["road_class"] = "C"

    reference_spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="road_class_phase",
        heterogeneity="none",
    )
    reference_model = fit_temporal_model(
        train,
        "speeding",
        reference_spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
    )
    assert reference_model.baseline.road_class_reference == "A"
    reference_predictions = np.asarray(
        reference_model.predict(validation), dtype=float
    )
    assert np.isfinite(reference_predictions).all()
    assert reference_model.baseline.road_class_reference == "A"

    rank_spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="lanes_clock",
        heterogeneity="none",
    )
    rank_model = fit_temporal_model(
        train,
        "speeding",
        rank_spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
    )
    assert {
        "lanes_clock_sin_1",
        "lanes_clock_cos_1",
    }.issubset(rank_model.design.dropped)
    assert not any(
        name.startswith("lanes_clock") for name in rank_model.design.columns
    )
    varying_lanes_prediction = np.asarray(
        rank_model.predict(validation), dtype=float
    )
    altered_lanes = validation.copy()
    altered_lanes["lanes"] = 7.5
    altered_lanes_prediction = np.asarray(
        rank_model.predict(altered_lanes), dtype=float
    )
    assert np.isfinite(varying_lanes_prediction).all()
    np.testing.assert_allclose(
        varying_lanes_prediction,
        altered_lanes_prediction,
        rtol=0,
        atol=1e-12,
    )
