"""Tests for separable temporal families and production temporal search.

The count-data examples are clearly labelled synthetic panels.  They check the
reference feature builder, hierarchy and alias rejection, the production
MetaCountRegressor estimation path, fixture-disjoint held-out comparison,
warm starts/cache consistency and segment-by-bin prediction export.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

import metacountregressor.temporal_families as temporal_families_module
from metacountregressor.temporal_families import (
    TemporalBaseline,
    TemporalDesignConfig,
    TemporalModelHistory,
    TemporalSearchResult,
    TemporalSpec,
    build_temporal_design,
    candidates,
    compare_temporal_forecast_surfaces,
    compare_temporal_model_surfaces,
    default_temporal_specs,
    design,
    export_segment_bin_predictions,
    extended_candidates,
    fit_temporal_model,
    fit_temporal_search,
    temporal_neighbours,
)
from metacountregressor.validation import make_folds


def _reference_frame():
    return pd.DataFrame(
        {
            "hour_of_day": [17.0, 19.0, 23.0],
            "weekday": [1, 2, 3],
            "relative_hour": [-1.0, 1.0, 3.0],
            "stadium_distance": [1.0, 2.0, 3.0],
            "lanes": [2.0, 3.0, 4.0],
        }
    )


# ---------------------------------------------------------------------------
# Portable reference tests
# ---------------------------------------------------------------------------


def test_distinct_temporal_groups():
    frame = _reference_frame()
    matrix = design(
        frame,
        TemporalSpec(
            general="fourier", event="phases", interaction="distance_phase"
        ),
    )
    assert matrix.pre_game.tolist() == [1.0, 0.0, 0.0]
    assert matrix.post_game.tolist() == [0.0, 0.0, 1.0]
    assert np.isclose(matrix.distance_post.iloc[2], 3.0)
    assert "clock_sin_1" in matrix and "weekday_1" in matrix


def test_hierarchy_and_schema():
    frame = _reference_frame()
    with pytest.raises(ValueError):
        design(
            frame,
            TemporalSpec(
                general="none", event="phases", interaction="lanes_clock"
            ),
        )
    for spec in candidates():
        matrix = design(frame, spec)
        assert matrix.columns.is_unique
        assert np.isfinite(matrix.to_numpy()).all()


def test_no_event_is_clock_only():
    frame = _reference_frame()
    first = design(frame, TemporalSpec(event="none"))
    frame["relative_hour"] += 8.0
    second = design(frame, TemporalSpec(event="none"))
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Specification, hierarchy, references and feature determinism
# ---------------------------------------------------------------------------


def test_temporal_spec_serialises_and_hashes_semantically():
    first = TemporalSpec("none", order=1, calendar="none", event="none")
    second = TemporalSpec("none", order=3, calendar="none", event="none")
    assert first.to_dict() != second.to_dict()
    assert first.canonical_hash() == second.canonical_hash()
    assert first.group_names() == ()
    assert TemporalSpec(general="fourier", calendar="none", event="none").group_names() == (
        "general",
    )
    assert TemporalDesignConfig().canonical_hash()
    assert json.loads(first.canonical_json())["schema"] == "temporal_spec_v1"
    restored = TemporalSpec.from_dict(first.to_dict())
    assert restored == first
    assert restored.canonical_hash() == first.canonical_hash()
    with pytest.raises(ValueError):
        TemporalSpec.from_dict({"general": "fourier", "unknown": 1})
    with pytest.raises(ValueError):
        TemporalSpec(interaction="distance_phase", event="none")
    with pytest.raises(ValueError):
        TemporalSpec(order=4)
    with pytest.raises(ValueError):
        TemporalSpec(general="fourier", order=4)


def test_fourier_midnight_and_no_outcome_or_exposure_leakage():
    hours = np.array([0.0, 6.0, 12.0, 18.0, 23.999999])
    frame = pd.DataFrame(
        {
            "hour_of_day": hours,
            "weekday": np.array([0, 1, 2, 3, 4]),
            "relative_hour": np.array([-1.0, 0.5, 1.5, 2.0, 4.0]),
            "outcome": np.array([0.0, 5.0, 1.0, 2.0, 9.0]),
            "exposure": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        }
    )
    spec = TemporalSpec("fourier", order=2, calendar="weekday", event="phases")
    baseline = design(frame, spec)
    assert np.isclose(baseline.loc[0, "clock_sin_1"], 0.0, atol=1e-9)
    assert np.isclose(baseline.loc[0, "clock_cos_1"], 1.0, atol=1e-9)
    assert np.isclose(baseline.loc[1, "clock_sin_1"], 1.0, atol=1e-9)
    assert np.isclose(baseline.loc[2, "clock_sin_1"], 0.0, atol=1e-9)
    assert np.isclose(baseline.loc[3, "clock_sin_1"], -1.0, atol=1e-9)
    # Near-midnight values approach the hour-zero harmonics.
    assert np.isclose(
        baseline.loc[4, "clock_cos_1"], 1.0, atol=1e-5
    )
    changed = frame.copy()
    changed["outcome"] = 1000.0
    changed["exposure"] = 0.0
    pd.testing.assert_frame_equal(
        baseline, design(changed, spec)
    )


def test_categorical_baseline_is_fixed_across_train_and_prediction_frames():
    rows = 24
    relative_pattern = np.array([-1.0, 0.5, 3.0, 2.5])
    train = pd.DataFrame(
        {
            "hour_of_day": (8.0 + np.arange(rows) * 0.7) % 24.0,
            "weekday": np.arange(rows) % 7,
            "relative_hour": relative_pattern[np.arange(rows) % 4],
            "road_class": ["A", "B", "C"] * 8,
        }
    )
    test = pd.DataFrame(
        {
            "hour_of_day": [9.0, 18.0],
            "weekday": [1, 4],
            "relative_hour": [-0.5, 3.0],
            "road_class": ["B", "C"],
        }
    )
    spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="road_class_phase",
    )
    train_design = build_temporal_design(train, spec)
    test_design = build_temporal_design(
        test, spec, baseline=train_design.baseline
    )
    assert train_design.baseline.road_class_reference == "A"
    assert train_design.baseline.road_class_levels == ("A", "B", "C")
    assert test_design.baseline == train_design.baseline
    assert test_design.features.columns.tolist() == (
        train_design.features.columns.tolist()
    )
    assert "road_class_A" not in train_design.features.columns
    assert "road_class_A_pre" not in train_design.features.columns
    assert test_design.features.loc[0, "road_class_B_pre"] == 1.0
    assert test_design.features.loc[1, "road_class_C_post"] == 1.0
    assert "road_class_C_pre" in train_design.parents
    assert set(train_design.parents["road_class_C_pre"]) == {
        "road_class_C",
        "pre_game",
    }


def test_extended_families_build_finite_unique_designs():
    frame = pd.DataFrame(
        {
            "hour_of_day": np.tile([8.0, 12.0, 17.0, 21.0], 2),
            "weekday": [0, 1, 2, 3, 4, 5, 6, 0],
            "relative_hour": [-1.0, 0.5, 1.5, 3.0, -2.0, 0.25, 1.75, 4.0],
            "stadium_distance": [1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 3.0, 4.0],
            "lanes": [2.0, 3.0, 2.0, 4.0, 3.0, 2.0, 4.0, 3.0],
            "road_class": ["A", "B", "C", "A", "B", "C", "A", "B"],
            "speed_limit": [50.0, 60.0, 70.0, 60.0, 50.0, 70.0, 60.0, 50.0],
        }
    )
    for spec in extended_candidates():
        matrix = design(frame, spec)
        assert matrix.columns.is_unique
        assert np.isfinite(matrix.to_numpy()).all()
        production = build_temporal_design(frame, spec)
        assert production.columns == list(production.columns)
    piecewise = build_temporal_design(
        frame, TemporalSpec("fourier", order=1, calendar="none", event="piecewise")
    )
    assert {
        "event_piecewise_pre",
        "event_piecewise_during",
        "event_piecewise_post",
    }.issubset(piecewise.columns)


def test_neighbours_change_one_group_and_parent_terms_are_preserved():
    spec = TemporalSpec(
        "fourier", order=1, calendar="weekday", event="phases"
    )
    neighbours = temporal_neighbours(spec)
    assert neighbours
    hashes = {item.canonical_hash() for item in neighbours}
    assert len(hashes) == len(neighbours)
    assert spec.canonical_hash() not in hashes
    for item in neighbours:
        item.validate()

    frame = pd.DataFrame(
        {
            "hour_of_day": [2.0, 8.0, 11.0, 14.0, 17.0, 19.0, 21.0, 23.0],
            "weekday": [0, 1, 2, 3, 4, 5, 6, 0],
            "relative_hour": [-1.0, 0.25, 0.75, 1.25, 1.75, 2.25, 3.0, 3.5],
            "stadium_distance": [1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5],
            "lanes": [2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0, 3.0],
        }
    )
    lane_design = build_temporal_design(
        frame,
        TemporalSpec(
            general="fourier",
            order=1,
            calendar="none",
            event="phases",
            interaction="lanes_clock",
        ),
    )
    assert lane_design.parents["lanes_clock_sin_1"] == ("clock_sin_1",)
    assert lane_design.with_heredity(["lanes_clock_cos_1"]) == [
        "clock_cos_1",
        "lanes_clock_cos_1",
    ]
    distance_design = build_temporal_design(
        frame,
        TemporalSpec(
            general="fourier",
            order=1,
            calendar="none",
            event="phases",
            interaction="distance_phase",
        ),
    )
    assert "post_game" in distance_design.with_heredity(["distance_post"])


def test_constant_parent_and_dropped_children_are_recorded():
    frame = pd.DataFrame(
        {
            "hour_of_day": [8.0, 12.0, 17.0, 21.0],
            "weekday": [0, 1, 2, 3],
            "relative_hour": [-2.0, -1.0, -0.5, -0.25],
            "stadium_distance": [1.0, 2.0, 3.0, 4.0],
        }
    )
    design_obj = build_temporal_design(
        frame,
        TemporalSpec(
            general="fourier",
            order=1,
            calendar="none",
            event="phases",
            interaction="distance_phase",
        ),
    )
    assert "post_game" in design_obj.dropped
    assert "distance_post" in design_obj.dropped
    assert "event" not in design_obj.groups
    for members in design_obj.groups.values():
        for member in members:
            for parent in design_obj.parents.get(member, ()):
                assert parent in design_obj.columns


def test_invalid_parented_spec_is_rejected_in_search():
    frame = _reference_frame()
    spec = TemporalSpec(
        general="fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="distance_phase",
    )
    renamed = frame.drop(columns=["stadium_distance"])
    with pytest.raises(ValueError, match="stadium_distance"):
        fit_temporal_search(
            renamed.assign(
                outcome=[0, 1, 2],
                exposure=[1.0, 1.0, 1.0],
                fixture_id=["F1", "F1", "F2"],
                segment_id=["S1", "S1", "S1"],
            ),
            "outcome",
            specs=[spec],
            exposure_col="exposure",
            fixture_col="fixture_id",
            segment_col="segment_id",
            R=2,
        )


# ---------------------------------------------------------------------------
# Synthetic production search and export
# ---------------------------------------------------------------------------


def _synthetic_panel(*, with_event_effect: bool = True) -> pd.DataFrame:
    """Clearly labelled synthetic panel (no empirical claim)."""
    rng = np.random.default_rng(12)
    records = []
    fixtures = [f"F{i}" for i in range(8)]
    segments = ["S1", "S2", "S3"]
    for fixture_index, fixture in enumerate(fixtures):
        for segment in segments:
            for bin_index in range(6):
                records.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": int(bin_index),
                        "hour_of_day": float((17 + bin_index * 0.25) % 24),
                        "weekday": int((fixture_index + bin_index) % 7),
                        "relative_hour": float(-1.0 + bin_index * 1.0),
                        "stadium_distance": float(1 + bin_index * 0.5),
                        "lanes": float(2 + int(segment[-1])),
                        "road_class": float(int(segment[-1])),
                        "speed_limit": float(50 + 10 * int(segment[-1])),
                        "spatial_x": float(rng.normal()),
                        "exposure": float(rng.uniform(0.8, 2.0)),
                    }
                )
    panel = pd.DataFrame(records)
    event_component = (
        (
            0.9 * (panel["relative_hour"] >= 2.0).astype(float)
            + 0.3 * (panel["relative_hour"] < 0).astype(float)
        )
        if with_event_effect
        else 0.0
    )
    eta_speed = (
        0.1
        + 0.25 * panel["spatial_x"]
        + 0.2 * np.sin(2 * np.pi * panel["hour_of_day"] / 24)
        + event_component
    )
    eta_brake = (
        0.0
        + 0.2 * panel["spatial_x"]
        + 0.7 * (panel["relative_hour"] >= 2.0).astype(float)
        + 0.2 * np.cos(2 * np.pi * panel["hour_of_day"] / 24)
    )
    panel["speeding"] = rng.poisson(panel["exposure"] * np.exp(eta_speed))
    panel["braking"] = rng.poisson(panel["exposure"] * np.exp(eta_brake))
    return panel


@pytest.fixture(scope="module")
def synthetic_panel():
    return _synthetic_panel(with_event_effect=True)


@pytest.fixture(scope="module")
def search_bundle(synthetic_panel):
    specs = [
        TemporalSpec("none", calendar="none", event="none"),
        TemporalSpec(
            "fourier", order=1, calendar="none", event="none"
        ),
        TemporalSpec(
            "fourier", order=1, calendar="none", event="phases"
        ),
        TemporalSpec(
            "fourier",
            order=1,
            calendar="none",
            event="phases",
            heterogeneity="segment_effects",
        ),
    ]
    history = TemporalModelHistory()
    result = fit_temporal_search(
        synthetic_panel,
        "speeding",
        specs=specs,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        n_splits=2,
        random_state=3,
        history=history,
    )
    return {
        "panel": synthetic_panel,
        "specs": specs,
        "history": history,
        "result": result,
    }


def test_fixture_disjoint_search_recovers_event_family_with_warm_starts(
    search_bundle,
):
    panel = search_bundle["panel"]
    result = search_bundle["result"]
    assert len(result.records) == 4
    summary = result.summary()
    assert set(summary["fit_status"]) == {"ok"}
    assert "none" in set(summary["general"])
    assert "fourier" in set(summary["general"])
    assert "phases" in set(summary["event"])
    assert "segment_effects" in set(summary["heterogeneity"])

    # Fixture-disjoint folds cover every row once.
    for fold in result.folds:
        train_fixtures = set(
            panel["fixture_id"].iloc[fold.train_positions]
        )
        test_fixtures = set(panel["fixture_id"].iloc[fold.test_positions])
        assert train_fixtures.isdisjoint(test_fixtures)
        assert train_fixtures | test_fixtures == set(panel["fixture_id"])

    # The planted synthetic event effect selects the event family.
    assert result.selected_spec.event == "phases"
    assert result.selected_spec.heterogeneity == "none"
    assert result.selected_groups.get("event") == [
        "pre_game",
        "post_game",
    ]
    assert result.selected_groups.get("general")
    selected_record = next(
        record
        for record in result.records
        if record["spec_hash"] == result.selected_spec.canonical_hash()
    )
    spatial_record = next(
        record for record in result.records if record["general"] == "none"
    )
    assert (
        selected_record["held_out_deviance"]
        < spatial_record["held_out_deviance"]
    )
    assert result.selected_model_hash == result.fitted_model.model_hash
    assert result.fitted_model is not None
    fixed_names = list(result.fitted_model.model_spec.fixed_names)
    raw_params = result.fitted_model.params
    post_index = fixed_names.index("post_game")
    # Post-game coefficient is positive in the planted synthetic panel.
    assert raw_params[post_index] > 0.2

    # Held-out predictions are finite, non-negative and complete.
    heldout = result.held_out_predictions[result.selected_spec.canonical_hash()]
    assert len(heldout) == len(panel)
    assert heldout.index.equals(panel.index)
    assert np.isfinite(heldout.to_numpy()).all()
    assert (heldout.to_numpy() >= 0.0).all()
    assert "calibration" in selected_record
    assert "temporal_ranking" in selected_record

    # The candidate inventory covers M0 spatial, M1 general, M2 event and
    # M3 segment-event forecast surfaces for downstream comparison.
    inventory = result.candidate_inventory
    assert len(inventory) == 4
    assert {"none", "fourier"}.issubset(set(inventory["general"]))
    assert "phases" in set(inventory["event"])
    assert "segment_effects" in set(inventory["heterogeneity"])

    # Nested warm starts align parents and zero new terms.
    event_record = next(
        record
        for record in result.records
        if record["event"] == "phases"
        and record["heterogeneity"] == "none"
    )
    assert event_record["warm_started"] is True
    assert any(
        "clock_sin_1" in term
        for term in event_record["warm_start_matched_terms"]
    )
    assert any(
        "pre_game" in term
        for term in event_record["warm_start_new_terms_zeroed"]
    )
    assert result.history.records


def test_cached_search_reuses_identical_estimates(search_bundle):
    panel = search_bundle["panel"]
    original = search_bundle["result"]
    history = copy.deepcopy(search_bundle["history"])
    hits_before = history.hits
    cached = fit_temporal_search(
        panel,
        "speeding",
        specs=search_bundle["specs"],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        n_splits=2,
        random_state=3,
        history=history,
    )
    assert history.hits > hits_before
    assert cached.selected_spec == original.selected_spec
    pd.testing.assert_frame_equal(
        cached.summary()[
            ["spec_hash", "held_out_deviance", "mean_bic"]
        ].reset_index(drop=True),
        original.summary()[
            ["spec_hash", "held_out_deviance", "mean_bic"]
        ].reset_index(drop=True),
    )
    for spec_hash, predictions in original.held_out_predictions.items():
        pd.testing.assert_series_equal(
            cached.held_out_predictions[spec_hash], predictions
        )
    assert all(
        record["cache_hits"] == len(original.folds)
        for record in cached.records
    )


def test_history_save_load_restores_cache_states_and_predictions(
    search_bundle, tmp_path
):
    original = search_bundle["result"]
    path = tmp_path / "temporal_history.json"
    search_bundle["history"].save(path)
    loaded = TemporalModelHistory.load(path)
    assert loaded.selected_model_hash == original.selected_model_hash
    assert loaded._states
    assert loaded._predictions
    cached = fit_temporal_search(
        search_bundle["panel"],
        "speeding",
        specs=search_bundle["specs"],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        n_splits=2,
        random_state=3,
        history=loaded,
    )
    assert loaded.hits >= 9
    assert cached.selected_spec == original.selected_spec
    assert cached.selected_model_hash == original.selected_model_hash
    for spec_hash, predictions in original.held_out_predictions.items():
        pd.testing.assert_series_equal(
            cached.held_out_predictions[spec_hash], predictions
        )
    np.testing.assert_allclose(
        cached.fitted_model.predict(search_bundle["panel"]),
        original.fitted_model.predict(search_bundle["panel"]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_default_spec_inventory_includes_heterogeneity_and_extended_families():
    panel = _synthetic_panel(with_event_effect=True)
    specs = default_temporal_specs(panel)
    assert {spec.heterogeneity for spec in specs}.issuperset(
        {"none", "grouped", "segment_effects", "random_coefficients"}
    )
    assert {spec.interaction for spec in specs}.issuperset(
        {
            "distance_phase",
            "lanes_clock",
            "road_class_phase",
            "speed_limit_postgame",
        }
    )
    assert len({spec.canonical_hash() for spec in specs}) == len(specs)
    segment_specs = [
        spec for spec in specs if spec.heterogeneity == "segment_effects"
    ]
    random_specs = [
        spec for spec in specs if spec.heterogeneity == "random_coefficients"
    ]
    assert len(segment_specs) == 1
    assert len(random_specs) == 1
    assert segment_specs[0].general == "none"
    assert segment_specs[0].event == "phases"
    assert random_specs[0].general == "none"
    assert random_specs[0].event == "phases"

    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])
    ]
    small_specs = default_temporal_specs(small)
    small_heterogeneity = {
        spec.heterogeneity for spec in small_specs
    }
    assert "grouped" not in small_heterogeneity
    assert {"segment_effects", "random_coefficients"}.issubset(
        small_heterogeneity
    )
    six_fixture_panel = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2", "F3", "F4", "F5"])
    ]
    assert "grouped" not in {
        spec.heterogeneity for spec in default_temporal_specs(six_fixture_panel)
    }


def test_default_search_branch_runs_end_to_end_including_random_coefficients(
    monkeypatch,
):
    panel = _synthetic_panel(with_event_effect=True)
    specs = [
        TemporalSpec("none", calendar="none", event="none"),
        TemporalSpec("fourier", order=1, calendar="none", event="none"),
        TemporalSpec(
            "fourier",
            order=1,
            calendar="none",
            event="none",
            heterogeneity="random_coefficients",
        ),
    ]
    monkeypatch.setattr(
        temporal_families_module,
        "default_temporal_specs",
        lambda *args, **kwargs: list(specs),
    )
    train_ids = panel.index[
        ~panel["fixture_id"].isin(["F6", "F7"])
    ].tolist()
    test_ids = panel.index[
        panel["fixture_id"].isin(["F6", "F7"])
    ].tolist()
    folds = make_folds(
        panel,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=panel["fixture_id"],
    )
    result = fit_temporal_search(
        panel,
        "speeding",
        specs=None,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        folds=folds,
        refit=False,
    )
    assert set(result.summary()["fit_status"]) == {"ok"}
    random_records = [
        record
        for record in result.records
        if record["heterogeneity"] == "random_coefficients"
    ]
    assert len(random_records) == 1
    assert random_records[0]["fit_status"] == "ok"
    assert random_records[0]["held_out_deviance"] >= 0.0


def test_real_small_panel_default_search_is_finite_and_complete():
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])
    ].reset_index(drop=True)
    train_ids = small.index[small["fixture_id"] != "F3"].tolist()
    test_ids = small.index[small["fixture_id"] == "F3"].tolist()
    folds = make_folds(
        small,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=small["fixture_id"],
    )
    result = fit_temporal_search(
        small,
        "speeding",
        specs=None,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        folds=folds,
        refit=False,
    )
    summary = result.summary()
    assert set(summary["fit_status"]) == {"ok"}
    assert np.isfinite(
        summary["held_out_deviance"].astype(float).to_numpy()
    ).all()
    heterogeneity = {record["heterogeneity"] for record in result.records}
    assert "grouped" not in heterogeneity
    assert {"segment_effects", "random_coefficients"}.issubset(
        heterogeneity
    )
    random_record = next(
        record
        for record in result.records
        if record["heterogeneity"] == "random_coefficients"
    )
    assert random_record["fit_status"] == "ok"
    random_folds = random_record["folds"]
    assert random_folds
    assert all(fold["fit_status"] == "ok" for fold in random_folds)
    assert all(fold["fit_attempts"] == 1 for fold in random_folds)
    assert all(fold["retry_used"] is False for fold in random_folds)


def test_nonfinite_validation_failure_marks_history_record_failed(
    monkeypatch,
):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    train_ids = small.index[small["fixture_id"] != "F2"].tolist()
    test_ids = small.index[small["fixture_id"] == "F2"].tolist()
    folds = make_folds(
        small,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=small["fixture_id"],
    )
    original_predict = temporal_families_module._predict_from_state

    def nonfinite_predict(*args, **kwargs):
        prediction = original_predict(*args, **kwargs)
        return np.where(np.asarray(prediction) >= 0.0, np.nan, prediction)

    monkeypatch.setattr(
        temporal_families_module, "_predict_from_state", nonfinite_predict
    )
    history = TemporalModelHistory()
    spec = TemporalSpec("none", calendar="none", event="none")
    with pytest.raises(RuntimeError):
        fit_temporal_search(
            small,
            "speeding",
            specs=[spec],
            exposure_col="exposure",
            base_terms=["spatial_x"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=3,
            folds=folds,
            history=history,
            refit=False,
        )
    failed_record = history.records[-1]
    assert failed_record["fit_status"] == "failed"
    assert "non-finite" in failed_record["error"]
    assert history.get(str(failed_record["cache_key"])) is None


def test_convergence_failure_retries_once_from_fresh_start(monkeypatch):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    spec = TemporalSpec(
        "fourier", order=1, calendar="none", event="none"
    )
    original = temporal_families_module.ExperimentBuilder.fit_manual_model
    calls = []

    def flaky_fit(self, *args, **kwargs):
        calls.append(bool(kwargs.get("use_prefit_start", True)))
        if len(calls) == 1:
            raise RuntimeError(
                "optimizer reached max iterations (2000) without convergence"
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        temporal_families_module.ExperimentBuilder,
        "fit_manual_model",
        flaky_fit,
    )
    model = fit_temporal_model(
        small,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=3,
    )
    assert calls == [True, False]
    assert model.state.fit_summary["loglik"] is not None
    assert np.isfinite(model.predict(small)).all()


def test_persistent_convergence_failure_falls_back_to_slsqp(monkeypatch):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    spec = TemporalSpec(
        "fourier", order=1, calendar="none", event="none"
    )
    original = temporal_families_module.ExperimentBuilder.fit_manual_model
    calls = []

    def flaky_fit(self, *args, **kwargs):
        calls.append((
            bool(kwargs.get("use_prefit_start", True)),
            bool(kwargs.get("_fallback_slsqp", False)),
        ))
        if len(calls) <= 2:
            raise RuntimeError(
                "optimizer reached max iterations (2000) without convergence"
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        temporal_families_module.ExperimentBuilder,
        "fit_manual_model",
        flaky_fit,
    )
    model = fit_temporal_model(
        small,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=3,
    )
    assert calls == [(True, False), (False, False), (True, True)]
    assert model.state.fit_summary["loglik"] is not None
    assert np.isfinite(model.predict(small)).all()


def test_fitted_model_and_search_result_predict_honor_patched_hook(
    monkeypatch,
):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    spec = TemporalSpec("none", calendar="none", event="none")
    model = fit_temporal_model(
        small,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
    )
    result = TemporalSearchResult(
        outcome_col="speeding",
        selected_spec=spec,
        selected_model_hash=model.model_hash,
        records=[],
        rejected=[],
        history=TemporalModelHistory(),
        folds=None,
        fitted_model=model,
    )
    original_predict = temporal_families_module._predict_from_state
    calls = []

    def zero_predict(*args, **kwargs):
        calls.append(True)
        prediction = original_predict(*args, **kwargs)
        return np.zeros_like(np.asarray(prediction, dtype=float))

    monkeypatch.setattr(
        temporal_families_module, "_predict_from_state", zero_predict
    )
    zeros = np.zeros(len(small), dtype=float)
    assert np.array_equal(model.predict(small), zeros)
    assert np.array_equal(result.predict(small), zeros)
    assert len(calls) == 2


def test_search_refit_held_out_predictions_honor_patched_hook(monkeypatch):
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2"])
    ].reset_index(drop=True)
    train_ids = small.index[small["fixture_id"] != "F2"].tolist()
    test_ids = small.index[small["fixture_id"] == "F2"].tolist()
    folds = make_folds(
        small,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=small["fixture_id"],
    )
    spec = TemporalSpec("none", calendar="none", event="none")
    original_predict = temporal_families_module._predict_from_state
    calls = []

    def constant_predict(*args, **kwargs):
        calls.append(True)
        prediction = original_predict(*args, **kwargs)
        return np.full(np.asarray(prediction).shape, 3.0, dtype=float)

    monkeypatch.setattr(
        temporal_families_module, "_predict_from_state", constant_predict
    )
    history = TemporalModelHistory()
    search_kwargs = {
        "specs": [spec],
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 3,
        "folds": folds,
        "history": history,
        "refit": True,
    }
    result = fit_temporal_search(small, "speeding", **search_kwargs)
    assert result.fitted_model is not None
    assert calls == [True] * len(result.folds)
    key = result.selected_spec.canonical_hash()
    test_labels = small.index[small["fixture_id"] == "F2"]
    heldout = result.held_out_predictions[key]
    assert heldout.index.equals(small.index)
    assert heldout.drop(index=test_labels).isna().all()
    np.testing.assert_allclose(heldout.loc[test_labels].to_numpy(), 3.0)

    # A cache hit reuses stored predictions and does not call the hook.
    calls_before_cache = len(calls)
    cached = fit_temporal_search(small, "speeding", **search_kwargs)
    assert len(calls) == calls_before_cache
    assert cached.selected_spec == spec
    assert all(
        record["cache_hits"] == len(result.folds)
        for record in cached.records
    )
    np.testing.assert_allclose(
        cached.held_out_predictions[key].loc[test_labels].to_numpy(), 3.0
    )

    # use_cache=False reruns the patched hook with the same history.
    rerun = fit_temporal_search(
        small, "speeding", **{**search_kwargs, "use_cache": False}
    )
    assert rerun.fitted_model is not None
    assert len(calls) == calls_before_cache + len(result.folds)
    assert rerun.selected_spec == spec
    assert all(record["cache_hits"] == 0 for record in rerun.records)
    np.testing.assert_allclose(
        rerun.held_out_predictions[key].loc[test_labels].to_numpy(), 3.0
    )


def test_min_improvement_selects_simpler_model_within_tolerance(
    search_bundle,
):
    history = copy.deepcopy(search_bundle["history"])
    original = search_bundle["result"]
    result = fit_temporal_search(
        search_bundle["panel"],
        "speeding",
        specs=search_bundle["specs"],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        folds=original.folds,
        history=history,
        refit=False,
        min_improvement=1e6,
    )
    assert result.selected_spec.general == "none"
    assert result.selected_spec.event == "none"
    assert int(result.summary().iloc[0]["n_features"]) == 0


def test_nb2_and_nb1_fit_and_use_correct_interval_variance():
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])
    ].reset_index(drop=True)
    spec = TemporalSpec(
        "fourier", order=1, calendar="none", event="phases"
    )
    for family in ("nb", "nb1"):
        model = fit_temporal_model(
            small,
            "speeding",
            spec,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family=family,
            R=3,
        )
        assert model.model_spec.model == family
        assert np.isfinite(model.fit_summary["loglik"])
        frame = small.iloc[:8].reset_index(drop=True)
        lower, upper = model.predict_interval(frame, level=0.90)
        assert np.isfinite(lower).all()
        assert np.isfinite(upper).all()
        assert (upper >= lower).all()
        mean = model.predict(frame)
        dispersion_index = model.state.param_index.get("dispersion")
        assert dispersion_index is not None
        alpha = float(
            np.exp(
                np.clip(
                    model.state.params[int(dispersion_index)],
                    -20.0,
                    20.0,
                )
            )
        )
        q = 0.05
        positive = np.maximum(mean, 1e-12)
        if family == "nb":
            size = 1.0 / alpha
            probability = size / (size + positive)
        else:
            size = positive / alpha
            probability = 1.0 / (1.0 + alpha)
        expected_lower = scipy_stats.nbinom.ppf(q, size, probability)
        expected_upper = scipy_stats.nbinom.ppf(1.0 - q, size, probability)
        np.testing.assert_allclose(lower, expected_lower, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(upper, expected_upper, rtol=1e-6, atol=1e-6)


def test_grouped_and_random_predictions_are_stable_on_subsets():
    panel = _synthetic_panel(with_event_effect=True)
    segment_spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="none",
        heterogeneity="segment_effects",
    )
    segment_model = fit_temporal_model(
        panel,
        "speeding",
        segment_spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
    )
    subset = panel.iloc[::3].reset_index(drop=True)
    full_prediction = segment_model.predict(panel)
    subset_prediction = segment_model.predict(subset)
    assert np.isfinite(full_prediction).all()
    assert np.isfinite(subset_prediction).all()
    np.testing.assert_allclose(
        full_prediction[::3], subset_prediction, rtol=1e-5, atol=1e-5
    )

    random_spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="none",
        heterogeneity="random_coefficients",
    )
    random_model = fit_temporal_model(
        panel,
        "speeding",
        random_spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
    )
    first = random_model.predict(panel)
    second = random_model.predict(panel)
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12)
    subset_random = random_model.predict(subset)
    assert np.isfinite(first).all()
    assert np.isfinite(subset_random).all()
    assert (first >= 0.0).all()
    assert (subset_random >= 0.0).all()
    # Population-level mean predictions should be close across row subsets.
    np.testing.assert_allclose(
        first[::3], subset_random, rtol=0.25, atol=0.25
    )


def test_warm_start_matches_cold_optimum(search_bundle):
    panel = search_bundle["panel"]
    result = search_bundle["result"]
    spec = result.selected_spec
    history = copy.deepcopy(search_bundle["history"])
    warm = fit_temporal_model(
        panel,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        history=history,
        use_cache=False,
        warm_start=True,
    )
    warm_record = history.records[-1]
    assert warm_record["warm_started"] is True
    cold = fit_temporal_model(
        panel,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
        history=None,
        use_cache=False,
        warm_start=False,
    )
    assert np.isclose(
        warm.fit_summary["loglik"],
        cold.fit_summary["loglik"],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        warm.predict(panel), cold.predict(panel), rtol=1e-4, atol=1e-4
    )


def test_duplicate_canonical_and_aliased_designs_are_rejected(
    synthetic_panel,
):
    small = (
        synthetic_panel[synthetic_panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])]
        .reset_index(drop=True)
        .copy()
    )
    small["lanes"] = 1.0
    train_ids = small.index[small["fixture_id"] != "F3"].tolist()
    test_ids = small.index[small["fixture_id"] == "F3"].tolist()
    folds = make_folds(
        small,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=small["fixture_id"],
    )
    general = TemporalSpec(
        "fourier", order=1, calendar="none", event="none"
    )
    spatial = TemporalSpec("none", order=1, calendar="none", event="none")
    spatial_alias = TemporalSpec(
        "none", order=3, calendar="none", event="none"
    )
    design_alias = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="none",
        interaction="lanes_clock",
    )
    result = fit_temporal_search(
        small,
        "speeding",
        specs=[general, spatial, spatial_alias, design_alias],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=3,
        folds=folds,
        refit=False,
    )
    reasons = {entry["reason"] for entry in result.rejected}
    assert "duplicate_canonical_spec" in reasons
    assert "duplicate_design_matrix" in reasons
    assert {record["spec_hash"] for record in result.records} == {
        general.canonical_hash(),
        spatial.canonical_hash(),
    }
    assert result.fitted_model is None
    with pytest.raises(RuntimeError):
        result.predict(small)


def test_null_synthetic_panel_does_not_select_event_family():
    panel = _synthetic_panel(with_event_effect=False)
    small = panel.reset_index(drop=True)
    train_ids = small.index[
        ~small["fixture_id"].isin(["F6", "F7"])
    ].tolist()
    test_ids = small.index[
        small["fixture_id"].isin(["F6", "F7"])
    ].tolist()
    folds = make_folds(
        small,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=small["fixture_id"],
    )
    general = TemporalSpec(
        "fourier", order=1, calendar="none", event="none"
    )
    event = TemporalSpec(
        "fourier", order=1, calendar="none", event="phases"
    )
    result = fit_temporal_search(
        small,
        "speeding",
        specs=[general, event],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=3,
        folds=folds,
        refit=False,
    )
    assert result.selected_spec.event == "none"


def test_export_has_required_columns_and_zero_exposure_semantics(
    synthetic_panel,
):
    panel = synthetic_panel
    spec = TemporalSpec(
        "fourier", order=1, calendar="none", event="phases"
    )
    speeding_model = fit_temporal_model(
        panel,
        "speeding",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
    )
    braking_model = fit_temporal_model(
        panel,
        "braking",
        spec,
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=4,
    )
    export = export_segment_bin_predictions(
        panel,
        speeding_model=speeding_model,
        braking_model=braking_model,
    )
    required = {
        "fixture_id",
        "segment_id",
        "bin",
        "pred_speeding",
        "pred_braking",
    }
    assert required.issubset(export.columns)
    assert len(export) == len(panel)
    assert np.isfinite(export["pred_speeding"]).all()
    assert np.isfinite(export["pred_braking"]).all()
    assert (export["pred_speeding"] >= 0.0).all()
    assert (export["pred_braking"] >= 0.0).all()
    assert "pred_speeding_lower" in export.columns
    assert "pred_speeding_upper" in export.columns

    # Outcome values must not alter prediction; zero exposure gives zero.
    frame_for_prediction = panel.copy()
    frame_for_prediction["speeding"] = 0
    frame_for_prediction["braking"] = 0
    export_changed = export_segment_bin_predictions(
        frame_for_prediction,
        speeding_model=speeding_model,
        braking_model=braking_model,
    )
    np.testing.assert_allclose(
        export["pred_speeding"], export_changed["pred_speeding"]
    )
    np.testing.assert_allclose(
        export["pred_braking"], export_changed["pred_braking"]
    )

    zero_row = panel.iloc[[0]].copy()
    zero_row["exposure"] = 0.0
    zero_row["speeding"] = 0
    zero_row["braking"] = 0
    zero_export = export_segment_bin_predictions(
        zero_row,
        speeding_model=speeding_model,
        braking_model=braking_model,
    )
    assert zero_export.loc[0, "pred_speeding"] == 0.0
    assert zero_export.loc[0, "pred_braking"] == 0.0
    assert zero_export.loc[0, "pred_speeding_upper"] == 0.0


def test_compare_temporal_forecast_surfaces_uses_shared_policy():
    grid = pd.DataFrame(
        [
            {
                "fixture_id": fixture,
                "segment_id": segment,
                "bin": bin_index,
            }
            for fixture in ("F0", "F1")
            for segment in ("S1", "S2")
            for bin_index in range(4)
        ]
    )
    m0 = grid.copy()
    m0["pred_speeding"] = np.where(
        (m0["segment_id"] == "S1") & (m0["bin"] == 0), 10.0, 0.0
    )
    m0["pred_braking"] = 0.0
    m1 = grid.copy()
    m1["pred_speeding"] = np.where(
        (m1["segment_id"] == "S2") & (m1["bin"] == 3), 10.0, 0.0
    )
    m1["pred_braking"] = 0.0
    result = compare_temporal_forecast_surfaces(
        {"M0": m0, "M1": m1},
        shift_bins=2,
        squad_size=1,
        baseline="M0",
    )
    assert result["baseline"] == "M0"
    assert result["policy"]["post_network_size"] == len(grid)
    assert list(result["summary"]["surface"]) == ["M0", "M1"]
    assert (result["summary"]["n_shifts"] == 2).all()
    selected = result["selected_shifts"]
    m0_rows = selected[selected["surface"] == "M0"]
    assert set(m0_rows["segment_id"]) == {"S1"}
    assert set(m0_rows["start_bin"]) == {0}
    assert set(m0_rows["end_bin"]) == {1}
    assert np.allclose(m0_rows["pred_speeding"], 10.0)
    m1_rows = selected[selected["surface"] == "M1"]
    assert set(m1_rows["segment_id"]) == {"S2"}
    assert set(m1_rows["start_bin"]) == {2}
    assert set(m1_rows["end_bin"]) == {3}
    comparison = result["comparison"].set_index("surface")
    assert bool(comparison.loc["M0", "same_decision"])
    assert int(comparison.loc["M0", "n_changed_shifts"]) == 0
    assert not bool(comparison.loc["M1", "same_decision"])
    assert int(comparison.loc["M1", "n_common_shifts"]) == 0
    assert int(comparison.loc["M1", "n_changed_shifts"]) == 4
    assert float(comparison.loc["M1", "jaccard"]) == 0.0

    with pytest.raises(ValueError):
        compare_temporal_forecast_surfaces({})
    with pytest.raises(ValueError):
        compare_temporal_forecast_surfaces({"M0": m0, "M1": m1.iloc[:-1]})
    with pytest.raises(ValueError):
        compare_temporal_forecast_surfaces({"M0": m0}, shift_bins=0)


def test_compare_temporal_forecast_surfaces_policy_edge_cases():
    grid = pd.DataFrame(
        [
            {
                "fixture_id": fixture,
                "segment_id": segment,
                "bin": bin_index,
            }
            for fixture in ("F0", "F1")
            for segment in ("S1", "S2")
            for bin_index in range(4)
        ]
    )
    multi = grid.copy()
    multi["pred_speeding"] = np.where(
        (multi["segment_id"] == "S1")
        & multi["bin"].isin([0, 2]),
        10.0,
        0.0,
    )
    multi["pred_braking"] = 0.0
    selected = compare_temporal_forecast_surfaces(
        {"M0": multi}, shift_bins=2, squad_size=2
    )["selected_shifts"]
    assert len(selected) == 4
    for fixture in ("F0", "F1"):
        rows = selected[selected["fixture_id"] == fixture].sort_values(
            "start_bin"
        )
        assert rows["start_bin"].tolist() == [0, 2]
        assert rows["end_bin"].tolist() == [1, 3]

    weighted = pd.DataFrame(
        {
            "fixture_id": ["F0", "F0"],
            "segment_id": ["S1", "S2"],
            "bin": [0, 1],
            "pred_speeding": [10.0, 0.0],
            "pred_braking": [0.0, 10.0],
        }
    )
    speed_choice = compare_temporal_forecast_surfaces(
        {"A": weighted},
        shift_bins=1,
        squad_size=1,
        speeding_weight=1.0,
        braking_weight=0.0,
    )
    assert speed_choice["selected_shifts"].iloc[0]["segment_id"] == "S1"
    brake_choice = compare_temporal_forecast_surfaces(
        {"A": weighted},
        shift_bins=1,
        squad_size=1,
        speeding_weight=0.0,
        braking_weight=1.0,
    )
    assert brake_choice["selected_shifts"].iloc[0]["segment_id"] == "S2"

    zero = grid.copy()
    zero["pred_speeding"] = 0.0
    zero["pred_braking"] = 0.0
    zero_result = compare_temporal_forecast_surfaces(
        {"Z": zero}, shift_bins=2, squad_size=2
    )
    assert zero_result["selected_shifts"].empty
    assert int(zero_result["summary"].loc[0, "n_shifts"]) == 0

    categorical = grid.copy()
    categorical["fixture_id"] = categorical["fixture_id"].astype("category")
    categorical["segment_id"] = categorical["segment_id"].astype("category")
    categorical["pred_speeding"] = np.where(
        categorical["bin"].isin([0, 1]), 5.0, 0.0
    )
    categorical["pred_braking"] = 0.0
    categorical_result = compare_temporal_forecast_surfaces(
        {"M0": categorical}, shift_bins=2, squad_size=1
    )
    assert len(categorical_result["selected_shifts"]) == 2


def test_m0_to_m3_exported_surfaces_compare_with_shared_policy():
    panel = _synthetic_panel(with_event_effect=True)
    small = panel[
        panel["fixture_id"].isin(["F0", "F1", "F2", "F3"])
    ].reset_index(drop=True)
    specs = {
        "M0": TemporalSpec("none", order=1, calendar="none", event="none"),
        "M1": TemporalSpec("fourier", order=1, calendar="none", event="none"),
        "M2": TemporalSpec("fourier", order=1, calendar="none", event="phases"),
        "M3": TemporalSpec(
            "fourier",
            order=1,
            calendar="none",
            event="phases",
            heterogeneity="segment_effects",
        ),
    }
    model_surfaces = {}
    for label, spec in specs.items():
        speeding = fit_temporal_model(
            small,
            "speeding",
            spec,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
        )
        braking = fit_temporal_model(
            small,
            "braking",
            spec,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
        )
        model_surfaces[label] = (speeding, braking)
    result = compare_temporal_model_surfaces(
        small,
        model_surfaces,
        baseline="M0",
        shift_bins=2,
        squad_size=1,
    )
    assert result["policy"]["post_network_size"] == len(small)
    assert list(result["summary"]["surface"]) == ["M0", "M1", "M2", "M3"]
    assert set(result["selected_shifts"]["surface"]) == {
        "M0",
        "M1",
        "M2",
        "M3",
    }
    assert np.isfinite(
        result["summary"]["selected_score"].astype(float).to_numpy()
    ).all()
    comparison = result["comparison"].set_index("surface")
    assert set(comparison.index) == {"M0", "M1", "M2", "M3"}
    assert set(comparison["baseline"]) == {"M0"}
    assert bool(comparison.loc["M0", "same_decision"])
    assert int(comparison.loc["M0", "n_changed_shifts"]) == 0
    assert comparison["n_changed_shifts"].notna().all()
    assert comparison["jaccard"].between(0.0, 1.0).all()
    assert (comparison.drop(index="M0")["n_changed_shifts"] > 0).any()
    assert (
        result["selected_shifts"]["start_bin"]
        <= result["selected_shifts"]["end_bin"]
    ).all()


def test_package_exports_temporal_family_api():
    import metacountregressor as package

    assert package.TemporalSpec is TemporalSpec
    assert package.TemporalDesignConfig is TemporalDesignConfig
    assert package.TemporalModelHistory is TemporalModelHistory
    assert package.default_temporal_specs is default_temporal_specs
    assert package.fit_temporal_search is fit_temporal_search
    assert package.fit_temporal_model is fit_temporal_model
    assert (
        package.export_segment_bin_predictions
        is export_segment_bin_predictions
    )
    assert (
        package.compare_temporal_forecast_surfaces
        is compare_temporal_forecast_surfaces
    )
    assert (
        package.compare_temporal_model_surfaces
        is compare_temporal_model_surfaces
    )
