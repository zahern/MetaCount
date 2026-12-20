"""Cache isolation, identity and warm-start tests (issue #53 Test G)."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from metacountregressor._version import __version__ as SOFTWARE_VERSION
from metacountregressor.temporal_families import (
    TemporalFeatureProvenance,
    TemporalModelHistory,
    TemporalSpec,
    fit_temporal_model,
    fit_temporal_search,
)
from metacountregressor.validation import make_folds

SEED = 2026
BIN_MINUTES = 15
EVENT_START = pd.Timestamp("2026-01-03 12:00:00")
ISSUE_TIME = EVENT_START + pd.Timedelta(minutes=2 * BIN_MINUTES)
REQUIRED_IDENTITY_FIELDS = {
    "model_specification",
    "training_data_fingerprint",
    "training_partition",
    "feature_transformation",
    "feature_provenance",
    "forecast_issue_time",
    "forecast_horizon",
    "likelihood_settings",
    "software_version",
    "information_snapshot",
}


def _cache_panel() -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 11)
    records: list[dict[str, object]] = []
    for fixture_index in range(3):
        fixture = f"F{fixture_index}"
        weekday = int(fixture_index % 7)
        for segment_index in range(3):
            segment = f"S{segment_index:02d}"
            spatial_x = float(rng.normal())
            for bin_index in range(6):
                hour = float((12.0 + bin_index * BIN_MINUTES / 60.0) % 24.0)
                relative_hour = float((bin_index - 2) * BIN_MINUTES / 60.0)
                exposure = float(rng.uniform(0.8, 2.0))
                eta_speed = (
                    0.2
                    + 0.25 * spatial_x
                    + 0.2 * bin_index
                    + 0.15 * fixture_index
                )
                eta_brake = (
                    0.1
                    + 0.2 * spatial_x
                    + 0.1 * bin_index
                    + 0.1 * fixture_index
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
                        "speeding": int(rng.poisson(exposure * np.exp(eta_speed))),
                        "braking": int(rng.poisson(exposure * np.exp(eta_brake))),
                    }
                )
    return pd.DataFrame(records)


def _provenance() -> dict[str, TemporalFeatureProvenance]:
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


def test_cache_identity_validation_outcomes_do_not_change_training_fit():
    panel = _cache_panel()
    train_mask = panel["fixture_id"].isin(["F0", "F1"])
    validation_mask = panel["fixture_id"] == "F2"
    assert int(train_mask.sum()) == 36
    assert int(validation_mask.sum()) == 18
    folds = make_folds(
        panel,
        test_ids=panel.index[validation_mask],
        train_ids=panel.index[train_mask],
        groups=panel["fixture_id"],
    )
    assert len(folds) == 1
    fold = folds[0]
    assert set(panel.iloc[fold.train_positions]["fixture_id"]) == {"F0", "F1"}
    assert set(panel.iloc[fold.test_positions]["fixture_id"]) == {"F2"}

    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    history = TemporalModelHistory()
    search_kwargs = {
        "specs": [spec],
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "folds": folds,
        "history": history,
        "refit": False,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": _provenance(),
        "forecast_horizon": 2,
    }

    panel_a = panel.copy()
    result_a = fit_temporal_search(panel_a, "speeding", **search_kwargs)
    assert history.misses == 1
    assert history.hits == 0
    summary_a = result_a.records[0]
    assert summary_a["fit_status"] == "ok"
    assert summary_a["cache_hits"] == 0
    fold_a = summary_a["folds"][0]
    assert fold_a["cache_hit"] is False
    cache_key_a = fold_a["cache_key"]
    state_a = history.get_state(cache_key_a)
    assert state_a is not None
    params_a = np.asarray(state_a.params, dtype=float).copy()
    predictions_a = result_a.held_out_predictions[
        spec.canonical_hash()
    ].copy()
    assert np.isfinite(
        predictions_a.loc[validation_mask].to_numpy()
    ).all()
    assert predictions_a.loc[train_mask].isna().all()
    deviance_a = float(summary_a["held_out_deviance"])
    assert np.isfinite(deviance_a)

    # The covariate snapshot is unchanged, but validation outcomes change.
    panel_b = panel.copy()
    panel_b.loc[validation_mask, "speeding"] = (
        panel_b.loc[validation_mask, "speeding"] * 25 + 500
    )
    panel_b.loc[validation_mask, "braking"] = (
        panel_b.loc[validation_mask, "braking"] * 40 + 700
    )
    assert panel_b.loc[train_mask].equals(panel.loc[train_mask])
    assert not panel_b.loc[validation_mask].equals(panel.loc[validation_mask])

    result_b = fit_temporal_search(panel_b, "speeding", **search_kwargs)
    assert history.misses == 2
    summary_b = result_b.records[0]
    assert summary_b["fit_status"] == "ok"
    assert summary_b["cache_hits"] == 0
    fold_b = summary_b["folds"][0]
    assert fold_b["cache_hit"] is False
    cache_key_b = fold_b["cache_key"]
    assert cache_key_b != cache_key_a
    assert fold_b["warm_context"] == fold_a["warm_context"]
    state_b = history.get_state(cache_key_b)
    assert state_b is not None
    params_b = np.asarray(state_b.params, dtype=float).copy()
    # Training parameters are identical; only validation scoring changed.
    np.testing.assert_allclose(params_a, params_b, rtol=0, atol=1e-6)
    predictions_b = result_b.held_out_predictions[
        spec.canonical_hash()
    ].copy()
    assert np.isfinite(
        predictions_b.loc[validation_mask].to_numpy()
    ).all()
    assert predictions_b.loc[train_mask].isna().all()
    np.testing.assert_allclose(
        predictions_a.to_numpy(),
        predictions_b.to_numpy(),
        rtol=0,
        atol=1e-6,
        equal_nan=True,
    )
    deviance_b = float(summary_b["held_out_deviance"])
    assert np.isfinite(deviance_b)
    assert abs(deviance_a - deviance_b) > 1e-6

    # Cache identity is explicit and includes every required dimension.
    identity = fold_b["cache_identity"]
    assert set(REQUIRED_IDENTITY_FIELDS).issubset(identity)
    assert identity["model_specification"] == spec.canonical_payload()
    assert identity["training_data_fingerprint"]
    assert identity["training_partition"]["fixture_ids"] == ["F0", "F1"]
    assert identity["training_partition"]["n_rows"] == 36
    assert identity["training_partition"]["fingerprint"]
    assert identity["feature_transformation"]["design_config"]
    assert identity["feature_transformation"]["design_signature"]
    assert pd.Timestamp(identity["forecast_issue_time"]) == ISSUE_TIME
    assert identity["forecast_horizon"] == 2
    assert identity["likelihood_settings"] == {
        "family": "poisson",
        "R": 2,
        "outcome": "speeding",
        "exposure": "exposure",
    }
    assert identity["software_version"] == SOFTWARE_VERSION
    assert identity["information_snapshot"]
    assert identity["information_snapshot"] != "full-fit"
    # Validation values alter only the information snapshot, not training
    # identity fields.
    identity_a = fold_a["cache_identity"]
    for key in (
        "model_specification",
        "training_data_fingerprint",
        "training_partition",
        "feature_transformation",
        "feature_provenance",
        "forecast_issue_time",
        "forecast_horizon",
        "likelihood_settings",
        "software_version",
    ):
        assert identity_a[key] == identity[key]
    assert identity_a["information_snapshot"] != identity["information_snapshot"]


def test_training_full_fit_cache_reuse_and_issue_horizon_separation():
    panel = _cache_panel()
    train = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(
        drop=True
    )
    validation = panel[panel["fixture_id"] == "F2"].reset_index(drop=True)
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    history = TemporalModelHistory()
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "history": history,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": _provenance(),
        "forecast_horizon": 1,
    }
    first = fit_temporal_model(train, "speeding", spec, **fit_kwargs)
    assert history.misses == 1
    assert history.hits == 0
    first_record = history.records[-1]
    assert first_record["role"] == "full-fit"
    assert first_record["cache_identity"]["information_snapshot"] == "full-fit"
    assert first_record["cache_identity"]["forecast_horizon"] == 1
    assert pd.Timestamp(
        first_record["cache_identity"]["forecast_issue_time"]
    ) == ISSUE_TIME
    assert set(REQUIRED_IDENTITY_FIELDS).issubset(
        first_record["cache_identity"]
    )
    first_params = np.asarray(first.params, dtype=float).copy()

    # Change validation outcomes only; the training table extracted from the
    # changed panel is byte-for-byte identical and reuses the stored cache.
    panel_after_validation_change = panel.copy()
    validation_mask = panel_after_validation_change["fixture_id"] == "F2"
    panel_after_validation_change.loc[validation_mask, "speeding"] = (
        panel_after_validation_change.loc[validation_mask, "speeding"] * 50
        + 900
    )
    changed_validation = panel_after_validation_change.loc[validation_mask]
    assert not changed_validation.equals(validation)
    train_after_validation_change = panel_after_validation_change[
        panel_after_validation_change["fixture_id"].isin(["F0", "F1"])
    ].reset_index(drop=True)
    assert train_after_validation_change.equals(train)
    second = fit_temporal_model(
        train_after_validation_change,
        "speeding",
        spec,
        **fit_kwargs,
    )
    assert history.misses == 1
    assert history.hits == 1
    assert len(history.records) == 1
    assert second.model_hash == first.model_hash
    np.testing.assert_allclose(
        np.asarray(second.params, dtype=float),
        first_params,
        rtol=0,
        atol=0,
    )

    # A different forecast horizon is a different cache identity.
    horizon_kwargs = {**fit_kwargs, "forecast_horizon": 2}
    third = fit_temporal_model(train, "speeding", spec, **horizon_kwargs)
    assert history.misses == 2
    assert history.hits == 1
    assert len(history.records) == 2
    assert history.records[-1]["cache_identity"]["forecast_horizon"] == 2
    assert (
        history.records[-1]["cache_key"]
        != first_record["cache_key"]
    )
    np.testing.assert_allclose(
        np.asarray(third.params, dtype=float),
        first_params,
        rtol=0,
        atol=1e-6,
    )

    # A different forecast issue time is also a different cache identity.
    later_issue = ISSUE_TIME + pd.Timedelta(minutes=BIN_MINUTES)
    later_provenance = _provenance()
    later_provenance["spatial_x"] = TemporalFeatureProvenance(
        feature_name="spatial_x",
        observation_time=EVENT_START,
        available_at=EVENT_START,
        forecast_issue_time=later_issue,
        source_type="static",
    )
    later_provenance["exposure"] = TemporalFeatureProvenance(
        feature_name="exposure",
        observation_time=EVENT_START,
        available_at=later_issue,
        forecast_issue_time=later_issue,
        source_type="scheduled",
    )
    fourth = fit_temporal_model(
        train,
        "speeding",
        spec,
        **{
            **fit_kwargs,
            "forecast_issue_time": later_issue,
            "feature_provenance": later_provenance,
        },
    )
    assert history.misses == 3
    assert history.hits == 1
    assert len(history.records) == 3
    assert pd.Timestamp(
        history.records[-1]["cache_identity"]["forecast_issue_time"]
    ) == later_issue
    np.testing.assert_allclose(
        np.asarray(fourth.params, dtype=float),
        first_params,
        rtol=0,
        atol=1e-6,
    )


def test_cache_identity_changes_with_feature_provenance_metadata():
    panel = _cache_panel()
    train = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(
        drop=True
    )
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    history = TemporalModelHistory()
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "history": history,
        "warm_start": False,
        "forecast_issue_time": ISSUE_TIME,
        "forecast_horizon": 1,
    }
    provenance_a = _provenance()
    first = fit_temporal_model(
        train,
        "speeding",
        spec,
        feature_provenance=provenance_a,
        **fit_kwargs,
    )
    record_a = history.records[-1]
    assert history.misses == 1
    assert history.hits == 0
    repeated = fit_temporal_model(
        train,
        "speeding",
        spec,
        feature_provenance=provenance_a,
        **fit_kwargs,
    )
    assert history.misses == 1
    assert history.hits == 1
    assert len(history.records) == 1
    assert repeated.model_hash == first.model_hash

    # Same issue time and training data, different provenance metadata.
    provenance_b = _provenance()
    provenance_b["spatial_x"] = TemporalFeatureProvenance(
        feature_name="spatial_x",
        observation_time=EVENT_START + pd.Timedelta(minutes=BIN_MINUTES),
        available_at=EVENT_START,
        forecast_issue_time=ISSUE_TIME,
        source_type="historical",
    )
    changed = fit_temporal_model(
        train,
        "speeding",
        spec,
        feature_provenance=provenance_b,
        **fit_kwargs,
    )
    record_b = history.records[-1]
    assert history.misses == 2
    assert history.hits == 1
    assert len(history.records) == 2
    assert record_b["cache_key"] != record_a["cache_key"]
    assert record_a["cache_identity"]["feature_provenance"]
    assert record_b["cache_identity"]["feature_provenance"]
    assert (
        record_a["cache_identity"]["feature_provenance"]
        != record_b["cache_identity"]["feature_provenance"]
    )
    for key in (
        "model_specification",
        "training_data_fingerprint",
        "training_partition",
        "feature_transformation",
        "forecast_issue_time",
        "forecast_horizon",
        "likelihood_settings",
        "software_version",
        "information_snapshot",
    ):
        assert record_a["cache_identity"][key] == record_b["cache_identity"][key]
    np.testing.assert_allclose(
        np.asarray(changed.params, dtype=float),
        np.asarray(first.params, dtype=float),
        rtol=0,
        atol=1e-6,
    )


def test_cache_misses_when_training_partition_or_rows_change():
    panel = _cache_panel()
    train_a = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(
        drop=True
    )
    train_b = panel[panel["fixture_id"].isin(["F0", "F2"])].reset_index(
        drop=True
    )
    assert len(train_a) == len(train_b) == 36
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    history = TemporalModelHistory()
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "history": history,
        "use_cache": True,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": _provenance(),
        "forecast_horizon": 1,
    }
    first = fit_temporal_model(train_a, "speeding", spec, **fit_kwargs)
    record_a = history.records[-1]
    assert history.misses == 1
    assert history.hits == 0
    fit_temporal_model(train_b, "speeding", spec, **fit_kwargs)
    record_b = history.records[-1]
    assert history.misses == 2
    assert history.hits == 0
    assert len(history.records) == 2
    assert record_b["cache_key"] != record_a["cache_key"]
    assert record_a["cache_identity"]["training_partition"]["fixture_ids"] == [
        "F0",
        "F1",
    ]
    assert record_b["cache_identity"]["training_partition"]["fixture_ids"] == [
        "F0",
        "F2",
    ]
    assert (
        record_a["cache_identity"]["training_data_fingerprint"]
        != record_b["cache_identity"]["training_data_fingerprint"]
    )

    # Changed training rows in the same fixture partition also miss.
    altered_train = train_a.copy()
    altered_train.loc[0, "speeding"] = (
        altered_train.loc[0, "speeding"] + 25
    )
    third = fit_temporal_model(altered_train, "speeding", spec, **fit_kwargs)
    record_c = history.records[-1]
    assert history.misses == 3
    assert history.hits == 0
    assert len(history.records) == 3
    assert record_c["cache_key"] not in {
        record_a["cache_key"],
        record_b["cache_key"],
    }
    assert record_c["cache_identity"]["training_partition"]["fixture_ids"] == [
        "F0",
        "F1",
    ]
    assert (
        record_c["cache_identity"]["training_data_fingerprint"]
        != record_a["cache_identity"]["training_data_fingerprint"]
    )
    assert history.get_state(record_a["cache_key"]) is not None
    assert history.get_state(record_c["cache_key"]) is not None
    assert not np.allclose(
        np.asarray(first.params, dtype=float),
        np.asarray(third.params, dtype=float),
        rtol=0,
        atol=1e-12,
    )


def test_warm_start_only_uses_matching_training_partition_context():
    panel = _cache_panel()
    train = panel[panel["fixture_id"].isin(["F0", "F1"])].reset_index(
        drop=True
    )
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    warm_history = TemporalModelHistory()
    fit_kwargs = {
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "history": warm_history,
        "use_cache": False,
        "warm_start": False,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": _provenance(),
        "forecast_horizon": 1,
    }
    # First fit records the state and warm context for training partition A.
    model_a = fit_temporal_model(
        train, "speeding", spec, **fit_kwargs
    )
    record_a = warm_history.records[-1]
    context_a = str(record_a["warm_context"])
    state_a = warm_history.get_state(record_a["cache_key"])
    assert state_a is not None
    feature_terms = state_a.feature_terms
    assert warm_history.find_warm_state(context_a, feature_terms) is not None
    only_a = deepcopy(warm_history)

    # Change one training outcome; training partition B gets its own context.
    altered_train = train.copy()
    altered_train.loc[0, "speeding"] = (
        altered_train.loc[0, "speeding"] + 25
    )
    model_b = fit_temporal_model(
        altered_train,
        "speeding",
        spec,
        **{**fit_kwargs, "warm_start": True, "history": only_a},
    )
    record_b = only_a.records[-1]
    context_b = str(record_b["warm_context"])
    assert context_b != context_a
    assert record_b["warm_started"] is False
    assert only_a.find_warm_state(context_b, feature_terms) is not None
    # Before partition B was added, its context did not resolve to A's state.
    assert warm_history.find_warm_state(context_b, feature_terms) is None
    assert warm_history.find_warm_state(context_a, feature_terms) is not None
    state_b = only_a.get_state(record_b["cache_key"])
    assert state_b is not None
    assert state_b.feature_terms == feature_terms
    assert not np.allclose(
        np.asarray(model_a.params, dtype=float),
        np.asarray(model_b.params, dtype=float),
        rtol=0,
        atol=1e-12,
    )

    # Warm contexts for a fold depend on the training rows, not validation
    # outcomes.  The same training rows with altered validation outcomes have
    # the same warm context.
    search_history = TemporalModelHistory()
    train_mask = panel["fixture_id"].isin(["F0", "F1"])
    validation_mask = panel["fixture_id"] == "F2"
    holdout = make_folds(
        panel,
        test_ids=panel.index[validation_mask],
        train_ids=panel.index[train_mask],
        groups=panel["fixture_id"],
    )
    search_kwargs = {
        "specs": [spec],
        "exposure_col": "exposure",
        "base_terms": ["spatial_x"],
        "fixture_col": "fixture_id",
        "segment_col": "segment_id",
        "family": "poisson",
        "R": 2,
        "folds": holdout,
        "history": search_history,
        "refit": False,
        "forecast_issue_time": ISSUE_TIME,
        "feature_provenance": _provenance(),
        "forecast_horizon": 1,
    }
    first_search = fit_temporal_search(panel.copy(), "speeding", **search_kwargs)
    changed_panel = panel.copy()
    changed_panel.loc[validation_mask, "speeding"] = (
        changed_panel.loc[validation_mask, "speeding"] * 20 + 300
    )
    second_search = fit_temporal_search(
        changed_panel, "speeding", **search_kwargs
    )
    first_ctx = first_search.records[0]["folds"][0]["warm_context"]
    second_ctx = second_search.records[0]["folds"][0]["warm_context"]
    assert first_ctx == second_ctx
    # The fold uses the same training partition as the earlier full fit, so
    # it may reuse that warm context; altered training data may not.
    assert first_ctx == context_a
    assert first_ctx != context_b


def test_search_aligns_per_row_provenance_and_vector_issue_times_to_folds():
    panel = _cache_panel()
    train_mask = panel["fixture_id"].isin(["F0", "F1"])
    validation_mask = panel["fixture_id"] == "F2"
    folds = make_folds(
        panel,
        test_ids=panel.index[validation_mask],
        train_ids=panel.index[train_mask],
        groups=panel["fixture_id"],
    )
    observation_times = pd.Series(
        [
            EVENT_START + pd.Timedelta(minutes=BIN_MINUTES * int(bin_index))
            for bin_index in panel["bin"]
        ]
    )
    available_times = pd.Series([EVENT_START] * len(panel))
    issue_times = pd.Series([ISSUE_TIME] * len(panel))
    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=observation_times,
            available_at=available_times,
            forecast_issue_time=issue_times,
            source_type="static",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=observation_times,
            available_at=available_times,
            forecast_issue_time=issue_times,
            source_type="scheduled",
        ),
    }
    spec = TemporalSpec("fourier", order=1, calendar="none", event="none")
    history = TemporalModelHistory()
    result = fit_temporal_search(
        panel,
        "speeding",
        specs=[spec],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
        folds=folds,
        history=history,
        refit=False,
        forecast_issue_time=issue_times,
        feature_provenance=provenance,
        forecast_horizon=1,
    )
    assert history.misses == 1
    assert result.records[0]["fit_status"] == "ok"
    fold_record = result.records[0]["folds"][0]
    assert fold_record["fit_status"] == "ok"
    assert fold_record["n_test_rows"] == int(validation_mask.sum())
    predictions = result.held_out_predictions[spec.canonical_hash()]
    assert np.isfinite(predictions.loc[validation_mask].to_numpy()).all()
    assert predictions.loc[train_mask].isna().all()
    metadata = result.records[0]["feature_provenance"]
    spatial_metadata = next(
        record
        for record in metadata
        if record["feature_name"] == "spatial_x"
    )
    assert len(spatial_metadata["observation_time"]) == len(panel)
    assert len(spatial_metadata["available_at"]) == len(panel)
    assert len(spatial_metadata["forecast_issue_time"]) == len(panel)
    assert {
        pd.Timestamp(value)
        for value in spatial_metadata["forecast_issue_time"]
    } == {ISSUE_TIME}


def test_vector_issue_times_follow_validation_fold(monkeypatch):
    import metacountregressor.temporal_fitting as temporal_fitting

    panel = _cache_panel()
    # Give every row its own issue time and shuffle the rows so positional
    # and sorted-order slicing cannot be confused.
    rng = np.random.default_rng(SEED + 23)
    panel = panel.iloc[rng.permutation(len(panel))].reset_index(drop=True)
    row_keys = list(
        zip(
            panel["fixture_id"].astype(str),
            panel["segment_id"].astype(str),
            panel["bin"].astype(int),
        )
    )
    assert len(set(row_keys)) == len(panel)
    issue_times = pd.Series(
        [
            EVENT_START + pd.Timedelta(minutes=7 * int(offset))
            for offset in range(len(panel))
        ]
    )
    observation_times = pd.Series(
        [value - pd.Timedelta(minutes=1) for value in issue_times]
    )
    available_times = issue_times.copy()
    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=observation_times,
            available_at=available_times,
            forecast_issue_time=issue_times,
            source_type="observed",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=observation_times,
            available_at=available_times,
            forecast_issue_time=issue_times,
            source_type="observed",
        ),
    }
    expected = {
        key: (
            issue_times.iloc[position],
            observation_times.iloc[position],
            available_times.iloc[position],
        )
        for position, key in enumerate(row_keys)
    }
    train_mask = panel["fixture_id"].isin(["F0", "F1"])
    validation_mask = panel["fixture_id"] == "F2"
    folds = make_folds(
        panel,
        test_ids=panel.index[validation_mask],
        train_ids=panel.index[train_mask],
        groups=panel["fixture_id"],
    )
    assert len(folds) == 1

    captured: list[dict[str, object]] = []
    original_build = temporal_fitting.build_temporal_design

    def capture_design(frame, spec, config=None, **kwargs):
        issue = kwargs.get("forecast_issue_time")
        if issue is not None:
            captured.append(
                {
                    "frame": frame.copy(),
                    "issue": issue,
                    "provenance": kwargs.get("feature_provenance"),
                }
            )
        return original_build(frame, spec, config, **kwargs)

    monkeypatch.setattr(
        temporal_fitting, "build_temporal_design", capture_design
    )
    spec = TemporalSpec("none", calendar="none", event="none")
    result = fit_temporal_search(
        panel,
        "speeding",
        specs=[spec],
        exposure_col="exposure",
        base_terms=["spatial_x"],
        fixture_col="fixture_id",
        segment_col="segment_id",
        family="poisson",
        R=2,
        folds=folds,
        history=TemporalModelHistory(),
        refit=True,
        forecast_issue_time=issue_times,
        feature_provenance=provenance,
        forecast_horizon=2,
    )
    assert result.records[0]["fit_status"] == "ok"
    assert result.fitted_model is not None

    # The fold train, fold test and full-fit designs all receive sliced
    # vectors aligned row-for-row with their own frames.
    assert sorted(len(item["frame"]) for item in captured) == sorted(
        [
            int(validation_mask.sum()),
            int(train_mask.sum()),
            len(panel),
            len(panel),
        ]
    )
    for item in captured:
        frame = item["frame"].reset_index(drop=True)
        issue_vector = pd.Series(item["issue"]).reset_index(drop=True)
        assert len(issue_vector) == len(frame)
        frame_keys = list(
            zip(
                frame["fixture_id"].astype(str),
                frame["segment_id"].astype(str),
                frame["bin"].astype(int),
            )
        )
        expected_issue = [expected[key][0] for key in frame_keys]
        assert issue_vector.tolist() == expected_issue
        raw_provenance = item["provenance"]
        if isinstance(raw_provenance, TemporalFeatureProvenance):
            provenance_records = [raw_provenance]
        elif isinstance(raw_provenance, dict):
            provenance_records = list(raw_provenance.values())
        else:
            provenance_records = list(raw_provenance)
        assert provenance_records
        for record in provenance_records:
            assert isinstance(record, TemporalFeatureProvenance)
            observation = pd.Series(record.observation_time).reset_index(
                drop=True
            )
            available = pd.Series(record.available_at).reset_index(drop=True)
            issue = pd.Series(record.forecast_issue_time).reset_index(drop=True)
            assert len(observation) == len(frame)
            assert len(available) == len(frame)
            assert len(issue) == len(frame)
            assert observation.tolist() == [
                expected[key][1] for key in frame_keys
            ]
            assert available.tolist() == [
                expected[key][2] for key in frame_keys
            ]
            assert issue.tolist() == expected_issue
