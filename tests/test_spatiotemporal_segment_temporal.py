"""SVT01-SVT15 acceptance tests for segment-varying temporal model discovery.

Every tabular dataset in this module is *synthetic* and generated with fixed
NumPy seeds.  No empirical or Suncorp data are used and no empirical claim is
made.  The tests exercise the canonical specification -> compiler -> capability
validation -> fit -> scoring -> ranking -> selected model -> prediction path,
including Poisson, NB and Gaussian families, sparse-segment regularisation,
grouped significance penalties, exposure/offset semantics and independent
prediction cross-checks.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from metacountregressor.spatial_temporal import (
    CAPABILITY_MATRIX,
    DEPENDENCE_AR1,
    DEPENDENCE_CAR,
    GROUPED_SIGNIFICANCE_PENALTIES,
    IDENTITY_EXPOSURE,
    IDENTITY_OFFSET,
    LOG_EXPOSURE,
    PARTIAL_POOLING,
    RANDOM_TEMPORAL_COEFFICIENTS,
    SEGMENT_FIXED_EFFECTS,
    SEGMENT_TIME_PREDICTION,
    SEGMENT_VARYING_TEMPORAL,
    TEMPORAL_INFERENCE,
    TEMPORAL_PIECEWISE,
    TEMPORAL_POLYNOMIAL,
    TEMPORAL_SPLINES,
    EventSpec,
    HarmonicTerm,
    InteractionTerm,
    RankDeficiencyError,
    SpatialSpec,
    SpatialTemporalSpec,
    SpecificationError,
    StochasticDependenceSpec,
    TemporalSpec,
    UnseenLevelError,
    UnseenSegmentError,
    UnsupportedCapabilityError,
    capability_matrix,
    compile_design,
    estimator_capabilities,
    fit_spatial_temporal_model,
    fit_spatial_temporal_search,
    generate_candidates,
    generate_candidates_with_report,
    required_capabilities_for_spec,
    validate_capabilities_for_family,
    validate_prediction_frame,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


_SEGMENTS = ("A", "B", "C", "D")
_HOURS = tuple(range(0, 24, 3))


def _hour_profiles() -> dict[str, list[float]]:
    return {
        "A": [1.5, 1.1, 0.2, -0.7, -1.2, -0.4, 0.4, 1.0],
        "B": [-0.6, 0.1, 1.2, 1.8, 0.9, 0.0, -0.8, -1.0],
        "C": [0.1, -1.0, -0.5, 0.4, 1.4, 1.2, 0.2, -0.5],
        "D": [0.8, -0.2, -1.2, -0.5, 0.5, 1.6, 1.5, 0.4],
    }


def _shared_hour_profile() -> list[float]:
    return [1.4, 1.0, 0.2, -0.8, -1.2, -0.5, 0.3, 0.9]


def _make_panel(
    *,
    seed: int,
    n_reps: int = 12,
    with_exposure: bool = False,
    with_offset: bool = False,
    sparse_segment: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp("2024-01-01 00:00:00+00:00")
    rows = []
    for rep in range(n_reps):
        for segment in _SEGMENTS:
            if sparse_segment and segment == "D" and rep > 0:
                continue
            for hour_index, hour in enumerate(_HOURS):
                row = {
                    "segment_id": segment,
                    "timestamp": origin
                    + pd.Timedelta(days=rep)
                    + pd.Timedelta(hours=hour),
                    "hour_index": hour_index,
                    "hour": hour,
                    "x": float(rng.normal()),
                    "exposure": float(np.exp(rng.normal(0.0, 0.4))),
                    "offset": float(0.15 * ((hour_index % 3) - 1)),
                }
                rows.append(row)
    return pd.DataFrame(rows)


def _tod_spec(
    *,
    interactions: tuple[str, ...] = (),
    exposure_col: str | None = None,
    offset_col: str | None = None,
) -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("x",)),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            cyclic=("hour_of_day",),
            hour_bins=8,
        ),
        interactions=interactions,
        exposure_col=exposure_col,
        offset_col=offset_col,
    )


def _fourier_spec(
    *,
    interactions: tuple[str, ...] = (),
    exposure_col: str | None = None,
    offset_col: str | None = None,
    exposure_transform: str = "log",
) -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("x",)),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            harmonics=(HarmonicTerm(24.0, 1),),
        ),
        interactions=interactions,
        exposure_col=exposure_col,
        exposure_transform=exposure_transform,
        offset_col=offset_col,
    )


def _event_panel(*, seed: int, n_events: int = 10, with_nonevents: bool = True):
    rng = np.random.default_rng(seed)
    rows = []
    for event_index in range(n_events):
        start = (
            pd.Timestamp("2024-01-01 11:00:00+00:00")
            + pd.Timedelta(hours=3 * event_index)
        )
        end = start + pd.Timedelta(hours=2)
        for segment in ("S1", "S2", "S3"):
            for relative_hour in np.arange(-2.0, 4.0, 0.5):
                timestamp = start + pd.Timedelta(hours=float(relative_hour))
                rows.append(
                    {
                        "segment_id": segment,
                        "fixture_id": f"F{event_index}",
                        "timestamp": timestamp,
                        "kickoff": start,
                        "final_whistle": end,
                        "relative_hour": float(relative_hour),
                        "attendance": 18000.0 + event_index * 750.0,
                        "event_type": "league" if event_index % 2 == 0 else "cup",
                        "x": float(rng.normal()),
                        "exposure": 1.0,
                    }
                )
    if with_nonevents:
        for index in range(9):
            rows.append(
                {
                    "segment_id": ("S1", "S2", "S3")[index % 3],
                    "fixture_id": None,
                    "timestamp": pd.Timestamp("2024-03-01 00:00:00+00:00")
                    + pd.Timedelta(hours=index),
                    "kickoff": pd.NaT,
                    "final_whistle": pd.NaT,
                    "relative_hour": np.nan,
                    "attendance": np.nan,
                    "event_type": None,
                    "x": float(rng.normal()),
                    "exposure": 1.0,
                }
            )
    return pd.DataFrame(rows)


def _event_spec(*, interactions: tuple[str, ...] = ()) -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("x",)),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="30min",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
        ),
        event=EventSpec(
            event_id_col="fixture_id",
            start_col="kickoff",
            end_col="final_whistle",
            windows={
                "pre": (None, 0.0),
                "during": (0.0, 2.0),
                "post": (2.0, None),
            },
            relative_time="linear",
            covariates=("attendance", "event_type"),
        ),
        interactions=interactions,
        exposure_col="exposure",
    )


# ---------------------------------------------------------------------------
# SVT01-SVT03: capabilities, canonical compiler and basis families
# ---------------------------------------------------------------------------


def test_svt01_capability_registry_is_truthful_and_specification_is_canonical():
    matrix = capability_matrix()
    assert {"poisson", "nb", "nb2", "nb1", "gaussian"} <= set(matrix)
    for family in ("poisson", "nb2", "nb1", "gaussian"):
        row = matrix[family]
        assert row[SEGMENT_VARYING_TEMPORAL] is True
        assert row[SEGMENT_FIXED_EFFECTS] is True
        assert row[SEGMENT_TIME_PREDICTION] is True
        assert row[TEMPORAL_INFERENCE] is True
        assert row[GROUPED_SIGNIFICANCE_PENALTIES] is True
        # Class/config names must not be used to infer unsupported support.
        assert row[RANDOM_TEMPORAL_COEFFICIENTS] is False
        assert row[PARTIAL_POOLING] is False
        assert row[DEPENDENCE_AR1] is False
        assert row[DEPENDENCE_CAR] is False
    assert matrix["poisson"][LOG_EXPOSURE] is True
    assert matrix["poisson"][IDENTITY_OFFSET] is False
    assert matrix["gaussian"][LOG_EXPOSURE] is False
    assert matrix["gaussian"][IDENTITY_OFFSET] is True
    assert matrix["gaussian"][IDENTITY_EXPOSURE] is True

    spec_with_interaction = _tod_spec(interactions=("segment_id:hour_of_day",))
    assert SEGMENT_VARYING_TEMPORAL in required_capabilities_for_spec(
        spec_with_interaction
    )
    assert SEGMENT_VARYING_TEMPORAL not in required_capabilities_for_spec(_tod_spec())
    with pytest.raises(UnsupportedCapabilityError, match="offset:log_exposure"):
        validate_capabilities_for_family(_fourier_spec(exposure_col="exposure"), "gaussian")
    with pytest.raises(UnsupportedCapabilityError, match="offset:identity"):
        validate_capabilities_for_family(
            _tod_spec(offset_col="offset"), "poisson"
        )

    # Canonical spec serialization is deterministic and round-trips.
    spec = _fourier_spec()
    assert spec.canonical_json() == spec.canonical_json()
    assert SpatialTemporalSpec.from_dict(spec.to_dict()) == spec
    assert spec.fingerprint() == spec.canonical_hash()
    assert len(spec.fingerprint()) == 64


def test_svt02_compiler_is_deterministic_row_order_invariant_and_rank_aware():
    frame = _make_panel(seed=3, n_reps=2)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="segment_id",
            fixed_effects=("x", "road_class"),
            categorical_terms=("road_class",),
            reference_levels={"road_class": "A"},
        ),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            cyclic=("hour_of_day", "weekday"),
            hour_bins=8,
            harmonics=(HarmonicTerm(24.0, 1),),
        ),
        interactions=("segment_id:hour_of_day",),
    )
    frame["road_class"] = ["A", "B", "C", "A"] * (len(frame) // 4)
    first = compile_design(frame, spec)
    second = compile_design(frame.copy(), spec)
    assert first.feature_names == second.feature_names
    assert first.schema_fingerprint == second.schema_fingerprint
    assert first.matrix_fingerprint == second.matrix_fingerprint
    np.testing.assert_allclose(first.matrix, second.matrix)

    shuffled = frame.sample(frac=1.0, random_state=9).reset_index(drop=True)
    shuffled_design = compile_design(shuffled, spec)
    keys = ["segment_id", "timestamp"]
    left = first.features.copy()
    left[keys] = frame[keys]
    left = left.sort_values(keys).reset_index(drop=True)
    right = shuffled_design.features.copy()
    right[keys] = shuffled[keys]
    right = right.sort_values(keys).reset_index(drop=True)
    np.testing.assert_allclose(
        left[list(first.feature_names)].to_numpy(dtype=float),
        right[list(first.feature_names)].to_numpy(dtype=float),
    )
    assert first.matrix_fingerprint == shuffled_design.matrix_fingerprint

    # Explicit deterministic rank drop and strict rejection.
    deficient = SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("road_class",), categorical_terms=("road_class",), reference_levels={"road_class": "A"}),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            cyclic=("weekday", "weekend"),
        ),
    )
    week_frame = frame.copy()
    week_frame["timestamp"] = pd.date_range(
        "2024-01-01", periods=len(week_frame), freq="6h", tz="UTC"
    )
    week_frame["road_class"] = ["A", "B"] * (len(week_frame) // 2)
    dropped = compile_design(week_frame, deficient)
    assert dropped.dropped["weekend"] == "dependent"
    assert dropped.rank == len(dropped.feature_names)
    with pytest.raises(RankDeficiencyError):
        compile_design(week_frame, deficient, strict_rank=True)


def test_svt03_temporal_basis_families_compile_and_fit():
    frame = _make_panel(seed=4, n_reps=5)
    # Hand-calculated harmonic columns on a clean grid.
    harmony = TemporalSpec(
        time_col="timestamp",
        frequency="3h",
        time_unit="hours",
        time_zone="UTC",
        reference_origin="2024-01-01 00:00:00+00:00",
        harmonics=(HarmonicTerm(24.0, 1),),
    )
    design = compile_design(
        frame,
        SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            temporal=harmony,
        ),
        check_rank=False,
    )
    elapsed_hours = (
        (frame["timestamp"] - pd.Timestamp("2024-01-01 00:00:00+00:00"))
        .dt.total_seconds()
        .to_numpy(dtype=float)
        / 3600.0
    )
    np.testing.assert_allclose(design.features["trend_linear"], elapsed_hours) if "trend_linear" in design.features else None
    np.testing.assert_allclose(
        design.features["harmonic_24_sin_1"],
        np.sin(2.0 * np.pi * elapsed_hours / 24.0),
    )
    np.testing.assert_allclose(
        design.features["harmonic_24_cos_1"],
        np.cos(2.0 * np.pi * elapsed_hours / 24.0),
    )

    # Every configured basis family is operational and produces deterministic
    # named columns; the non-spline families also fit end-to-end.
    families = [
        ("categorical_tod", TemporalSpec(time_col="timestamp", frequency="3h", time_unit="hours", reference_origin="2024-01-01 00:00:00+00:00", cyclic=("hour_of_day",), hour_bins=8), "hour_of_day["),
        ("day_of_week", TemporalSpec(time_col="timestamp", frequency="3h", time_unit="hours", reference_origin="2024-01-01 00:00:00+00:00", cyclic=("weekday",)), "weekday["),
        ("fourier", harmony, "harmonic_24_"),
        ("piecewise", TemporalSpec(time_col="timestamp", frequency="3h", time_unit="hours", reference_origin="2024-01-01 00:00:00+00:00", piecewise_knots=(6.0, 12.0)), "piecewise_"),
        ("polynomial", TemporalSpec(time_col="timestamp", frequency="3h", time_unit="hours", reference_origin="2024-01-01 00:00:00+00:00", polynomial_degree=2), "poly_"),
        ("spline", TemporalSpec(time_col="timestamp", frequency="3h", time_unit="hours", reference_origin="2024-01-01 00:00:00+00:00", spline_knots=(6.0, 12.0), spline_degree=2), "spline_"),
    ]
    frame["y"] = np.random.default_rng(4).poisson(2.0, size=len(frame))
    required_tokens = {
        "piecewise": TEMPORAL_PIECEWISE,
        "polynomial": TEMPORAL_POLYNOMIAL,
        "spline": TEMPORAL_SPLINES,
    }
    for family_name, temporal, prefix in families:
        candidate_spec = SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            temporal=temporal,
        )
        if family_name in required_tokens:
            assert required_tokens[family_name] in candidate_spec.required_capabilities()
        candidate_design = compile_design(frame, candidate_spec)
        assert any(name.startswith(prefix) for name in candidate_design.feature_names), family_name
        fit = fit_spatial_temporal_model(frame, "y", candidate_spec, family="poisson")
        assert fit.converged
        assert math.isfinite(fit.loglik)
        assert math.isfinite(fit.bic)


# ---------------------------------------------------------------------------
# SVT04-SVT07: controlled selection across families
# ---------------------------------------------------------------------------


def test_svt04_poisson_search_selects_segment_varying_categorical_tod():
    frame = _make_panel(seed=101, n_reps=14)
    profiles = _hour_profiles()
    eta = np.array(
        [
            profiles[segment][hour_index] + 0.35 * x
            for segment, hour_index, x in zip(
                frame["segment_id"], frame["hour_index"], frame["x"]
            )
        ]
    )
    rng = np.random.default_rng(101)
    frame["y"] = rng.poisson(np.exp(eta))
    result = fit_spatial_temporal_search(
        frame, "y", _tod_spec(), family="poisson", criterion="bic"
    )
    assert result.selected_candidate.label == "segment_varying:categorical_tod"
    assert result.selected_form["form"] == "segment_varying"
    assert result.selected_form["segment_varying"] is True
    assert result.selected_model.design.segment_varying_columns
    assert result.selected_model.loglik > 0 or math.isfinite(result.selected_model.loglik)
    assert math.isfinite(result.selected_model.bic)
    # Different segments have genuinely different predicted day profiles.
    surface = result.predict_segment_time(frame)
    pivots = (
        surface.groupby(["segment_id", "hour_index"])["predicted_mean"]
        .mean()
        .unstack("hour_index")
    )
    peaks = pivots.idxmax(axis=1).to_dict()
    assert len(set(peaks.values())) >= 3
    correlations = np.corrcoef(pivots.to_numpy(dtype=float))
    assert float(np.min(correlations)) < 0.85


def test_svt05_shared_temporal_truth_selects_shared_not_segment_varying():
    frame = _make_panel(seed=102, n_reps=12)
    shared = _shared_hour_profile()
    eta = np.array(
        [
            shared[hour_index] + 0.25 * x
            for hour_index, x in zip(frame["hour_index"], frame["x"])
        ]
    )
    rng = np.random.default_rng(102)
    frame["y"] = rng.poisson(np.exp(eta))
    result = fit_spatial_temporal_search(
        frame, "y", _tod_spec(), family="poisson", criterion="bic"
    )
    assert result.selected_candidate.form == "shared"
    assert result.selected_candidate.label == "shared:categorical_tod"
    assert result.selected_model.design.segment_varying_columns == ()
    varying_record = next(
        record
        for record in result.records
        if record["label"] == "segment_varying:categorical_tod"
    )
    selected_record = next(record for record in result.records if record["selected"])
    assert selected_record["bic"] < varying_record["bic"]


def test_svt06_gaussian_segment_varying_fourier_and_identity_offset():
    frame = _make_panel(seed=103, n_reps=14)
    phases = {"A": 0.0, "B": math.pi / 2.0, "C": math.pi, "D": 3.0 * math.pi / 2.0}
    varying_profiles = np.array(
        [
            1.8 * math.sin(2.0 * math.pi * hour / 24.0 + phases[segment])
            for segment, hour in zip(frame["segment_id"], frame["hour"])
        ]
    )
    rng = np.random.default_rng(103)
    frame["y"] = (
        1.0
        + varying_profiles
        + 0.4 * frame["x"]
        + frame["offset"]
        + rng.normal(0.0, 0.35, len(frame))
    )
    result = fit_spatial_temporal_search(
        frame,
        "y",
        _fourier_spec(offset_col="offset"),
        family="gaussian",
        criterion="bic",
    )
    assert result.selected_candidate.label == "segment_varying:fourier"
    model = result.selected_model
    assert model.canonical_family == "gaussian"
    assert model.design.offset_kind == "identity"
    assert "offset" not in model.design.feature_names
    np.testing.assert_allclose(model.design.offset, frame["offset"].to_numpy())
    assert model.dispersion is not None and model.dispersion > 0.0
    manual = (
        model.design.matrix @ model.params[: len(model.design.feature_names)]
        + model.design.offset
    )
    np.testing.assert_allclose(model.predict(frame), manual, rtol=1e-8, atol=1e-8)
    surface = model.predict_segment_time(frame)
    profile_means = (
        surface.groupby(["segment_id", "hour_index"])["predicted_mean"]
        .mean()
        .unstack("hour_index")
    )
    assert float(np.min(np.corrcoef(profile_means.to_numpy(dtype=float)))) < 0.9


def test_svt07_nb2_segment_varying_selection_and_dispersion():
    frame = _make_panel(seed=104, n_reps=14, with_exposure=True)
    phases = {"A": 0.2, "B": 1.3, "C": 2.8, "D": 4.1}
    eta = np.array(
        [
            1.6 * math.sin(2.0 * math.pi * hour / 24.0 + phases[segment])
            + 0.3 * x
            for segment, hour, x in zip(
                frame["segment_id"], frame["hour"], frame["x"]
            )
        ]
    )
    mu = frame["exposure"].to_numpy() * np.exp(eta)
    alpha = 0.5
    size = 1.0 / alpha
    probability = size / (size + mu)
    rng = np.random.default_rng(104)
    frame["y"] = rng.negative_binomial(size, probability)
    result = fit_spatial_temporal_search(
        frame,
        "y",
        _fourier_spec(exposure_col="exposure"),
        family="nb",
        criterion="bic",
    )
    assert result.selected_candidate.label == "segment_varying:fourier"
    model = result.selected_model
    assert model.canonical_family == "nb"
    assert model.design.offset_kind == "log_exposure"
    assert model.dispersion is not None and model.dispersion > 0.0
    assert math.isfinite(model.loglik) and math.isfinite(model.bic)
    # Independent NB2 mean cross-check with log exposure offset.
    manual = np.exp(
        model.design.matrix @ model.params[: len(model.design.feature_names)]
        + np.log(frame["exposure"].to_numpy())
    )
    np.testing.assert_allclose(model.predict(frame), manual, rtol=1e-8, atol=1e-8)
    # NB1 adapter is also operational for a simple model.
    nb1 = fit_spatial_temporal_model(
        frame, "y", _fourier_spec(exposure_col="exposure"), family="nb1"
    )
    assert nb1.converged
    assert nb1.dispersion is not None and nb1.dispersion > 0.0


# ---------------------------------------------------------------------------
# SVT08-SVT10: regularisation, events, hierarchy and rejections
# ---------------------------------------------------------------------------


def test_svt08_sparse_segment_regularisation_shrinks_deviations():
    frame = _make_panel(seed=105, n_reps=10, sparse_segment=True)
    phases = {"A": 0.0, "B": 1.1, "C": 2.2, "D": 3.0}
    eta = np.array(
        [
            (1.2 if segment != "D" else 0.6)
            * math.sin(2.0 * math.pi * hour / 24.0 + phases[segment])
            + 0.2 * x
            for segment, hour, x in zip(
                frame["segment_id"], frame["hour"], frame["x"]
            )
        ]
    )
    rng = np.random.default_rng(105)
    frame["y"] = rng.poisson(np.exp(eta))
    varying_spec = next(
        candidate.spec
        for candidate in generate_candidates(
            _fourier_spec(), frame=frame
        )
        if candidate.label == "segment_varying:fourier"
    )
    unpenalized = fit_spatial_temporal_model(
        frame, "y", varying_spec, family="poisson"
    )
    penalized = fit_spatial_temporal_model(
        frame,
        "y",
        varying_spec,
        family="poisson",
        regularization="ridge",
        penalty_strength=25.0,
        penalty_groups=("segment_temporal",),
    )
    assert unpenalized.converged and penalized.converged
    assert penalized.penalty > 0.0
    assert penalized.effective_df <= unpenalized.effective_df + 1e-8
    assert penalized.penalty_groups == ("segment_temporal",)
    assert set(penalized.penalized_columns) == set(
        unpenalized.design.segment_varying_columns
    )
    varying_indices = [
        unpenalized.design.feature_names.index(name)
        for name in unpenalized.design.segment_varying_columns
    ]
    norm_unpenalized = float(
        np.linalg.norm(unpenalized.params[varying_indices])
    )
    norm_penalized = float(np.linalg.norm(penalized.params[varying_indices]))
    assert norm_penalized <= norm_unpenalized + 1e-8
    assert norm_penalized < norm_unpenalized
    # Sparse-segment predictions remain finite for dense and sparse segments.
    predictions = penalized.predict(frame)
    assert np.isfinite(predictions).all() and (predictions >= 0).all()


def test_svt09_event_windows_outside_zeros_and_segment_varying_event():
    frame = _event_panel(seed=106)
    compiled = compile_design(frame, _event_spec())
    event_columns = [
        name
        for name in compiled.feature_names
        if name.startswith("event_")
        or "__x__event_window" in name
    ]
    assert "event_window[pre]" in compiled.feature_names
    assert "event_window[post]" in compiled.feature_names
    assert "event_relative_time" in compiled.feature_names
    assert event_columns
    # Hand-calculated half-open window indicators with 'during' as reference.
    pre_row = frame.index[(frame["relative_hour"] == -1.0)].tolist()[0]
    post_row = frame.index[(frame["relative_hour"] == 2.5)].tolist()[0]
    during_row = frame.index[(frame["relative_hour"] == 0.5)].tolist()[0]
    assert compiled.features.loc[pre_row, "event_window[pre]"] == 1.0
    assert compiled.features.loc[pre_row, "event_window[post]"] == 0.0
    assert compiled.features.loc[post_row, "event_window[post]"] == 1.0
    assert compiled.features.loc[post_row, "event_window[pre]"] == 0.0
    assert compiled.features.loc[during_row, "event_window[pre]"] == 0.0
    assert compiled.features.loc[during_row, "event_window[post]"] == 0.0
    np.testing.assert_allclose(
        compiled.features.loc[pre_row, "event_relative_time"], -1.0
    )
    # Non-event rows have zero event terms, including covariates.
    nonevent_rows = frame.index[frame["fixture_id"].isna()].tolist()
    for row in nonevent_rows:
        for name in compiled.feature_names:
            if name.startswith("event_") or "event_window" in name:
                assert compiled.features.loc[row, name] == 0.0

    # Build synthetic segment-varying post-event effect and search events.
    eta = np.zeros(len(frame), dtype=float)
    for index, row in frame.iterrows():
        if pd.isna(row["fixture_id"]):
            base = 0.0
        elif row["relative_hour"] >= 2.0:
            base = 1.4 if row["segment_id"] == "S2" else 0.2
        else:
            base = 0.3
        eta[index] = base + 0.2 * row["x"]
    rng = np.random.default_rng(106)
    frame["y"] = rng.poisson(np.exp(eta))
    spec = _event_spec()
    result = fit_spatial_temporal_search(
        frame, "y", spec, family="poisson", criterion="bic"
    )
    assert result.selected_candidate.label == "segment_varying:event"
    assert result.selected_model.design.segment_varying_columns
    assert all(
        "event" in name
        for name in result.selected_model.design.segment_varying_columns
    )
    predictions = result.predict(frame)
    assert np.isfinite(predictions).all()
    assert predictions[nonevent_rows].max() >= 0.0


def test_svt10_hierarchy_identifiability_and_capability_rejections():
    # Unsupported temporal-basis combinations and hierarchy parents.
    with pytest.raises(SpecificationError, match="unsupported temporal combination"):
        TemporalSpec(trend="linear", polynomial_degree=2)
    with pytest.raises(SpecificationError, match="unsupported temporal combination"):
        TemporalSpec(polynomial_degree=2, piecewise_knots=(1.0,))
    with pytest.raises(SpecificationError, match="spline_degree requires"):
        TemporalSpec(spline_degree=2)
    with pytest.raises(SpecificationError, match="requires an EventSpec"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            interactions=("segment_id:pre",),
        )
    with pytest.raises(SpecificationError, match="piecewise is not enabled"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            interactions=("segment_id:piecewise",),
        )
    with pytest.raises(SpecificationError, match="polynomial is not enabled"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            interactions=("segment_id:polynomial",),
        )

    # Parent drop propagates to interaction children.
    frame = _make_panel(seed=107, n_reps=1)
    frame["timestamp"] = pd.Timestamp("2024-01-01 00:00:00+00:00")
    constant_time = SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id"),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            trend="linear",
        ),
        interactions=("segment_id:trend",),
    )
    dropped = compile_design(frame, constant_time)
    assert dropped.dropped["trend_linear"] == "constant"
    assert (
        dropped.dropped["segment_id[B]__x__trend_linear"]
        == "parent_dropped"
    )

    # AR1/CAR and unsupported exposure semantics are rejected before fitting.
    frame = _make_panel(seed=107, n_reps=4)
    rng = np.random.default_rng(107)
    frame["y"] = rng.poisson(2.0, size=len(frame))
    ar1_spec = SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", adjacency_ref="upstream"),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            cyclic=("hour_of_day",),
            hour_bins=8,
        ),
        dependence=StochasticDependenceSpec(temporal="ar1"),
    )
    good_spec = _tod_spec()
    result = fit_spatial_temporal_search(
        frame,
        "y",
        specs=[ar1_spec, good_spec],
        family="poisson",
        criterion="bic",
    )
    rejected_reasons = {item["reason"] for item in result.rejected}
    assert "unsupported_capability" in rejected_reasons
    assert any(
        DEPENDENCE_AR1 in item.get("missing_capabilities", [])
        for item in result.rejected
    )
    assert result.selected_model.family == "poisson"


# ---------------------------------------------------------------------------
# SVT11-SVT13: full workflow, predictive ranking, penalties/reporting
# ---------------------------------------------------------------------------


def test_svt11_spec_to_prediction_workflow_metadata_and_duplicate_elimination():
    frame = _make_panel(seed=108, n_reps=10)
    shared = _shared_hour_profile()
    eta = np.array(
        [
            shared[hour_index] + 0.25 * x
            for hour_index, x in zip(frame["hour_index"], frame["x"])
        ]
    )
    rng = np.random.default_rng(108)
    frame["y"] = rng.poisson(np.exp(eta))
    spec = _tod_spec()
    candidates, unsupported = generate_candidates_with_report(spec, frame=frame)
    assert unsupported == []
    labels = {candidate.label for candidate in candidates}
    assert {"static", "shared:categorical_tod", "segment_varying:categorical_tod"} <= labels
    result = fit_spatial_temporal_search(
        frame, "y", spec, family="poisson", criterion="bic"
    )
    summary = result.summary()
    for column in (
        "label",
        "form",
        "spec_fingerprint",
        "feature_names",
        "groups",
        "dropped",
        "loglik",
        "aic",
        "bic",
        "effective_df",
        "n_parameters",
        "ranking_score",
        "rank",
        "selected",
    ):
        assert column in summary.columns
    assert int(summary["selected"].sum()) == 1
    assert result.selected_candidate.spec.fingerprint() == result.selected_model.spec.fingerprint()
    assert result.selected_spec.fingerprint() == result.selected_candidate.spec.fingerprint()
    assert result.selected_form["label"] == result.selected_candidate.label
    assert result.selected_form["segment_varying"] is result.selected_candidate.segment_varying
    assert "temporal_forms" in result.selected_form_metadata
    assert result.selected_model.n_parameters >= len(result.selected_model.feature_names)
    assert result.selected_model.effective_df <= result.selected_model.n_parameters + 1e-8
    assert result.selected_groups
    np.testing.assert_allclose(
        result.predict(frame), result.selected_model.predict(frame)
    )
    surface = result.predict_segment_time(frame.head(16))
    assert {"predicted_mean", "mu", "segment_temporal_component"} <= set(surface.columns)
    # Search result export is JSON serialisable.
    json.dumps(result.to_dict(), allow_nan=False)

    # Duplicate canonical specifications and aliased design matrices are
    # rejected before refitting.
    trend_spec = SpatialTemporalSpec(
        spatial=spec.spatial,
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            trend="linear",
        ),
    )
    poly_spec = SpatialTemporalSpec(
        spatial=spec.spatial,
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="3h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01 00:00:00+00:00",
            polynomial_degree=1,
        ),
    )
    dedup = fit_spatial_temporal_search(
        frame,
        "y",
        specs=[trend_spec, trend_spec, poly_spec],
        family="poisson",
        criterion="bic",
    )
    reasons = [item["reason"] for item in dedup.rejected]
    assert "duplicate_canonical_spec" in reasons
    assert "duplicate_design_matrix" in reasons
    assert len(dedup.candidate_fits) == 1


def test_svt12_predictive_ranking_uses_held_out_folds_and_records_metrics():
    frame = _make_panel(seed=109, n_reps=12)
    profiles = _hour_profiles()
    eta = np.array(
        [
            profiles[segment][hour_index] + 0.3 * x
            for segment, hour_index, x in zip(
                frame["segment_id"], frame["hour_index"], frame["x"]
            )
        ]
    )
    rng = np.random.default_rng(109)
    frame["y"] = rng.poisson(np.exp(eta))
    folds = [
        {
            "fold_id": "early",
            "train_positions": np.arange(0, len(frame) // 2),
            "test_positions": np.arange(len(frame) // 2, len(frame)),
        },
        {
            "fold_id": "late",
            "train_positions": np.arange(len(frame) // 2, len(frame)),
            "test_positions": np.arange(0, len(frame) // 2),
        },
    ]
    result = fit_spatial_temporal_search(
        frame,
        "y",
        _tod_spec(),
        family="poisson",
        criterion="predictive",
        folds=folds,
        min_improvement=0.0,
    )
    assert result.criterion == "predictive"
    assert len(result.folds) == 2
    assert result.selected_candidate.label == "segment_varying:categorical_tod"
    for record in result.records:
        assert record["fit_status"] == "ok"
        assert record["predictive_success"] is True
        assert math.isfinite(record["predictive_deviance"])
        assert math.isfinite(record["predictive_deviance_per_row"])
        assert record["ranking_score"] == pytest.approx(
            record["predictive_deviance_per_row"]
            + record["significance_penalty"]
        )
    assert result.held_out_predictions
    held = result.held_out_predictions[result.selected_candidate.label]
    assert len(held) == len(frame)
    assert np.isfinite(held.to_numpy(dtype=float)).all()
    assert (held.to_numpy(dtype=float) >= 0).all()


def test_svt13_grouped_significance_penalties_and_unsupported_reporting():
    frame = _make_panel(seed=110, n_reps=12)
    shared = _shared_hour_profile()
    eta = np.array(
        [
            shared[hour_index] + 0.2 * x
            for hour_index, x in zip(frame["hour_index"], frame["x"])
        ]
    )
    rng = np.random.default_rng(110)
    frame["y"] = rng.poisson(np.exp(eta))
    result = fit_spatial_temporal_search(
        frame,
        "y",
        _tod_spec(),
        family="poisson",
        criterion="bic",
        significance_penalty=500.0,
        significance_groups=("segment_temporal",),
        significance_alpha=0.05,
    )
    by_label = {record["label"]: record for record in result.records}
    varying = by_label["segment_varying:categorical_tod"]
    assert varying["significance"]["groups"]["segment_temporal"]["p_value"] > 0.05
    assert "segment_temporal" in varying["insignificant_groups"]
    assert varying["significance_penalty"] == pytest.approx(500.0)
    assert varying["ranking_score"] == pytest.approx(varying["bic"] + 500.0)
    assert by_label["shared:categorical_tod"]["significance_penalty"] == 0.0
    assert result.selected_candidate.form == "shared"

    term_mode = fit_spatial_temporal_search(
        frame,
        "y",
        _tod_spec(),
        family="poisson",
        criterion="bic",
        significance_penalty=2.0,
        significance_groups=("segment_temporal",),
        significance_penalty_mode="term",
    )
    term_varying = next(
        record
        for record in term_mode.records
        if record["label"] == "segment_varying:categorical_tod"
    )
    group = term_varying["significance"]["groups"]["segment_temporal"]
    assert group["mode"] == "term"
    assert term_varying["significance_penalty"] == pytest.approx(
        2.0 * len(group["insignificant_terms"])
    )

    # Unsupported families/terms are reported explicitly rather than guessed.
    spec_without_event = _tod_spec()
    candidates, report = generate_candidates_with_report(
        spec_without_event, frame=None, families=["event", "piecewise"]
    )
    assert all(candidate.label == "static" for candidate in candidates)
    reported_terms = {item["term"] for item in report}
    assert {"event", "piecewise"} <= reported_terms
    assert all(item["reason"] == "unsupported_term" for item in report)


# ---------------------------------------------------------------------------
# SVT14-SVT15: exposure/offset semantics, validation and independent checks
# ---------------------------------------------------------------------------


def test_svt14_exposure_offset_semantics_validation_and_unseen_segments():
    frame = _make_panel(seed=111, n_reps=6, with_exposure=True)
    rng = np.random.default_rng(111)
    frame["y"] = rng.poisson(2.0 * frame["exposure"].to_numpy())
    poisson_spec = _tod_spec(exposure_col="exposure")
    model = fit_spatial_temporal_model(frame, "y", poisson_spec, family="poisson")
    assert model.design.offset_kind == "log_exposure"
    assert "exposure" not in model.design.feature_names
    np.testing.assert_allclose(
        model.design.offset, np.log(frame["exposure"].to_numpy())
    )
    base_prediction = model.predict(frame)
    doubled = frame.copy()
    doubled["exposure"] = doubled["exposure"] * 2.0
    np.testing.assert_allclose(model.predict(doubled), base_prediction * 2.0)

    invalid = frame.copy()
    invalid.loc[invalid.index[0], "exposure"] = 0.0
    with pytest.raises(SpecificationError, match="strictly positive|invalid offset"):
        fit_spatial_temporal_model(invalid, "y", poisson_spec, family="poisson")
    with pytest.raises(SpecificationError, match="strictly positive|invalid offset"):
        model.predict(invalid)

    # Gaussian identity exposure is an additive identity-scale offset, and log
    # exposure is rejected before fitting.
    gaussian_exposure_spec = _tod_spec(exposure_col="exposure")
    gaussian_exposure_spec = SpatialTemporalSpec(
        spatial=gaussian_exposure_spec.spatial,
        temporal=gaussian_exposure_spec.temporal,
        exposure_col="exposure",
        exposure_transform="identity",
    )
    frame["yg"] = 1.0 + 0.2 * frame["x"] + frame["exposure"] + rng.normal(0, 0.2, len(frame))
    gaussian_model = fit_spatial_temporal_model(
        frame, "yg", gaussian_exposure_spec, family="gaussian"
    )
    assert gaussian_model.design.offset_kind == "identity_exposure"
    np.testing.assert_allclose(
        gaussian_model.design.offset, frame["exposure"].to_numpy()
    )
    manual = (
        gaussian_model.design.matrix
        @ gaussian_model.params[: len(gaussian_model.design.feature_names)]
        + frame["exposure"].to_numpy()
    )
    np.testing.assert_allclose(gaussian_model.predict(frame), manual)
    with pytest.raises(UnsupportedCapabilityError, match="offset:log_exposure"):
        fit_spatial_temporal_model(
            frame, "yg", poisson_spec, family="gaussian"
        )
    with pytest.raises(UnsupportedCapabilityError, match="offset:identity"):
        fit_spatial_temporal_model(
            frame,
            "y",
            _tod_spec(offset_col="offset"),
            family="poisson",
        )

    # Prediction-time feature validation and explicit unseen-segment policy.
    missing_feature = frame.drop(columns=["x"]).head(3)
    with pytest.raises(Exception):
        model.predict(missing_feature)
    with pytest.raises(Exception):
        model.predict(frame.drop(columns=["timestamp"]).head(3))

    novel = frame.head(4).copy()
    novel["segment_id"] = "Z"
    with pytest.raises(UnseenSegmentError):
        model.predict(novel)
    unseen_shared = model.predict(novel, unseen_segment="shared")
    reference_segment = sorted(frame["segment_id"].unique())[0]
    reference_prediction = model.predict(
        novel.assign(segment_id=reference_segment)
    )
    np.testing.assert_allclose(unseen_shared, reference_prediction)
    design_shared = validate_prediction_frame(
        model, novel, unseen_segment="shared"
    )
    assert design_shared.feature_names == model.design.feature_names

    # Feature provenance availability is validated at prediction time.
    future_issue = pd.Timestamp("2024-01-01 00:00:00+00:00")
    with pytest.raises(ValueError, match="unavailable"):
        model.predict(
            frame.head(2),
            forecast_issue_time=future_issue,
            feature_provenance={
                "feature_name": "x",
                "available_at": pd.Timestamp("2024-01-02 00:00:00+00:00"),
            },
        )
    model.predict(
        frame.head(2),
        forecast_issue_time=future_issue,
        feature_provenance={
            "feature_name": "x",
            "available_at": pd.Timestamp("2023-12-31 00:00:00+00:00"),
        },
    )

    # Unseen category policy is explicit; default errors, reference returns zero
    # contrast columns.
    cat_spec = SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="segment_id",
            fixed_effects=("road_class",),
            categorical_terms=("road_class",),
            reference_levels={"road_class": "A"},
        ),
        temporal=_tod_spec().temporal,
    )
    cat_frame = frame.copy()
    cat_frame["road_class"] = ["A", "B"] * (len(cat_frame) // 2)
    cat_model = fit_spatial_temporal_model(
        cat_frame, "y", cat_spec, family="poisson"
    )
    novel_cat = cat_frame.head(2).copy()
    novel_cat["road_class"] = "Z"
    with pytest.raises(UnseenLevelError):
        cat_model.predict(novel_cat)
    reference_encoded = validate_prediction_frame(
        cat_model, novel_cat, unseen_level="reference"
    )
    assert float(reference_encoded.features["road_class[B]"].abs().max()) == 0.0


def test_svt15_independent_prediction_and_component_cross_checks():
    frame = _make_panel(seed=112, n_reps=8, with_exposure=True)
    phases = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0}
    eta = np.array(
        [
            1.2 * math.sin(2.0 * math.pi * hour / 24.0 + phases[segment])
            + 0.25 * x
            for segment, hour, x in zip(
                frame["segment_id"], frame["hour"], frame["x"]
            )
        ]
    )
    mu = frame["exposure"].to_numpy() * np.exp(eta)
    rng = np.random.default_rng(112)
    frame["y_poisson"] = rng.poisson(mu)
    frame["y_gaussian"] = eta + np.log(frame["exposure"]) + rng.normal(0, 0.3, len(frame))
    frame["y_nb"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))

    specs = {
        "poisson": _fourier_spec(
            interactions=("segment_id:harmonic",), exposure_col="exposure"
        ),
        "nb": _fourier_spec(
            interactions=("segment_id:harmonic",), exposure_col="exposure"
        ),
        "gaussian": _fourier_spec(
            interactions=("segment_id:harmonic",), exposure_col="exposure"
        ),
    }
    # Gaussian needs identity exposure to be capability-compatible; use an
    # additive offset column so the log-scale comparison remains linear.
    gaussian_frame = frame.copy()
    gaussian_frame["offset"] = np.log(gaussian_frame["exposure"])
    gaussian_spec = _fourier_spec(
        interactions=("segment_id:harmonic",), offset_col="offset"
    )
    specs["gaussian"] = gaussian_spec
    outcomes = {
        "poisson": ("y_poisson", frame, specs["poisson"]),
        "nb": ("y_nb", frame, specs["nb"]),
        "gaussian": ("y_gaussian", gaussian_frame, gaussian_spec),
    }
    for family, (outcome, data, spec) in outcomes.items():
        model = fit_spatial_temporal_model(data, outcome, spec, family=family)
        assert model.converged
        design = compile_design(
            data,
            spec,
            baseline=model.baseline,
            fit=False,
            check_rank=False,
        )
        assert design.feature_names == model.design.feature_names
        beta = model.params[: len(model.design.feature_names)]
        eta_independent = design.matrix @ beta
        if family == "gaussian":
            manual = eta_independent + design.offset
        else:
            manual = np.exp(eta_independent + design.offset)
        np.testing.assert_allclose(
            model.predict(data), manual, rtol=1e-8, atol=1e-8
        )
        surface = model.predict_segment_time(data)
        component_columns = [
            column for column in surface.columns if column.startswith("component[")
        ]
        assert component_columns
        np.testing.assert_allclose(
            surface[component_columns].sum(axis=1).to_numpy(dtype=float)
            + surface["offset"].to_numpy(dtype=float),
            surface["linear_predictor_total"].to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-8,
        )
        np.testing.assert_allclose(surface["mu"], surface["predicted_mean"])
        # Change one prediction-time feature and ensure it changes through the
        # frozen schema rather than through silently refitting.
        perturbed = data.head(5).copy()
        perturbed["x"] = perturbed["x"] + 1.0
        perturbed_manual_design = compile_design(
            perturbed,
            spec,
            baseline=model.baseline,
            fit=False,
            check_rank=False,
        )
        perturbed_eta = perturbed_manual_design.matrix @ beta
        expected = (
            perturbed_eta + perturbed_manual_design.offset
            if family == "gaussian"
            else np.exp(perturbed_eta + perturbed_manual_design.offset)
        )
        np.testing.assert_allclose(model.predict(perturbed), expected)
