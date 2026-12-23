"""Deterministic compiler tests for issue #62 acceptance.

All tabular fixtures in this module are synthetic.  They exercise
hand-calculated harmonic, weekday, segment and offset values, repeated
compilation, row-order invariance, concatenation ordering, rank diagnostics
and explicit unseen-category/segment policies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    HarmonicTerm,
    RankDeficiencyError,
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    TemporalSpec,
    UnseenLevelError,
    UnseenSegmentError,
    compile_design,
)


def _hand_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": ["A", "B", "A", "B", "A", "B"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 00:00:00+00:00",  # Monday
                    "2024-01-01 06:00:00+00:00",
                    "2024-01-02 12:00:00+00:00",  # Tuesday
                    "2024-01-02 18:00:00+00:00",
                    "2024-01-03 00:00:00+00:00",
                    "2024-01-03 06:00:00+00:00",
                ]
            ),
            "lanes": [2.0, 4.0, 2.0, 4.0, 2.0, 4.0],
            "road_class": ["A", "B", "A", "C", "A", "B"],
            "exposure": [1.0, 2.0, 4.0, 8.0, 1.0, 2.0],
        }
    )


def _hand_spec() -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="segment_id",
            fixed_effects=("lanes", "road_class"),
            categorical_terms=("road_class",),
            reference_levels={"road_class": "A"},
        ),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="6h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01T00:00:00+00:00",
            trend="linear",
            cyclic=("weekday",),
            harmonics=(HarmonicTerm(24.0, 1),),
        ),
        exposure_col="exposure",
    )


def test_st_compiler_hand_calculated_columns_and_typed_offset():
    frame = _hand_frame()
    spec = _hand_spec()
    design = compile_design(frame, spec, check_rank=False)
    expected_columns = [
        "intercept",
        "lanes",
        "road_class[B]",
        "road_class[C]",
        "segment_id[B]",
        "trend_linear",
        "weekday[1]",
        "weekday[2]",
        "weekday[3]",
        "weekday[4]",
        "weekday[5]",
        "weekday[6]",
        "harmonic_24_sin_1",
        "harmonic_24_cos_1",
    ]
    assert list(design.feature_names) == expected_columns
    # Offset is separately typed, never a feature column.
    assert design.offset_kind == "log_exposure"
    assert design.offset_name == "exposure"
    assert "exposure" not in design.feature_names
    np.testing.assert_allclose(design.offset, np.log([1.0, 2.0, 4.0, 8.0, 1.0, 2.0]))

    # Hand-calculated values.
    features = design.features
    np.testing.assert_allclose(features["intercept"], np.ones(6))
    np.testing.assert_allclose(features["lanes"], [2.0, 4.0, 2.0, 4.0, 2.0, 4.0])
    np.testing.assert_allclose(features["road_class[B]"], [0, 1, 0, 0, 0, 1])
    np.testing.assert_allclose(features["road_class[C]"], [0, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(features["segment_id[B]"], [0, 1, 0, 1, 0, 1])
    np.testing.assert_allclose(features["trend_linear"], [0.0, 6.0, 36.0, 42.0, 48.0, 54.0])
    # 2024-01-02 is Tuesday; only that row has weekday[1].
    np.testing.assert_allclose(features["weekday[1]"], [0, 0, 1, 1, 0, 0])
    hours = np.array([0.0, 6.0, 36.0, 42.0, 48.0, 54.0])
    angle = 2.0 * np.pi * hours / 24.0
    np.testing.assert_allclose(features["harmonic_24_sin_1"], np.sin(angle))
    np.testing.assert_allclose(features["harmonic_24_cos_1"], np.cos(angle))
    assert design.rank <= len(expected_columns)


def test_st_compiler_repeated_compile_and_row_order_invariance():
    rng = np.random.default_rng(42)
    rows = []
    for day in range(7):
        for segment in ("S1", "S2", "S3"):
            for hour in (0, 6, 12, 18):
                rows.append(
                    {
                        "segment_id": segment,
                        "timestamp": pd.Timestamp("2024-01-01", tz="UTC")
                        + pd.Timedelta(days=day, hours=hour),
                        "lanes": 2.0 if segment != "S3" else 4.0,
                        "road_class": "A" if day % 3 == 0 else "B" if day % 3 == 1 else "C",
                        "exposure": 0.5 + rng.uniform(0.2, 2.0),
                    }
                )
    frame = pd.DataFrame(rows)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="segment_id",
            fixed_effects=("lanes", "road_class"),
            categorical_terms=("road_class",),
            reference_levels={"road_class": "A"},
        ),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="6h",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01T00:00:00+00:00",
            cyclic=("hour_of_day", "weekday"),
            hour_bins=4,
            harmonics=(HarmonicTerm(24.0, 1),),
        ),
        interactions=("segment_id:hour_of_day",),
        exposure_col="exposure",
    )
    first = compile_design(frame, spec)
    second = compile_design(frame.copy(), spec)
    assert first.feature_names == second.feature_names
    assert first.schema_fingerprint == second.schema_fingerprint
    assert first.matrix_fingerprint == second.matrix_fingerprint
    np.testing.assert_allclose(first.matrix, second.matrix)
    np.testing.assert_allclose(first.offset, second.offset)

    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    reordered = compile_design(shuffled, spec)
    keys = ["segment_id", "timestamp"]
    left = first.features.copy()
    left[keys] = frame[keys]
    left = left.sort_values(keys).reset_index(drop=True)
    right = reordered.features.copy()
    right[keys] = shuffled[keys]
    right = right.sort_values(keys).reset_index(drop=True)
    np.testing.assert_allclose(
        left[list(first.feature_names)].to_numpy(dtype=float),
        right[list(reordered.feature_names)].to_numpy(dtype=float),
    )
    assert first.schema_fingerprint == reordered.schema_fingerprint
    assert first.matrix_fingerprint == reordered.matrix_fingerprint


def test_st_compiler_spatial_only_temporal_only_and_combined_order():
    rows = []
    for day in range(7):
        for segment in ("A", "B"):
            rows.append(
                {
                    "segment_id": segment,
                    "timestamp": pd.Timestamp("2024-01-01", tz="UTC")
                    + pd.Timedelta(days=day, hours=day),
                    "lanes": 2.0 if segment == "A" else 4.0,
                    "exposure": 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    spatial = SpatialSpec(unit_col="segment_id", fixed_effects=("lanes",))
    temporal = TemporalSpec(
        time_col="timestamp",
        frequency="daily",
        time_unit="hours",
        time_zone="UTC",
        reference_origin="2024-01-01T00:00:00+00:00",
        trend="linear",
        cyclic=("weekday",),
    )
    spatial_design = compile_design(
        frame, SpatialTemporalSpec(spatial=spatial), include_unit_effects=True
    )
    temporal_design = compile_design(
        frame,
        SpatialTemporalSpec(
            spatial=SpatialSpec(unit_col="segment_id"),
            temporal=temporal,
        ),
        include_unit_effects=False,
    )
    combined = compile_design(
        frame, SpatialTemporalSpec(spatial=spatial, temporal=temporal)
    )
    assert combined.feature_names == (
        ("intercept",)
        + tuple(spatial_design.feature_names[1:])
        + tuple(temporal_design.feature_names[1:])
    )
    np.testing.assert_allclose(
        combined.matrix,
        np.column_stack(
            [
                spatial_design.matrix,
                temporal_design.matrix[:, 1:],
            ]
        ),
    )
    assert combined.groups["spatial_fixed"] == spatial_design.groups["spatial_fixed"]
    assert combined.groups["temporal_shared"] == temporal_design.groups["temporal_shared"]


def test_st_compiler_rank_deficiency_and_unseen_policy():
    rows = []
    for day in range(7):
        rows.append(
            {
                "segment_id": "A" if day % 2 == 0 else "B",
                "timestamp": pd.Timestamp("2024-01-01", tz="UTC")
                + pd.Timedelta(days=day, hours=6),
                "lanes": 2.0 if day % 2 == 0 else 4.0,
                "road_class": "A" if day % 3 == 0 else "B" if day % 3 == 1 else "C",
                "exposure": float(day + 1),
            }
        )
    frame = pd.DataFrame(rows)
    spec = _hand_spec()
    deficient = SpatialTemporalSpec(
        spatial=spec.spatial,
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="daily",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="2024-01-01T00:00:00+00:00",
            cyclic=("weekday", "weekend"),
        ),
        exposure_col="exposure",
    )
    design = compile_design(frame, deficient, check_rank=True)
    assert design.dropped
    assert "weekend" in design.dropped
    assert design.dropped["weekend"] == "dependent"
    assert design.rank == len(design.feature_names)
    with pytest.raises(RankDeficiencyError, match="rank deficient"):
        compile_design(frame, deficient, strict_rank=True)

    # Unknown category / segment policy is explicit and frozen by baseline.
    baseline = design.baseline
    novel = frame.iloc[[0]].copy()
    novel["road_class"] = "Z"
    novel["segment_id"] = "Z"
    with pytest.raises(UnseenLevelError, match="road_class"):
        compile_design(
            novel,
            deficient,
            baseline=baseline,
            fit=False,
            unseen_level="error",
            unseen_segment="shared",
        )
    with pytest.raises(UnseenSegmentError, match="segment_id"):
        compile_design(
            novel.assign(road_class="A"),
            deficient,
            baseline=baseline,
            fit=False,
            unseen_level="error",
            unseen_segment="error",
        )
    reference = compile_design(
        novel.assign(road_class="Z", segment_id="Z"),
        deficient,
        baseline=baseline,
        fit=False,
        unseen_level="reference",
        unseen_segment="shared",
    )
    assert reference.feature_names == design.feature_names
    # Unknown levels map to the reference coding (all-zero contrast columns).
    for name in reference.feature_names:
        if "road_class" in name or "weekend" in name or "segment_id" in name:
            assert float(reference.features.iloc[0][name]) == 0.0


def test_st_compiler_class_wrapper_matches_functional_compilation():
    frame = _hand_frame()
    spec = _hand_spec()
    compiler = SpatialTemporalCompiler(spec).fit(frame)
    transformed = compiler.transform(frame)
    direct = compile_design(frame, spec)
    assert transformed.feature_names == direct.feature_names
    assert transformed.schema_fingerprint == direct.schema_fingerprint
    np.testing.assert_allclose(transformed.matrix, direct.matrix)
    np.testing.assert_allclose(transformed.offset, direct.offset)
