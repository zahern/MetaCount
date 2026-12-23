"""Acceptance tests for the standalone issue #61 specification architecture.

Tests are grouped by ST-A01 to ST-A12.  They use synthetic data only.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest

from metacountregressor.spatial_temporal import (
    CAPABILITY_CONTRACT,
    CAPABILITY_DESCRIPTIONS,
    DEPENDENCE_AR1,
    DEPENDENCE_CAR,
    EVENT_COVARIATES,
    EVENT_RELATIVE_TIME,
    EVENT_WINDOWS,
    IDENTITY_EXPOSURE,
    IDENTITY_OFFSET,
    INTERACTIONS,
    LOG_EXPOSURE,
    PR_A_CAPABILITIES,
    SPATIAL_FIXED_EFFECTS,
    TEMPORAL_CYCLIC,
    TEMPORAL_HARMONICS,
    TEMPORAL_TREND,
    EstimatorCapabilities,
    EventSpec,
    EventWindow,
    HarmonicTerm,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    SpecificationError,
    StochasticDependenceSpec,
    TemporalSpec,
    UnsupportedCapabilityError,
)


def _suncorp_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": ["S1", "S1", "S2", "S2"],
            "x": [1.0, 1.0, 2.0, 2.0],
            "y": [3.0, 3.0, 4.0, 4.0],
            "lanes": [2, 2, 4, 4],
            "speed_limit": [60.0, 60.0, 50.0, 50.0],
            "road_class": ["A", "B", "A", "C"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 17:00:00+10:00",
                    "2024-01-01 19:00:00+10:00",
                    "2024-01-02 18:00:00+10:00",
                    "2024-01-02 20:00:00+10:00",
                ]
            ),
            "fixture_id": ["F1", "F1", "F2", "F2"],
            "kickoff": pd.to_datetime(
                [
                    "2024-01-01 18:00:00+10:00",
                    "2024-01-01 18:00:00+10:00",
                    "2024-01-02 19:00:00+10:00",
                    "2024-01-02 19:00:00+10:00",
                ]
            ),
            "final_whistle": pd.to_datetime(
                [
                    "2024-01-01 20:00:00+10:00",
                    "2024-01-01 20:00:00+10:00",
                    "2024-01-02 21:00:00+10:00",
                    "2024-01-02 21:00:00+10:00",
                ]
            ),
            "attendance": [25000, 25000, 18000, 18000],
            "event_type": ["league", "league", "cup", "cup"],
            "exposure": [1.5, 0.75, 2.0, 1.0],
        }
    )


def _suncorp_spec() -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="segment_id",
            coordinates=("x", "y"),
            adjacency_ref="upstream_segments",
            fixed_effects=("lanes", "speed_limit", "road_class"),
            categorical_terms=("road_class",),
            reference_levels={"road_class": "A"},
        ),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="1h",
            time_unit="hours",
            time_zone="Australia/Brisbane",
            reference_origin="2024-01-01T00:00:00+10:00",
            trend="linear",
            cyclic=("weekday", "hour_of_day"),
            harmonics=(HarmonicTerm(24.0, 2),),
            reference_levels={"weekday": 0},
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
            overlap_policy="error",
            relative_time="linear",
            covariates=("attendance", "event_type"),
        ),
        interactions=(
            InteractionTerm("road_class", "post"),
            InteractionTerm("segment_id", "hour_of_day"),
            InteractionTerm("segment_id", "relative_time"),
            InteractionTerm("segment_id", "attendance"),
        ),
        exposure_col="exposure",
        exposure_transform="log",
    )


def _panel_spec() -> SpatialTemporalSpec:
    return SpatialTemporalSpec(
        spatial=SpatialSpec(
            unit_col="firm_id",
            fixed_effects=("size", "sector"),
            categorical_terms=("sector",),
            reference_levels={"sector": "services"},
        ),
        temporal=TemporalSpec(
            time_col="year",
            frequency="yearly",
            time_zone="UTC",
            reference_origin="2000-01-01",
            trend="linear",
            cyclic=("weekend",),
            reference_levels={"weekend": 0},
        ),
        offset_col="base_rate_offset",
    )


def _panel_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "firm_id": ["F1", "F1", "F2", "F2"],
            "year": [2020, 2021, 2020, 2021],
            "size": [10.0, 11.0, 20.0, 18.0],
            "sector": ["services", "manufacturing", "services", "mining"],
            "base_rate_offset": [0.1, 0.2, -0.1, 0.0],
        }
    )


# ---------------------------------------------------------------------------
# ST-A01: canonical classes import successfully
# ---------------------------------------------------------------------------


def test_st_a01_canonical_classes_import_successfully():
    from metacountregressor.spatial_temporal import (
        EventSpec as ImportedEventSpec,
        SpatialSpec as ImportedSpatialSpec,
        SpatialTemporalSpec as ImportedSpatialTemporalSpec,
        TemporalSpec as ImportedTemporalSpec,
    )

    for cls in (
        ImportedSpatialSpec,
        ImportedTemporalSpec,
        ImportedEventSpec,
        ImportedSpatialTemporalSpec,
    ):
        assert inspect.isclass(cls)
    assert ImportedSpatialSpec is SpatialSpec
    assert ImportedTemporalSpec is TemporalSpec
    assert ImportedEventSpec is EventSpec
    assert ImportedSpatialTemporalSpec is SpatialTemporalSpec


# ---------------------------------------------------------------------------
# ST-A02: legacy implementation remains unchanged
# ---------------------------------------------------------------------------


def test_st_a02_legacy_temporal_spec_public_api_is_unchanged():
    import metacountregressor
    from metacountregressor.temporal_design import (
        TemporalSpec as DesignTemporalSpec,
    )
    from metacountregressor.temporal_families import (
        TemporalSpec as LegacyTemporalSpec,
    )

    assert metacountregressor.TemporalSpec is LegacyTemporalSpec
    assert LegacyTemporalSpec is DesignTemporalSpec
    assert DesignTemporalSpec is not TemporalSpec

    legacy = DesignTemporalSpec("none", calendar="none", event="none")
    legacy_payload = {
        "general": "none",
        "order": 1,
        "calendar": "none",
        "event": "none",
        "interaction": "none",
        "heterogeneity": "none",
    }
    assert legacy.to_dict() == legacy_payload
    assert DesignTemporalSpec.from_dict(legacy_payload) == legacy
    assert json.loads(legacy.canonical_json())["schema"] == "temporal_spec_v1"
    assert legacy.canonical_hash()
    assert legacy.complexity_key()
    assert legacy.group_names() == ()


# ---------------------------------------------------------------------------
# ST-A03: new specifications have no legacy dependency
# ---------------------------------------------------------------------------


def test_st_a03_canonical_spec_has_no_legacy_fields_or_imports():
    canonical = TemporalSpec()
    for field_name in (
        "general",
        "order",
        "calendar",
        "event",
        "interaction",
        "heterogeneity",
    ):
        assert not hasattr(canonical, field_name)
        with pytest.raises(TypeError):
            TemporalSpec(**{field_name: "none"})  # type: ignore[arg-type]

    repo_root = Path(__file__).resolve().parents[1]
    script = """
import sys

class BlockLegacyAndCMF:
    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split(".")
        if (
            "cmf_package" in parts
            or "cmf_hierarchy" in parts
            or "temporal_design" in parts
            or "temporal_families" in parts
            or "temporal_fitting" in parts
            or "temporal_spec_compat" in parts
        ):
            raise ImportError("blocked legacy/CMF import: " + fullname)
        return None

sys.meta_path.insert(0, BlockLegacyAndCMF())
from metacountregressor.spatial_temporal import (
    EventSpec,
    HarmonicTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    TemporalSpec,
)
spec = SpatialTemporalSpec(
    spatial=SpatialSpec(
        unit_col="segment_id",
        coordinates=("x", "y"),
        fixed_effects=("road_class",),
        categorical_terms=("road_class",),
        reference_levels={"road_class": "A"},
    ),
    temporal=TemporalSpec(
        frequency="1h",
        cyclic=("weekday", "weekend"),
        harmonics=(HarmonicTerm(24.0),),
    ),
    event=EventSpec(relative_time="linear", covariates=("attendance",)),
    interactions=("road_class:pre", "segment_id:relative_time"),
    exposure_col="exposure",
)
assert spec.required_capabilities()
assert not any(
    name in sys.modules
    for name in (
        "metacountregressor.cmf_package",
        "metacountregressor.cmf_hierarchy",
        "metacountregressor.temporal_design",
        "metacountregressor.temporal_families",
        "metacountregressor.temporal_fitting",
        "metacountregressor.temporal_spec_compat",
    )
)
print("ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# ST-A04: general temporal and event effects remain independent
# ---------------------------------------------------------------------------


def test_st_a04_general_temporal_forms_validate_without_event_effects():
    temporal = TemporalSpec(
        cyclic=("hour_of_day", "weekday", "weekend"),
        harmonics=(HarmonicTerm(24.0, 2), HarmonicTerm(12.0, 1)),
        trend="linear",
        reference_levels={"hour_of_day": 0, "weekday": 0, "weekend": 0},
    )
    assert temporal.weekday_weekend is True
    assert temporal.cyclic == ("hour_of_day", "weekday", "weekend")
    assert temporal.harmonics == (HarmonicTerm(12.0), HarmonicTerm(24.0, 2))

    spec = SpatialTemporalSpec(temporal=temporal)
    assert spec.event is None
    assert EVENT_WINDOWS not in spec.required_capabilities()
    assert TEMPORAL_CYCLIC in spec.required_capabilities()
    assert TEMPORAL_HARMONICS in spec.required_capabilities()
    assert TEMPORAL_TREND in spec.required_capabilities()
    spec.validate(columns=["unit_id", "timestamp"])

    for form in (
        TemporalSpec(cyclic=("hour_of_day",)),
        TemporalSpec(cyclic=("weekday",)),
        TemporalSpec(cyclic=("weekend",)),
        TemporalSpec(harmonics=(HarmonicTerm(24.0),)),
        TemporalSpec(trend="quadratic"),
        TemporalSpec(cyclic=("none",), trend="none"),
    ):
        no_event = SpatialTemporalSpec(temporal=form)
        assert no_event.event is None
        assert EVENT_WINDOWS not in no_event.required_capabilities()
        no_event.validate(columns=["unit_id", "timestamp"])


def test_st_a04_event_effects_validate_independently_of_general_temporal():
    event = EventSpec(
        event_id_col="fixture_id",
        start_col="kickoff",
        end_col="final_whistle",
        relative_time="quadratic",
        covariates=("attendance", "event_type"),
    )
    assert event.has_relative_time is True
    assert [window.name for window in event.windows] == [
        "pre",
        "during",
        "post",
    ]
    assert event.window_unit is None

    spec = SpatialTemporalSpec(event=event)
    assert spec.temporal.trend == "none"
    assert spec.temporal.cyclic == ()
    assert spec.temporal.harmonics == ()
    assert EVENT_WINDOWS in spec.required_capabilities()
    assert EVENT_RELATIVE_TIME in spec.required_capabilities()
    assert EVENT_COVARIATES in spec.required_capabilities()
    assert TEMPORAL_CYCLIC not in spec.required_capabilities()
    assert spec.required_columns() == (
        "unit_id",
        "timestamp",
        "fixture_id",
        "kickoff",
        "final_whistle",
        "attendance",
        "event_type",
    )
    spec.validate(columns=spec.required_columns())

    no_event = SpatialTemporalSpec(temporal=TemporalSpec())
    assert no_event.event is None
    assert "fixture_id" not in no_event.required_columns()
    assert EVENT_WINDOWS not in no_event.required_capabilities()

    with pytest.raises(
        SpecificationError,
        match="event covariates must be distinct from event identifier",
    ):
        EventSpec(event_id_col="fixture_id", covariates=("fixture_id",))
    with pytest.raises(SpecificationError, match="duplicate column"):
        EventSpec(covariates=("attendance", "attendance"))
    with pytest.raises(SpecificationError, match="relative_time must be one of"):
        EventSpec(relative_time="cubic")
    with pytest.raises(SpecificationError, match="event windows overlap"):
        EventSpec(
            windows=(
                EventWindow("a", 0.0, 2.0),
                EventWindow("b", 1.0, 3.0),
            )
        )
    with pytest.raises(SpecificationError, match="must satisfy start < end"):
        EventWindow("pre", 2.0, 0.0)
    with pytest.raises(SpecificationError, match="incompatible time units"):
        SpatialTemporalSpec(
            temporal=TemporalSpec(frequency="monthly"),
            event=EventSpec(),
        )


# ---------------------------------------------------------------------------
# ST-A05: spatial-temporal interactions validate correctly
# ---------------------------------------------------------------------------


def test_st_a05_spatial_by_temporal_and_event_interactions_validate():
    spec = _suncorp_spec()
    assert INTERACTIONS in spec.required_capabilities()
    assert spec.spatial.unit_col == "segment_id"
    assert spec.spatial.fixed_effects == ("lanes", "speed_limit", "road_class")
    assert spec.spatial.coordinates == ("x", "y")
    assert InteractionTerm("segment_id", "hour_of_day") in spec.interactions
    assert InteractionTerm("road_class", "post") in spec.interactions
    assert InteractionTerm("segment_id", "relative_time") in spec.interactions
    assert InteractionTerm("segment_id", "attendance") in spec.interactions
    spec.validate(_suncorp_frame())
    spec.validate_capabilities(PR_A_CAPABILITIES)


def test_st_a05_invalid_interaction_combinations_are_rejected():
    with pytest.raises(SpecificationError, match="requires an EventSpec"):
        SpatialTemporalSpec(interactions=("unit_id:post",))
    with pytest.raises(
        SpecificationError, match="cyclic term 'weekday' is not enabled"
    ):
        SpatialTemporalSpec(interactions=("unit_id:weekday",))
    with pytest.raises(SpecificationError, match="temporal trend is not enabled"):
        SpatialTemporalSpec(interactions=("unit_id:trend",))
    with pytest.raises(
        SpecificationError, match="temporal harmonics are not enabled"
    ):
        SpatialTemporalSpec(interactions=("unit_id:harmonic",))
    with pytest.raises(
        SpecificationError, match="not defined by the specification"
    ):
        SpatialTemporalSpec(interactions=("unit_id:unknown",))
    with pytest.raises(
        SpecificationError, match="event-relative time is not enabled"
    ):
        SpatialTemporalSpec(
            event=EventSpec(),
            interactions=("unit_id:relative_time",),
        )
    with pytest.raises(
        SpecificationError,
        match="must combine one spatial term with one temporal or event term",
    ):
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("lanes", "road_class")),
            interactions=("lanes:road_class",),
        )
    with pytest.raises(
        SpecificationError,
        match="must combine one spatial term with one temporal or event term",
    ):
        SpatialTemporalSpec(
            temporal=TemporalSpec(cyclic=("weekday",), trend="linear"),
            interactions=("weekday:trend",),
        )
    with pytest.raises(
        SpecificationError,
        match="must combine one spatial term with one temporal or event term",
    ):
        SpatialTemporalSpec(
            temporal=TemporalSpec(cyclic=("weekday",)),
            event=EventSpec(),
            interactions=("pre:weekday",),
        )
    with pytest.raises(SpecificationError, match="duplicate interaction term"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("a", "b")),
            interactions=("a:b", "b:a"),
        )


# ---------------------------------------------------------------------------
# ST-A06: invalid configurations are rejected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: SpatialSpec(unit_col=""), "unit_col must be a non-empty string"),
        (lambda: SpatialSpec(coordinates=("x",)), "at least 2 column names"),
        (lambda: SpatialSpec(coordinates=("x", "x")), "duplicate column"),
        (lambda: SpatialSpec(fixed_effects=("x", "x")), "duplicate column"),
        (lambda: SpatialSpec(adjacency_ref=""), "adjacency_ref must be a non-empty"),
        (
            lambda: SpatialSpec(
                fixed_effects=("lanes",), categorical_terms=("road_class",)
            ),
            "categorical_terms must also appear in fixed_effects",
        ),
        (
            lambda: SpatialSpec(
                fixed_effects=("road_class",), categorical_terms=("road_class",)
            ),
            "require explicit reference_levels",
        ),
        (
            lambda: SpatialSpec(
                fixed_effects=("road_class",),
                categorical_terms=("road_class",),
                reference_levels={"lanes": "A"},
            ),
            "reference level supplied for unknown term",
        ),
        (lambda: SpatialSpec(include_intercept="yes"), "include_intercept must be"),
        (lambda: TemporalSpec(time_col=""), "time_col must be a non-empty string"),
        (lambda: TemporalSpec(frequency="0h"), "frequency must be positive"),
        (lambda: TemporalSpec(frequency="bogus"), "frequency must be a positive"),
        (lambda: TemporalSpec(time_unit="months"), "incompatible non-fixed time unit"),
        (lambda: TemporalSpec(time_zone="Not/AZone"), "valid IANA time zone"),
        (lambda: TemporalSpec(reference_origin="not-a-date"), "ISO-8601"),
        (lambda: TemporalSpec(trend="cubic"), "trend must be one of"),
        (lambda: TemporalSpec(cyclic=("fortnight",)), "cyclic term must be one of"),
        (
            lambda: TemporalSpec(cyclic=("weekday", "weekday")),
            "duplicate column",
        ),
        (
            lambda: TemporalSpec(cyclic=("weekend", "weekday_weekend")),
            "duplicate term",
        ),
        (
            lambda: TemporalSpec(cyclic=("none", "weekday")),
            "cyclic='none' cannot be combined",
        ),
        (
            lambda: TemporalSpec(
                harmonics=(HarmonicTerm(24), HarmonicTerm(24, 2))
            ),
            "duplicate harmonic period",
        ),
        (
            lambda: TemporalSpec(
                cyclic=("weekday",), reference_levels={"weekday": 7}
            ),
            "reference level for cyclic term 'weekday' must be in 0..6",
        ),
        (
            lambda: TemporalSpec(
                cyclic=("weekend",), reference_levels={"weekend": 2}
            ),
            "reference level for cyclic term 'weekend' must be in 0..1",
        ),
        (
            lambda: TemporalSpec(reference_levels={"month": 1}),
            "unknown cyclic term 'month'",
        ),
        (lambda: HarmonicTerm(0), "harmonic period must be positive"),
        (lambda: HarmonicTerm(24, 0), "harmonic order must be a positive integer"),
        (lambda: EventWindow("pre", 2.0, 0.0), "must satisfy start < end"),
        (lambda: EventWindow("all", None, None), "at least one finite bound"),
        (lambda: EventWindow("bad", float("nan"), 0.0), "must be finite"),
        (
            lambda: EventSpec(start_col="event_id", end_col="other"),
            "must be distinct columns",
        ),
        (lambda: EventSpec(windows=()), "at least one relative-time window"),
        (
            lambda: EventSpec(
                windows=(EventWindow("a", 0.0, 2.0), EventWindow("b", 1.0, 3.0))
            ),
            "event windows overlap",
        ),
        (
            lambda: EventSpec(
                windows=(EventWindow("a", 0.0, 2.0), EventWindow("a", 2.0, 4.0))
            ),
            "duplicate event window name",
        ),
        (lambda: EventSpec(overlap_policy="bogus"), "overlap_policy must be one of"),
        (
            lambda: EventSpec(overlap_policy="priority"),
            "overlap_policy='priority' requires priority_col",
        ),
        (
            lambda: EventSpec(priority_col="priority", overlap_policy="error"),
            "priority_col is only valid",
        ),
        (
            lambda: EventSpec(
                windows=(EventWindow("a", 0.0, 2.0),), window_unit="months"
            ),
            "incompatible non-fixed time unit",
        ),
        (lambda: EventSpec(relative_time="cubic"), "relative_time must be one of"),
        (
            lambda: EventSpec(covariates=("event_start",)),
            "event covariates must be distinct",
        ),
        (lambda: InteractionTerm("same", "same"), "must be distinct"),
        (
            lambda: StochasticDependenceSpec(temporal="ar2"),
            "temporal dependence must be 'none' or 'ar1'",
        ),
        (
            lambda: StochasticDependenceSpec(spatial="sar"),
            "spatial dependence must be 'none' or 'car'",
        ),
    ],
)
def test_st_a06_invalid_values_fail_with_precise_errors(factory, match):
    with pytest.raises(SpecificationError, match=match):
        factory()


def test_st_a06_incompatible_time_units_and_offsets_fail():
    with pytest.raises(SpecificationError, match="incompatible time units"):
        SpatialTemporalSpec(
            temporal=TemporalSpec(frequency="monthly"),
            event=EventSpec(),
        )
    with pytest.raises(SpecificationError, match="incompatible time units"):
        SpatialTemporalSpec(
            temporal=TemporalSpec(time_unit="hours"),
            event=EventSpec(
                window_unit="minutes",
                windows=(EventWindow("pre", None, 0.0),),
            ),
        )
    with pytest.raises(SpecificationError, match="incompatible time units"):
        TemporalSpec(frequency="monthly", harmonics=(HarmonicTerm(12),))

    with pytest.raises(
        SpecificationError, match="cannot define both exposure_col and offset_col"
    ):
        SpatialTemporalSpec(exposure_col="exposure", offset_col="offset")
    with pytest.raises(SpecificationError, match="exposure_transform must be"):
        SpatialTemporalSpec(exposure_col="exposure", exposure_transform="sqrt")
    with pytest.raises(
        SpecificationError, match="exposure_transform requires exposure_col"
    ):
        SpatialTemporalSpec(exposure_transform="identity")
    with pytest.raises(SpecificationError, match="invalid offset: exposure column"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("exposure",)),
            exposure_col="exposure",
        )
    with pytest.raises(SpecificationError, match="invalid offset: offset column"):
        SpatialTemporalSpec(
            temporal=TemporalSpec(time_col="offset"),
            offset_col="offset",
        )
    with pytest.raises(SpecificationError, match="invalid offset: exposure column"):
        SpatialTemporalSpec(
            event=EventSpec(covariates=("exposure",)),
            exposure_col="exposure",
        )
    with pytest.raises(SpecificationError, match="duplicate reference level term"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(
                fixed_effects=("weekday",),
                categorical_terms=("weekday",),
                reference_levels={"weekday": 0},
            ),
            temporal=TemporalSpec(
                cyclic=("weekday",), reference_levels={"weekday": 1}
            ),
        )


def test_st_a06_frame_validation_reports_missing_and_invalid_values():
    spec = _suncorp_spec()
    missing_frame = _suncorp_frame().drop(
        columns=["kickoff", "exposure", "final_whistle", "attendance"]
    )
    with pytest.raises(SpecificationError) as exc_info:
        spec.validate(missing_frame)
    message = str(exc_info.value)
    assert "missing required column" in message
    for column in ("kickoff", "final_whistle", "exposure", "attendance"):
        assert repr(column) in message

    frame = _suncorp_frame()
    frame.loc[1, "exposure"] = 0.0
    with pytest.raises(
        SpecificationError, match="must be strictly positive for log exposure"
    ):
        spec.validate(frame)
    frame = _suncorp_frame()
    frame.loc[0, "exposure"] = -1.0
    with pytest.raises(SpecificationError, match="invalid offset: exposure column"):
        spec.validate(frame)
    frame = _suncorp_frame()
    frame.loc[0, "exposure"] = float("nan")
    with pytest.raises(SpecificationError, match="missing value"):
        spec.validate(frame)
    frame = _suncorp_frame()
    frame["exposure"] = ["1.5", "not-a-number", "2.0", "1.0"]
    with pytest.raises(SpecificationError, match="must be numeric"):
        spec.validate(frame)

    panel = _panel_spec()
    panel_frame = _panel_frame()
    panel_frame.loc[2, "base_rate_offset"] = float("inf")
    with pytest.raises(
        SpecificationError, match="offset column.*must be finite"
    ):
        panel.validate(panel_frame)
    panel_frame = _panel_frame()
    panel_frame.loc[2, "base_rate_offset"] = None
    with pytest.raises(
        SpecificationError, match="offset column.*missing value"
    ):
        panel.validate(panel_frame)

    bad_ref = _suncorp_frame()
    bad_ref["road_class"] = ["B", "C", "B", "C"]
    with pytest.raises(
        SpecificationError, match="unidentifiable reference level 'A'"
    ):
        spec.validate(bad_ref)
    constant_ref = _suncorp_frame()
    constant_ref["road_class"] = ["A", "A", "A", "A"]
    with pytest.raises(
        SpecificationError, match="fewer than two observed levels"
    ):
        spec.validate(constant_ref)
    all_missing = _suncorp_frame()
    all_missing["road_class"] = [None, None, None, None]
    with pytest.raises(SpecificationError, match="no observed values"):
        spec.validate(all_missing)


# ---------------------------------------------------------------------------
# ST-A07: serialisation is deterministic
# ---------------------------------------------------------------------------


def test_st_a07_serialisation_is_deterministic_and_round_trips():
    spec = _suncorp_spec()
    assert copy.deepcopy(spec) == spec
    assert copy.deepcopy(TemporalSpec()) == TemporalSpec()
    payload = spec.to_dict()
    assert json.loads(spec.canonical_json())["schema"] == "spatial_temporal_spec_v1"
    assert spec.canonical_json() == spec.canonical_json()
    assert json.dumps(payload, sort_keys=True)
    restored = SpatialTemporalSpec.from_dict(payload)
    assert restored == spec
    assert restored.fingerprint() == spec.fingerprint()
    assert len(spec.fingerprint()) == 64
    restored.validate(_suncorp_frame())

    assert TemporalSpec.from_dict(TemporalSpec().to_dict()) == TemporalSpec()
    assert HarmonicTerm.from_dict(HarmonicTerm(24).to_dict()) == HarmonicTerm(24)
    assert EventSpec.from_dict(EventSpec().to_dict()) == EventSpec()
    assert SpatialSpec.from_dict(SpatialSpec().to_dict()) == SpatialSpec()
    assert InteractionTerm.from_dict(
        InteractionTerm("road_class", "post").to_dict()
    ) == InteractionTerm("road_class", "post")
    assert EventWindow.from_dict(
        EventWindow("pre", None, 0.0).to_dict()
    ) == EventWindow("pre", None, 0.0)

    with pytest.raises(SpecificationError, match="Unknown SpatialTemporalSpec fields"):
        SpatialTemporalSpec.from_dict({"unknown": 1})
    with pytest.raises(SpecificationError, match="payload must be a mapping"):
        SpatialSpec.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Unknown EventSpec fields"):
        EventSpec.from_dict({"unknown": 1})
    with pytest.raises(SpecificationError, match="Unknown TemporalSpec fields"):
        TemporalSpec.from_dict({"general": "fourier"})

    nested = SpatialTemporalSpec(
        spatial={"unit_col": "segment_id", "fixed_effects": ["lanes"]},
        temporal={"time_col": "timestamp", "trend": "linear"},
        event={"event_id_col": "event_id", "covariates": ["attendance"]},
        interactions=("segment_id:trend",),
    )
    assert SpatialTemporalSpec.from_dict(nested.to_dict()) == nested


def test_st_a01_specification_objects_are_frozen_and_collections_are_immutable():
    spatial = SpatialSpec(
        fixed_effects=("road_class",),
        categorical_terms=("road_class",),
        reference_levels={"road_class": "A"},
    )
    harmonic = HarmonicTerm(24.0, 2)
    window = EventWindow("pre", None, 0.0)
    interaction = InteractionTerm("road_class", "pre")
    temporal = TemporalSpec(
        cyclic=("weekday",),
        harmonics=(harmonic,),
        reference_levels={"weekday": 0},
    )
    event = EventSpec(windows=(window,))
    dependence = StochasticDependenceSpec()
    spec = SpatialTemporalSpec(
        spatial=spatial,
        temporal=temporal,
        event=event,
        interactions=(interaction,),
        dependence=dependence,
    )

    for obj, field_name in (
        (spatial, "unit_col"),
        (harmonic, "order"),
        (window, "name"),
        (interaction, "left"),
        (temporal, "trend"),
        (event, "overlap_policy"),
        (dependence, "temporal"),
        (spec, "offset_col"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field_name, "changed")

    assert isinstance(spatial.reference_levels, MappingProxyType)
    assert isinstance(temporal.reference_levels, MappingProxyType)
    assert isinstance(spec.reference_levels, MappingProxyType)
    with pytest.raises(TypeError):
        spatial.reference_levels["road_class"] = "B"  # type: ignore[index]
    with pytest.raises(TypeError):
        temporal.reference_levels["weekday"] = 2  # type: ignore[index]
    assert spec.interactions == (interaction,)
    assert isinstance(spec.interactions, tuple)
    assert temporal.harmonics == (harmonic,)
    assert isinstance(event.windows, tuple)


def test_st_a01_defaults_are_valid_and_family_neutral():
    spatial = SpatialSpec()
    temporal = TemporalSpec()
    event = EventSpec()
    dependence = StochasticDependenceSpec()
    spec = SpatialTemporalSpec()

    assert spatial.unit_col == "unit_id"
    assert spatial.coordinates == ()
    assert spatial.adjacency_ref is None
    assert spatial.fixed_effects == ()
    assert spatial.include_intercept is True
    assert temporal.time_col == "timestamp"
    assert temporal.frequency == "hourly"
    assert temporal.frequency_seconds == 3600.0
    assert temporal.is_calendar_frequency is False
    assert temporal.time_unit == "hours"
    assert temporal.time_zone == "UTC"
    assert temporal.reference_origin == "1970-01-01T00:00:00+00:00"
    assert temporal.trend == "none"
    assert temporal.cyclic == ()
    assert temporal.harmonics == ()
    assert temporal.weekday_weekend is False
    assert [window.name for window in event.windows] == [
        "pre",
        "during",
        "post",
    ]
    assert event.overlap_policy == "error"
    assert event.relative_time == "none"
    assert event.has_relative_time is False
    assert event.covariates == ()
    assert dependence.ar1 is False
    assert dependence.car is False
    assert dependence.to_metadata()["likelihood_implemented"] is False
    assert spec.event is None
    assert spec.interactions == ()
    assert spec.exposure_col is None
    assert spec.offset_col is None
    assert spec.required_capabilities() == frozenset()
    assert spec.capability_report()["ok"] is True
    spec.validate()
    spec.validate_capabilities()

    for forbidden in (
        "family",
        "link",
        "dispersion",
        "optimizer",
        "penalty",
        "search_penalty",
    ):
        assert not hasattr(spec, forbidden)
        with pytest.raises(TypeError):
            SpatialTemporalSpec(**{forbidden: "poisson"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ST-A08: fingerprints preserve semantic identity
# ---------------------------------------------------------------------------


def test_st_a08_semantically_equivalent_specs_have_identical_fingerprints():
    temporal_a = TemporalSpec(
        time_unit="h",
        frequency="1h",
        trend="LINEAR",
        cyclic=("weekday_weekend",),
        reference_levels={"weekend": 0.0},
        harmonics=(HarmonicTerm(24, 1),),
    )
    temporal_b = TemporalSpec(
        time_unit="hours",
        frequency="60min",
        trend="linear",
        cyclic=("weekend",),
        reference_levels={"weekend": 0},
        harmonics=(HarmonicTerm(24.0, 1),),
    )
    assert temporal_a == temporal_b
    assert temporal_a.canonical_json() == temporal_b.canonical_json()
    assert temporal_a.fingerprint() == temporal_b.fingerprint()

    harmonics_a = TemporalSpec(
        harmonics=(HarmonicTerm(12.0), HarmonicTerm(24.0))
    )
    harmonics_b = TemporalSpec(
        harmonics=(HarmonicTerm(24.0), HarmonicTerm(12.0))
    )
    assert harmonics_a.fingerprint() == harmonics_b.fingerprint()

    event_a = EventSpec(
        windows={
            "post": (2.0, None),
            "pre": (None, 0.0),
            "during": (0.0, 2.0),
        },
        covariates=["attendance"],
    )
    event_b = EventSpec(
        windows=(
            EventWindow("during", 0.0, 2.0),
            EventWindow("post", 2.0, None),
            EventWindow("pre", None, 0.0),
        ),
        covariates=("attendance",),
    )
    assert event_a == event_b
    assert event_a.fingerprint() == event_b.fingerprint()

    reference_order_a = SpatialSpec(
        fixed_effects=("lanes", "road_class"),
        categorical_terms=("road_class",),
        reference_levels={"road_class": "A"},
    )
    reference_order_b = SpatialSpec(
        fixed_effects=("lanes", "road_class"),
        reference_levels={"road_class": "A"},
        categorical_terms=("road_class",),
    )
    assert reference_order_a.fingerprint() == reference_order_b.fingerprint()

    spec_a = SpatialTemporalSpec(
        spatial={"unit_col": "segment_id", "fixed_effects": ["lanes"]},
        temporal={"time_col": "timestamp", "cyclic": ["weekend"]},
        event={"event_id_col": "event_id", "covariates": ["attendance"]},
        interactions=("segment_id:weekend", "segment_id:pre"),
    )
    spec_b = SpatialTemporalSpec(
        spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("lanes",)),
        temporal=TemporalSpec(
            time_col="timestamp",
            frequency="hourly",
            time_unit="hours",
            time_zone="UTC",
            reference_origin="1970-01-01T00:00:00+00:00",
            cyclic=("weekend",),
        ),
        event=EventSpec(
            event_id_col="event_id",
            covariates=("attendance",),
        ),
        interactions=(
            InteractionTerm("segment_id", "weekend"),
            InteractionTerm("segment_id", "pre"),
        ),
    )
    assert spec_a == spec_b
    assert spec_a.fingerprint() == spec_b.fingerprint()


def test_st_a08_meaningfully_different_specs_have_different_fingerprints():
    specs = [
        SpatialTemporalSpec(),
        SpatialTemporalSpec(temporal=TemporalSpec(trend="linear")),
        SpatialTemporalSpec(temporal=TemporalSpec(cyclic=("weekday",))),
        SpatialTemporalSpec(temporal=TemporalSpec(cyclic=("weekend",))),
        SpatialTemporalSpec(
            temporal=TemporalSpec(harmonics=(HarmonicTerm(24.0),))
        ),
        SpatialTemporalSpec(spatial=SpatialSpec(fixed_effects=("lanes",))),
        SpatialTemporalSpec(event=EventSpec()),
        SpatialTemporalSpec(event=EventSpec(relative_time="linear")),
        SpatialTemporalSpec(event=EventSpec(covariates=("attendance",))),
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("lanes",)),
            event=EventSpec(),
            interactions=(InteractionTerm("lanes", "pre"),),
        ),
        SpatialTemporalSpec(exposure_col="exposure"),
        SpatialTemporalSpec(offset_col="offset"),
        SpatialTemporalSpec(
            spatial=SpatialSpec(
                fixed_effects=("road_class",),
                categorical_terms=("road_class",),
                reference_levels={"road_class": "A"},
            )
        ),
    ]
    assert len({spec.fingerprint() for spec in specs}) == len(specs)
    assert len({spec.canonical_json() for spec in specs}) == len(specs)


# ---------------------------------------------------------------------------
# ST-A09: unsupported capabilities are rejected
# ---------------------------------------------------------------------------


def test_st_a09_capability_contract_and_rejections():
    expected = {
        SPATIAL_FIXED_EFFECTS,
        TEMPORAL_TREND,
        TEMPORAL_CYCLIC,
        TEMPORAL_HARMONICS,
        EVENT_WINDOWS,
        EVENT_RELATIVE_TIME,
        EVENT_COVARIATES,
        INTERACTIONS,
        LOG_EXPOSURE,
        IDENTITY_EXPOSURE,
        IDENTITY_OFFSET,
        DEPENDENCE_AR1,
        DEPENDENCE_CAR,
    }
    assert set(CAPABILITY_DESCRIPTIONS) == expected
    assert set(CAPABILITY_CONTRACT["tokens"]) == expected
    assert CAPABILITY_CONTRACT["version"] == "spatial_temporal_capability_v1"
    assert PR_A_CAPABILITIES.supports(DEPENDENCE_AR1) is False
    assert PR_A_CAPABILITIES.supports(DEPENDENCE_CAR) is False

    spec = _suncorp_spec()
    assert spec.required_capabilities() == frozenset(
        {
            SPATIAL_FIXED_EFFECTS,
            TEMPORAL_TREND,
            TEMPORAL_CYCLIC,
            TEMPORAL_HARMONICS,
            EVENT_WINDOWS,
            EVENT_RELATIVE_TIME,
            EVENT_COVARIATES,
            INTERACTIONS,
            LOG_EXPOSURE,
        }
    )
    spec.validate_capabilities(PR_A_CAPABILITIES)
    spec.validate_capabilities(
        EstimatorCapabilities(
            name="test_adapter", supported=spec.required_capabilities()
        )
    )

    empty = EstimatorCapabilities(name="empty")
    report = spec.capability_report(empty)
    assert report["ok"] is False
    assert set(report["missing"]) == set(spec.required_capabilities())
    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        spec.validate_capabilities(empty)
    for token in spec.required_capabilities():
        assert token in str(exc_info.value)

    with pytest.raises(UnsupportedCapabilityError, match="offset:log_exposure"):
        SpatialTemporalSpec(exposure_col="exposure").validate_capabilities(
            EstimatorCapabilities(supported=frozenset())
        )
    with pytest.raises(UnsupportedCapabilityError, match="offset:identity_exposure"):
        SpatialTemporalSpec(
            exposure_col="exposure", exposure_transform="identity"
        ).validate_capabilities(
            EstimatorCapabilities(supported=[LOG_EXPOSURE])
        )
    SpatialTemporalSpec(
        exposure_col="exposure", exposure_transform="identity"
    ).validate_capabilities(PR_A_CAPABILITIES)
    SpatialTemporalSpec(offset_col="offset").validate_capabilities(
        {"name": "gaussian_like", "supported": [IDENTITY_OFFSET]}
    )

    dependence_spec = SpatialTemporalSpec(
        spatial=SpatialSpec(adjacency_ref="directed_upstream_edges"),
        dependence=StochasticDependenceSpec(temporal="ar1", spatial="car"),
    )
    metadata = dependence_spec.stochastic_dependence_metadata
    assert metadata["temporal"] == "ar1"
    assert metadata["spatial"] == "car"
    assert metadata["deterministic_features"] is False
    assert metadata["likelihood_implemented"] is False
    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        dependence_spec.validate_capabilities()
    assert "dependence:ar1" in str(exc_info.value)
    assert "dependence:car" in str(exc_info.value)
    with pytest.raises(
        SpecificationError, match="CAR stochastic dependence requires a directed"
    ):
        SpatialTemporalSpec(dependence=StochasticDependenceSpec(spatial="car"))
    dependence_spec.validate_capabilities(
        EstimatorCapabilities(
            name="future_stochastic_adapter",
            supported=dependence_spec.required_capabilities(),
        )
    )


# ---------------------------------------------------------------------------
# ST-A10: CMF-independent imports work
# ---------------------------------------------------------------------------


def test_st_a10_cmf_independent_imports_and_no_circular_imports():
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import sys

class BlockCMF:
    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split(".")
        if "cmf_package" in parts or "cmf_hierarchy" in parts:
            raise ImportError("blocked CMF import: " + fullname)
        return None

sys.meta_path.insert(0, BlockCMF())
import metacountregressor
from metacountregressor.spatial_temporal import (
    EventSpec,
    SpatialSpec,
    SpatialTemporalSpec,
    TemporalSpec,
)
spec = SpatialTemporalSpec(
    spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("lanes",)),
    temporal=TemporalSpec(trend="linear"),
    event=EventSpec(relative_time="linear"),
    interactions=("lanes:trend",),
)
spec.validate(columns=["segment_id", "lanes", "timestamp", "event_id",
                        "event_start", "event_end"])
assert not any(
    name in sys.modules
    for name in ("metacountregressor.cmf_package", "metacountregressor.cmf_hierarchy")
)
print("ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# ST-A11: existing package regression tests pass
# ---------------------------------------------------------------------------


def test_st_a11_existing_package_entry_points_still_import():
    import metacountregressor
    from metacountregressor.temporal_design import (
        TemporalSpec as LegacyTemporalSpec,
    )
    from metacountregressor.temporal_families import (
        TemporalSpec as FamilyTemporalSpec,
    )

    assert metacountregressor.TemporalSpec is LegacyTemporalSpec
    assert FamilyTemporalSpec is LegacyTemporalSpec
    assert metacountregressor.__version__
    legacy = metacountregressor.TemporalSpec()
    assert json.loads(legacy.canonical_json())["schema"] == "temporal_spec_v1"
    assert legacy.to_dict() == {
        "general": "fourier",
        "order": 1,
        "calendar": "weekday",
        "event": "phases",
        "interaction": "none",
        "heterogeneity": "none",
    }


# ---------------------------------------------------------------------------
# ST-A12: new specification behaviour is independently tested
# ---------------------------------------------------------------------------


def test_st_a12_new_specification_behaviour_is_independently_usable():
    spec = _suncorp_spec()
    assert isinstance(spec.spatial, SpatialSpec)
    assert isinstance(spec.temporal, TemporalSpec)
    assert isinstance(spec.event, EventSpec)
    assert isinstance(spec.interactions, tuple)
    assert spec.reference_levels == {
        "road_class": "A",
        "weekday": 0,
    }
    spec.validate(_suncorp_frame())
    spec.validate_capabilities(PR_A_CAPABILITIES)

    panel = _panel_spec()
    assert panel.temporal.frequency == "yearly"
    assert panel.temporal.is_calendar_frequency is True
    assert panel.temporal.frequency_seconds is None
    assert panel.temporal.weekday_weekend is True
    assert panel.event is None
    assert panel.offset_col == "base_rate_offset"
    assert panel.required_capabilities() == frozenset(
        {SPATIAL_FIXED_EFFECTS, TEMPORAL_TREND, TEMPORAL_CYCLIC, IDENTITY_OFFSET}
    )
    panel.validate(_panel_frame())
    panel.validate_capabilities(PR_A_CAPABILITIES)
