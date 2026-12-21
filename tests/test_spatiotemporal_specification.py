"""Tests for the ST-A01/A04 spatial-temporal specification API.

The fixtures are synthetic.  They check immutability, defaults, serialization,
feature configuration for a Suncorp-style event panel and an ordinary
non-event panel, precise validation errors, capability negotiation, and import
independence from CMF modules.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest

import metacountregressor
from metacountregressor.spatial_temporal import (
    CAPABILITY_CONTRACT,
    CAPABILITY_DESCRIPTIONS,
    DEPENDENCE_AR1,
    DEPENDENCE_CAR,
    EVENT_WINDOWS,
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
        ),
        interactions=(
            InteractionTerm("road_class", "post"),
            InteractionTerm("segment_id", "hour_of_day"),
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
# ST-A01: immutable configuration, defaults, serialization and fingerprints
# ---------------------------------------------------------------------------


def test_specification_objects_are_frozen_and_collections_are_immutable():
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


def test_defaults_are_valid_and_family_neutral():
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
    assert temporal.trend == "none"
    assert temporal.cyclic == ()
    assert temporal.harmonics == ()
    assert [window.name for window in event.windows] == [
        "pre",
        "during",
        "post",
    ]
    assert event.overlap_policy == "error"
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

    # Family, link, dispersion, optimizer and search-penalty settings stay
    # outside the shared specification contract.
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


def test_suncorp_style_and_non_event_panel_specs_validate_without_likelihood():
    suncorp = _suncorp_spec()
    suncorp.validate(_suncorp_frame())
    assert suncorp.reference_levels == {
        "road_class": "A",
        "weekday": 0,
    }
    assert suncorp.required_capabilities() == frozenset(
        {
            SPATIAL_FIXED_EFFECTS,
            TEMPORAL_TREND,
            TEMPORAL_CYCLIC,
            TEMPORAL_HARMONICS,
            EVENT_WINDOWS,
            INTERACTIONS,
            LOG_EXPOSURE,
        }
    )
    suncorp.validate_capabilities(PR_A_CAPABILITIES)
    suncorp.validate_capabilities(
        EstimatorCapabilities(
            name="test_adapter", supported=suncorp.required_capabilities()
        )
    )

    panel = _panel_spec()
    panel.validate(_panel_frame())
    assert panel.temporal.is_calendar_frequency is True
    assert panel.temporal.frequency_seconds is None
    assert panel.event is None
    assert panel.exposure_col is None
    assert panel.offset_col == "base_rate_offset"
    assert panel.required_capabilities() == frozenset(
        {SPATIAL_FIXED_EFFECTS, TEMPORAL_TREND, IDENTITY_OFFSET}
    )
    panel.validate_capabilities(PR_A_CAPABILITIES)


def test_serialization_round_trip_and_stable_fingerprint():
    import copy

    spec = _suncorp_spec()
    assert copy.deepcopy(spec) == spec
    assert copy.deepcopy(TemporalSpec()) == TemporalSpec()
    payload = spec.to_dict()
    assert json.loads(spec.canonical_json())["schema"] == "spatial_temporal_spec_v1"
    restored = SpatialTemporalSpec.from_dict(payload)
    assert restored == spec
    assert hash(restored) == hash(spec)
    assert restored.fingerprint() == spec.fingerprint()
    assert len(spec.fingerprint()) == 64
    restored.validate(_suncorp_frame())
    assert TemporalSpec.from_dict(TemporalSpec().to_dict()) == TemporalSpec()
    assert HarmonicTerm.from_dict(HarmonicTerm(24).to_dict()) == HarmonicTerm(24)

    with pytest.raises(SpecificationError, match="Unknown SpatialTemporalSpec fields"):
        SpatialTemporalSpec.from_dict({"unknown": 1})
    with pytest.raises(SpecificationError, match="payload must be a mapping"):
        SpatialSpec.from_dict([])  # type: ignore[arg-type]


def test_capability_contract_documents_every_token():
    expected = {
        SPATIAL_FIXED_EFFECTS,
        TEMPORAL_TREND,
        TEMPORAL_CYCLIC,
        TEMPORAL_HARMONICS,
        EVENT_WINDOWS,
        INTERACTIONS,
        LOG_EXPOSURE,
        "offset:identity_exposure",
        IDENTITY_OFFSET,
        DEPENDENCE_AR1,
        DEPENDENCE_CAR,
    }
    assert set(CAPABILITY_DESCRIPTIONS) == expected
    assert set(CAPABILITY_CONTRACT["tokens"]) == expected
    assert CAPABILITY_CONTRACT["version"] == "spatial_temporal_capability_v1"
    assert PR_A_CAPABILITIES.supports(DEPENDENCE_AR1) is False
    assert PR_A_CAPABILITIES.supports(DEPENDENCE_CAR) is False


def test_stochastic_dependence_is_metadata_and_unsupported_capability():
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(adjacency_ref="directed_upstream_edges"),
        dependence=StochasticDependenceSpec(temporal="ar1", spatial="car"),
    )
    metadata = spec.stochastic_dependence_metadata
    assert metadata["temporal"] == "ar1"
    assert metadata["spatial"] == "car"
    assert metadata["deterministic_features"] is False
    assert metadata["likelihood_implemented"] is False
    assert DEPENDENCE_AR1 in spec.required_capabilities()
    assert DEPENDENCE_CAR in spec.required_capabilities()

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        spec.validate_capabilities()
    message = str(exc_info.value)
    assert "dependence:ar1" in message
    assert "dependence:car" in message
    report = spec.capability_report(PR_A_CAPABILITIES)
    assert report["ok"] is False
    assert report["missing"] == ["dependence:ar1", "dependence:car"]

    # Explicit adapter declaration can pass only when it advertises the tokens.
    custom = EstimatorCapabilities(
        name="future_stochastic_adapter",
        supported=spec.required_capabilities(),
    )
    report = spec.capability_report(custom)
    assert report["ok"] is True
    spec.validate_capabilities(custom)

    with pytest.raises(
        SpecificationError, match="CAR stochastic dependence requires a directed"
    ):
        SpatialTemporalSpec(dependence=StochasticDependenceSpec(spatial="car"))


def test_exposure_and_offset_capabilities_are_distinct():
    log_spec = SpatialTemporalSpec(exposure_col="exposure")
    assert log_spec.required_capabilities() == frozenset({LOG_EXPOSURE})
    with pytest.raises(UnsupportedCapabilityError, match="offset:log_exposure"):
        log_spec.validate_capabilities(EstimatorCapabilities(supported=frozenset()))
    with pytest.raises(UnsupportedCapabilityError, match="offset:log_exposure"):
        log_spec.validate_capabilities({IDENTITY_OFFSET: True})

    identity_offset = SpatialTemporalSpec(offset_col="offset")
    assert identity_offset.required_capabilities() == frozenset({IDENTITY_OFFSET})
    identity_offset.validate_capabilities(
        {"name": "gaussian_like", "supported": [IDENTITY_OFFSET]}
    )

    identity_exposure = SpatialTemporalSpec(
        exposure_col="exposure", exposure_transform="identity"
    )
    assert identity_exposure.required_capabilities() == frozenset(
        {"offset:identity_exposure"}
    )
    with pytest.raises(UnsupportedCapabilityError, match="offset:identity_exposure"):
        identity_exposure.validate_capabilities(
            EstimatorCapabilities(supported=[LOG_EXPOSURE])
        )
    identity_exposure.validate_capabilities(PR_A_CAPABILITIES)


# ---------------------------------------------------------------------------
# ST-A04: invalid specifications fail with precise errors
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
            lambda: TemporalSpec(cyclic=("none", "weekday")),
            "cyclic='none' cannot be combined",
        ),
        (
            lambda: TemporalSpec(harmonics=(HarmonicTerm(24), HarmonicTerm(24, 2))),
            "duplicate harmonic period",
        ),
        (
            lambda: TemporalSpec(cyclic=("weekday",), reference_levels={"weekday": 7}),
            "reference level for cyclic term 'weekday' must be in 0..6",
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
def test_invalid_values_fail_with_precise_errors(factory, match):
    with pytest.raises(SpecificationError, match=match):
        factory()


def test_incompatible_time_units_and_event_combination_fail():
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


def test_invalid_offsets_and_unsupported_combinations_fail():
    with pytest.raises(
        SpecificationError, match="cannot define both exposure_col and offset_col"
    ):
        SpatialTemporalSpec(exposure_col="exposure", offset_col="offset")
    with pytest.raises(SpecificationError, match="exposure_transform must be"):
        SpatialTemporalSpec(exposure_col="exposure", exposure_transform="sqrt")
    with pytest.raises(SpecificationError, match="exposure_transform requires exposure_col"):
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

    with pytest.raises(SpecificationError, match="requires an EventSpec"):
        SpatialTemporalSpec(interactions=("unit_id:post",))
    with pytest.raises(SpecificationError, match="cyclic term 'weekday' is not enabled"):
        SpatialTemporalSpec(interactions=("unit_id:weekday",))
    with pytest.raises(SpecificationError, match="temporal trend is not enabled"):
        SpatialTemporalSpec(interactions=("unit_id:trend",))
    with pytest.raises(SpecificationError, match="temporal harmonics are not enabled"):
        SpatialTemporalSpec(interactions=("unit_id:harmonic",))
    with pytest.raises(SpecificationError, match="not defined by the specification"):
        SpatialTemporalSpec(interactions=("unit_id:unknown",))
    with pytest.raises(SpecificationError, match="duplicate interaction term"):
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("a", "b")),
            interactions=("a:b", "b:a"),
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


def test_validate_reports_missing_columns_and_data_errors():
    spec = _suncorp_spec()
    missing_frame = _suncorp_frame().drop(
        columns=["kickoff", "exposure", "final_whistle"]
    )
    with pytest.raises(SpecificationError) as exc_info:
        spec.validate(missing_frame)
    message = str(exc_info.value)
    assert "missing required column" in message
    assert "'kickoff'" in message
    assert "'final_whistle'" in message
    assert "'exposure'" in message
    with pytest.raises(SpecificationError, match="missing required column.*'exposure'"):
        spec.validate_columns(
            ["segment_id", "x", "y", "lanes", "speed_limit", "road_class",
             "timestamp", "fixture_id", "kickoff", "final_whistle"]
        )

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
    with pytest.raises(SpecificationError, match="offset column.*must be finite"):
        panel.validate(panel_frame)
    panel_frame = _panel_frame()
    panel_frame.loc[2, "base_rate_offset"] = None
    with pytest.raises(SpecificationError, match="offset column.*missing value"):
        panel.validate(panel_frame)

    # Reference levels must exist in the data and must not be degenerate.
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
# Import independence and legacy temporal compatibility
# ---------------------------------------------------------------------------


def test_specification_import_and_creation_do_not_require_cmf():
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
        cyclic=("weekday",),
        harmonics=(HarmonicTerm(24.0),),
    ),
    event=EventSpec(),
    interactions=("road_class:pre",),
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


def test_legacy_temporal_spec_public_api_is_unchanged_and_distinct():
    from metacountregressor.temporal_families import (
        TemporalSpec as LegacyTemporalSpec,
    )
    from metacountregressor.temporal_design import (
        TemporalSpec as DesignTemporalSpec,
    )

    # Existing entry points still share the legacy class and schema.
    assert metacountregressor.TemporalSpec is LegacyTemporalSpec
    assert LegacyTemporalSpec is DesignTemporalSpec
    assert DesignTemporalSpec is not TemporalSpec

    legacy = LegacyTemporalSpec("none", calendar="none", event="none")
    assert legacy.canonical_hash()
    assert json.loads(legacy.canonical_json())["schema"] == "temporal_spec_v1"
    assert legacy.general == "none"
    assert legacy.interaction == "none"
    assert legacy.heterogeneity == "none"
    legacy_payload = {
        "general": "none",
        "order": 1,
        "calendar": "none",
        "event": "none",
        "interaction": "none",
        "heterogeneity": "none",
    }
    assert legacy.to_dict() == legacy_payload
    assert LegacyTemporalSpec.from_dict(legacy_payload) == legacy

    # The canonical class describes general temporal configuration only.
    canonical = TemporalSpec(
        time_col="stamp",
        frequency="15min",
        time_unit="minutes",
        time_zone="Australia/Brisbane",
        reference_origin="2024-01-01T00:00:00+10:00",
        trend="quadratic",
        cyclic=("weekday",),
        harmonics=(HarmonicTerm(24.0, 2),),
        reference_levels={"weekday": 0},
    )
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
    assert canonical.time_col == "stamp"
    assert canonical.trend == "quadratic"
    assert canonical.frequency_seconds == 900.0
    assert canonical.is_calendar_frequency is False
    assert TemporalSpec.from_dict(canonical.to_dict()) == canonical
    assert json.loads(canonical.canonical_json())["schema"] == (
        "temporal_configuration_spec_v1"
    )
    with pytest.raises(SpecificationError, match="Unknown TemporalSpec fields"):
        TemporalSpec.from_dict(legacy_payload)

    # Top-level canonical names are available and share the same classes.
    assert metacountregressor.SpatialTemporalSpec is SpatialTemporalSpec
    assert metacountregressor.SpatialSpec is SpatialSpec
    assert metacountregressor.EventSpec is EventSpec
    assert metacountregressor.legacy_to_canonical_spec is (
        __import__(
            "metacountregressor.temporal_spec_compat",
            fromlist=["legacy_to_canonical_spec"],
        ).legacy_to_canonical_spec
    )


def test_explicit_legacy_mapping_table_documents_every_legacy_family():
    from metacountregressor.temporal_spec_compat import LEGACY_SPEC_MAPPING

    assert set(LEGACY_SPEC_MAPPING) == {
        "general",
        "calendar",
        "event",
        "interaction",
        "heterogeneity",
    }
    assert set(LEGACY_SPEC_MAPPING["general"]) == {
        "none",
        "hour_dummies",
        "fourier",
    }
    assert set(LEGACY_SPEC_MAPPING["event"]) == {
        "none",
        "phases",
        "relative_linear",
        "piecewise",
    }
    assert set(LEGACY_SPEC_MAPPING["heterogeneity"]) == {
        "none",
        "grouped",
        "segment_effects",
        "random_coefficients",
    }
    assert "Unsupported" in LEGACY_SPEC_MAPPING["event"]["piecewise"]
    assert "Unsupported" in LEGACY_SPEC_MAPPING["heterogeneity"]["grouped"]


def _mapped_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": ["S1", "S1", "S1"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 17:00:00+10:00",
                    "2024-01-01 19:00:00+10:00",
                    "2024-01-01 21:00:00+10:00",
                ]
            ),
            "event_id": ["F1", "F1", "F1"],
            "event_start": pd.to_datetime(
                ["2024-01-01 18:00:00+10:00"] * 3
            ),
            "event_end": pd.to_datetime(
                ["2024-01-01 20:00:00+10:00"] * 3
            ),
            "stadium_distance": [100.0, 120.0, 80.0],
            "lanes": [2.0, 4.0, 2.0],
            "road_class": ["A", "B", "A"],
            "speed_limit": [60.0, 50.0, 60.0],
            "exposure": [1.0, 2.0, 1.5],
        }
    )


@pytest.mark.parametrize(
    ("legacy_kwargs", "expected_cyclic", "expected_harmonics", "event_expected"),
    [
        (
            {},
            ("weekday",),
            (HarmonicTerm(24.0, 1),),
            True,
        ),
        (
            {
                "general": "hour_dummies",
                "calendar": "none",
                "event": "none",
            },
            ("hour_of_day",),
            (),
            False,
        ),
        (
            {
                "general": "fourier",
                "order": 2,
                "calendar": "none",
                "event": "none",
            },
            (),
            (HarmonicTerm(24.0, 2),),
            False,
        ),
        (
            {
                "general": "none",
                "calendar": "weekday",
                "event": "none",
            },
            ("weekday",),
            (),
            False,
        ),
    ],
)
def test_supported_general_and_calendar_legacy_modes_map_to_canonical(
    legacy_kwargs, expected_cyclic, expected_harmonics, event_expected
):
    from metacountregressor.temporal_design import TemporalSpec as LegacyTemporalSpec
    from metacountregressor.temporal_spec_compat import legacy_to_canonical_spec

    legacy = LegacyTemporalSpec(**legacy_kwargs)
    spec = legacy_to_canonical_spec(
        legacy,
        time_zone="Australia/Brisbane",
        reference_origin="2024-01-01T00:00:00+10:00",
        exposure_col="exposure",
    )
    assert isinstance(spec, SpatialTemporalSpec)
    assert isinstance(spec.temporal, TemporalSpec)
    assert spec.temporal.cyclic == expected_cyclic
    assert spec.temporal.harmonics == expected_harmonics
    assert (spec.event is not None) is event_expected
    if event_expected:
        assert [window.name for window in spec.event.windows] == [
            "pre",
            "during",
            "post",
        ]
        assert spec.event.window_unit == "hours"
    assert spec.spatial.fixed_effects == ()
    assert spec.interactions == ()
    assert spec.exposure_col == "exposure"
    spec.validate(_mapped_frame())
    assert spec.validate_capabilities(PR_A_CAPABILITIES) is None


@pytest.mark.parametrize(
    ("interaction", "expected_spatial", "expected_interactions", "legacy_kwargs"),
    [
        (
            "distance_phase",
            ("stadium_distance",),
            (
                InteractionTerm("stadium_distance", "pre"),
                InteractionTerm("stadium_distance", "post"),
            ),
            {"general": "none", "calendar": "none"},
        ),
        (
            "lanes_clock",
            ("lanes",),
            (InteractionTerm("lanes", "harmonic"),),
            {"general": "fourier", "order": 2, "calendar": "none", "event": "none"},
        ),
        (
            "road_class_phase",
            ("road_class",),
            (
                InteractionTerm("road_class", "pre"),
                InteractionTerm("road_class", "post"),
            ),
            {"general": "none", "calendar": "none"},
        ),
        (
            "speed_limit_postgame",
            ("speed_limit",),
            (InteractionTerm("speed_limit", "post"),),
            {"general": "none", "calendar": "none"},
        ),
    ],
)
def test_legacy_interactions_map_to_canonical_spatial_temporal_terms(
    interaction, expected_spatial, expected_interactions, legacy_kwargs
):
    from metacountregressor.temporal_design import TemporalSpec as LegacyTemporalSpec
    from metacountregressor.temporal_spec_compat import legacy_to_canonical_spec

    legacy = LegacyTemporalSpec(interaction=interaction, **legacy_kwargs)
    spec = legacy_to_canonical_spec(legacy, exposure_col="exposure")
    assert spec.spatial.fixed_effects == expected_spatial
    assert spec.interactions == expected_interactions
    assert INTERACTIONS in spec.required_capabilities()
    spec.validate(_mapped_frame())


def test_legacy_mapping_preserves_existing_spatial_spec_and_adds_missing_terms():
    from metacountregressor.temporal_design import TemporalSpec as LegacyTemporalSpec
    from metacountregressor.temporal_spec_compat import legacy_to_canonical_spec

    spatial = SpatialSpec(
        unit_col="segment_id",
        fixed_effects=("lanes",),
        categorical_terms=(),
    )
    legacy = LegacyTemporalSpec(
        general="none",
        calendar="none",
        interaction="speed_limit_postgame",
        heterogeneity="none",
    )
    spec = legacy_to_canonical_spec(legacy, spatial=spatial)
    assert spec.spatial.unit_col == "segment_id"
    assert spec.spatial.fixed_effects == ("lanes", "speed_limit")
    assert spec.interactions == (InteractionTerm("speed_limit", "post"),)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("event", "relative_linear"),
        ("event", "piecewise"),
        ("heterogeneity", "grouped"),
        ("heterogeneity", "segment_effects"),
        ("heterogeneity", "random_coefficients"),
    ],
)
def test_unsupported_legacy_modes_raise_explicit_errors(field_name, value):
    from metacountregressor.temporal_design import TemporalSpec as LegacyTemporalSpec
    from metacountregressor.temporal_spec_compat import (
        UnsupportedLegacySpecError,
        legacy_to_canonical_spec,
    )

    legacy = LegacyTemporalSpec(**{field_name: value})
    with pytest.raises(UnsupportedLegacySpecError) as exc_info:
        legacy_to_canonical_spec(legacy)
    message = str(exc_info.value)
    assert field_name in message
    assert repr(value) in message
    assert "cannot be mapped" in message


def test_mapping_rejects_non_legacy_input_and_invalid_spatial_input():
    from metacountregressor.temporal_design import TemporalSpec as LegacyTemporalSpec
    from metacountregressor.temporal_spec_compat import legacy_to_canonical_spec

    with pytest.raises(TypeError, match="legacy_spec must be"):
        legacy_to_canonical_spec(TemporalSpec())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="spatial must be"):
        legacy_to_canonical_spec(
            LegacyTemporalSpec(), spatial="segment_id"  # type: ignore[arg-type]
        )


def test_different_canonical_specs_have_distinct_fingerprints():
    specs = [
        SpatialTemporalSpec(),
        SpatialTemporalSpec(temporal=TemporalSpec(trend="linear")),
        SpatialTemporalSpec(temporal=TemporalSpec(cyclic=("weekday",))),
        SpatialTemporalSpec(
            temporal=TemporalSpec(harmonics=(HarmonicTerm(24.0),))
        ),
        SpatialTemporalSpec(spatial=SpatialSpec(fixed_effects=("lanes",))),
        SpatialTemporalSpec(event=EventSpec()),
        SpatialTemporalSpec(
            spatial=SpatialSpec(fixed_effects=("lanes",)),
            event=EventSpec(),
            interactions=(InteractionTerm("lanes", "pre"),),
        ),
    ]
    assert len({spec.fingerprint() for spec in specs}) == len(specs)
    assert len({spec.canonical_json() for spec in specs}) == len(specs)
