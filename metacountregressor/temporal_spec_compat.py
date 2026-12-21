"""Explicit mapping from legacy temporal search decisions to canonical specs.

The canonical spatial-temporal layer lives in
:mod:`metacountregressor.spatial_temporal` and does not import this module or
any legacy estimator module.  This compatibility module is the only bridge from
legacy :class:`metacountregressor.temporal_design.TemporalSpec` objects to the
canonical :class:`metacountregressor.spatial_temporal.SpatialTemporalSpec`.

Supported legacy decisions are mapped to canonical components.  Legacy
behaviours without a canonical representation raise
:class:`UnsupportedLegacySpecError` with the exact field, value and reason.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Any, Mapping, Optional

from .spatial_temporal.specification import (
    EventSpec,
    HarmonicTerm,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    TemporalSpec,
    default_event_windows,
)

try:
    from .temporal_design import TemporalSpec as LegacyTemporalSpec
except ImportError:  # flat module imports
    from temporal_design import TemporalSpec as LegacyTemporalSpec

__all__ = [
    "LEGACY_SPEC_MAPPING",
    "UnsupportedLegacySpecError",
    "legacy_to_canonical_spec",
]


class UnsupportedLegacySpecError(ValueError):
    """Raised when a legacy TemporalSpec field has no canonical mapping."""


LEGACY_SPEC_MAPPING = MappingProxyType(
    {
        "general": MappingProxyType(
            {
                "none": "No general temporal terms.",
                "hour_dummies": (
                    "Mapped to canonical TemporalSpec.cyclic=('hour_of_day',)."
                ),
                "fourier": (
                    "Mapped to HarmonicTerm(period=24.0, order=legacy.order) "
                    "using hours; legacy 24-hour clock harmonics."
                ),
            }
        ),
        "calendar": MappingProxyType(
            {
                "none": "No weekday term.",
                "weekday": (
                    "Mapped to canonical TemporalSpec.cyclic containing 'weekday'."
                ),
            }
        ),
        "event": MappingProxyType(
            {
                "none": "No EventSpec.",
                "phases": (
                    "Mapped to EventSpec with pre=[-inf,0), during=[0,2), "
                    "post=[2,inf) relative-time windows."
                ),
                "relative_linear": (
                    "Unsupported: relative-linear event terms belong to issue #63."
                ),
                "piecewise": (
                    "Unsupported: piecewise event terms belong to issue #63."
                ),
            }
        ),
        "interaction": MappingProxyType(
            {
                "none": "No interactions.",
                "distance_phase": (
                    "Mapped to canonical interactions stadium_distance x pre and "
                    "stadium_distance x post; stadium_distance is added to "
                    "SpatialSpec.fixed_effects."
                ),
                "lanes_clock": (
                    "Mapped to canonical interaction lanes x harmonic; lanes is "
                    "added to SpatialSpec.fixed_effects."
                ),
                "road_class_phase": (
                    "Mapped to canonical interactions road_class x pre and "
                    "road_class x post; road_class is added to "
                    "SpatialSpec.fixed_effects."
                ),
                "speed_limit_postgame": (
                    "Mapped to canonical interaction speed_limit x post; "
                    "speed_limit is added to SpatialSpec.fixed_effects."
                ),
            }
        ),
        "heterogeneity": MappingProxyType(
            {
                "none": "No extra dependence or estimator heterogeneity metadata.",
                "grouped": (
                    "Unsupported: estimator/search heterogeneity is not a "
                    "deterministic canonical specification."
                ),
                "segment_effects": (
                    "Unsupported: estimator/search heterogeneity is not a "
                    "deterministic canonical specification."
                ),
                "random_coefficients": (
                    "Unsupported: random-coefficient estimation belongs to "
                    "estimator integration, not the canonical specification."
                ),
            }
        ),
    }
)


_LEGACY_INTERACTIONS = MappingProxyType(
    {
        "distance_phase": (
            "stadium_distance",
            ("pre", "post"),
        ),
        "lanes_clock": (
            "lanes",
            ("harmonic",),
        ),
        "road_class_phase": (
            "road_class",
            ("pre", "post"),
        ),
        "speed_limit_postgame": (
            "speed_limit",
            ("post",),
        ),
    }
)


def _unsupported(
    field_name: str, value: Any, detail: str
) -> UnsupportedLegacySpecError:
    reason = LEGACY_SPEC_MAPPING.get(field_name, {}).get(
        value, "No canonical mapping is defined."
    )
    return UnsupportedLegacySpecError(
        f"legacy TemporalSpec {field_name}={value!r} cannot be mapped to the "
        f"canonical spatial-temporal specification: {detail} {reason}"
    )


def legacy_to_canonical_spec(
    legacy_spec: LegacyTemporalSpec,
    *,
    spatial: Optional[SpatialSpec] = None,
    time_col: str = "timestamp",
    frequency: Any = "hourly",
    time_unit: str = "hours",
    time_zone: str = "UTC",
    reference_origin: Any = "1970-01-01T00:00:00+00:00",
    event_id_col: str = "event_id",
    event_start_col: str = "event_start",
    event_end_col: str = "event_end",
    reference_levels: Optional[Mapping[str, Any]] = None,
    exposure_col: Optional[str] = None,
    offset_col: Optional[str] = None,
) -> SpatialTemporalSpec:
    """Map one legacy ``TemporalSpec`` to a canonical specification.

    The mapping is structural and column-configurable.  Legacy
    ``relative_linear``/``piecewise`` events and all non-``none`` heterogeneity
    values are rejected explicitly instead of being silently approximated.
    """

    if not isinstance(legacy_spec, LegacyTemporalSpec):
        raise TypeError(
            "legacy_spec must be a temporal_design.TemporalSpec; got "
            f"{type(legacy_spec).__name__}"
        )
    if spatial is not None and not isinstance(spatial, SpatialSpec):
        raise TypeError("spatial must be a SpatialSpec or None")

    if legacy_spec.event in ("relative_linear", "piecewise"):
        raise _unsupported(
            "event",
            legacy_spec.event,
            "Canonical EventSpec currently defines window indicators only.",
        )
    if legacy_spec.heterogeneity != "none":
        raise _unsupported(
            "heterogeneity",
            legacy_spec.heterogeneity,
            "Heterogeneity describes estimator/search structure, not deterministic "
            "features.",
        )

    cyclic: list[str] = []
    harmonics: list[HarmonicTerm] = []
    if legacy_spec.general == "hour_dummies":
        cyclic.append("hour_of_day")
    elif legacy_spec.general == "fourier":
        harmonics.append(HarmonicTerm(period=24.0, order=legacy_spec.order))
    elif legacy_spec.general != "none":
        raise _unsupported(
            "general", legacy_spec.general, "Unknown legacy general family."
        )

    if legacy_spec.calendar == "weekday":
        cyclic.append("weekday")
    elif legacy_spec.calendar != "none":
        raise _unsupported(
            "calendar", legacy_spec.calendar, "Unknown legacy calendar family."
        )

    canonical_event: Optional[EventSpec]
    if legacy_spec.event == "none":
        canonical_event = None
    elif legacy_spec.event == "phases":
        canonical_event = EventSpec(
            event_id_col=event_id_col,
            start_col=event_start_col,
            end_col=event_end_col,
            windows=default_event_windows(),
            overlap_policy="error",
            window_unit=time_unit,
        )
    else:
        raise _unsupported(
            "event", legacy_spec.event, "Unknown legacy event family."
        )

    interaction_terms: list[InteractionTerm] = []
    required_spatial_terms: list[str] = []
    if legacy_spec.interaction != "none":
        mapped = _LEGACY_INTERACTIONS.get(legacy_spec.interaction)
        if mapped is None:
            raise _unsupported(
                "interaction",
                legacy_spec.interaction,
                "Unknown legacy interaction family.",
            )
        spatial_term, temporal_terms = mapped
        required_spatial_terms.append(spatial_term)
        for temporal_term in temporal_terms:
            interaction_terms.append(
                InteractionTerm(spatial_term, temporal_term)
            )

    if spatial is None:
        canonical_spatial = SpatialSpec(
            fixed_effects=tuple(dict.fromkeys(required_spatial_terms))
        )
    else:
        existing_terms = (
            set(spatial.fixed_effects)
            | set(spatial.coordinates)
            | {spatial.unit_col}
        )
        missing = [
            term
            for term in required_spatial_terms
            if term not in existing_terms
        ]
        if missing:
            canonical_spatial = replace(
                spatial,
                fixed_effects=spatial.fixed_effects
                + tuple(dict.fromkeys(missing)),
            )
        else:
            canonical_spatial = spatial

    canonical_temporal = TemporalSpec(
        time_col=time_col,
        frequency=frequency,
        time_unit=time_unit,
        time_zone=time_zone,
        reference_origin=reference_origin,
        trend="none",
        cyclic=tuple(dict.fromkeys(cyclic)),
        harmonics=tuple(harmonics),
        reference_levels=reference_levels or {},
    )

    return SpatialTemporalSpec(
        spatial=canonical_spatial,
        temporal=canonical_temporal,
        event=canonical_event,
        interactions=tuple(interaction_terms),
        exposure_col=exposure_col,
        offset_col=offset_col,
    )
