"""Canonical candidate generation for shared and segment-varying temporal models.

Candidates are immutable :class:`SpatialTemporalCandidate` wrappers around
canonical :class:`SpatialTemporalSpec` objects.  Generation is driven by the
semantic terms enabled in the specification (never by class names or estimator
family): each enabled temporal basis family produces a shared candidate and a
segment-varying candidate whose interactions target the unit identifiers.
Static, full-shared and full-segment-varying candidates complete the nested
comparison.  Unsupported term requests are reported explicitly instead of
being silently dropped.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .compiler import (
    _event_reference_window,
    _time_context,
)
from .specification import (
    EventSpec,
    HarmonicTerm,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalSpec,
)

__all__ = [
    "TEMPORAL_BASIS_FAMILIES",
    "SpatialTemporalCandidate",
    "generate_candidates",
    "generate_candidates_with_report",
    "generate_candidate_specs",
    "segment_temporal_neighbours",
]

TEMPORAL_BASIS_FAMILIES = (
    "categorical_tod",
    "day_of_week",
    "weekend",
    "fourier",
    "trend",
    "piecewise",
    "polynomial",
    "spline",
    "event",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@dataclass(frozen=True)
class SpatialTemporalCandidate:
    """One canonical candidate participating in segment-temporal discovery."""

    spec: SpatialTemporalSpec
    label: str
    form: str
    temporal_family: str
    segment_varying: bool = False
    metadata: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.spec, SpatialTemporalSpec):
            raise TypeError("candidate spec must be a SpatialTemporalSpec")
        if self.form not in {"static", "shared", "segment_varying"}:
            raise ValueError(
                "candidate form must be 'static', 'shared' or 'segment_varying'"
            )
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("candidate label must be a non-empty string")
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )

    @property
    def spec_fingerprint(self) -> str:
        return self.spec.fingerprint()

    # Convenience spec-like delegation for callers that iterate candidates.
    @property
    def spatial(self) -> SpatialSpec:
        return self.spec.spatial

    @property
    def temporal(self) -> TemporalSpec:
        return self.spec.temporal

    @property
    def event(self) -> Optional[EventSpec]:
        return self.spec.event

    @property
    def interactions(self) -> tuple[InteractionTerm, ...]:
        return self.spec.interactions

    @property
    def exposure_col(self) -> Optional[str]:
        return self.spec.exposure_col

    @property
    def offset_col(self) -> Optional[str]:
        return self.spec.offset_col

    def canonical_payload(self) -> dict[str, Any]:
        return self.spec.canonical_payload()

    def canonical_json(self) -> str:
        return self.spec.canonical_json()

    def canonical_hash(self) -> str:
        return self.spec.canonical_hash()

    def fingerprint(self) -> str:
        return self.spec.fingerprint()

    @property
    def selected_form(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "form": self.form,
            "segment_varying": bool(self.segment_varying),
            "shared": not bool(self.segment_varying),
            "temporal_family": self.temporal_family,
            "basis_family": self.temporal_family,
            "spec_fingerprint": self.spec.fingerprint(),
            "interactions": [term.name for term in self.spec.interactions],
            "metadata": _json_safe(dict(self.metadata)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "form": self.form,
            "temporal_family": self.temporal_family,
            "segment_varying": bool(self.segment_varying),
            "spec": self.spec.canonical_payload(),
            "spec_fingerprint": self.spec.fingerprint(),
            "metadata": _json_safe(dict(self.metadata)),
        }


# ---------------------------------------------------------------------------
# Specification subsetting helpers
# ---------------------------------------------------------------------------


def _empty_temporal(base: TemporalSpec, **overrides: Any) -> TemporalSpec:
    cyclic = tuple(overrides.pop("cyclic", ()))
    trend = overrides.pop("trend", "none")
    harmonics = tuple(overrides.pop("harmonics", ()))
    polynomial_degree = int(overrides.pop("polynomial_degree", 0))
    piecewise_knots = tuple(overrides.pop("piecewise_knots", ()))
    spline_knots = tuple(overrides.pop("spline_knots", ()))
    spline_degree = int(overrides.pop("spline_degree", 3))
    if not spline_knots:
        spline_degree = 3
    if not isinstance(cyclic, tuple):
        cyclic = tuple(cyclic)
    references = {
        key: value
        for key, value in base.reference_levels.items()
        if key in cyclic
    }
    return TemporalSpec(
        time_col=base.time_col,
        frequency=base.frequency,
        time_unit=base.time_unit,
        time_zone=base.time_zone,
        reference_origin=base.reference_origin,
        trend=trend,
        cyclic=cyclic,
        harmonics=harmonics,
        reference_levels=references,
        hour_bins=base.hour_bins,
        polynomial_degree=polynomial_degree,
        piecewise_knots=piecewise_knots,
        spline_knots=spline_knots,
        spline_degree=spline_degree,
    )


def _defined_terms(
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
) -> tuple[set[str], set[str], set[str]]:
    spatial_terms = (
        set(spatial.fixed_effects)
        | set(spatial.coordinates)
        | {spatial.unit_col}
    )
    temporal_terms = set(temporal.cyclic)
    if temporal.trend != "none":
        temporal_terms.add("trend")
    if temporal.harmonics:
        temporal_terms.add("harmonic")
    if temporal.polynomial_degree:
        temporal_terms.add("polynomial")
    if temporal.piecewise_knots:
        temporal_terms.add("piecewise")
    if temporal.spline_knots:
        temporal_terms.add("spline")
    event_terms: set[str] = set()
    if event is not None:
        event_terms.add("event")
        event_terms.update(window.name for window in event.windows)
        event_terms.update(event.covariates)
        if event.relative_time != "none":
            event_terms.add("relative_time")
    return spatial_terms, temporal_terms, event_terms


def _filter_interactions(
    interactions: Sequence[InteractionTerm],
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
    keep_unit: bool,
) -> list[InteractionTerm]:
    spatial_terms, temporal_terms, event_terms = _defined_terms(
        spatial, temporal, event
    )
    non_spatial = temporal_terms | event_terms
    kept: list[InteractionTerm] = []
    seen: set[frozenset[str]] = set()
    for interaction in interactions:
        if not keep_unit and (
            interaction.left == spatial.unit_col
            or interaction.right == spatial.unit_col
        ):
            continue
        left, right = interaction.left, interaction.right
        valid = (
            (left in spatial_terms and right in non_spatial)
            or (right in spatial_terms and left in non_spatial)
        )
        if not valid:
            continue
        key = frozenset({left, right})
        if key in seen:
            continue
        seen.add(key)
        kept.append(interaction)
    return kept


def _add_unit_interactions(
    interactions: Sequence[InteractionTerm],
    unit_col: str,
    right_terms: Sequence[str],
) -> list[InteractionTerm]:
    result = list(interactions)
    seen = {frozenset({term.left, term.right}) for term in result}
    for right in right_terms:
        if right == unit_col:
            continue
        key = frozenset({unit_col, right})
        if key in seen:
            continue
        seen.add(key)
        result.append(InteractionTerm(unit_col, right))
    return result


def _temporal_time_values_for_knots(
    frame: Optional[pd.DataFrame], temporal: TemporalSpec
) -> Optional[np.ndarray]:
    if frame is None or temporal.time_col not in frame.columns or frame.empty:
        return None
    try:
        return _time_context(frame, temporal).numeric
    except Exception:
        return None


def _quantile_knots(
    frame: Optional[pd.DataFrame], temporal: TemporalSpec
) -> tuple[float, ...]:
    values = _temporal_time_values_for_knots(frame, temporal)
    if values is None or not np.isfinite(values).all() or float(np.ptp(values)) <= 0:
        return ()
    quantiles = np.quantile(values, [0.25, 0.5, 0.75])
    unique = sorted({round(float(value), 10) for value in quantiles})
    return tuple(unique)


def _default_daily_period(time_unit: str) -> float:
    return {
        "seconds": 86400.0,
        "minutes": 1440.0,
        "hours": 24.0,
        "days": 1.0,
        "weeks": 1.0 / 7.0,
    }[time_unit]


def _component_right_terms(
    *,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
) -> tuple[str, ...]:
    right: list[str] = []
    if temporal.trend != "none":
        right.append("trend")
    for cyclic in temporal.cyclic:
        right.append(cyclic)
    if temporal.harmonics:
        right.append("harmonic")
    if temporal.polynomial_degree:
        right.append("polynomial")
    if temporal.piecewise_knots:
        right.append("piecewise")
    if temporal.spline_knots:
        right.append("spline")
    if event is not None:
        reference_window = _event_reference_window(event)
        for window in event.windows:
            if window.name != reference_window:
                right.append(window.name)
        if event.relative_time != "none":
            right.append("relative_time")
    # Stable unique order.
    return tuple(dict.fromkeys(right))


def _explicit_unit_right_terms(
    interactions: Sequence[InteractionTerm],
    *,
    unit_col: str,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
) -> tuple[str, ...]:
    _spatial, temporal_terms, event_terms = _defined_terms(
        SpatialSpec(unit_col=unit_col), temporal, event
    )
    allowed = temporal_terms | event_terms
    rights: list[str] = []
    for interaction in interactions:
        if interaction.left == unit_col:
            other = interaction.right
        elif interaction.right == unit_col:
            other = interaction.left
        else:
            continue
        if other in allowed:
            rights.append(other)
    return tuple(dict.fromkeys(rights))


@dataclass(frozen=True)
class _Component:
    family: str
    temporal: TemporalSpec
    event: Optional[EventSpec]
    right_terms: tuple[str, ...]
    term_metadata: Mapping[str, Any] = field(default_factory=dict)


def _build_component(
    family: str,
    base: SpatialTemporalSpec,
    frame: Optional[pd.DataFrame],
    *,
    use_base_terms: bool,
) -> _Component:
    temporal = base.temporal
    event: Optional[EventSpec] = None
    right_terms: tuple[str, ...] = ()
    if family == "trend":
        trend = temporal.trend if use_base_terms else "linear"
        if trend == "none":
            trend = "linear"
        variant = _empty_temporal(temporal, trend=trend)
        right_terms = ("trend",)
    elif family in {"categorical_tod", "hour_of_day", "tod"}:
        variant = _empty_temporal(temporal, cyclic=("hour_of_day",))
        right_terms = ("hour_of_day",)
        family = "categorical_tod"
    elif family in {"day_of_week", "weekday", "dow"}:
        variant = _empty_temporal(temporal, cyclic=("weekday",))
        right_terms = ("weekday",)
        family = "day_of_week"
    elif family == "weekend":
        variant = _empty_temporal(temporal, cyclic=("weekend",))
        right_terms = ("weekend",)
    elif family in {"fourier", "harmonic", "harmonics"}:
        harmonics = temporal.harmonics
        if use_base_terms and not harmonics:
            harmonics = (
                HarmonicTerm(_default_daily_period(temporal.time_unit), 1),
            )
        if not harmonics:
            harmonics = (
                HarmonicTerm(_default_daily_period(temporal.time_unit), 1),
            )
        variant = _empty_temporal(temporal, harmonics=harmonics)
        right_terms = ("harmonic",)
        family = "fourier"
    elif family in {"polynomial", "poly"}:
        degree = temporal.polynomial_degree if use_base_terms else 0
        if degree <= 0:
            degree = 2
        variant = _empty_temporal(
            temporal, polynomial_degree=degree
        )
        right_terms = ("polynomial",)
        family = "polynomial"
    elif family == "piecewise":
        knots = temporal.piecewise_knots if use_base_terms else ()
        if not knots:
            knots = _quantile_knots(frame, temporal)
        if not knots:
            raise SpecificationError(
                "piecewise temporal candidate requires piecewise_knots or a "
                "frame with time variation to derive quantile knots"
            )
        variant = _empty_temporal(temporal, piecewise_knots=knots)
        right_terms = ("piecewise",)
    elif family in {"spline", "splines"}:
        knots = temporal.spline_knots if use_base_terms else ()
        if not knots:
            knots = _quantile_knots(frame, temporal)
        if not knots:
            raise SpecificationError(
                "spline temporal candidate requires spline_knots or a frame "
                "with time variation to derive quantile knots"
            )
        degree = temporal.spline_degree if temporal.spline_knots else 3
        variant = _empty_temporal(
            temporal,
            spline_knots=knots,
            spline_degree=degree,
        )
        right_terms = ("spline",)
        family = "spline"
    elif family in {"event", "event_windows", "event_relative"}:
        if base.event is None:
            raise SpecificationError(
                "event temporal candidate requires an EventSpec"
            )
        event = base.event
        if family == "event_relative" and event.relative_time == "none":
            event = EventSpec.from_dict(
                {**event.to_dict(), "relative_time": "linear"}
            )
        variant = _empty_temporal(temporal)
        right_terms = _component_right_terms(temporal=variant, event=event)
        family = "event"
    else:
        raise SpecificationError(f"unknown temporal basis family {family!r}")
    return _Component(
        family=family,
        temporal=variant,
        event=event,
        right_terms=right_terms,
    )


def _make_candidate(
    base: SpatialTemporalSpec,
    *,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
    interactions: Sequence[InteractionTerm],
    label: str,
    form: str,
    temporal_family: str,
    metadata: Optional[Mapping[str, Any]] = None,
) -> SpatialTemporalCandidate:
    spec = SpatialTemporalSpec(
        spatial=base.spatial,
        temporal=temporal,
        event=event,
        interactions=tuple(interactions),
        exposure_col=base.exposure_col,
        exposure_transform=base.exposure_transform,
        offset_col=base.offset_col,
        dependence=base.dependence,
    )
    return SpatialTemporalCandidate(
        spec=spec,
        label=label,
        form=form,
        temporal_family=temporal_family,
        segment_varying=form == "segment_varying",
        metadata=dict(metadata or {}),
    )


def _active_components(
    spec: SpatialTemporalSpec,
    frame: Optional[pd.DataFrame],
) -> list[_Component]:
    temporal = spec.temporal
    components: list[_Component] = []
    if temporal.trend != "none":
        components.append(
            _build_component("trend", spec, frame, use_base_terms=True)
        )
    for cyclic in temporal.cyclic:
        mapping = {
            "hour_of_day": "categorical_tod",
            "weekday": "day_of_week",
            "weekend": "weekend",
            "month": "month",
            "quarter": "quarter",
        }
        family = mapping[cyclic]
        variant = _empty_temporal(temporal, cyclic=(cyclic,))
        components.append(
            _Component(
                family=family,
                temporal=variant,
                event=None,
                right_terms=(cyclic,),
                term_metadata={"cyclic": cyclic},
            )
        )
    if temporal.harmonics:
        components.append(
            _build_component("fourier", spec, frame, use_base_terms=True)
        )
    if temporal.polynomial_degree > 0:
        components.append(
            _build_component("polynomial", spec, frame, use_base_terms=True)
        )
    if temporal.piecewise_knots:
        components.append(
            _build_component("piecewise", spec, frame, use_base_terms=True)
        )
    if temporal.spline_knots:
        components.append(
            _build_component("spline", spec, frame, use_base_terms=True)
        )
    if spec.event is not None:
        components.append(
            _build_component("event", spec, frame, use_base_terms=True)
        )
    return components


def generate_candidates_with_report(
    spec: SpatialTemporalSpec,
    *,
    frame: Optional[pd.DataFrame] = None,
    families: Optional[Sequence[str]] = None,
    include_static: bool = True,
    include_shared: bool = True,
    include_segment_varying: bool = True,
    include_full: bool = True,
) -> tuple[list[SpatialTemporalCandidate], list[dict[str, Any]]]:
    """Generate candidates and return ``(candidates, unsupported_report)``.

    ``unsupported_report`` records explicit requests that could not be turned
    into canonical candidates (for example event-relative terms without an
    :class:`EventSpec`, or unknown family names).
    """

    if not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    candidates: list[SpatialTemporalCandidate] = []
    unsupported: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()
    seen_labels: set[str] = set()

    def add(candidate: SpatialTemporalCandidate) -> None:
        fingerprint = candidate.spec.fingerprint()
        if fingerprint in seen_fingerprints or candidate.label in seen_labels:
            return
        seen_fingerprints.add(fingerprint)
        seen_labels.add(candidate.label)
        candidates.append(candidate)

    unit = spec.spatial.unit_col
    base_interactions = list(spec.interactions)
    base_spatial = spec.spatial

    if families is not None:
        requested = [str(name).strip().lower() for name in families]
        components: list[_Component] = []
        for family in requested:
            try:
                component = _build_component(
                    family,
                    spec,
                    frame,
                    use_base_terms=False,
                )
                components.append(component)
            except SpecificationError as exc:
                unsupported.append(
                    {
                        "term": family,
                        "reason": "unsupported_term",
                        "detail": str(exc),
                    }
                )
    else:
        components = _active_components(spec, frame)

    # Static baseline -------------------------------------------------------
    if include_static:
        static_temporal = _empty_temporal(spec.temporal)
        static_candidate = _make_candidate(
            spec,
            temporal=static_temporal,
            event=None,
            interactions=(),
            label="static",
            form="static",
            temporal_family="none",
            metadata={"source": "canonical_specification"},
        )
        add(static_candidate)

    # Atomic shared and segment-varying candidates --------------------------
    for component in components:
        shared_non_unit = _filter_interactions(
            base_interactions,
            spatial=base_spatial,
            temporal=component.temporal,
            event=component.event,
            keep_unit=False,
        )
        metadata = {
            "source": "canonical_specification",
            "right_terms": list(component.right_terms),
            **dict(component.term_metadata),
        }
        if include_shared:
            candidate = _make_candidate(
                spec,
                temporal=component.temporal,
                event=component.event,
                interactions=shared_non_unit,
                label=f"shared:{component.family}",
                form="shared",
                temporal_family=component.family,
                metadata=metadata,
            )
            add(candidate)
        if include_segment_varying and component.right_terms:
            interactions = _filter_interactions(
                base_interactions,
                spatial=base_spatial,
                temporal=component.temporal,
                event=component.event,
                keep_unit=False,
            )
            explicit = _explicit_unit_right_terms(
                base_interactions,
                unit_col=unit,
                temporal=component.temporal,
                event=component.event,
            )
            right_terms = tuple(dict.fromkeys((*component.right_terms, *explicit)))
            interactions = _add_unit_interactions(
                interactions, unit, right_terms
            )
            candidate = _make_candidate(
                spec,
                temporal=component.temporal,
                event=component.event,
                interactions=interactions,
                label=f"segment_varying:{component.family}",
                form="segment_varying",
                temporal_family=component.family,
                metadata=metadata,
            )
            add(candidate)

    # Full base specification candidates ------------------------------------
    if include_full and components:
        full_right_terms = _component_right_terms(
            temporal=spec.temporal, event=spec.event
        )
        shared_full_interactions = _filter_interactions(
            base_interactions,
            spatial=base_spatial,
            temporal=spec.temporal,
            event=spec.event,
            keep_unit=False,
        )
        metadata = {
            "source": "canonical_specification",
            "right_terms": list(full_right_terms),
        }
        if include_shared:
            add(
                _make_candidate(
                    spec,
                    temporal=spec.temporal,
                    event=spec.event,
                    interactions=shared_full_interactions,
                    label="shared:full",
                    form="shared",
                    temporal_family="full",
                    metadata=metadata,
                )
            )
        if include_segment_varying and (full_right_terms or spec.interactions):
            explicit = _explicit_unit_right_terms(
                base_interactions,
                unit_col=unit,
                temporal=spec.temporal,
                event=spec.event,
            )
            right_terms = tuple(
                dict.fromkeys((*full_right_terms, *explicit))
            )
            full_interactions = _add_unit_interactions(
                shared_full_interactions, unit, right_terms
            )
            add(
                _make_candidate(
                    spec,
                    temporal=spec.temporal,
                    event=spec.event,
                    interactions=full_interactions,
                    label="segment_varying:full",
                    form="segment_varying",
                    temporal_family="full",
                    metadata=metadata,
                )
            )
    elif include_full and not components and include_shared:
        # No temporal terms: the base spec (if it carries non-temporal
        # interactions) is still a valid candidate.
        if base_interactions:
            add(
                _make_candidate(
                    spec,
                    temporal=spec.temporal,
                    event=spec.event,
                    interactions=base_interactions,
                    label="shared:full",
                    form="shared",
                    temporal_family="full",
                    metadata={"source": "canonical_specification"},
                )
            )

    # Record requested interactions whose parent terms are not present in the
    # specification so the search reports rather than silently ignores them.
    spatial_terms, temporal_terms, event_terms = _defined_terms(
        base_spatial, spec.temporal, spec.event
    )
    non_spatial = temporal_terms | event_terms
    for interaction in base_interactions:
        for term in (interaction.left, interaction.right):
            if term not in spatial_terms and term not in non_spatial:
                unsupported.append(
                    {
                        "term": term,
                        "interaction": interaction.name,
                        "reason": "unsupported_term",
                        "detail": "interaction term is not defined by the specification",
                    }
                )
    return candidates, unsupported


def generate_candidates(
    spec: SpatialTemporalSpec,
    *,
    frame: Optional[pd.DataFrame] = None,
    families: Optional[Sequence[str]] = None,
    include_static: bool = True,
    include_shared: bool = True,
    include_segment_varying: bool = True,
    include_full: bool = True,
) -> list[SpatialTemporalCandidate]:
    """Return deduplicated canonical candidates for ``spec``."""

    candidates, _unsupported = generate_candidates_with_report(
        spec,
        frame=frame,
        families=families,
        include_static=include_static,
        include_shared=include_shared,
        include_segment_varying=include_segment_varying,
        include_full=include_full,
    )
    return candidates


def generate_candidate_specs(
    spec: SpatialTemporalSpec,
    **kwargs: Any,
) -> list[SpatialTemporalSpec]:
    """Return candidate specifications (without wrapper metadata)."""

    return [candidate.spec for candidate in generate_candidates(spec, **kwargs)]


def segment_temporal_neighbours(
    candidate: SpatialTemporalCandidate,
) -> list[SpatialTemporalCandidate]:
    """Return shared/segment-varying neighbours of a candidate."""

    if not isinstance(candidate, SpatialTemporalCandidate):
        raise TypeError("candidate must be a SpatialTemporalCandidate")
    return [
        item
        for item in generate_candidates(
            candidate.spec,
            include_static=False,
            include_full=False,
        )
        if item.spec.fingerprint() != candidate.spec.fingerprint()
    ]
