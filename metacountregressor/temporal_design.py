"""Separable temporal design specs, feature builder and candidate inventory.

This module owns the explicit temporal decisions, deterministic feature
matrices, hierarchy metadata and default candidate inventory used by the
production temporal search.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from .temporal_validation import (
        TemporalFeatureProvenance,
        TemporalLeakageError,
        normalise_feature_provenance,
        validate_temporal_features,
    )
except ImportError:  # flat module imports
    from temporal_validation import (
        TemporalFeatureProvenance,
        TemporalLeakageError,
        normalise_feature_provenance,
        validate_temporal_features,
    )

__all__ = [
    "GENERAL_FAMILIES",
    "CALENDAR_FAMILIES",
    "EVENT_FAMILIES",
    "INTERACTION_FAMILIES",
    "HETEROGENEITY_FAMILIES",
    "TemporalBaseline",
    "TemporalDesignConfig",
    "TemporalFamilyDesign",
    "TemporalFeatureProvenance",
    "TemporalLeakageError",
    "TemporalSpec",
    "build_temporal_design",
    "candidates",
    "default_temporal_specs",
    "design",
    "extended_candidates",
    "no_game_rows",
    "without_game",
    "temporal_neighbours",
    "validate_temporal_features",
]


GENERAL_FAMILIES = ("none", "hour_dummies", "fourier")


CALENDAR_FAMILIES = ("none", "weekday")


EVENT_FAMILIES = ("none", "phases", "relative_linear", "piecewise")


INTERACTION_FAMILIES = (
    "none",
    "distance_phase",
    "lanes_clock",
    "road_class_phase",
    "speed_limit_postgame",
)


HETEROGENEITY_FAMILIES = (
    "none",
    "grouped",
    "segment_effects",
    "random_coefficients",
    "segment_event",
)


_SPEC_FIELDS = (
    "general",
    "order",
    "calendar",
    "event",
    "interaction",
    "heterogeneity",
)


_PHASE_INTERACTIONS = (
    "distance_phase",
    "road_class_phase",
    "speed_limit_postgame",
)


_INTERACTION_PARENT_GROUPS = {
    "distance_phase": ("event",),
    "lanes_clock": ("general",),
    "road_class_phase": ("event",),
    "speed_limit_postgame": ("event",),
}


_SEMANTIC_FIELDS = (
    "general",
    "calendar",
    "event",
    "interaction",
    "heterogeneity",
)


_SPEC_FAMILIES = (
    ("general", GENERAL_FAMILIES),
    ("calendar", CALENDAR_FAMILIES),
    ("event", EVENT_FAMILIES),
    ("interaction", INTERACTION_FAMILIES),
    ("heterogeneity", HETEROGENEITY_FAMILIES),
)


_PHASE_TERMS = (("pre", "pre_game"), ("post", "post_game"))


# With days without a game in the data, "no game" is the reference phase and
# the game itself has its own effect.
_PHASE_TERMS_WITH_ORDINARY = (
    ("pre", "pre_game"), ("in", "in_game"), ("post", "post_game"))


_DESIGN_COLUMN_FIELDS = (
    "hour_col",
    "weekday_col",
    "relative_hour_col",
    "distance_col",
    "lanes_col",
    "road_class_col",
    "speed_limit_col",
)


def _clean_token(value: Any) -> str:
    token = "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")
    return token or "level"


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return value


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class TemporalSpec:
    """One serialisable temporal search decision.

    ``general`` controls clock time, ``calendar`` controls weekday, ``event``
    controls fixture-relative time, ``interaction`` controls a phase/time
    interaction, and ``heterogeneity`` controls how the selected temporal terms
    enter the count model.  ``heterogeneity="segment_event"`` lets only the
    event terms (and their interactions) differ between segments; the clock and
    weekday terms stay common.  It is fitted by Laplace's method (see
    :mod:`metacountregressor.temporal_segments`), not by simulation.
    """

    general: str = "fourier"
    order: int = 1
    calendar: str = "weekday"
    event: str = "phases"
    interaction: str = "none"
    heterogeneity: str = "none"

    def __post_init__(self) -> None:
        if isinstance(self.order, bool) or not isinstance(
            self.order, (int, np.integer)
        ):
            raise ValueError("order must be an integer in 1..3")
        object.__setattr__(self, "order", int(self.order))
        self.validate()

    def validate(self) -> None:
        for name, allowed in _SPEC_FAMILIES:
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(
                    f"{name} must be one of {list(allowed)}; got {value!r}"
                )
        if not 1 <= self.order <= 3:
            raise ValueError("order must be 1..3")
        if self.interaction in _PHASE_INTERACTIONS and self.event != "phases":
            raise ValueError(
                f"{self.interaction} requires event='phases'; got {self.event!r}"
            )
        if self.interaction == "lanes_clock" and self.general != "fourier":
            raise ValueError("lanes_clock requires general='fourier'")
        if self.heterogeneity == "segment_event" and self.event == "none":
            raise ValueError("segment_event requires an event family")

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _SPEC_FIELDS}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TemporalSpec":
        if not isinstance(payload, Mapping):
            raise TypeError("TemporalSpec payload must be a mapping")
        unknown = sorted(set(payload) - set(_SPEC_FIELDS))
        if unknown:
            raise ValueError(f"Unknown TemporalSpec fields: {', '.join(unknown)}")
        return cls(**dict(payload))

    def canonical_payload(self) -> dict[str, Any]:
        """Return the semantic payload; irrelevant order digits are removed."""
        return {
            "schema": "temporal_spec_v1",
            "general": self.general,
            "order": self.order if self.general == "fourier" else None,
            "calendar": self.calendar,
            "event": self.event,
            "interaction": self.interaction,
            "heterogeneity": self.heterogeneity,
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":")
        )

    def canonical_hash(self) -> str:
        return _stable_hash(self.canonical_payload())

    def complexity_key(self) -> tuple[int, int, str]:
        active = sum(
            getattr(self, name) != "none" for name in _SEMANTIC_FIELDS
        )
        order = self.order if self.general == "fourier" else 0
        return (int(active), int(order), self.canonical_json())

    def group_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in _SEMANTIC_FIELDS
            if getattr(self, name) != "none"
        )


@dataclass(frozen=True)
class TemporalBaseline:
    """Reference levels carried from training data to validation/prediction."""

    hour_reference: int = 0
    weekday_reference: int = 0
    road_class_reference: Any = None
    road_class_levels: tuple[Any, ...] = ()
    # True when the training rows include times without a game effect.
    ordinary_days: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {"ordinary_days": True} if self.ordinary_days else {}
        return payload | {
            "hour_reference": int(self.hour_reference),
            "weekday_reference": int(self.weekday_reference),
            "road_class_reference": _json_safe(self.road_class_reference),
            "road_class_levels": _json_safe(list(self.road_class_levels)),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "TemporalBaseline":
        return cls(
            hour_reference=int(payload.get("hour_reference", 0)),
            weekday_reference=int(payload.get("weekday_reference", 0)),
            road_class_reference=payload.get("road_class_reference"),
            road_class_levels=tuple(payload.get("road_class_levels", ())),
            ordinary_days=bool(payload.get("ordinary_days", False)),
        )


@dataclass(frozen=True)
class TemporalDesignConfig:
    """Column mapping and event-relative threshold for a temporal design.

    A row without a game has a missing ``relative_hour_col``, or 0 in
    ``event_col`` when that optional 0/1 column is named; its game effect is
    zero.  A missing relative hour on a row that ``event_col`` marks as a game
    is an error.

    ``event_window``: optional ``(first, last)`` hours relative to kick-off.
    Outside it a game day counts as an ordinary day.  By default a game affects
    its whole day.

    ``day_col``: optional column that names the day.  It fills the fixture
    identifier of rows without a game, so that whole days are held out.
    """

    hour_col: str = "hour_of_day"
    weekday_col: str = "weekday"
    relative_hour_col: str = "relative_hour"
    distance_col: str = "stadium_distance"
    lanes_col: str = "lanes"
    road_class_col: str = "road_class"
    speed_limit_col: str = "speed_limit"
    post_start_hour: float = 2.0
    event_col: Optional[str] = None
    event_window: Optional[tuple[float, float]] = None
    day_col: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("event_col", "day_col"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a column name or None")
        if self.event_window is not None:
            window = tuple(float(value) for value in self.event_window)
            if len(window) != 2 or not np.isfinite(window).all() or window[0] >= window[1]:
                raise ValueError("event_window must be (first, last) in hours, first < last")
            object.__setattr__(self, "event_window", window)
        post = float(self.post_start_hour)
        if not np.isfinite(post) or post <= 0:
            raise ValueError("post_start_hour must be positive and finite")
        object.__setattr__(self, "post_start_hour", post)
        for field_name in _DESIGN_COLUMN_FIELDS:
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty column name")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            name: getattr(self, name) for name in _DESIGN_COLUMN_FIELDS
        }
        payload["post_start_hour"] = float(self.post_start_hour)
        # Only when used, so that hashes of existing configurations stay valid.
        for name in ("event_col", "event_window", "day_col"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = list(value) if isinstance(value, tuple) else value
        return payload

    def canonical_hash(self) -> str:
        return _stable_hash(self.to_dict())


@dataclass
class TemporalFamilyDesign:
    """Generated temporal features plus group, parent and reference metadata."""

    spec: TemporalSpec
    config: TemporalDesignConfig
    features: pd.DataFrame
    columns: list[str]
    groups: dict[str, tuple[str, ...]]
    parents: dict[str, tuple[str, ...]]
    references: dict[str, Any]
    baseline: TemporalBaseline
    metadata: dict[str, Any]
    dropped: dict[str, str]

    def with_heredity(self, selected: Iterable[str]) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()

        def add(term: str) -> None:
            if term in seen:
                return
            for parent in self.parents.get(term, ()):
                add(parent)
            seen.add(term)
            ordered.append(term)

        for term in selected:
            add(str(term))
        return ordered

    def signature(self) -> str:
        return _design_signature(self.features, self.columns)


def _as_baseline(
    baseline: Optional[TemporalBaseline | Mapping[str, Any]]
) -> TemporalBaseline:
    if baseline is None:
        return TemporalBaseline()
    if isinstance(baseline, TemporalBaseline):
        return baseline
    if isinstance(baseline, Mapping):
        return TemporalBaseline.from_mapping(baseline)
    raise TypeError("baseline must be a TemporalBaseline, a mapping or None")


def _numeric_column(
    frame: pd.DataFrame,
    column: str,
    *,
    context: str,
    allow_nan: bool = False,
) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(f"{context} is missing column {column!r}")
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        if allow_nan and np.isfinite(values).any():
            return values
        count = int(np.sum(~np.isfinite(values)))
        raise ValueError(
            f"{context} column {column!r} has {count} missing or non-finite value(s)"
        )
    return values


def no_game_rows(frame: pd.DataFrame, config: Optional[TemporalDesignConfig] = None) -> np.ndarray:
    """Which rows have no game: see :class:`TemporalDesignConfig`."""
    config = config or TemporalDesignConfig()
    for column in (config.relative_hour_col, config.event_col):
        if column is not None and column not in frame.columns:
            raise ValueError(f"temporal design is missing column {column!r}")
    relative = pd.to_numeric(frame[config.relative_hour_col], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(relative).any():
        raise ValueError(f"temporal design column {config.relative_hour_col!r} has non-finite values")
    missing = np.isnan(relative)
    if config.event_col is None:
        return missing
    event = pd.to_numeric(frame[config.event_col], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if not np.isin(event, (0.0, 1.0)).all():
        raise ValueError(f"{config.event_col} must be 0 (no game) or 1 (game)")
    if (missing & (event == 1.0)).any():
        raise ValueError(
            f"{config.relative_hour_col!r} has missing values on rows that {config.event_col!r} marks as a game"
        )
    return event == 0.0


def without_game(frame: pd.DataFrame, config: Optional[TemporalDesignConfig] = None) -> pd.DataFrame:
    """The same rows as if no game took place."""
    config = config or TemporalDesignConfig()
    out = frame.copy()
    out[config.relative_hour_col] = np.nan
    if config.event_col is not None:
        out[config.event_col] = 0
    return out


def _ordinary_rows(frame: pd.DataFrame, config: TemporalDesignConfig) -> tuple[np.ndarray, np.ndarray]:
    """Rows without a game effect, and relative hours with 0 on those rows."""
    ordinary = no_game_rows(frame, config)
    relative = pd.to_numeric(frame[config.relative_hour_col]).to_numpy(dtype=float, na_value=np.nan)
    if config.event_window is not None:
        first, last = config.event_window
        with np.errstate(invalid="ignore"):
            ordinary = ordinary | (relative < first) | (relative > last)
    return ordinary, np.where(ordinary, 0.0, relative)


def _build_feature_frame(
    frame: pd.DataFrame,
    spec: TemporalSpec,
    config: TemporalDesignConfig,
    baseline: Optional[TemporalBaseline | Mapping[str, Any]] = None,
) -> tuple[
    pd.DataFrame,
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, Any],
    TemporalBaseline,
    dict[str, Any],
]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame is empty")
    if not isinstance(config, TemporalDesignConfig):
        raise TypeError("config must be a TemporalDesignConfig")
    spec.validate()
    base = _as_baseline(baseline)

    hour = _numeric_column(frame, config.hour_col, context="temporal design")
    weekday = _numeric_column(frame, config.weekday_col, context="temporal design")
    ordinary, relative = _ordinary_rows(frame, config)
    if baseline is None:
        base = replace(base, ordinary_days=bool(ordinary.any()))
    elif ordinary.any() and not base.ordinary_days and spec.event != "none":
        raise ValueError(
            "these rows include times without a game, but the model was fitted "
            "on game days only, so it has no ordinary day to compare with. Fit "
            "it on data that include days without a game."
        )
    game = (~ordinary).astype(float)
    phase_terms = _PHASE_TERMS_WITH_ORDINARY if base.ordinary_days else _PHASE_TERMS
    if ((hour < 0) | (hour >= 24)).any():
        raise ValueError(
            f"{config.hour_col} must be in [0,24); got values outside that range"
        )
    if not np.allclose(weekday, np.round(weekday)):
        raise ValueError(f"{config.weekday_col} must contain integer weekday codes")
    weekday_int = weekday.astype(int)
    if ((weekday_int < 0) | (weekday_int > 6)).any():
        raise ValueError(f"{config.weekday_col} must be in 0..6")

    hour_ref = int(base.hour_reference)
    weekday_ref = int(base.weekday_reference)
    if not 0 <= hour_ref < 24:
        raise ValueError("hour_reference must be in [0,24)")
    if not 0 <= weekday_ref < 7:
        raise ValueError("weekday_reference must be in 0..6")

    features = pd.DataFrame(index=frame.index)
    groups: dict[str, list[str]] = {
        "general": [],
        "calendar": [],
        "event": [],
        "interaction": [],
    }
    parents: dict[str, tuple[str, ...]] = {}
    external_parents: dict[str, tuple[str, ...]] = {}
    feature_sources: dict[str, tuple[str, ...]] = {}
    metadata: dict[str, Any] = {
        "spec": spec.to_dict(),
        "config": config.to_dict(),
        "external_parents": external_parents,
        "feature_sources": feature_sources,
    }

    if spec.general == "fourier":
        for order in range(1, spec.order + 1):
            angle = 2.0 * np.pi * order * hour / 24.0
            sin_name = f"clock_sin_{order}"
            cos_name = f"clock_cos_{order}"
            features[sin_name] = np.sin(angle).astype(float)
            features[cos_name] = np.cos(angle).astype(float)
            groups["general"].extend([sin_name, cos_name])
            feature_sources[sin_name] = (config.hour_col,)
            feature_sources[cos_name] = (config.hour_col,)
    elif spec.general == "hour_dummies":
        hour_index = np.floor(hour).astype(int)
        for level in range(24):
            if level == hour_ref:
                continue
            name = f"hour_{level}"
            features[name] = (hour_index == level).astype(float)
            groups["general"].append(name)
            feature_sources[name] = (config.hour_col,)
        external_parents["hour"] = (config.hour_col,)

    if spec.calendar == "weekday":
        for level in range(7):
            if level == weekday_ref:
                continue
            name = f"weekday_{level}"
            features[name] = (weekday_int == level).astype(float)
            groups["calendar"].append(name)
            feature_sources[name] = (config.weekday_col,)

    phase_arrays: dict[str, np.ndarray] = {}
    if spec.event == "phases":
        pre = (relative < 0.0).astype(float)
        post = (relative >= config.post_start_hour).astype(float)
        phase_arrays = {"pre": pre, "in": game - pre - post, "post": post}
        for suffix, name in phase_terms:
            features[name] = phase_arrays[suffix]
            groups["event"].append(name)
            feature_sources[name] = (config.relative_hour_col,)
    elif spec.event == "relative_linear" and base.ordinary_days:
        for name, values in (("game_active", game), ("event_relative_hour", relative)):
            features[name] = values.astype(float)
            groups["event"].append(name)
            feature_sources[name] = (config.relative_hour_col,)
    elif spec.event == "relative_linear":
        features["relative_hour"] = relative.astype(float)
        groups["event"].append("relative_hour")
        feature_sources["relative_hour"] = (config.relative_hour_col,)
    elif spec.event == "piecewise":
        pre_basis = np.minimum(relative, 0.0)
        during_basis = np.clip(relative, 0.0, config.post_start_hour)
        post_basis = np.maximum(relative - config.post_start_hour, 0.0)
        if base.ordinary_days:
            # the level at kick-off; without a game all four terms are zero
            features["game_active"] = game
            groups["event"].append("game_active")
            feature_sources["game_active"] = (config.relative_hour_col,)
        for name, values in (
            ("event_piecewise_pre", pre_basis),
            ("event_piecewise_during", during_basis),
            ("event_piecewise_post", post_basis),
        ):
            features[name] = values.astype(float)
            groups["event"].append(name)
            feature_sources[name] = (config.relative_hour_col,)
        external_parents["event_piecewise"] = (
            config.relative_hour_col,
            config.post_start_hour,
        )

    def add_numeric_phase_terms(
        prefix: str,
        values: np.ndarray,
        source_columns: Sequence[str],
    ) -> None:
        for suffix, phase_name in phase_terms:
            name = f"{prefix}_{suffix}"
            features[name] = (values * phase_arrays[suffix]).astype(float)
            groups["interaction"].append(name)
            parents[name] = (phase_name,)
            feature_sources[name] = tuple(source_columns)

    if spec.interaction == "distance_phase":
        distance = _numeric_column(
            frame, config.distance_col, context="distance_phase interaction"
        )
        add_numeric_phase_terms(
            "distance",
            distance,
            (config.distance_col, config.relative_hour_col),
        )
        external_parents[config.distance_col] = (config.distance_col,)
    elif spec.interaction == "lanes_clock":
        lanes = _numeric_column(
            frame, config.lanes_col, context="lanes_clock interaction"
        )
        for order in range(1, spec.order + 1):
            sin_parent = f"clock_sin_{order}"
            cos_parent = f"clock_cos_{order}"
            sin_name = f"lanes_clock_sin_{order}"
            cos_name = f"lanes_clock_cos_{order}"
            features[sin_name] = lanes * features[sin_parent].to_numpy(float)
            features[cos_name] = lanes * features[cos_parent].to_numpy(float)
            groups["interaction"].extend([sin_name, cos_name])
            parents[sin_name] = (sin_parent,)
            parents[cos_name] = (cos_parent,)
            feature_sources[sin_name] = (config.lanes_col, config.hour_col)
            feature_sources[cos_name] = (config.lanes_col, config.hour_col)
        external_parents[config.lanes_col] = (config.lanes_col,)
    elif spec.interaction == "road_class_phase":
        if config.road_class_col not in frame.columns:
            raise ValueError(
                f"road_class_phase is missing column {config.road_class_col!r}"
            )
        series = frame[config.road_class_col]
        if series.isna().any():
            raise ValueError(
                f"road_class_phase column {config.road_class_col!r} has missing values"
            )
        if pd.api.types.is_numeric_dtype(series):
            road_class = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
            if not np.isfinite(road_class).all():
                raise ValueError(
                    f"road_class_phase column {config.road_class_col!r} is non-finite"
                )
            add_numeric_phase_terms(
                "road_class",
                road_class,
                (config.road_class_col, config.relative_hour_col),
            )
            external_parents[config.road_class_col] = (
                config.road_class_col,
            )
        else:
            levels = sorted(
                {str(value) for value in series.astype(str).tolist()}
            )
            model_levels = [str(level) for level in base.road_class_levels]
            if not model_levels:
                model_levels = levels
            reference = base.road_class_reference
            if reference is None:
                reference = model_levels[0]
            reference = str(reference)
            if reference not in model_levels:
                raise ValueError(
                    f"road_class reference {reference!r} is not in baseline levels"
                )
            unseen = sorted(set(levels) - set(model_levels))
            if unseen:
                raise ValueError(
                    "road_class values are not in the training baseline levels: "
                    + ", ".join(unseen)
                )
            base = replace(
                base,
                road_class_reference=reference,
                road_class_levels=tuple(model_levels),
            )
            series_str = series.astype(str)
            for level in model_levels:
                if level == reference:
                    continue
                token = _clean_token(level)
                main = f"road_class_{token}"
                indicator = (series_str == level).astype(float)
                features[main] = indicator
                groups["interaction"].append(main)
                feature_sources[main] = (config.road_class_col,)
                for suffix, phase_name in phase_terms:
                    name = f"{main}_{suffix}"
                    features[name] = (
                        indicator.to_numpy(float) * phase_arrays[suffix]
                    )
                    groups["interaction"].append(name)
                    parents[name] = (main, phase_name)
                    feature_sources[name] = (
                        config.road_class_col,
                        config.relative_hour_col,
                    )
            external_parents[config.road_class_col] = (
                config.road_class_col,
            )
    elif spec.interaction == "speed_limit_postgame":
        speed_limit = _numeric_column(
            frame, config.speed_limit_col, context="speed_limit_postgame"
        )
        name = "speed_limit_post"
        features[name] = (
            speed_limit * phase_arrays["post"]
        ).astype(float)
        groups["interaction"].append(name)
        parents[name] = ("post_game",)
        feature_sources[name] = (
            config.speed_limit_col,
            config.relative_hour_col,
        )
        external_parents[config.speed_limit_col] = (
            config.speed_limit_col,
        )

    references = {
        "hour_reference": hour_ref,
        "weekday_reference": weekday_ref,
        "road_class_reference": base.road_class_reference,
        "road_class_levels": tuple(base.road_class_levels),
        "post_start_hour": float(config.post_start_hour),
        "phase_reference": "no_game" if base.ordinary_days else "in_game",
        "phase_levels": (("no_game",) if base.ordinary_days else ())
        + ("pre_game", "in_game", "post_game"),
    }

    if spec.heterogeneity != "none":
        metadata["heterogeneity"] = spec.heterogeneity
    metadata["group_inventory"] = {
        name: list(values)
        for name, values in groups.items()
        if values
    }
    metadata["group_parents"] = dict(_INTERACTION_PARENT_GROUPS)
    if spec.interaction != "none":
        metadata["interaction_parent_groups"] = list(
            _INTERACTION_PARENT_GROUPS[spec.interaction]
        )
    group_tuple = {
        name: tuple(values) for name, values in groups.items() if values
    }
    features = features.astype(float)
    if not features.columns.is_unique:
        raise ValueError("temporal design produced duplicate feature names")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("temporal design contains non-finite feature values")
    return features, group_tuple, parents, references, base, metadata


def _design_signature(features: pd.DataFrame, columns: Sequence[str]) -> str:
    selected = [str(column) for column in columns]
    hash_obj = hashlib.sha256()
    # Hash the numeric design matrix itself, not the names.  Two different
    # temporal decisions that generate the same numeric matrix are aliased
    # model specifications even when their column labels differ.
    if selected:
        values = features[selected].to_numpy(dtype=float)
        rounded = np.round(values, decimals=12)
        hash_obj.update(str(rounded.shape).encode("utf-8"))
        hash_obj.update(np.ascontiguousarray(rounded).tobytes())
    else:
        hash_obj.update(f"(empty,{len(features)})".encode("utf-8"))
    return hash_obj.hexdigest()


def _propagate_parent_drops(
    columns: Sequence[str],
    parents: Mapping[str, tuple[str, ...]],
    dropped: set[str],
    reasons: dict[str, str],
) -> None:
    changed = True
    while changed:
        changed = False
        for column in columns:
            if column in dropped:
                continue
            if any(parent in dropped for parent in parents.get(column, ())):
                dropped.add(column)
                reasons[column] = "parent_dropped"
                changed = True


def _rank_drop(
    features: pd.DataFrame,
    columns: Sequence[str],
    parents: Mapping[str, tuple[str, ...]],
    *,
    tol: float = 1e-8,
) -> tuple[list[str], dict[str, str]]:
    active = [str(column) for column in columns]
    dropped: dict[str, str] = {}
    if not active:
        return active, dropped
    if len(features) < 2:
        raise ValueError(
            "temporal design needs at least two rows to check rank"
        )
    arrays = {
        column: features[column].to_numpy(dtype=float) for column in active
    }
    basis_start = np.ones(len(features), dtype=float) / np.sqrt(len(features))
    while active:
        constant: list[str] = []
        dependent: list[str] = []
        basis: list[np.ndarray] = [basis_start]
        for column in active:
            array = arrays[column]
            if not np.isfinite(array).all():
                raise ValueError(
                    f"temporal feature {column!r} contains non-finite values"
                )
            scale = float(np.std(array))
            if scale <= tol:
                constant.append(column)
                continue
            vector = (array - float(np.mean(array))) / scale
            for direction in basis:
                vector = vector - float(np.dot(vector, direction)) * direction
            length = float(np.linalg.norm(vector))
            if length <= tol:
                dependent.append(column)
            else:
                basis.append(vector / length)
        to_drop = constant + dependent
        if not to_drop:
            break
        drop_set = set(to_drop)
        for column in constant:
            dropped.setdefault(column, "constant")
        for column in dependent:
            dropped.setdefault(column, "dependent")
        _propagate_parent_drops(active, parents, drop_set, dropped)
        active = [column for column in active if column not in drop_set]
    return active, dropped


def _temporal_design_input_columns(
    spec: TemporalSpec, config: TemporalDesignConfig
) -> tuple[str, ...]:
    columns = [config.hour_col, config.weekday_col, config.relative_hour_col]
    if spec.interaction == "distance_phase":
        columns.append(config.distance_col)
    elif spec.interaction == "lanes_clock":
        columns.append(config.lanes_col)
    elif spec.interaction == "road_class_phase":
        columns.append(config.road_class_col)
    elif spec.interaction == "speed_limit_postgame":
        columns.append(config.speed_limit_col)
    return tuple(dict.fromkeys(columns))


def _design_feature_provenance(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    spec: TemporalSpec,
    config: TemporalDesignConfig,
    feature_sources: Mapping[str, Sequence[str]],
    *,
    forecast_issue_time: Any,
    target_time: Any,
    feature_provenance: Any,
    required_features: Sequence[str],
) -> Optional[list[dict[str, Any]]]:
    if forecast_issue_time is None and feature_provenance is None:
        return None
    provided_records = normalise_feature_provenance(feature_provenance)
    issue_default = forecast_issue_time
    if issue_default is None and provided_records:
        issue_default = provided_records[0].forecast_issue_time
    if issue_default is None:
        raise ValueError(
            "forecast_issue_time is required when validating temporal features"
        )
    by_name: dict[str, TemporalFeatureProvenance] = {}
    for record in provided_records:
        by_name.setdefault(record.feature_name, record)
    required = [str(name) for name in required_features]
    if required:
        validate_temporal_features(
            provided_records,
            forecast_issue_time=forecast_issue_time,
            n_rows=len(frame),
            required_features=required,
        )

    input_columns = _temporal_design_input_columns(spec, config)
    scheduled_columns = {
        config.hour_col,
        config.weekday_col,
        config.relative_hour_col,
    }
    for column in input_columns:
        if column in by_name:
            continue
        source_type = "scheduled" if column in scheduled_columns else "static"
        by_name[column] = TemporalFeatureProvenance(
            feature_name=column,
            observation_time=issue_default,
            available_at=issue_default,
            forecast_issue_time=issue_default,
            source_type=source_type,
        )
    provided_names = {record.feature_name for record in provided_records}
    all_records = list(provided_records)
    for column in input_columns:
        if column not in provided_names:
            all_records.append(by_name[column])
    for feature_name in features.columns:
        name = str(feature_name)
        if name in by_name:
            continue
        sources = tuple(feature_sources.get(name, ()))
        source_records = [
            by_name[source] for source in sources if source in by_name
        ]
        if not source_records:
            source_records = [
                by_name[column]
                for column in input_columns
                if column in by_name
            ][:1]
        if len(source_records) == 1:
            available_at = source_records[0].available_at
            source_type = source_records[0].source_type
        else:
            available_at = issue_default
            source_types = {record.source_type for record in source_records}
            source_type = (
                source_types.pop() if len(source_types) == 1 else "derived"
            )
        by_name[name] = TemporalFeatureProvenance(
            feature_name=name,
            observation_time=(
                target_time if target_time is not None else issue_default
            ),
            available_at=available_at,
            forecast_issue_time=issue_default,
            source_type=source_type,
        )
        all_records.append(by_name[name])
    return validate_temporal_features(
        all_records,
        forecast_issue_time=forecast_issue_time,
        n_rows=len(frame),
    )


def build_temporal_design(
    frame: pd.DataFrame,
    spec: TemporalSpec,
    config: Optional[TemporalDesignConfig] = None,
    *,
    baseline: Optional[TemporalBaseline | Mapping[str, Any]] = None,
    drop_constant: bool = True,
    check_rank: bool = True,
    forecast_issue_time: Any = None,
    target_time: Any = None,
    feature_provenance: Any = None,
    required_features: Sequence[str] = (),
) -> TemporalFamilyDesign:
    """Build a production temporal design with metadata and rank handling.

    When ``forecast_issue_time`` or ``feature_provenance`` is supplied, every
    declared feature and every required feature must be available at the
    forecast issue time.  Required deterministic design inputs that are not
    declared explicitly are recorded as scheduled (clock/event time) or static
    (road/segment attributes) and receive ``available_at=forecast_issue_time``.
    Unavailable or undeclared required features raise
    :class:`TemporalLeakageError`.
    """
    if not isinstance(spec, TemporalSpec):
        raise TypeError("spec must be a TemporalSpec")
    cfg = config if config is not None else TemporalDesignConfig()
    features, groups, parents, references, baseline_out, metadata = (
        _build_feature_frame(frame, spec, cfg, baseline)
    )
    provenance_metadata = _design_feature_provenance(
        frame,
        features,
        spec,
        cfg,
        metadata.get("feature_sources", {}),
        forecast_issue_time=forecast_issue_time,
        target_time=target_time,
        feature_provenance=feature_provenance,
        required_features=required_features,
    )
    if provenance_metadata is not None:
        metadata["feature_provenance"] = provenance_metadata
    collisions: list[str] = []
    for column in features.columns:
        if column not in frame.columns:
            continue
        try:
            existing = pd.to_numeric(frame[column], errors="raise").to_numpy(
                dtype=float
            )
            generated = features[column].to_numpy(dtype=float)
            if not np.allclose(existing, generated, rtol=0.0, atol=1e-12):
                collisions.append(column)
        except (TypeError, ValueError):
            collisions.append(column)
    if collisions:
        raise ValueError(
            "input frame already contains generated temporal column(s) "
            "with different values: " + ", ".join(sorted(collisions))
        )
    all_columns = list(features.columns)
    dropped: dict[str, str] = {}
    if check_rank:
        columns, dropped = _rank_drop(features, all_columns, parents)
    elif drop_constant:
        for column in all_columns:
            if float(np.std(features[column].to_numpy(dtype=float))) <= 1e-8:
                dropped[column] = "constant"
        drop_set = set(dropped)
        _propagate_parent_drops(all_columns, parents, drop_set, dropped)
        columns = [column for column in all_columns if column not in drop_set]
    else:
        columns = all_columns

    kept = set(columns)
    groups_kept = {
        name: tuple(column for column in members if column in kept)
        for name, members in groups.items()
    }
    groups_kept = {name: members for name, members in groups_kept.items() if members}
    parents_kept = {
        column: tuple(parent for parent in members if parent in kept)
        for column, members in parents.items()
        if column in kept
    }
    parents_kept = {
        column: members for column, members in parents_kept.items() if members
    }
    metadata = dict(metadata)
    metadata.update(
        {
            "n_rows": int(len(features)),
            "n_candidates": int(len(all_columns)),
            "n_features": int(len(columns)),
            "n_dropped": int(len(dropped)),
            "dropped": dict(dropped),
            "generated_columns": list(all_columns),
            "groups": {name: list(members) for name, members in groups_kept.items()},
            "design_signature": _design_signature(features, columns),
            "baseline": baseline_out.to_dict(),
        }
    )
    return TemporalFamilyDesign(
        spec=spec,
        config=cfg,
        features=features,
        columns=columns,
        groups=groups_kept,
        parents=parents_kept,
        references=references,
        baseline=baseline_out,
        metadata=metadata,
        dropped=dropped,
    )


def design(
    frame: pd.DataFrame,
    spec: TemporalSpec,
    baseline: Optional[TemporalBaseline | Mapping[str, Any]] = None,
    *,
    config: Optional[TemporalDesignConfig] = None,
) -> pd.DataFrame:
    """Reference-style feature DataFrame builder.

    Returns the deterministic feature matrix as a DataFrame.  Use
    :func:`build_temporal_design` for the production object with metadata,
    parent terms and rank handling.
    """
    if not isinstance(spec, TemporalSpec):
        raise TypeError("spec must be a TemporalSpec")
    cfg = config if config is not None else TemporalDesignConfig()
    features, _, _, _, _, _ = _build_feature_frame(frame, spec, cfg, baseline)
    return features


def _temporal_spec(
    general: str = "fourier",
    *,
    order: int = 2,
    calendar: str = "weekday",
    event: str = "phases",
    interaction: str = "none",
    heterogeneity: str = "none",
) -> TemporalSpec:
    return TemporalSpec(
        general=general,
        order=order,
        calendar=calendar,
        event=event,
        interaction=interaction,
        heterogeneity=heterogeneity,
    )


def _unique_specs(specs: Iterable[TemporalSpec]) -> list[TemporalSpec]:
    unique: list[TemporalSpec] = []
    seen: set[str] = set()
    for spec in specs:
        key = spec.canonical_hash()
        if key not in seen:
            seen.add(key)
            unique.append(spec)
    return unique


_EXTRA_INTERACTION_SPECS = {
    "road_class_phase": _temporal_spec(interaction="road_class_phase"),
    "speed_limit_postgame": _temporal_spec(
        interaction="speed_limit_postgame"
    ),
}


_INTERACTION_SPECS = {
    "distance_phase": _temporal_spec(interaction="distance_phase"),
    "lanes_clock": _temporal_spec(interaction="lanes_clock"),
    **_EXTRA_INTERACTION_SPECS,
}


_BASE_CANDIDATE_SPECS = (
    _temporal_spec("none", order=1, calendar="none", event="none"),
    _temporal_spec(order=1, event="none"),
    _temporal_spec(event="none"),
    _temporal_spec("hour_dummies", order=1, event="none"),
    _temporal_spec(order=1),
    _temporal_spec(),
    _temporal_spec(event="relative_linear"),
)


_CANDIDATE_SPECS = (
    *_BASE_CANDIDATE_SPECS,
    _INTERACTION_SPECS["distance_phase"],
    _INTERACTION_SPECS["lanes_clock"],
)


_PIECEWISE_SPEC = _temporal_spec(event="piecewise")


_EXTENDED_HETEROGENEITY_SPECS = tuple(
    _temporal_spec(heterogeneity=heterogeneity)
    for heterogeneity in (
        "grouped",
        "segment_effects",
        "random_coefficients",
    )
)


_DEFAULT_BASE_SPECS = (*_BASE_CANDIDATE_SPECS, _PIECEWISE_SPEC)


_GROUPED_DEFAULT_SPEC = _temporal_spec(
    order=1,
    calendar="none",
    event="none",
    heterogeneity="grouped",
)


_SEGMENT_DEFAULT_SPEC = _temporal_spec(
    "none",
    order=1,
    calendar="none",
    event="phases",
    heterogeneity="segment_effects",
)


_SEGMENT_EVENT_SPEC = _temporal_spec(
    order=2, calendar="weekday", event="phases", heterogeneity="segment_event"
)


_RANDOM_DEFAULT_SPEC = _temporal_spec(
    "none",
    order=1,
    calendar="none",
    event="phases",
    heterogeneity="random_coefficients",
)


def candidates() -> list[TemporalSpec]:
    """Reference candidate list of grouped temporal-family decisions."""
    return list(_CANDIDATE_SPECS)


def extended_candidates(
    *, include_heterogeneity: bool = True
) -> list[TemporalSpec]:
    """Production candidate list including piecewise and extended families."""
    specs = [*_CANDIDATE_SPECS, _PIECEWISE_SPEC]
    specs.extend(_EXTRA_INTERACTION_SPECS.values())
    if include_heterogeneity:
        specs.extend(_EXTENDED_HETEROGENEITY_SPECS)
    return _unique_specs(specs)


def temporal_neighbours(spec: TemporalSpec) -> list[TemporalSpec]:
    """Return valid one-group perturbations of ``spec``.

    Each returned specification differs in exactly one semantic group.  Invalid
    parent/child combinations are skipped rather than silently fixed, and
    every neighbour has a distinct canonical hash.
    """
    if not isinstance(spec, TemporalSpec):
        raise TypeError("spec must be a TemporalSpec")
    spec.validate()
    base_hash = spec.canonical_hash()
    general_options = (
        ("none", 1),
        ("hour_dummies", 1),
        ("fourier", 1),
        ("fourier", 2),
        ("fourier", 3),
    )
    proposals: list[TemporalSpec] = []

    def _add(**changes: Any) -> None:
        # Replacing a parent family can make a retained interaction invalid
        # (for example road_class_phase requires event='phases').  Skip that
        # proposal instead of aborting the whole neighbour list.
        try:
            proposals.append(replace(spec, **changes))
        except ValueError:
            pass

    for general, order in general_options:
        _add(general=general, order=order)
    for value in CALENDAR_FAMILIES:
        _add(calendar=value)
    for value in EVENT_FAMILIES:
        _add(event=value)
    for value in INTERACTION_FAMILIES:
        _add(interaction=value)
    for value in HETEROGENEITY_FAMILIES:
        _add(heterogeneity=value)
    unique: list[TemporalSpec] = []
    seen: set[str] = {base_hash}
    for proposal in proposals:
        try:
            proposal.validate()
        except ValueError:
            continue
        key = proposal.canonical_hash()
        if key in seen:
            continue
        seen.add(key)
        unique.append(proposal)
    return unique


def default_temporal_specs(
    frame: pd.DataFrame,
    *,
    fixture_col: str = "fixture_id",
    segment_col: Optional[str] = "segment_id",
    group_col: Optional[str] = None,
    config: Optional[TemporalDesignConfig] = None,
) -> list[TemporalSpec]:
    """Return the default candidate inventory for the available columns.

    The default includes the spatial-only baseline, general clock/calendar
    families, event families and conditional interactions.  It also includes
    segment-effect and random-coefficient variants with compact designs.
    Grouped coefficients are included only when at least eight groups exist,
    so a two-fold split leaves at least four groups per training fold.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    cfg = config if config is not None else TemporalDesignConfig()
    specs = list(_DEFAULT_BASE_SPECS)
    interaction_columns = {
        "distance_phase": cfg.distance_col,
        "lanes_clock": cfg.lanes_col,
        "road_class_phase": cfg.road_class_col,
        "speed_limit_postgame": cfg.speed_limit_col,
    }
    for interaction, column in interaction_columns.items():
        if column in frame.columns:
            specs.append(_INTERACTION_SPECS[interaction])

    group_column = group_col or fixture_col
    if (
        group_column in frame.columns
        and frame[group_column].nunique(dropna=True) >= 8
    ):
        specs.append(_GROUPED_DEFAULT_SPEC)
    if (
        segment_col is not None
        and segment_col in frame.columns
        and frame[segment_col].nunique(dropna=True) >= 2
    ):
        specs.append(_SEGMENT_DEFAULT_SPEC)
        if cfg.relative_hour_col in frame.columns and _ordinary_rows(frame, cfg)[0].any():
            specs.append(_SEGMENT_EVENT_SPEC)
    specs.append(_RANDOM_DEFAULT_SPEC)
    return _unique_specs(specs)
