"""Separable general, event-relative and segment-varying temporal families.

This module integrates the temporal handoff design with MetaCountRegressor's
production count-model path.  It builds deterministic design matrices for
separable temporal decisions, then fits and compares candidate specifications
through :class:`metacountregressor.ExperimentBuilder` with fixture-disjoint
held-out predictions.

The temporal decisions are explicit and independently selectable:

* ``general`` -- none, hour-of-day dummies, or Fourier order 1..3.
* ``calendar`` -- none or weekday indicators.
* ``event`` -- none, event phases, linear relative time, or piecewise relative
  time.  Event phases use ``pre_game`` and ``post_game`` indicators with the
  in-game period as reference.
* ``interaction`` -- none, distance-by-phase, lanes-by-clock,
  road-class-by-phase, or speed-limit-by-postgame.
* ``heterogeneity`` -- none, grouped coefficients, segment effects, or random
  coefficients.  These are fitted as fixed, grouped, or random terms by the
  existing count-model likelihood.

The design builder records parent terms and reference levels.  The search
rejects invalid specifications, duplicate canonical specifications and
equivalent (aliased) design matrices.  It caches estimates and aligns warm
starts by coefficient name.  All synthetic examples in the test suite are
clearly labelled as synthetic.

Downstream comparison boundary
------------------------------
:func:`compare_temporal_forecast_surfaces` compares exported
``fixture_id, segment_id, bin`` forecast surfaces with one fixed,
deterministic decision rule.  It fixes the post network, shift length, travel
rule, squad size and objective weights across surfaces.  It is not a MIP
solver.  A full MIP model needs external post-network, shift, travel and
optimizer inputs, so it remains downstream of MetaCount; MetaCount owns the
count-model fit and forecast export.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

try:
    from .experiment_package import ExperimentBuilder
    from .main_hpc import predict_model
    from .main_hpc_lc_patch import (
        ModelSpec,
        build_model_from_manual_spec,
        build_param_index,
    )
    from .nb_parameterization import nb2_dispersion
    from .validation import ValidationFolds, make_folds
except ImportError:  # flat module imports
    from experiment_package import ExperimentBuilder
    from main_hpc import predict_model
    from main_hpc_lc_patch import (
        ModelSpec,
        build_model_from_manual_spec,
        build_param_index,
    )
    from nb_parameterization import nb2_dispersion
    from validation import ValidationFolds, make_folds

__all__ = [
    "GENERAL_FAMILIES",
    "CALENDAR_FAMILIES",
    "EVENT_FAMILIES",
    "INTERACTION_FAMILIES",
    "HETEROGENEITY_FAMILIES",
    "TemporalBaseline",
    "TemporalDesignConfig",
    "TemporalFamilyDesign",
    "TemporalSpec",
    "TemporalModelHistory",
    "TemporalSearchResult",
    "TemporalFittedModel",
    "build_temporal_design",
    "candidates",
    "compare_temporal_forecast_surfaces",
    "compare_temporal_model_surfaces",
    "default_temporal_specs",
    "design",
    "export_segment_bin_predictions",
    "extended_candidates",
    "fit_temporal_model",
    "fit_temporal_search",
    "temporal_neighbours",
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
_MODEL_ROOT = "__temporal_row_id__"
_LOG_EXPOSURE = "__temporal_log_exposure__"
_COUNT_FAMILIES = ("poisson", "nb", "nb1")
_NB_FAMILIES = ("nb", "nb1")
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
    enter the count model.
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
        )


@dataclass(frozen=True)
class TemporalDesignConfig:
    """Column mapping and event-relative threshold for a temporal design."""

    hour_col: str = "hour_of_day"
    weekday_col: str = "weekday"
    relative_hour_col: str = "relative_hour"
    distance_col: str = "stadium_distance"
    lanes_col: str = "lanes"
    road_class_col: str = "road_class"
    speed_limit_col: str = "speed_limit"
    post_start_hour: float = 2.0

    def __post_init__(self) -> None:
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
    relative = _numeric_column(
        frame, config.relative_hour_col, context="temporal design"
    )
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
    metadata: dict[str, Any] = {
        "spec": spec.to_dict(),
        "config": config.to_dict(),
        "external_parents": external_parents,
    }

    if spec.general == "fourier":
        for order in range(1, spec.order + 1):
            angle = 2.0 * np.pi * order * hour / 24.0
            sin_name = f"clock_sin_{order}"
            cos_name = f"clock_cos_{order}"
            features[sin_name] = np.sin(angle).astype(float)
            features[cos_name] = np.cos(angle).astype(float)
            groups["general"].extend([sin_name, cos_name])
    elif spec.general == "hour_dummies":
        hour_index = np.floor(hour).astype(int)
        for level in range(24):
            if level == hour_ref:
                continue
            name = f"hour_{level}"
            features[name] = (hour_index == level).astype(float)
            groups["general"].append(name)
        external_parents["hour"] = (config.hour_col,)

    if spec.calendar == "weekday":
        for level in range(7):
            if level == weekday_ref:
                continue
            name = f"weekday_{level}"
            features[name] = (weekday_int == level).astype(float)
            groups["calendar"].append(name)

    phase_arrays: dict[str, np.ndarray] = {}
    if spec.event == "phases":
        pre = (relative < 0.0).astype(float)
        post = (relative >= config.post_start_hour).astype(float)
        phase_arrays = {"pre": pre, "post": post}
        features["pre_game"] = pre
        features["post_game"] = post
        groups["event"].extend(["pre_game", "post_game"])
    elif spec.event == "relative_linear":
        features["relative_hour"] = relative.astype(float)
        groups["event"].append("relative_hour")
    elif spec.event == "piecewise":
        pre_basis = np.minimum(relative, 0.0)
        during_basis = np.clip(relative, 0.0, config.post_start_hour)
        post_basis = np.maximum(relative - config.post_start_hour, 0.0)
        for name, values in (
            ("event_piecewise_pre", pre_basis),
            ("event_piecewise_during", during_basis),
            ("event_piecewise_post", post_basis),
        ):
            features[name] = values.astype(float)
            groups["event"].append(name)
        external_parents["event_piecewise"] = (
            config.relative_hour_col,
            config.post_start_hour,
        )

    def add_numeric_phase_terms(prefix: str, values: np.ndarray) -> None:
        for suffix, phase_name in _PHASE_TERMS:
            name = f"{prefix}_{suffix}"
            features[name] = (values * phase_arrays[suffix]).astype(float)
            groups["interaction"].append(name)
            parents[name] = (phase_name,)

    if spec.interaction == "distance_phase":
        distance = _numeric_column(
            frame, config.distance_col, context="distance_phase interaction"
        )
        add_numeric_phase_terms("distance", distance)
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
            add_numeric_phase_terms("road_class", road_class)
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
            base = TemporalBaseline(
                hour_reference=base.hour_reference,
                weekday_reference=base.weekday_reference,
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
                for suffix, phase_name in _PHASE_TERMS:
                    name = f"{main}_{suffix}"
                    features[name] = (
                        indicator.to_numpy(float) * phase_arrays[suffix]
                    )
                    groups["interaction"].append(name)
                    parents[name] = (main, phase_name)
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
        external_parents[config.speed_limit_col] = (
            config.speed_limit_col,
        )

    references = {
        "hour_reference": hour_ref,
        "weekday_reference": weekday_ref,
        "road_class_reference": base.road_class_reference,
        "road_class_levels": tuple(base.road_class_levels),
        "post_start_hour": float(config.post_start_hour),
        "phase_reference": "in_game",
        "phase_levels": ("pre_game", "in_game", "post_game"),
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


def build_temporal_design(
    frame: pd.DataFrame,
    spec: TemporalSpec,
    config: Optional[TemporalDesignConfig] = None,
    *,
    baseline: Optional[TemporalBaseline | Mapping[str, Any]] = None,
    drop_constant: bool = True,
    check_rank: bool = True,
) -> TemporalFamilyDesign:
    """Build a production temporal design with metadata and rank handling."""
    if not isinstance(spec, TemporalSpec):
        raise TypeError("spec must be a TemporalSpec")
    cfg = config if config is not None else TemporalDesignConfig()
    features, groups, parents, references, baseline_out, metadata = (
        _build_feature_frame(frame, spec, cfg, baseline)
    )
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
    proposals = [
        replace(spec, general=general, order=order)
        for general, order in general_options
    ]
    proposals.extend(replace(spec, calendar=value) for value in CALENDAR_FAMILIES)
    proposals.extend(replace(spec, event=value) for value in EVENT_FAMILIES)
    proposals.extend(
        replace(spec, interaction=value) for value in INTERACTION_FAMILIES
    )
    proposals.extend(
        replace(spec, heterogeneity=value) for value in HETEROGENEITY_FAMILIES
    )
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


# ---------------------------------------------------------------------------
# Production count-model fitting, search and history
# ---------------------------------------------------------------------------


@dataclass
class WarmStartState:
    """Internal coefficient state for warm starts and prediction."""

    temporal_spec: TemporalSpec
    model_spec: Any
    param_index: dict[str, Any]
    params: np.ndarray
    manual_spec: dict[str, Any]
    feature_terms: tuple[str, ...]
    family: str
    baseline: TemporalBaseline
    fit_summary: dict[str, Any] = field(default_factory=dict)


def _serialise_warm_state(state: WarmStartState) -> dict[str, Any]:
    return {
        "temporal_spec": state.temporal_spec.to_dict(),
        "model_spec": _json_safe(asdict(state.model_spec)),
        "param_index": _json_safe(state.param_index),
        "params": [float(value) for value in np.asarray(state.params).reshape(-1)],
        "manual_spec": _json_safe(state.manual_spec),
        "feature_terms": list(state.feature_terms),
        "family": state.family,
        "baseline": state.baseline.to_dict(),
        "fit_summary": _json_safe(state.fit_summary),
    }


def _deserialise_warm_state(payload: Mapping[str, Any]) -> WarmStartState:
    model_payload = dict(payload["model_spec"])
    return WarmStartState(
        temporal_spec=TemporalSpec.from_dict(payload["temporal_spec"]),
        model_spec=ModelSpec(**model_payload),
        param_index=dict(payload.get("param_index", {})),
        params=np.asarray(payload.get("params", []), dtype=float),
        manual_spec=dict(payload.get("manual_spec", {})),
        feature_terms=tuple(payload.get("feature_terms", ())),
        family=str(payload.get("family", "poisson")),
        baseline=TemporalBaseline.from_mapping(
            payload.get("baseline", {})
        ),
        fit_summary=dict(payload.get("fit_summary", {})),
    )


@dataclass
class TemporalFittedModel:
    """A temporal count model fitted through the production likelihood."""

    state: WarmStartState
    design: TemporalFamilyDesign
    config: TemporalDesignConfig
    outcome_col: str
    exposure_col: Optional[str]
    base_terms: tuple[str, ...]
    fixture_col: str
    segment_col: Optional[str]
    group_col: Optional[str]
    R: int
    model_hash: str

    @property
    def spec(self) -> TemporalSpec:
        return self.state.temporal_spec

    @property
    def model_spec(self) -> Any:
        return self.state.model_spec

    @property
    def params(self) -> np.ndarray:
        return self.state.params

    @property
    def fit_summary(self) -> dict[str, Any]:
        return self.state.fit_summary

    @property
    def baseline(self) -> TemporalBaseline:
        return self.state.baseline

    @property
    def selected_groups(self) -> dict[str, list[str]]:
        return {
            name: list(members)
            for name, members in self.design.groups.items()
        }

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict expected counts on a row-level forecast frame."""
        design = build_temporal_design(
            frame,
            self.spec,
            self.config,
            baseline=self.baseline,
            drop_constant=False,
            check_rank=False,
        )
        return _predict_from_state(
            self.state,
            design,
            frame,
            outcome_col=self.outcome_col,
            exposure_col=self.exposure_col,
            row_id_col=_MODEL_ROOT,
            R=self.R,
        )

    def predict_interval(
        self,
        frame: pd.DataFrame,
        *,
        level: float = 0.90,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return observation-level predictive intervals for counts."""
        return _predictive_interval(self.predict(frame), self.state, level=level)


class TemporalModelHistory:
    """Persistent model-history cache for temporal candidate estimates."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []
        self.hits = 0
        self.misses = 0
        self.selected_model_hash: Optional[str] = None
        self._cache: dict[str, int] = {}
        self._states: dict[int, WarmStartState] = {}
        self._predictions: dict[str, pd.Series] = {}
        self._context_states: dict[str, list[int]] = {}

    def add(
        self,
        record: Mapping[str, Any],
        *,
        state: Optional[WarmStartState] = None,
        predictions: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        stored = dict(record)
        stored["record_id"] = len(self.records)
        self.records.append(stored)
        if state is not None:
            self._store_state(stored["record_id"], state)
            cache_key = stored.get("cache_key")
            # Only successful fits with a stored state are reusable.
            if cache_key is not None:
                self._cache[str(cache_key)] = stored["record_id"]
                if predictions is not None:
                    self._store_predictions(cache_key, predictions)
        return stored

    def _store_state(self, record_id: int, state: WarmStartState) -> None:
        self._states[record_id] = state
        context = str(self.records[record_id].get("warm_context", ""))
        self._context_states.setdefault(context, []).append(record_id)

    def _store_predictions(
        self, cache_key: Any, predictions: pd.Series
    ) -> None:
        self._predictions[str(cache_key)] = predictions.copy()

    def get(self, cache_key: str) -> Optional[dict[str, Any]]:
        record_id = self._cache.get(str(cache_key))
        if record_id is None:
            return None
        record = dict(self.records[record_id])
        record["cache_hit"] = True
        self.hits += 1
        return record

    def get_state(self, cache_key: str) -> Optional[WarmStartState]:
        record_id = self._cache.get(str(cache_key))
        if record_id is None:
            return None
        return self._states.get(record_id)

    def get_predictions(self, cache_key: str) -> Optional[pd.Series]:
        predictions = self._predictions.get(str(cache_key))
        return None if predictions is None else predictions.copy()

    def add_rejected(self, spec: TemporalSpec, reason: str, **extra: Any) -> None:
        entry = {
            "spec": spec.to_dict(),
            "spec_hash": spec.canonical_hash(),
            "reason": reason,
        }
        entry.update(extra)
        self.rejected.append(_json_safe(entry))

    def find_warm_state(
        self, warm_context: str, feature_terms: Sequence[str]
    ) -> Optional[WarmStartState]:
        target = set(feature_terms)
        best: Optional[WarmStartState] = None
        best_score: tuple[int, int] = (-1, -1)
        for record_id in self._context_states.get(str(warm_context), []):
            state = self._states.get(record_id)
            if state is None:
                continue
            previous = set(state.feature_terms)
            overlap = len(previous & target)
            if overlap == 0:
                continue
            subset = int(previous <= target)
            score = (subset, overlap)
            if score > best_score:
                best_score = score
                best = state
        return best

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        predictions = [
            {
                "cache_key": cache_key,
                "index": _json_safe(list(series.index.tolist())),
                "values": _json_safe(series.to_numpy().tolist()),
                "name": _json_safe(series.name),
            }
            for cache_key, series in self._predictions.items()
        ]
        payload = _json_safe(
            {
                "schema": "temporal_history_v1",
                "records": self.records,
                "rejected": self.rejected,
                "hits": self.hits,
                "misses": self.misses,
                "selected_model_hash": self.selected_model_hash,
                "states": {
                    str(record_id): _serialise_warm_state(state)
                    for record_id, state in self._states.items()
                },
                "predictions": predictions,
            }
        )
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TemporalModelHistory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        history = cls()
        raw_records = list(payload.get("records", []))
        for index, record in enumerate(raw_records):
            stored = dict(record)
            stored["record_id"] = index
            history.records.append(stored)
        history.rejected = list(payload.get("rejected", []))
        history.hits = int(payload.get("hits", 0))
        history.misses = int(payload.get("misses", 0))
        history.selected_model_hash = payload.get("selected_model_hash")

        history._states = {}
        history._context_states = {}
        for record_id_text, state_payload in (
            payload.get("states", {}) or {}
        ).items():
            record_id = int(record_id_text)
            if not 0 <= record_id < len(history.records):
                continue
            history._store_state(
                record_id, _deserialise_warm_state(state_payload)
            )

        history._predictions = {}
        for entry in payload.get("predictions", []) or []:
            values = list(entry.get("values", []))
            index_values = entry.get("index")
            if index_values is None:
                index_values = list(range(len(values)))
            history._store_predictions(
                entry["cache_key"],
                pd.Series(
                    values,
                    index=pd.Index(index_values),
                    name=entry.get("name"),
                ),
            )

        history._cache = {}
        for index, record in enumerate(history.records):
            cache_key = record.get("cache_key")
            if cache_key is None or record.get("fit_status") != "ok":
                continue
            if index not in history._states:
                continue
            if (
                record.get("role") == "fold"
                and str(cache_key) not in history._predictions
            ):
                continue
            history._cache[str(cache_key)] = index
        return history


@dataclass
class TemporalSearchResult:
    """Candidate comparison result for one outcome."""

    outcome_col: str
    selected_spec: TemporalSpec
    selected_model_hash: str
    records: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    history: TemporalModelHistory
    folds: Optional[ValidationFolds]
    fitted_model: Optional[TemporalFittedModel]
    held_out_predictions: dict[str, pd.Series] = field(default_factory=dict)
    selected_groups: dict[str, list[str]] = field(default_factory=dict)
    candidate_inventory: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        rows = []
        for record in self.records:
            row = {
                key: value
                for key, value in record.items()
                if not str(key).startswith("_")
                and key not in (
                    "folds",
                    "warm_start_matched_terms",
                    "warm_start_new_terms_zeroed",
                )
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def _require_fitted_model(self) -> TemporalFittedModel:
        if self.fitted_model is None:
            raise RuntimeError(
                "The search result has no refitted model; enable refit=True."
            )
        return self.fitted_model

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self._require_fitted_model().predict(frame)

    def predict_interval(
        self, frame: pd.DataFrame, *, level: float = 0.90
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._require_fitted_model().predict_interval(
            frame, level=level
        )


def _validate_outcome_and_exposure(
    frame: pd.DataFrame,
    outcome_col: str,
    exposure_col: Optional[str],
    *,
    fork: str = "fit",
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if fork == "fit" and frame.empty:
        raise ValueError("frame is empty")
    if outcome_col not in frame.columns:
        if fork == "fit":
            raise ValueError(f"frame is missing outcome column {outcome_col!r}")
        y = np.zeros(len(frame), dtype=float)
    else:
        y = pd.to_numeric(frame[outcome_col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError(f"outcome column {outcome_col!r} has non-finite values")
        if (y < 0).any() or not np.allclose(y, np.round(y)):
            raise ValueError(
                f"outcome column {outcome_col!r} must contain non-negative integers"
            )
    if exposure_col is None:
        exposure = np.ones(len(frame), dtype=float)
    else:
        if exposure_col not in frame.columns:
            raise ValueError(
                f"frame is missing exposure column {exposure_col!r}"
            )
        exposure = pd.to_numeric(
            frame[exposure_col], errors="raise"
        ).to_numpy(dtype=float)
        if not np.isfinite(exposure).all():
            raise ValueError(
                f"exposure column {exposure_col!r} has non-finite values"
            )
        if (exposure < 0).any():
            raise ValueError(
                f"exposure column {exposure_col!r} has negative values"
            )
        zero = exposure == 0.0
        if (y[zero] > 0).any():
            raise ValueError(
                "zero-exposure rows must have zero outcome; "
                "exposure zero cannot produce positive counts"
            )
    return y, exposure


def _augment_frame(
    frame: pd.DataFrame,
    design: TemporalFamilyDesign,
    *,
    outcome_col: str,
    exposure: np.ndarray,
    row_id_col: str,
    zero_outcome_placeholder: bool = False,
) -> pd.DataFrame:
    work = frame.reset_index(drop=True).copy()
    work[row_id_col] = np.arange(len(work), dtype=int)
    for column in design.columns:
        work[column] = design.features[column].to_numpy(dtype=float)
    positive_exposure = np.where(exposure > 0, exposure, 1.0)
    work[_LOG_EXPOSURE] = np.where(
        exposure > 0, np.log(positive_exposure), 0.0
    )
    if zero_outcome_placeholder:
        work[outcome_col] = 0.0
    return work


def _build_manual_spec(
    *,
    design_columns: Sequence[str],
    base_terms: Sequence[str],
    temporal_spec: TemporalSpec,
    family: str,
    group_id_col: Optional[str],
) -> dict[str, Any]:
    if temporal_spec.heterogeneity == "none":
        fixed = list(base_terms) + list(design_columns)
        grouped: list[str] = []
        random_terms: list[str] = []
    elif temporal_spec.heterogeneity in ("grouped", "segment_effects"):
        fixed = list(base_terms)
        grouped = [f"{column}:normal" for column in design_columns]
        random_terms = []
    elif temporal_spec.heterogeneity == "random_coefficients":
        fixed = list(base_terms)
        grouped = []
        random_terms = [f"{column}:normal" for column in design_columns]
    else:  # pragma: no cover - guarded by TemporalSpec.validate
        raise ValueError(f"unknown heterogeneity {temporal_spec.heterogeneity!r}")
    return {
        "fixed_terms": fixed,
        "rdm_terms": random_terms,
        "grouped_terms": grouped,
        "dispersion": 1 if family in _NB_FAMILIES else 0,
        "group_id_col": group_id_col,
    }


def _heterogeneity_group_column(
    temporal_spec: TemporalSpec,
    *,
    fixture_col: str,
    segment_col: Optional[str],
    group_col: Optional[str],
) -> Optional[str]:
    if temporal_spec.heterogeneity == "grouped":
        return group_col or fixture_col
    if temporal_spec.heterogeneity == "segment_effects":
        if segment_col is None:
            raise ValueError(
                "segment_effects requires segment_col to be set"
            )
        return segment_col
    return None


def _frame_fingerprint(
    frame: pd.DataFrame, columns: Sequence[str]
) -> str:
    selected_columns = [
        column for column in columns if column in frame.columns
    ]
    if not selected_columns:
        return _stable_hash({"rows": int(len(frame)), "columns": []})
    data = frame[selected_columns].reset_index(drop=True)
    hashed_rows = pd.util.hash_pandas_object(data, index=False).to_numpy()
    digest = hashlib.sha256()
    digest.update(
        json.dumps(selected_columns, separators=(",", ":")).encode("utf-8")
    )
    digest.update(hashed_rows.tobytes())
    return digest.hexdigest()


def _warm_context_payload(
    *,
    train_fingerprint: str,
    outcome_col: str,
    exposure_col: Optional[str],
    family: str,
    base_terms: Sequence[str],
    design_config: TemporalDesignConfig,
    group_id_col: Optional[str],
) -> dict[str, Any]:
    return {
        "train_fingerprint": train_fingerprint,
        "outcome": outcome_col,
        "exposure": exposure_col or "none",
        "family": family,
        "base_terms": list(base_terms),
        "design_config": design_config.to_dict(),
        "heterogeneity_group": group_id_col or "none",
    }


def _align_warm_start(
    previous: WarmStartState,
    *,
    frame: pd.DataFrame,
    manual_spec: Mapping[str, Any],
    outcome_col: str,
    row_id_col: str,
    R: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    _, new_spec = build_model_from_manual_spec(
        df=frame,
        manual_spec=dict(manual_spec),
        id_col=row_id_col,
        y_col=outcome_col,
        offset_col=_LOG_EXPOSURE,
        R=R,
        standardize=False,
    )
    new_index = build_param_index(new_spec)
    init = np.zeros(int(new_index["total_params"]), dtype=float)
    prev_index = previous.param_index
    prev_spec = previous.model_spec
    prev_params = np.asarray(previous.params, dtype=float)
    matched: list[str] = []
    new_terms: list[str] = []

    def copy_named_block(
        prev_names: Sequence[str],
        prev_range: Optional[tuple[int, int]],
        new_names: Sequence[str],
        new_range: Optional[tuple[int, int]],
        *,
        label: str,
    ) -> None:
        if prev_range is None or new_range is None:
            return
        start_prev, _ = prev_range
        start_new, _ = new_range
        previous_map = {
            str(name): float(prev_params[start_prev + offset])
            for offset, name in enumerate(prev_names)
        }
        for offset, name in enumerate(new_names):
            name = str(name)
            if name in previous_map:
                init[start_new + offset] = previous_map[name]
                matched.append(f"{label}:{name}")
            else:
                new_terms.append(f"{label}:{name}")

    blocks = (
        ("fixed", "fixed_names", "fixed"),
        ("rdm_mean", "random_ind_names", "ind_mean"),
        ("rdm_sd", "random_ind_names", "ind_sd"),
        ("group_mean", "grouped_names", "group_mean"),
        ("group_sd", "grouped_names", "group_sd"),
    )
    for label, names_attr, index_key in blocks:
        copy_named_block(
            getattr(prev_spec, names_attr, ()),
            prev_index.get(index_key),
            getattr(new_spec, names_attr, ()),
            new_index.get(index_key),
            label=label,
        )
    if (
        "dispersion" in prev_index
        and "dispersion" in new_index
        and str(getattr(prev_spec, "model", "")) == str(
            getattr(new_spec, "model", "")
        )
    ):
        init[int(new_index["dispersion"])] = float(
            prev_params[int(prev_index["dispersion"])]
        )
        matched.append("dispersion")
    elif "dispersion" in new_index:
        new_terms.append("dispersion")
    report = {
        "used": True,
        "matched_terms": matched,
        "new_terms_zeroed": new_terms,
        "source_temporal_spec": previous.temporal_spec.to_dict(),
    }
    return init, report


def _count_deviance(
    y: np.ndarray,
    mu: np.ndarray,
    *,
    family: str,
    alpha: float = 0.0,
) -> float:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    positive = y > 0
    contribution = np.zeros_like(y, dtype=float)
    contribution[positive] = y[positive] * np.log(y[positive] / mu[positive])
    if family == "nb" and alpha > 1e-10:
        term = (y + 1.0 / alpha) * np.log(
            (1.0 + alpha * y) / (1.0 + alpha * mu)
        )
        deviance = 2.0 * np.sum(contribution - term)
    elif family == "nb1" and alpha > 1e-10:
        size = mu / alpha
        term = (y + size) * np.log((y + size) / (mu + size))
        deviance = 2.0 * np.sum(contribution - term)
    else:
        deviance = 2.0 * np.sum(contribution - (y - mu))
    return float(deviance)


def _fit_alpha_from_state(state: WarmStartState) -> float:
    dispersion = state.param_index.get("dispersion")
    model_name = str(getattr(state.model_spec, "model", "")).lower()
    if dispersion is None or model_name not in _NB_FAMILIES:
        return 0.0
    raw = float(state.params[int(dispersion)])
    if model_name == "nb":
        return float(nb2_dispersion(raw))
    return float(np.exp(np.clip(raw, -20.0, 20.0)))


def _predictive_interval(
    mean: np.ndarray,
    state: WarmStartState,
    *,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < float(level) < 1.0:
        raise ValueError("level must be between 0 and 1")
    mean = np.maximum(np.asarray(mean, dtype=float), 0.0)
    alpha_quantile = (1.0 - float(level)) / 2.0
    model_name = str(getattr(state.model_spec, "model", "")).lower()
    alpha = _fit_alpha_from_state(state)
    if model_name in _NB_FAMILIES and alpha > 1e-10:
        positive_mean = np.maximum(mean, 1e-12)
        if model_name == "nb":
            # NB2: Var = mu + alpha * mu^2, size = 1 / alpha.
            size = 1.0 / alpha
            probability = size / (size + positive_mean)
        else:
            # NB1: Var = mu * (1 + alpha), size = mu / alpha,
            # p = 1 / (1 + alpha).  Do not use the NB2 size formula.
            size = positive_mean / alpha
            probability = 1.0 / (1.0 + alpha)
        lower = scipy_stats.nbinom.ppf(alpha_quantile, size, probability)
        upper = scipy_stats.nbinom.ppf(1.0 - alpha_quantile, size, probability)
    else:
        lower = scipy_stats.poisson.ppf(alpha_quantile, mean)
        upper = scipy_stats.poisson.ppf(1.0 - alpha_quantile, mean)
    lower = np.nan_to_num(lower, nan=0.0)
    upper = np.nan_to_num(upper, nan=0.0)
    zero = mean <= 0.0
    lower = np.where(zero, 0.0, lower)
    upper = np.where(zero, 0.0, upper)
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def _predict_from_state(
    state: WarmStartState,
    design: TemporalFamilyDesign,
    frame: pd.DataFrame,
    *,
    outcome_col: str,
    exposure_col: Optional[str],
    row_id_col: str,
    R: int,
) -> np.ndarray:
    _, exposure = _validate_outcome_and_exposure(
        frame, outcome_col, exposure_col, fork="predict"
    )
    work = _augment_frame(
        frame,
        design,
        outcome_col=outcome_col,
        exposure=exposure,
        row_id_col=row_id_col,
        zero_outcome_placeholder=True,
    )
    manual_spec = dict(state.manual_spec)
    # A validation fold can drop a category that was present in training.
    # Add any missing generated columns from the full feature frame as zeros
    # so the fitted model contract is preserved.
    required_terms: list[str] = []
    for label in ("fixed_terms", "rdm_terms", "grouped_terms"):
        for term in manual_spec.get(label, []) or []:
            name = str(term).split(":")[0]
            if name != "__INTERCEPT__":
                required_terms.append(name)
    for term in required_terms:
        if term not in work.columns:
            if term in design.features.columns:
                work[term] = design.features[term].to_numpy(dtype=float)
            else:
                work[term] = 0.0
    group_id_col = manual_spec.get("group_id_col")
    if group_id_col is not None and group_id_col not in work.columns:
        raise ValueError(
            f"prediction frame is missing group column {group_id_col!r} "
            f"needed by heterogeneity={state.temporal_spec.heterogeneity!r}"
        )
    data, data_spec = build_model_from_manual_spec(
        df=work,
        manual_spec=manual_spec,
        id_col=row_id_col,
        y_col=outcome_col,
        offset_col=_LOG_EXPOSURE,
        R=R,
        standardize=False,
    )
    raw_prediction = predict_model(
        state.params,
        data,
        data_spec,
        level="population",
        n_draws=max(int(R), 64),
    )
    prediction = np.asarray(raw_prediction, dtype=float).reshape(-1)
    if prediction.size != len(work):
        # A panel id could produce (N, P); our helper always uses row ids.
        prediction = prediction.reshape(len(work), -1).mean(axis=1)
    prediction = np.maximum(prediction, 0.0)
    prediction[exposure == 0.0] = 0.0
    if not np.isfinite(prediction).all():
        raise RuntimeError("temporal model produced non-finite predictions")
    return prediction


def _is_convergence_failure(error: BaseException) -> bool:
    message = f"{type(error).__name__}: {error}".lower()
    return any(
        marker in message
        for marker in (
            "max iterations",
            "without convergence",
            "did not converge",
            "failed to converge",
            "convergence",
            "non-finite log-likelihood",
            "non-finite objective",
        )
    )


def _fit_manual_with_retry(
    builder: ExperimentBuilder,
    manual_spec: Mapping[str, Any],
    *,
    family: str,
    R: int,
    init_params: Optional[np.ndarray],
) -> tuple[dict[str, Any], int]:
    attempts = ((init_params, True), (None, False))
    for attempt, (attempt_init, attempt_prefit) in enumerate(attempts, start=1):
        try:
            fit = builder.fit_manual_model(
                manual_spec=dict(manual_spec),
                model=family,
                R=R,
                print_report=False,
                standardize=False,
                init_params=attempt_init,
                continuous_de_warm_start=False,
                use_prefit_start=attempt_prefit,
                use_slsqp=True,
            )
            return fit, attempt
        except Exception as fit_error:
            if attempt == 1 and _is_convergence_failure(fit_error):
                # Retry once from a fresh non-prefit start before marking the
                # candidate failed.
                continue
            raise
    raise RuntimeError("temporal fit did not run")  # pragma: no cover


_OutcomeFitResult = tuple[
    dict[str, Any],
    Optional[WarmStartState],
    TemporalFamilyDesign,
    Optional[pd.Series],
    Optional[dict[str, Any]],
]


def _fit_outcome_on_train(
    train_frame: pd.DataFrame,
    *,
    test_frame: Optional[pd.DataFrame],
    spec: TemporalSpec,
    outcome_col: str,
    exposure_col: Optional[str],
    base_terms: Sequence[str],
    fixture_col: str,
    segment_col: Optional[str],
    group_col: Optional[str],
    family: str,
    R: int,
    design_config: TemporalDesignConfig,
    history: Optional[TemporalModelHistory],
    use_cache: bool,
    warm_start: bool,
    fold_id: Optional[Hashable],
    role: str,
) -> _OutcomeFitResult:
    spec.validate()
    if family not in _COUNT_FAMILIES:
        raise ValueError("family must be 'poisson', 'nb' or 'nb1'")
    y, exposure = _validate_outcome_and_exposure(
        train_frame, outcome_col, exposure_col, fork="fit"
    )
    design = build_temporal_design(
        train_frame, spec, design_config, baseline=None
    )
    group_id_col = _heterogeneity_group_column(
        spec,
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
    )
    if group_id_col is not None and group_id_col not in train_frame.columns:
        raise ValueError(
            f"heterogeneity={spec.heterogeneity!r} needs column "
            f"{group_id_col!r} in the training frame"
        )
    train_fingerprint = _frame_fingerprint(
        train_frame, list(train_frame.columns)
    )
    warm_payload = _warm_context_payload(
        train_fingerprint=train_fingerprint,
        outcome_col=outcome_col,
        exposure_col=exposure_col,
        family=family,
        base_terms=base_terms,
        design_config=design_config,
        group_id_col=group_id_col,
    )
    warm_context = _stable_hash(warm_payload)
    cache_payload = {
        **warm_payload,
        "spec": spec.canonical_payload(),
        "test_fingerprint": (
            _frame_fingerprint(test_frame, list(test_frame.columns))
            if test_frame is not None
            else "full-fit"
        ),
        "role": role,
    }
    cache_key = _stable_hash(cache_payload)
    if use_cache and history is not None:
        cached = history.get(cache_key)
        if cached is not None:
            state = history.get_state(cache_key)
            predictions = history.get_predictions(cache_key)
            return cached, state, design, predictions, None
    if history is not None:
        history.misses += 1

    positive = exposure > 0.0
    if not positive.any():
        raise ValueError("no positive-exposure rows are available for fitting")
    fit_frame = _augment_frame(
        train_frame,
        design,
        outcome_col=outcome_col,
        exposure=exposure,
        row_id_col=_MODEL_ROOT,
    ).iloc[positive].reset_index(drop=True)
    manual_spec = _build_manual_spec(
        design_columns=design.columns,
        base_terms=base_terms,
        temporal_spec=spec,
        family=family,
        group_id_col=group_id_col,
    )
    builder = ExperimentBuilder(
        df=fit_frame,
        id_col=_MODEL_ROOT,
        y_col=outcome_col,
        offset_col=_LOG_EXPOSURE,
        group_id_col=group_id_col,
    )
    manual_spec = builder.make_manual_spec(
        fixed_terms=list(manual_spec["fixed_terms"]),
        rdm_terms=list(manual_spec["rdm_terms"]),
        grouped_terms=list(manual_spec["grouped_terms"]),
        dispersion=int(manual_spec["dispersion"]),
        latent_classes=1,
        group_id_col=group_id_col,
    )
    feature_terms = tuple(list(base_terms) + list(design.columns))
    warm_report: Optional[dict[str, Any]] = None
    init_params: Optional[np.ndarray] = None
    if warm_start and history is not None:
        previous = history.find_warm_state(warm_context, feature_terms)
        if previous is not None:
            init_params, warm_report = _align_warm_start(
                previous,
                frame=fit_frame,
                manual_spec=manual_spec,
                outcome_col=outcome_col,
                row_id_col=_MODEL_ROOT,
                R=R,
            )
    design_signature = design.signature()
    model_hash = _stable_hash(
        {
            "spec": spec.canonical_payload(),
            "design_config": design_config.to_dict(),
            "design_signature": design_signature,
            "family": family,
            "base_terms": list(base_terms),
            "heterogeneity_group": group_id_col or "none",
        }
    )
    groups_payload = {
        name: list(members) for name, members in design.groups.items()
    }
    record: dict[str, Any] = {
        "spec": spec.to_dict(),
        "spec_hash": spec.canonical_hash(),
        "model_hash": model_hash,
        "outcome": outcome_col,
        "exposure": exposure_col or "none",
        "family": family,
        "heterogeneity": spec.heterogeneity,
        "fold_id": None if fold_id is None else _json_safe(fold_id),
        "role": role,
        "cache_key": cache_key,
        "warm_context": warm_context,
        "groups": groups_payload,
        "selected_groups": {
            name: list(members)
            for name, members in groups_payload.items()
        },
        "n_features": len(design.columns),
        "dropped": dict(design.dropped),
        "design_signature": design_signature,
        "warm_started": False,
        "cache_hit": False,
        "fit_status": "failed",
        "error": None,
    }
    try:
        fit, fit_attempts = _fit_manual_with_retry(
            builder,
            manual_spec,
            family=family,
            R=R,
            init_params=init_params,
        )
        summary = dict(fit.get("summary", {}))
        loglik = float(summary.get("loglik", float("nan")))
        aic = float(summary.get("aic", float("nan")))
        bic = float(summary.get("bic", float("nan")))
        if not np.isfinite(loglik):
            raise RuntimeError("non-finite log-likelihood from temporal fit")
        raw_params = np.asarray(fit["result"].params, dtype=float).reshape(-1)
        if not np.isfinite(raw_params).all():
            raise RuntimeError("non-finite parameters from temporal fit")
        state = WarmStartState(
            temporal_spec=spec,
            model_spec=fit["spec"],
            param_index=dict(fit["param_index"]),
            params=raw_params,
            manual_spec=dict(manual_spec),
            feature_terms=feature_terms,
            family=family,
            baseline=design.baseline,
            fit_summary=summary,
        )
        record.update(
            {
                "fit_status": "ok",
                "loglik": loglik,
                "aic": aic,
                "bic": bic,
                "num_parm": int(summary.get("num_parm", raw_params.size)),
                "n_obs": int(summary.get("n_obs", len(fit_frame))),
                "n_zero_exposure_rows": int((~positive).sum()),
                "warm_started": bool(warm_report and warm_report.get("used")),
                "fit_attempts": int(fit_attempts),
                "retry_used": bool(fit_attempts > 1),
            }
        )
        if warm_report is not None:
            record["warm_start_matched_terms"] = warm_report.get(
                "matched_terms", []
            )
            record["warm_start_new_terms_zeroed"] = warm_report.get(
                "new_terms_zeroed", []
            )

        predictions: Optional[pd.Series] = None
        heldout_metrics: Optional[dict[str, Any]] = None
        if test_frame is not None:
            test_y, test_exposure = _validate_outcome_and_exposure(
                test_frame, outcome_col, exposure_col, fork="predict"
            )
            test_design = build_temporal_design(
                test_frame,
                spec,
                design_config,
                baseline=design.baseline,
                drop_constant=False,
                check_rank=False,
            )
            prediction = _predict_from_state(
                state,
                test_design,
                test_frame,
                outcome_col=outcome_col,
                exposure_col=exposure_col,
                row_id_col=_MODEL_ROOT,
                R=R,
            )
            predictions = pd.Series(
                prediction,
                index=test_frame.index,
                name="predicted_mean",
            )
            alpha = _fit_alpha_from_state(state)
            deviance = _count_deviance(
                test_y, prediction, family=family, alpha=alpha
            )
            if not np.isfinite(deviance):
                raise RuntimeError(
                    "non-finite held-out deviance from temporal fit"
                )
            predicted_total = float(np.sum(prediction))
            observed_total = float(np.sum(test_y))
            calibration = (
                observed_total / predicted_total
                if predicted_total > 0
                else float("nan")
            )
            ranking = _within_segment_ranking(
                test_frame,
                prediction,
                outcome_col=outcome_col,
                segment_col=segment_col,
                bin_col="bin",
            )
            heldout_metrics = {
                "held_out_deviance": deviance,
                "held_out_deviance_per_row": (
                    deviance / max(len(test_frame), 1)
                ),
                "calibration": calibration,
                "temporal_ranking": ranking,
                "n_test_rows": int(len(test_frame)),
            }
            record.update(heldout_metrics)
        if history is not None:
            history.add(
                record,
                state=state,
                predictions=predictions,
            )
        return record, state, design, predictions, heldout_metrics
    except Exception as exc:
        record["fit_status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        if history is not None:
            history.add(record)
        return record, None, design, None, None


@dataclass(frozen=True)
class _FitContext:
    """Common inputs for one outcome's temporal candidate fits."""

    outcome_col: str
    exposure_col: Optional[str]
    base_terms: tuple[str, ...]
    fixture_col: str
    segment_col: Optional[str]
    group_col: Optional[str]
    family: str
    R: int
    design_config: TemporalDesignConfig
    history: Optional[TemporalModelHistory]
    use_cache: bool
    warm_start: bool

    def fit(
        self,
        train_frame: pd.DataFrame,
        *,
        spec: TemporalSpec,
        test_frame: Optional[pd.DataFrame] = None,
        fold_id: Optional[Hashable] = None,
        role: str,
    ) -> _OutcomeFitResult:
        return _fit_outcome_on_train(
            train_frame,
            test_frame=test_frame,
            spec=spec,
            outcome_col=self.outcome_col,
            exposure_col=self.exposure_col,
            base_terms=self.base_terms,
            fixture_col=self.fixture_col,
            segment_col=self.segment_col,
            group_col=self.group_col,
            family=self.family,
            R=self.R,
            design_config=self.design_config,
            history=self.history,
            use_cache=self.use_cache,
            warm_start=self.warm_start,
            fold_id=fold_id,
            role=role,
        )


def _within_segment_ranking(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    *,
    outcome_col: str,
    segment_col: Optional[str],
    bin_col: str = "bin",
) -> float:
    if segment_col is None or segment_col not in frame.columns:
        return float("nan")
    if bin_col not in frame.columns:
        return float("nan")
    work = pd.DataFrame(
        {
            "segment": frame[segment_col].to_numpy(),
            "bin": frame[bin_col].to_numpy(),
            "y": pd.to_numeric(
                frame[outcome_col], errors="raise"
            ).to_numpy(dtype=float),
            "pred": np.asarray(prediction, dtype=float),
        }
    )
    grouped = (
        work.groupby(["segment", "bin"], observed=True, sort=False)[
            ["y", "pred"]
        ]
        .mean()
        .reset_index()
    )
    correlations: list[float] = []
    for _, part in grouped.groupby("segment", observed=True, sort=False):
        if len(part) < 2:
            continue
        if part["y"].nunique() < 2 or part["pred"].nunique() < 2:
            continue
        value = part["y"].corr(part["pred"], method="spearman")
        if np.isfinite(value):
            correlations.append(float(value))
    if not correlations:
        return float("nan")
    return float(np.mean(correlations))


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
    specs.append(_RANDOM_DEFAULT_SPEC)
    return _unique_specs(specs)


def _summarise_candidate(
    spec: TemporalSpec,
    fold_records: Sequence[Mapping[str, Any]],
    *,
    success: bool,
) -> dict[str, Any]:
    first = fold_records[0] if fold_records else {}
    summary: dict[str, Any] = {
        "spec": spec.to_dict(),
        "spec_hash": spec.canonical_hash(),
        "model_hash": first.get("model_hash"),
        "general": spec.general,
        "order": spec.order,
        "calendar": spec.calendar,
        "event": spec.event,
        "interaction": spec.interaction,
        "heterogeneity": spec.heterogeneity,
        "n_features": int(first.get("n_features", 0)),
        "groups": first.get("groups", {}),
        "selected_groups": first.get("selected_groups", {}),
        "dropped": first.get("dropped", {}),
        "design_signature": first.get("design_signature"),
        "cache_hits": sum(
            bool(entry.get("cache_hit")) for entry in fold_records
        ),
        "fold_ids": [entry.get("fold_id") for entry in fold_records],
        "folds": list(fold_records),
    }
    metrics: dict[str, Any] = {
        "fit_status": "failed",
        "mean_loglik": float("nan"),
        "mean_aic": float("nan"),
        "mean_bic": float("nan"),
        "held_out_deviance": float("inf"),
        "held_out_deviance_per_row": float("inf"),
        "calibration": float("nan"),
        "temporal_ranking": float("nan"),
        "warm_started": False,
        "warm_start_matched_terms": [],
        "warm_start_new_terms_zeroed": [],
    }
    if success:
        heldout_total = float(
            sum(
                float(entry.get("held_out_deviance", 0.0))
                for entry in fold_records
            )
        )
        heldout_rows = sum(
            int(entry.get("n_test_rows", 0)) for entry in fold_records
        )

        def mean_of(key: str, *, finite_only: bool = False) -> float:
            values = [
                float(entry[key])
                for entry in fold_records
                if entry.get(key) is not None
                and (not finite_only or np.isfinite(float(entry[key])))
            ]
            return float(np.mean(values)) if values else float("nan")

        metrics.update(
            {
                "fit_status": "ok",
                "mean_loglik": mean_of("loglik"),
                "mean_aic": mean_of("aic"),
                "mean_bic": mean_of("bic"),
                "held_out_deviance": heldout_total,
                "held_out_deviance_per_row": (
                    heldout_total / max(heldout_rows, 1)
                ),
                "calibration": mean_of("calibration", finite_only=True),
                "temporal_ranking": mean_of(
                    "temporal_ranking", finite_only=True
                ),
                "warm_started": any(
                    bool(entry.get("warm_started"))
                    for entry in fold_records
                ),
                "warm_start_matched_terms": [
                    term
                    for entry in fold_records
                    for term in entry.get("warm_start_matched_terms", [])
                ],
                "warm_start_new_terms_zeroed": [
                    term
                    for entry in fold_records
                    for term in entry.get("warm_start_new_terms_zeroed", [])
                ],
            }
        )
    else:
        errors = [
            entry.get("error")
            for entry in fold_records
            if entry.get("error")
        ]
        metrics["error"] = "; ".join(str(item) for item in errors)
    summary.update(metrics)
    return _json_safe(summary)


def _make_fitted_model(
    state: WarmStartState,
    design: TemporalFamilyDesign,
    *,
    config: TemporalDesignConfig,
    outcome_col: str,
    exposure_col: Optional[str],
    base_terms: Sequence[str],
    fixture_col: str,
    segment_col: Optional[str],
    group_col: Optional[str],
    R: int,
    model_hash: str,
) -> TemporalFittedModel:
    return TemporalFittedModel(
        state=state,
        design=design,
        config=config,
        outcome_col=outcome_col,
        exposure_col=exposure_col,
        base_terms=tuple(base_terms),
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        R=R,
        model_hash=model_hash,
    )


def fit_temporal_model(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: TemporalSpec,
    *,
    exposure_col: Optional[str] = None,
    base_terms: Sequence[str] = (),
    fixture_col: str = "fixture_id",
    segment_col: Optional[str] = "segment_id",
    group_col: Optional[str] = None,
    family: str = "poisson",
    R: int = 20,
    design_config: Optional[TemporalDesignConfig] = None,
    history: Optional[TemporalModelHistory] = None,
    use_cache: bool = True,
    warm_start: bool = True,
) -> TemporalFittedModel:
    """Fit one temporal specification with the production count likelihood."""
    cfg = design_config if design_config is not None else TemporalDesignConfig()
    if not isinstance(spec, TemporalSpec):
        raise TypeError("spec must be a TemporalSpec")
    if fixture_col not in frame.columns:
        raise ValueError(f"frame is missing fixture column {fixture_col!r}")
    fit_context = _FitContext(
        outcome_col=outcome_col,
        exposure_col=exposure_col,
        base_terms=tuple(base_terms),
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        family=family,
        R=R,
        design_config=cfg,
        history=history,
        use_cache=use_cache,
        warm_start=warm_start,
    )
    record, state, design, _, _ = fit_context.fit(
        frame, spec=spec, role="full-fit"
    )
    if state is None:
        raise RuntimeError(
            f"Temporal model fit failed: {record.get('error')}"
        )
    return _make_fitted_model(
        state,
        design,
        config=cfg,
        outcome_col=outcome_col,
        exposure_col=exposure_col,
        base_terms=base_terms,
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        R=R,
        model_hash=record["model_hash"],
    )


def fit_temporal_search(
    frame: pd.DataFrame,
    outcome_col: str,
    *,
    specs: Optional[Sequence[TemporalSpec]] = None,
    exposure_col: Optional[str] = None,
    base_terms: Sequence[str] = (),
    fixture_col: str = "fixture_id",
    segment_col: Optional[str] = "segment_id",
    group_col: Optional[str] = None,
    family: str = "poisson",
    R: int = 20,
    n_splits: int = 2,
    random_state: int = 0,
    folds: Optional[ValidationFolds] = None,
    design_config: Optional[TemporalDesignConfig] = None,
    history: Optional[TemporalModelHistory] = None,
    use_cache: bool = True,
    warm_start: bool = True,
    refit: bool = True,
    min_improvement: float = 1e-9,
    expand_neighbours: bool = False,
) -> TemporalSearchResult:
    """Compare temporal specifications with fixture-disjoint held-out data.

    ``specs`` defaults to :func:`default_temporal_specs`, which includes the
    spatial-only baseline, general/calendar/event families, conditional
    interactions, segment/random heterogeneity and grouped heterogeneity when
    enough groups exist.  Invalid
    specifications raise a ``ValueError``.  Duplicate canonical
    specifications and equivalent design matrices are recorded in
    ``rejected`` and are not fitted.  Set ``expand_neighbours=True`` to add
    one-group perturbations from :func:`temporal_neighbours`.  Models whose
    held-out deviance is within ``min_improvement`` of the best deviance are
    compared by complexity, so a simpler specification wins ties.
    """
    cfg = design_config if design_config is not None else TemporalDesignConfig()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not np.isfinite(float(min_improvement)) or float(min_improvement) < 0:
        raise ValueError("min_improvement must be finite and non-negative")
    if frame.empty:
        raise ValueError("frame is empty")
    if outcome_col not in frame.columns:
        raise ValueError(f"frame is missing outcome column {outcome_col!r}")
    for term in base_terms:
        if term not in frame.columns:
            raise ValueError(
                f"base term {term!r} is not a column of frame"
            )
    if fixture_col not in frame.columns:
        raise ValueError(f"frame is missing fixture column {fixture_col!r}")
    if frame[fixture_col].isna().any():
        raise ValueError(f"fixture column {fixture_col!r} has missing values")
    if history is None:
        history = TemporalModelHistory()
    working = frame.reset_index(drop=True).copy()
    # Preserve original row labels for returned held-out predictions.
    original_index = frame.index.copy()
    if folds is None:
        folds = make_folds(
            working,
            groups=working[fixture_col],
            n_splits=int(n_splits),
            random_state=random_state,
        )
    else:
        if not isinstance(folds, ValidationFolds):
            raise TypeError("folds must be a ValidationFolds instance")
        if not folds.index.equals(working.index):
            raise ValueError(
                "folds.index does not match the frame index; build folds on "
                "the frame after resetting to a RangeIndex"
            )
        for fold in folds:
            train_fixtures = set(
                working.iloc[fold.train_positions][fixture_col]
            )
            test_fixtures = set(
                working.iloc[fold.test_positions][fixture_col]
            )
            shared = train_fixtures & test_fixtures
            if shared:
                raise ValueError(
                    "fixture-disjoint folds required; shared fixtures: "
                    + ", ".join(map(str, sorted(shared)[:5]))
                )

    fit_context = _FitContext(
        outcome_col=outcome_col,
        exposure_col=exposure_col,
        base_terms=tuple(base_terms),
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        family=family,
        R=R,
        design_config=cfg,
        history=history,
        use_cache=use_cache,
        warm_start=warm_start,
    )

    if specs is None:
        candidate_specs = default_temporal_specs(
            working,
            fixture_col=fixture_col,
            segment_col=segment_col,
            group_col=group_col,
            config=cfg,
        )
    else:
        candidate_specs = list(specs)
        if not candidate_specs:
            raise ValueError("specs must contain at least one TemporalSpec")
        for spec in candidate_specs:
            if not isinstance(spec, TemporalSpec):
                raise TypeError("each spec must be a TemporalSpec")
            spec.validate()

    if expand_neighbours:
        base_specs = list(candidate_specs)
        seen_neighbour_hashes = {
            spec.canonical_hash() for spec in base_specs
        }
        for parent in base_specs:
            for proposal in temporal_neighbours(parent):
                if proposal.canonical_hash() in seen_neighbour_hashes:
                    continue
                try:
                    build_temporal_design(
                        working, proposal, cfg, baseline=None
                    )
                except ValueError:
                    # The proposal needs a column that this panel lacks.
                    continue
                seen_neighbour_hashes.add(proposal.canonical_hash())
                candidate_specs.append(proposal)

    # Sort simple candidates first so nested warm starts reuse parents.
    unique_specs: list[TemporalSpec] = []
    seen_canonical: set[str] = set()
    seen_designs: dict[str, str] = {}
    for spec in sorted(candidate_specs, key=lambda item: item.complexity_key()):
        canonical = spec.canonical_hash()
        if canonical in seen_canonical:
            history.add_rejected(spec, "duplicate_canonical_spec")
            continue
        full_design = build_temporal_design(working, spec, cfg, baseline=None)
        signature = full_design.signature()
        # Heterogeneity changes the fitted coefficient structure even when the
        # generated design matrix is the same.  Include it in the alias key.
        group_id_col = _heterogeneity_group_column(
            spec,
            fixture_col=fixture_col,
            segment_col=segment_col,
            group_col=group_col,
        )
        model_signature = _stable_hash(
            {
                "design_signature": signature,
                "heterogeneity": spec.heterogeneity,
                "heterogeneity_group": group_id_col or "none",
            }
        )
        if model_signature in seen_designs:
            history.add_rejected(
                spec,
                "duplicate_design_matrix",
                duplicate_of=seen_designs[model_signature],
                design_signature=signature,
            )
            continue
        seen_canonical.add(canonical)
        seen_designs[model_signature] = canonical
        unique_specs.append(spec)
    if not unique_specs:
        raise ValueError(
            "No valid, non-duplicate temporal specifications remain."
        )

    candidate_summaries: list[dict[str, Any]] = []
    selected_predictions: dict[str, pd.Series] = {}
    candidate_frame_rows: list[dict[str, Any]] = []
    for spec in unique_specs:
        fold_records: list[dict[str, Any]] = []
        fold_predictions: list[pd.Series] = []
        all_ok = True
        for fold in folds:
            train_frame = working.iloc[fold.train_positions].reset_index(drop=True)
            test_frame = working.iloc[fold.test_positions].reset_index(drop=True)
            # Keep original labels in predictions for the caller.
            test_labels = original_index.take(fold.test_positions)
            record, state, _, predictions, _ = fit_context.fit(
                train_frame,
                test_frame=test_frame,
                spec=spec,
                fold_id=fold.fold_id,
                role="fold",
            )
            if predictions is not None:
                labelled = predictions.copy()
                labelled.index = test_labels
                fold_predictions.append(labelled)
            fold_records.append(record)
            if state is None or record.get("fit_status") != "ok":
                all_ok = False
                break
        success = all_ok and bool(fold_predictions)
        if success:
            selected_predictions[spec.canonical_hash()] = pd.concat(
                fold_predictions
            ).reindex(original_index)
        summary = _summarise_candidate(
            spec, fold_records, success=success
        )
        candidate_summaries.append(summary)
        candidate_frame_rows.append(
            {
                key: summary[key]
                for key in (
                    "spec_hash",
                    "general",
                    "order",
                    "calendar",
                    "event",
                    "interaction",
                    "heterogeneity",
                    "n_features",
                    "fit_status",
                    "held_out_deviance",
                    "mean_bic",
                )
            }
        )

    ok_summaries = [
        item for item in candidate_summaries if item["fit_status"] == "ok"
    ]
    if not ok_summaries:
        errors = "; ".join(
            str(item.get("error", "fit failed")) for item in candidate_summaries
        )
        raise RuntimeError(f"All temporal candidates failed to fit: {errors}")
    finite_deviance = [
        item
        for item in ok_summaries
        if np.isfinite(float(item["held_out_deviance"]))
    ]
    if not finite_deviance:
        raise RuntimeError(
            "No temporal candidate produced a finite held-out deviance."
        )
    best_deviance = min(
        float(item["held_out_deviance"]) for item in finite_deviance
    )
    tolerance = float(min_improvement)
    eligible = [
        item
        for item in finite_deviance
        if float(item["held_out_deviance"])
        <= best_deviance + tolerance + 1e-12
    ]
    best = min(
        eligible,
        key=lambda item: (
            int(item["n_features"]),
            float(item["held_out_deviance"]),
            item["spec_hash"],
        ),
    )
    selected_spec = TemporalSpec.from_dict(best["spec"])
    selected_hash = str(best["spec_hash"])
    selected_groups = dict(best.get("selected_groups", {}))
    fitted_model: Optional[TemporalFittedModel] = None
    if refit:
        # Refit the winner on all fixtures and store it for prediction/export.
        final_record, final_state, final_design, _, _ = fit_context.fit(
            working, spec=selected_spec, role="full-fit"
        )
        if final_state is None:
            raise RuntimeError(
                "Selected temporal model failed during full-data refit: "
                f"{final_record.get('error')}"
            )
        fitted_model = _make_fitted_model(
            final_state,
            final_design,
            config=cfg,
            outcome_col=outcome_col,
            exposure_col=exposure_col,
            base_terms=base_terms,
            fixture_col=fixture_col,
            segment_col=segment_col,
            group_col=group_col,
            R=R,
            model_hash=final_record["model_hash"],
        )
    selected_model_hash = str(
        fitted_model.model_hash if fitted_model is not None else selected_hash
    )
    history.selected_model_hash = selected_model_hash
    return TemporalSearchResult(
        outcome_col=outcome_col,
        selected_spec=selected_spec,
        selected_model_hash=selected_model_hash,
        records=candidate_summaries,
        rejected=list(history.rejected),
        history=history,
        folds=folds,
        fitted_model=fitted_model,
        held_out_predictions=dict(selected_predictions),
        selected_groups=selected_groups,
        candidate_inventory=pd.DataFrame(candidate_frame_rows),
    )


def _coerce_fitted_model(
    model: TemporalFittedModel | TemporalSearchResult,
    *,
    role: str,
) -> TemporalFittedModel:
    if isinstance(model, TemporalSearchResult):
        if model.fitted_model is None:
            raise ValueError(
                f"{role} search result has no refitted model; enable refit=True"
            )
        return model.fitted_model
    if isinstance(model, TemporalFittedModel):
        return model
    raise TypeError(
        f"{role} must be a TemporalSearchResult or TemporalFittedModel"
    )


def export_segment_bin_predictions(
    frame: pd.DataFrame,
    *,
    speeding_model: TemporalSearchResult | TemporalFittedModel,
    braking_model: TemporalSearchResult | TemporalFittedModel,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    level: float = 0.90,
    include_uncertainty: bool = True,
) -> pd.DataFrame:
    """Export segment-by-bin speeding and hard-braking predictions.

    The returned table contains ``fixture_id,segment_id,bin,pred_speeding,
    pred_braking`` plus observation-level predictive bounds when requested.
    Zero-exposure rows receive zero predictions; exposure is never used as a
    predictor.
    """
    speeding = _coerce_fitted_model(speeding_model, role="speeding")
    braking = _coerce_fitted_model(braking_model, role="braking")
    for column in (fixture_col, segment_col, bin_col):
        if column not in frame.columns:
            raise ValueError(
                f"export frame is missing required column {column!r}"
            )
    if speeding.outcome_col == braking.outcome_col:
        raise ValueError(
            "speeding_model and braking_model must fit different outcome columns"
        )
    output = frame[[fixture_col, segment_col, bin_col]].reset_index(drop=True).copy()
    speeding_mean = speeding.predict(frame)
    braking_mean = braking.predict(frame)
    output["pred_speeding"] = speeding_mean
    output["pred_braking"] = braking_mean
    if include_uncertainty:
        speeding_lower, speeding_upper = _predictive_interval(
            speeding_mean, speeding.state, level=level
        )
        braking_lower, braking_upper = _predictive_interval(
            braking_mean, braking.state, level=level
        )
        output["pred_speeding_lower"] = speeding_lower
        output["pred_speeding_upper"] = speeding_upper
        output["pred_braking_lower"] = braking_lower
        output["pred_braking_upper"] = braking_upper
    return output


def _normalise_forecast_surface(
    surface: pd.DataFrame,
    label: str,
    *,
    fixture_col: str,
    segment_col: str,
    bin_col: str,
) -> pd.DataFrame:
    if not isinstance(surface, pd.DataFrame):
        raise TypeError(f"surface {label!r} must be a pandas DataFrame")
    if surface.empty:
        raise ValueError(f"surface {label!r} is empty")
    required = (
        fixture_col,
        segment_col,
        bin_col,
        "pred_speeding",
        "pred_braking",
    )
    missing = [column for column in required if column not in surface.columns]
    if missing:
        raise ValueError(
            f"surface {label!r} is missing required column(s): "
            + ", ".join(missing)
        )
    work = surface[list(required)].copy()
    if work[[fixture_col, segment_col]].isna().any().any():
        raise ValueError(f"surface {label!r} has missing fixture/segment values")
    bins = pd.to_numeric(work[bin_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(bins).all() or not np.allclose(bins, np.round(bins)):
        raise ValueError(f"surface {label!r} bin column must contain integers")
    work[bin_col] = bins.astype(int)
    for column in ("pred_speeding", "pred_braking"):
        values = pd.to_numeric(work[column], errors="raise").to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(
                f"surface {label!r} column {column!r} has non-finite values"
            )
        if (values < 0).any():
            raise ValueError(
                f"surface {label!r} column {column!r} has negative values"
            )
        work[column] = values
    if work.duplicated(subset=[fixture_col, segment_col, bin_col]).any():
        raise ValueError(
            f"surface {label!r} has duplicate fixture/segment/bin rows"
        )
    return work


def _shift_candidates(
    work: pd.DataFrame,
    *,
    fixture_col: str,
    segment_col: str,
    bin_col: str,
    shift_bins: int,
    speeding_weight: float,
    braking_weight: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for (fixture, segment), group in work.groupby(
        [fixture_col, segment_col], sort=False, observed=True
    ):
        group = group.sort_values(bin_col)
        bins = group[bin_col].to_numpy(dtype=int)
        speeding = group["pred_speeding"].to_numpy(dtype=float)
        braking = group["pred_braking"].to_numpy(dtype=float)
        for start_index in range(0, len(bins) - shift_bins + 1):
            window_bins = bins[start_index : start_index + shift_bins]
            if int(window_bins[-1] - window_bins[0]) != shift_bins - 1:
                continue
            stop_index = start_index + shift_bins
            speeding_total = float(speeding[start_index:stop_index].sum())
            braking_total = float(braking[start_index:stop_index].sum())
            candidates.append(
                {
                    fixture_col: fixture,
                    segment_col: segment,
                    "start_bin": int(window_bins[0]),
                    "end_bin": int(window_bins[-1]),
                    "pred_speeding": speeding_total,
                    "pred_braking": braking_total,
                    "score": float(
                        speeding_weight * speeding_total
                        + braking_weight * braking_total
                    ),
                }
            )
    return candidates


def _select_shift_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    fixture_col: str,
    segment_col: str,
    squad_size: int,
) -> list[dict[str, Any]]:
    by_fixture: dict[Any, list[Mapping[str, Any]]] = {}
    for candidate in candidates:
        by_fixture.setdefault(candidate[fixture_col], []).append(candidate)
    selected: list[dict[str, Any]] = []
    for fixture in sorted(by_fixture, key=str):
        chosen: list[Mapping[str, Any]] = []
        ordered = sorted(
            by_fixture[fixture],
            key=lambda item: (
                -float(item["score"]),
                str(item[segment_col]),
                int(item["start_bin"]),
                int(item["end_bin"]),
            ),
        )
        for candidate in ordered:
            if float(candidate["score"]) <= 0.0:
                break
            if any(
                int(candidate["start_bin"]) <= int(existing["end_bin"])
                and int(existing["start_bin"]) <= int(candidate["end_bin"])
                for existing in chosen
            ):
                continue
            chosen.append(candidate)
            if len(chosen) >= squad_size:
                break
        selected.extend(dict(candidate) for candidate in chosen)
    return selected


def compare_temporal_forecast_surfaces(
    surfaces: Mapping[str, pd.DataFrame],
    *,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    shift_bins: int = 2,
    squad_size: int = 2,
    speeding_weight: float = 1.0,
    braking_weight: float = 1.0,
    baseline: Optional[str] = None,
) -> dict[str, Any]:
    """Compare exported forecast surfaces with one fixed decision rule.

    Each surface must be an exported segment-bin table, for example from
    :func:`export_segment_bin_predictions`, with ``fixture_id``, ``segment_id``,
    ``bin``, ``pred_speeding`` and ``pred_braking`` columns.  Typical labels are
    ``M0`` (spatial), ``M1`` (general temporal), ``M2`` (event temporal) and
    ``M3`` (segment-event).

    This is a lightweight, deterministic greedy comparison, not a MIP solver.
    It fixes the same post network (all exported fixture/segment/bin cells),
    shift length (``shift_bins`` contiguous bins), travel rule (shifts stay in
    one fixture and segment and cannot overlap in bins inside a fixture),
    squad size (up to ``squad_size`` positive-score shifts per fixture) and
    objective weights (``speeding_weight`` and ``braking_weight``) across
    surfaces.  A
    full MIP model needs external post-network, shift, travel and optimizer
    inputs, so it remains downstream of MetaCount.

    Returns a dictionary with ``baseline``, ``policy``, ``summary``,
    ``selected_shifts`` and ``comparison``.  ``comparison`` reports selected
    shift overlap and changed decisions against ``baseline``.
    """
    if not isinstance(surfaces, Mapping):
        raise TypeError("surfaces must be a mapping of label to DataFrame")
    if not surfaces:
        raise ValueError("surfaces must contain at least one surface")
    if isinstance(shift_bins, bool) or not isinstance(
        shift_bins, (int, np.integer)
    ):
        raise ValueError("shift_bins must be a positive integer")
    if isinstance(squad_size, bool) or not isinstance(
        squad_size, (int, np.integer)
    ):
        raise ValueError("squad_size must be a positive integer")
    shift_bins = int(shift_bins)
    squad_size = int(squad_size)
    if shift_bins < 1 or squad_size < 1:
        raise ValueError("shift_bins and squad_size must be positive integers")
    speeding_weight = float(speeding_weight)
    braking_weight = float(braking_weight)
    if (
        not np.isfinite(speeding_weight)
        or not np.isfinite(braking_weight)
        or speeding_weight < 0
        or braking_weight < 0
    ):
        raise ValueError("objective weights must be finite and non-negative")
    if speeding_weight == 0 and braking_weight == 0:
        raise ValueError("at least one objective weight must be positive")

    if baseline is None:
        baseline = "M0" if "M0" in surfaces else next(iter(surfaces))
    if baseline not in surfaces:
        raise ValueError(f"baseline {baseline!r} is not in surfaces")

    normalised: dict[str, pd.DataFrame] = {}
    grid: Optional[set[tuple[Any, ...]]] = None
    for label, surface in surfaces.items():
        work = _normalise_forecast_surface(
            surface,
            str(label),
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
        )
        keys = set(
            work[[fixture_col, segment_col, bin_col]].itertuples(
                index=False, name=None
            )
        )
        if grid is None:
            grid = keys
        elif keys != grid:
            raise ValueError(
                "all surfaces must use the same post network "
                "(fixture, segment, bin rows)"
            )
        normalised[label] = work

    selected_columns = [
        "surface",
        fixture_col,
        segment_col,
        "start_bin",
        "end_bin",
        "pred_speeding",
        "pred_braking",
        "score",
    ]
    summary_columns = [
        "surface",
        "n_shifts",
        "selected_speeding",
        "selected_braking",
        "selected_score",
        "predicted_speeding_total",
        "predicted_braking_total",
        "selected_speeding_share",
        "selected_braking_share",
    ]
    comparison_columns = [
        "surface",
        "baseline",
        "n_shifts",
        "n_common_shifts",
        "n_new_shifts",
        "n_dropped_shifts",
        "n_changed_shifts",
        "jaccard",
        "same_decision",
        "selected_score",
        "score_delta_vs_baseline",
    ]

    selected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    selected_keys: dict[str, set[tuple[Any, ...]]] = {}
    selected_scores: dict[str, float] = {}
    for label in surfaces:
        work = normalised[label]
        candidates = _shift_candidates(
            work,
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
            shift_bins=shift_bins,
            speeding_weight=speeding_weight,
            braking_weight=braking_weight,
        )
        selected = _select_shift_candidates(
            candidates,
            fixture_col=fixture_col,
            segment_col=segment_col,
            squad_size=squad_size,
        )
        selected_rows.extend(
            {"surface": label, **row} for row in selected
        )
        selected_keys[label] = {
            (
                row[fixture_col],
                row[segment_col],
                int(row["start_bin"]),
                int(row["end_bin"]),
            )
            for row in selected
        }
        selected_speeding = float(
            sum(float(row["pred_speeding"]) for row in selected)
        )
        selected_braking = float(
            sum(float(row["pred_braking"]) for row in selected)
        )
        selected_score = float(
            sum(float(row["score"]) for row in selected)
        )
        selected_scores[label] = selected_score
        predicted_speeding = float(work["pred_speeding"].sum())
        predicted_braking = float(work["pred_braking"].sum())
        summary_rows.append(
            {
                "surface": label,
                "n_shifts": int(len(selected)),
                "selected_speeding": selected_speeding,
                "selected_braking": selected_braking,
                "selected_score": selected_score,
                "predicted_speeding_total": predicted_speeding,
                "predicted_braking_total": predicted_braking,
                "selected_speeding_share": (
                    selected_speeding / predicted_speeding
                    if predicted_speeding > 0
                    else float("nan")
                ),
                "selected_braking_share": (
                    selected_braking / predicted_braking
                    if predicted_braking > 0
                    else float("nan")
                ),
            }
        )

    baseline_keys = selected_keys[baseline]
    baseline_score = selected_scores[baseline]
    comparison_rows: list[dict[str, Any]] = []
    for label in surfaces:
        keys = selected_keys[label]
        common = len(keys & baseline_keys)
        new = len(keys - baseline_keys)
        dropped = len(baseline_keys - keys)
        union = len(keys | baseline_keys)
        comparison_rows.append(
            {
                "surface": label,
                "baseline": baseline,
                "n_shifts": len(keys),
                "n_common_shifts": common,
                "n_new_shifts": new,
                "n_dropped_shifts": dropped,
                "n_changed_shifts": new + dropped,
                "jaccard": common / union if union else 1.0,
                "same_decision": keys == baseline_keys,
                "selected_score": selected_scores[label],
                "score_delta_vs_baseline": (
                    selected_scores[label] - baseline_score
                ),
            }
        )

    return {
        "baseline": baseline,
        "policy": {
            "fixture_col": fixture_col,
            "segment_col": segment_col,
            "bin_col": bin_col,
            "shift_bins": shift_bins,
            "squad_size": squad_size,
            "speeding_weight": speeding_weight,
            "braking_weight": braking_weight,
            "post_network_size": int(len(grid) if grid is not None else 0),
            "selection_rule": "greedy positive weighted predicted count",
            "travel_rule": (
                "shifts stay in one fixture and segment; no overlapping "
                "shift bins within a fixture"
            ),
        },
        "summary": pd.DataFrame(summary_rows, columns=summary_columns),
        "selected_shifts": pd.DataFrame(
            selected_rows, columns=selected_columns
        ),
        "comparison": pd.DataFrame(
            comparison_rows, columns=comparison_columns
        ),
    }


def compare_temporal_model_surfaces(
    frame: pd.DataFrame,
    models: Mapping[str, Any],
    *,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    level: float = 0.90,
    include_uncertainty: bool = False,
    shift_bins: int = 2,
    squad_size: int = 2,
    speeding_weight: float = 1.0,
    braking_weight: float = 1.0,
    baseline: Optional[str] = None,
) -> dict[str, Any]:
    """Export fitted model pairs and compare their forecast decisions.

    ``models`` maps each surface label, such as ``M0``, ``M1``, ``M2`` or
    ``M3``, to a ``(speeding_model, braking_model)`` pair or a mapping with
    keys ``speeding_model`` and ``braking_model``.  Each model may be a
    :class:`TemporalFittedModel` or a refitted :class:`TemporalSearchResult`.
    Each pair is exported with :func:`export_segment_bin_predictions`, then
    compared with :func:`compare_temporal_forecast_surfaces` using the same
    decision policy.  Pass a held-out frame and models fitted on training data
    to compare held-out decisions; this helper does not refit models.
    """
    if not isinstance(models, Mapping):
        raise TypeError(
            "models must be a mapping of label to model pairs"
        )
    exported: dict[Any, pd.DataFrame] = {}
    for label, entry in models.items():
        if isinstance(entry, Mapping):
            if (
                "speeding_model" not in entry
                or "braking_model" not in entry
            ):
                raise ValueError(
                    f"model surface {label!r} must provide "
                    "speeding_model and braking_model"
                )
            speeding_model = entry["speeding_model"]
            braking_model = entry["braking_model"]
        elif isinstance(entry, Sequence) and not isinstance(
            entry, (str, bytes)
        ):
            if len(entry) != 2:
                raise ValueError(
                    f"model surface {label!r} must be a "
                    "(speeding_model, braking_model) pair"
                )
            speeding_model, braking_model = entry
        else:
            raise TypeError(
                f"model surface {label!r} must be a pair or mapping"
            )
        exported[label] = export_segment_bin_predictions(
            frame,
            speeding_model=speeding_model,
            braking_model=braking_model,
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
            level=level,
            include_uncertainty=include_uncertainty,
        )
    return compare_temporal_forecast_surfaces(
        exported,
        fixture_col=fixture_col,
        segment_col=segment_col,
        bin_col=bin_col,
        shift_bins=shift_bins,
        squad_size=squad_size,
        speeding_weight=speeding_weight,
        braking_weight=braking_weight,
        baseline=baseline,
    )
