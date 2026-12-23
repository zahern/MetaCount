"""Deterministic, family-neutral compilation of spatial-temporal designs.

The compiler turns an immutable :class:`~metacountregressor.spatial_temporal.specification.SpatialTemporalSpec`
into a frozen feature representation plus a separately typed offset/exposure
vector.  It intentionally imports no legacy temporal module and contains no
likelihood, family, optimizer or search-penalty settings.

Design construction rules
-------------------------
* Column ordering is deterministic: intercept, spatial fixed effects, segment
  indicators (when requested or required by a segment interaction), shared
  temporal terms, event terms and finally configured interactions.
* Categorical terms use explicit reference coding.  A training baseline stores
  all levels, references and the retained feature names so prediction frames
  are transformed with the frozen training contract.
* Rank checks drop constant or linearly dependent generated columns in a
  deterministic order, propagate parent drops to interaction children and
  record every dropped column and reason.  Passing ``strict_rank=True`` raises
  instead.
* Exposure and offset columns are never part of the feature matrix.  They are
  returned as a separately typed offset vector whose semantics are recorded as
  ``log_exposure``, ``identity_exposure``, ``identity`` or ``none``.
* Adjacency and stochastic AR1/CAR declarations are metadata only and never
  silently turned into dummy columns.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .specification import (
    EventSpec,
    EventWindow,
    InteractionTerm,
    SpatialSpec,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalSpec,
)

__all__ = [
    "CompiledDesign",
    "SpatialTemporalCompiler",
    "SpatialTemporalDesignError",
    "UnseenLevelError",
    "UnseenSegmentError",
    "RankDeficiencyError",
    "compile_design",
    "compile_spatial_temporal_design",
    "transform_design",
    "time_values",
    "feature_schema_fingerprint",
]


class SpatialTemporalDesignError(SpecificationError):
    """Raised when a frame cannot be compiled for a specification."""


class UnseenLevelError(SpatialTemporalDesignError):
    """Raised when a prediction frame contains an unseen categorical level."""


class UnseenSegmentError(UnseenLevelError):
    """Raised when an unseen segment is not allowed by the prediction policy."""


class RankDeficiencyError(SpatialTemporalDesignError):
    """Raised in strict rank mode when a generated design is rank deficient."""


_TIME_UNIT_SECONDS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
}


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64, _dt.datetime)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise SpatialTemporalDesignError("metadata contains a non-finite number")
    return value


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _normalise_scalar(value: Any) -> Any:
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (_dt.datetime, pd.Timestamp)):
        return value.isoformat()
    return value


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    try:
        result = bool(value != value)
    except Exception:
        result = False
    return result


def _level_key(value: Any) -> tuple[str, str]:
    normalised = _normalise_scalar(value)
    return (type(normalised).__name__, str(normalised))


def _sorted_levels(values: Sequence[Any]) -> list[Any]:
    unique: dict[tuple[str, str], Any] = {}
    for value in values:
        if _is_missing_scalar(value):
            continue
        normalised = _normalise_scalar(value)
        unique.setdefault(_level_key(normalised), normalised)
    return [unique[key] for key in sorted(unique)]


def _clean_token(value: Any) -> str:
    token = "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")
    return token or "level"


def _format_level(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return _clean_token(value)


def _unique_name(base: str, used: set[str]) -> str:
    name = base
    if name not in used:
        used.add(name)
        return name
    index = 2
    while f"{base}_{index}" in used:
        index += 1
    name = f"{base}_{index}"
    used.add(name)
    return name


def _contains_missing(series: pd.Series) -> bool:
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    ):
        return bool(series.isna().any())
    return bool(series.isna().any())


def _categories_equal(left: Any, right: Any) -> bool:
    left = _normalise_scalar(left)
    right = _normalise_scalar(right)
    try:
        return bool(left == right)
    except Exception:
        return False


def _categorical_series_values(series: pd.Series, column: str) -> list[Any]:
    if _contains_missing(series):
        raise SpatialTemporalDesignError(
            f"categorical column {column!r} has missing values"
        )
    return [_normalise_scalar(value) for value in series.tolist()]


def _numeric_values(series: pd.Series, column: str, *, context: str) -> np.ndarray:
    if _contains_missing(series):
        raise SpatialTemporalDesignError(f"{context} column {column!r} has missing values")
    try:
        values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise SpatialTemporalDesignError(
            f"{context} column {column!r} must be numeric; got {series.dtype}"
        ) from exc
    if not np.isfinite(values).all():
        raise SpatialTemporalDesignError(
            f"{context} column {column!r} has non-finite values"
        )
    return values


# ---------------------------------------------------------------------------
# Time handling
# ---------------------------------------------------------------------------


def _parse_origin(origin: str, time_zone: str) -> pd.Timestamp:
    parsed = pd.Timestamp(origin)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(time_zone)
    else:
        parsed = parsed.tz_convert(time_zone)
    return parsed


def _parse_timestamp_series(
    series: pd.Series,
    *,
    time_zone: str,
    column: str,
    allow_missing: bool = False,
) -> pd.Series:
    try:
        parsed = pd.to_datetime(series, errors="raise")
    except Exception as exc:
        raise SpatialTemporalDesignError(
            f"time column {column!r} cannot be parsed as datetimes"
        ) from exc
    if isinstance(parsed, pd.Series):
        if parsed.isna().any() and not allow_missing:
            raise SpatialTemporalDesignError(
                f"time column {column!r} has missing timestamps"
            )
        if parsed.dt.tz is None:
            parsed = parsed.dt.tz_localize(time_zone)
        else:
            parsed = parsed.dt.tz_convert(time_zone)
        return parsed
    raise SpatialTemporalDesignError(f"time column {column!r} is not a series")


def _looks_like_datetimes(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return True
    if pd.api.types.is_numeric_dtype(series.dtype):
        return False
    if pd.api.types.is_timedelta64_dtype(series.dtype):
        return False
    sample = series.dropna().iloc[: min(len(series), 8)]
    if sample.empty:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="raise")
        return parsed.notna().all()
    except Exception:
        return False


@dataclass(frozen=True)
class _TimeContext:
    numeric: np.ndarray
    timestamps: pd.Series
    numeric_mode: bool
    display_timezone: str


def _time_context(frame: pd.DataFrame, temporal: TemporalSpec) -> _TimeContext:
    column = temporal.time_col
    if column not in frame.columns:
        raise SpatialTemporalDesignError(
            f"frame is missing time column {column!r}"
        )
    series = frame[column]
    unit_seconds = _TIME_UNIT_SECONDS[temporal.time_unit]
    origin = _parse_origin(temporal.reference_origin, temporal.time_zone)
    if _looks_like_datetimes(series):
        timestamps = _parse_timestamp_series(
            series, time_zone=temporal.time_zone, column=column
        )
        elapsed = (timestamps - origin).dt.total_seconds().to_numpy(dtype=float)
        numeric = elapsed / unit_seconds
        return _TimeContext(
            numeric=numeric,
            timestamps=timestamps,
            numeric_mode=False,
            display_timezone=temporal.time_zone,
        )
    values = _numeric_values(series, column, context="time")
    # Numeric calendar years are ergonomic for annual panels (for example
    # ``year=2020`` with a 2000 reference origin).  Other numeric axes are
    # interpreted as elapsed time in the configured time unit.
    if temporal.is_calendar_frequency and temporal.frequency in {
        "yearly",
        "monthly",
        "quarterly",
    }:
        if temporal.frequency == "yearly" and np.all(
            (values >= 1000.0) & (values <= 3000.0)
        ):
            years = values - float(origin.year)
            timestamps = pd.Series(
                [
                    pd.Timestamp(
                        year=int(math.floor(year))
                        if math.floor(year) >= 1
                        else 1,
                        month=1,
                        day=1,
                    ).tz_localize(temporal.time_zone)
                    + pd.to_timedelta(
                        (year - math.floor(year)) * 365.25 * 86400.0, unit="s"
                    )
                    for year in years
                ],
                index=frame.index,
            )
            numeric = years * (365.25 * 86400.0 / unit_seconds)
            return _TimeContext(
                numeric=numeric,
                timestamps=timestamps,
                numeric_mode=False,
                display_timezone=temporal.time_zone,
            )
    seconds = values * unit_seconds
    timestamps = pd.Series(
        [origin + pd.to_timedelta(float(sec), unit="s") for sec in seconds],
        index=frame.index,
    )
    return _TimeContext(
        numeric=values.astype(float),
        timestamps=timestamps,
        numeric_mode=True,
        display_timezone=temporal.time_zone,
    )


def time_values(frame: pd.DataFrame, temporal: TemporalSpec) -> np.ndarray:
    """Return elapsed time in ``temporal.time_unit`` relative to the origin."""

    if not isinstance(temporal, TemporalSpec):
        raise TypeError("temporal must be a TemporalSpec")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    return _time_context(frame, temporal).numeric.copy()


# ---------------------------------------------------------------------------
# Compiled representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledDesign:
    """Frozen compiled matrix, metadata, baseline and typed offset vector."""

    spec: SpatialTemporalSpec
    features: pd.DataFrame
    feature_names: tuple[str, ...]
    groups: Mapping[str, tuple[str, ...]]
    parents: Mapping[str, tuple[str, ...]]
    references: Mapping[str, Any]
    baseline: Mapping[str, Any]
    offset: np.ndarray
    offset_name: Optional[str]
    offset_kind: str
    dropped: Mapping[str, str]
    generated_feature_names: tuple[str, ...]
    metadata: Mapping[str, Any]
    schema_fingerprint: str
    matrix_fingerprint: str
    design_fingerprint: str
    rank: int
    n_rows: int
    feature_terms: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def matrix(self) -> np.ndarray:
        if not self.feature_names:
            return np.empty((self.n_rows, 0), dtype=float)
        return self.features[list(self.feature_names)].to_numpy(dtype=float)

    @property
    def design_matrix(self) -> np.ndarray:
        return self.matrix

    @property
    def X(self) -> np.ndarray:
        return self.matrix

    @property
    def columns(self) -> tuple[str, ...]:
        return self.feature_names

    @property
    def offset_semantics(self) -> str:
        return self.offset_kind

    def fingerprint(self) -> str:
        return self.design_fingerprint

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of the compiled feature frame."""

        return self.features.copy()

    @property
    def column_names(self) -> tuple[str, ...]:
        return self.feature_names

    @property
    def segment_varying_columns(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, term in self.feature_terms.items()
            if bool(term.get("segment_varying", False))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "compiled_spatial_temporal_design_v1",
            "spec": self.spec.canonical_payload(),
            "spec_fingerprint": self.spec.fingerprint(),
            "feature_names": list(self.feature_names),
            "generated_feature_names": list(self.generated_feature_names),
            "groups": {name: list(members) for name, members in self.groups.items()},
            "parents": {name: list(members) for name, members in self.parents.items()},
            "references": _json_safe(dict(self.references)),
            "baseline": _json_safe(dict(self.baseline)),
            "offset_name": self.offset_name,
            "offset_kind": self.offset_kind,
            "offset": [float(value) for value in self.offset.tolist()],
            "dropped": dict(self.dropped),
            "metadata": _json_safe(dict(self.metadata)),
            "feature_terms": {
                name: _json_safe(dict(term))
                for name, term in self.feature_terms.items()
            },
            "schema_fingerprint": self.schema_fingerprint,
            "matrix_fingerprint": self.matrix_fingerprint,
            "design_fingerprint": self.design_fingerprint,
            "rank": int(self.rank),
            "n_rows": int(self.n_rows),
        }

    def matrix_bytes(self) -> bytes:
        return np.ascontiguousarray(self.matrix, dtype=float).tobytes()


# Internal raw-column builder ------------------------------------------------


@dataclass
class _RawColumn:
    name: str
    values: np.ndarray
    group: str
    family: str
    source_columns: tuple[str, ...]
    parents: tuple[str, ...] = ()
    segment_varying: bool = False
    segment_level: Any = None
    temporal_term: Optional[str] = None
    level: Any = None
    interaction_left: Optional[str] = None
    interaction_right: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _RawBuilder:
    used_names: set[str] = field(default_factory=set)
    columns: list[_RawColumn] = field(default_factory=list)

    def add(
        self,
        name: str,
        values: Any,
        *,
        group: str,
        family: str,
        source_columns: Sequence[str],
        parents: Sequence[str] = (),
        segment_varying: bool = False,
        segment_level: Any = None,
        temporal_term: Optional[str] = None,
        level: Any = None,
        interaction_left: Optional[str] = None,
        interaction_right: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> str:
        unique = _unique_name(name, self.used_names)
        array = np.asarray(values, dtype=float).reshape(-1)
        if not np.isfinite(array).all():
            raise SpatialTemporalDesignError(
                f"generated feature {unique!r} contains non-finite values"
            )
        self.columns.append(
            _RawColumn(
                name=unique,
                values=array,
                group=group,
                family=family,
                source_columns=tuple(str(column) for column in source_columns),
                parents=tuple(str(parent) for parent in parents),
                segment_varying=bool(segment_varying),
                segment_level=_json_safe(segment_level),
                temporal_term=temporal_term,
                level=_json_safe(level),
                interaction_left=interaction_left,
                interaction_right=interaction_right,
                metadata=dict(metadata or {}),
            )
        )
        return unique

    def by_name(self) -> dict[str, _RawColumn]:
        return {column.name: column for column in self.columns}


# ---------------------------------------------------------------------------
# Baseline and category handling
# ---------------------------------------------------------------------------


def _default_reference_level(
    term: str, levels: Sequence[Any], temporal: TemporalSpec
) -> Any:
    if term in temporal.reference_levels:
        return temporal.reference_levels[term]
    if not levels:
        raise SpatialTemporalDesignError(
            f"categorical term {term!r} has no observed levels"
        )
    if term == "hour_of_day":
        return levels[0]
    if term == "weekday":
        return levels[0]
    if term == "weekend":
        return 0
    if term == "month":
        return 1 if 1 in levels else levels[0]
    if term == "quarter":
        return 1 if 1 in levels else levels[0]
    return levels[0]


def _resolve_reference(
    column: str,
    levels: Sequence[Any],
    declared: Any,
    *,
    allow_default: bool,
) -> Any:
    if declared is None:
        if not allow_default:
            raise SpatialTemporalDesignError(
                f"categorical term {column!r} requires an explicit reference level"
            )
        return levels[0]
    for level in levels:
        if _categories_equal(level, declared):
            return level
    raise SpatialTemporalDesignError(
        f"unidentifiable reference level {declared!r} for column {column!r}: "
        "reference level is not present in the training data"
    )


def _baseline_levels(
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    *,
    fit: bool,
    baseline: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    spatial = spec.spatial
    temporal = spec.temporal
    supplied = dict(baseline or {}) if baseline is not None else None
    if supplied is not None:
        stored = supplied.get("levels")
        if not isinstance(stored, Mapping):
            raise SpatialTemporalDesignError(
                "baseline is missing its categorical level contract"
            )
        need = {"segment", "categorical", "event_categorical"}
        if not need <= set(stored):
            raise SpatialTemporalDesignError(
                "baseline is missing one or more level contracts"
            )
        return {
            "segment": dict(stored["segment"]),
            "categorical": {
                str(key): dict(value)
                for key, value in dict(stored["categorical"]).items()
            },
            "event_categorical": {
                str(key): dict(value)
                for key, value in dict(stored["event_categorical"]).items()
            },
        }

    categorical_declared = set(spatial.categorical_terms) | set(
        spatial.reference_levels
    )
    categorical: dict[str, Any] = {}
    for column in spatial.fixed_effects:
        if column == spatial.unit_col:
            continue
        if column not in frame.columns:
            raise SpatialTemporalDesignError(
                f"frame is missing spatial fixed-effect column {column!r}"
            )
        if column in categorical_declared:
            levels = _sorted_levels(
                _categorical_series_values(frame[column], column)
            )
            declared = spatial.reference_levels.get(column)
            reference = _resolve_reference(
                column,
                levels,
                declared,
                allow_default=not spatial.include_intercept,
            )
            if fit and len(levels) < 2:
                raise SpatialTemporalDesignError(
                    f"categorical column {column!r} has fewer than two observed "
                    "levels; cannot identify reference coding"
                )
            categorical[column] = {
                "levels": levels,
                "reference": reference,
                "kind": "spatial",
            }
        else:
            # Numeric check upfront; values re-read during compilation.
            _numeric_values(frame[column], column, context="spatial fixed effect")

    # Segment indicators are only compiled when requested by the caller or
    # required by an interaction; store the full observed level contract
    # regardless so segment interaction expansion can use it.
    unit_col = spatial.unit_col
    if unit_col not in frame.columns:
        raise SpatialTemporalDesignError(
            f"frame is missing spatial unit column {unit_col!r}"
        )
    segment_values = _categorical_series_values(frame[unit_col], unit_col)
    segment_levels = _sorted_levels(segment_values)
    if not segment_levels:
        raise SpatialTemporalDesignError(
            f"spatial unit column {unit_col!r} has no observed levels"
        )
    segment_reference = segment_levels[0]

    event_categorical: dict[str, Any] = {}
    if spec.event is not None:
        event_present = ~frame[spec.event.event_id_col].isna()
        for column in spec.event.covariates:
            if column not in frame.columns:
                raise SpatialTemporalDesignError(
                    f"frame is missing event covariate column {column!r}"
                )
            series = frame[column]
            if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(
                series.dtype
            ):
                missing = series.isna()
                if (missing & event_present).any():
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} has missing values "
                        "on rows with an event identifier"
                    )
                present_values = pd.to_numeric(
                    series[~missing], errors="raise"
                ).to_numpy(dtype=float)
                if not np.isfinite(present_values).all():
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} has non-finite values"
                    )
                continue
            # Treat booleans and strings/categories as categorical.
            values_series = series.astype(object).where(event_present, None)
            missing = values_series.isna()
            if (missing & event_present).any():
                raise SpatialTemporalDesignError(
                    f"event covariate column {column!r} has missing values on "
                    "rows with an event identifier"
                )
            values = [
                _normalise_scalar(value)
                for value in values_series[~missing].tolist()
            ]
            levels = _sorted_levels(values)
            if not levels:
                raise SpatialTemporalDesignError(
                    f"event covariate column {column!r} has no observed levels"
                )
            event_categorical[column] = {
                "levels": levels,
                "reference": levels[0],
                "kind": "event",
            }

    return {
        "segment": {
            "column": unit_col,
            "levels": segment_levels,
            "reference": segment_reference,
        },
        "categorical": categorical,
        "event_categorical": event_categorical,
    }


# ---------------------------------------------------------------------------
# Rank and fingerprints
# ---------------------------------------------------------------------------


def _rank_drop(
    columns: Sequence[_RawColumn],
    *,
    keep_intercept: bool,
    check_rank: bool,
    tolerance: float = 1e-8,
) -> tuple[list[_RawColumn], dict[str, str]]:
    if not columns:
        return [], {}
    if not check_rank:
        return list(columns), {}
    names = [column.name for column in columns]
    arrays = {column.name: column.values for column in columns}
    parents = {column.name: column.parents for column in columns}
    active = list(names)
    dropped: dict[str, str] = {}

    while True:
        basis: list[np.ndarray] = []
        if keep_intercept and "intercept" in arrays:
            n_rows = len(arrays["intercept"])
            if n_rows:
                basis.append(np.ones(n_rows, dtype=float) / math.sqrt(n_rows))
        constant: list[str] = []
        dependent: list[str] = []
        for name in active:
            if name == "intercept" and keep_intercept:
                continue
            array = arrays[name]
            scale = float(np.std(array))
            if scale <= tolerance:
                constant.append(name)
                continue
            vector = (array - float(np.mean(array))) / scale
            for direction in basis:
                vector = vector - float(np.dot(vector, direction)) * direction
            length = float(np.linalg.norm(vector))
            if length <= tolerance:
                dependent.append(name)
            else:
                basis.append(vector / length)
        to_drop = set(constant + dependent)
        if not to_drop:
            break
        for name in constant:
            dropped[name] = "constant"
        for name in dependent:
            dropped[name] = "dependent"
        # Propagate parent drops to children (overriding their raw reason).
        changed = True
        while changed:
            changed = False
            for name in active:
                if name in dropped and any(
                    parent in dropped for parent in parents[name]
                ):
                    if dropped[name] != "parent_dropped":
                        dropped[name] = "parent_dropped"
                        changed = True
                elif name not in dropped and any(
                    parent in dropped for parent in parents[name]
                ):
                    dropped[name] = "parent_dropped"
                    changed = True
        active = [name for name in active if name not in dropped]
    kept = [column for column in columns if column.name not in dropped]
    return kept, dropped


def _matrix_fingerprint(
    columns: Sequence[_RawColumn],
    *,
    feature_names: Sequence[str],
    offset: np.ndarray,
    offset_kind: str,
) -> str:
    by_name = {column.name: column.values for column in columns}
    n_rows = len(offset)
    if feature_names:
        matrix = np.column_stack(
            [by_name[name].reshape(-1) for name in feature_names]
        )
    else:
        matrix = np.empty((n_rows, 0), dtype=float)
    rounded = np.round(matrix, decimals=12)
    offset_rounded = np.round(np.asarray(offset, dtype=float), decimals=12)
    combined = np.column_stack([rounded, offset_rounded]) if n_rows else np.empty((0, 1))
    if n_rows == 0:
        payload = b"empty"
    else:
        # Order-independent content fingerprint: align shuffled copies of the
        # same panel before hashing.
        order = np.lexsort(combined.T[::-1]) if combined.shape[1] else np.arange(n_rows)
        aligned = np.ascontiguousarray(combined[order])
        payload = aligned.tobytes()
    digest = hashlib.sha256()
    digest.update(offset_kind.encode("utf-8"))
    digest.update(str(combined.shape).encode("utf-8"))
    digest.update(payload)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Offset validation
# ---------------------------------------------------------------------------


def _extract_offset(
    frame: pd.DataFrame, spec: SpatialTemporalSpec
) -> tuple[np.ndarray, Optional[str], str]:
    n_rows = len(frame)
    if spec.exposure_col is not None:
        column = spec.exposure_col
        if column not in frame.columns:
            raise SpatialTemporalDesignError(
                f"frame is missing exposure column {column!r}"
            )
        values = _numeric_values(frame[column], column, context="exposure")
        if spec.exposure_transform == "log":
            if (values <= 0.0).any():
                raise SpatialTemporalDesignError(
                    "invalid offset: exposure column "
                    f"{column!r} must be strictly positive for log exposure; "
                    f"got minimum {float(values.min()) if len(values) else float('nan'):g}"
                )
            return np.log(values), column, "log_exposure"
        return values.copy(), column, "identity_exposure"
    if spec.offset_col is not None:
        column = spec.offset_col
        if column not in frame.columns:
            raise SpatialTemporalDesignError(
                f"frame is missing offset column {column!r}"
            )
        values = _numeric_values(frame[column], column, context="offset")
        return values.copy(), column, "identity"
    return np.zeros(n_rows, dtype=float), None, "none"


# ---------------------------------------------------------------------------
# Specification helpers
# ---------------------------------------------------------------------------


def _has_interaction(spec: SpatialTemporalSpec, term: str) -> bool:
    for interaction in spec.interactions:
        if interaction.left == term or interaction.right == term:
            return True
    return False


def _describe_temporal_components(temporal: TemporalSpec) -> dict[str, Any]:
    return {
        "trend": temporal.trend,
        "cyclic": list(temporal.cyclic),
        "harmonic": [term.to_dict() for term in temporal.harmonics],
        "polynomial_degree": int(temporal.polynomial_degree),
        "piecewise_knots": list(temporal.piecewise_knots),
        "spline_knots": list(temporal.spline_knots),
        "spline_degree": int(temporal.spline_degree),
        "hour_bins": int(temporal.hour_bins),
    }


def _event_reference_window(event: EventSpec) -> Optional[str]:
    names = [window.name for window in event.windows]
    for preferred in ("during", "in_game"):
        if preferred in names:
            return preferred
    for window in event.windows:
        start = -math.inf if window.start is None else window.start
        end = math.inf if window.end is None else window.end
        if start <= 0.0 < end:
            return window.name
    return names[0] if names else None


def _event_relative_times(
    frame: pd.DataFrame,
    event: EventSpec,
    temporal: TemporalSpec,
    context: _TimeContext,
) -> tuple[np.ndarray, np.ndarray]:
    if event.event_id_col not in frame.columns:
        raise SpatialTemporalDesignError(
            f"frame is missing event id column {event.event_id_col!r}"
        )
    if event.start_col not in frame.columns or event.end_col not in frame.columns:
        missing = [
            col
            for col in (event.start_col, event.end_col)
            if col not in frame.columns
        ]
        raise SpatialTemporalDesignError(
            "frame is missing event schedule column(s): "
            + ", ".join(repr(col) for col in missing)
        )
    event_ids = frame[event.event_id_col]
    id_missing = event_ids.isna().to_numpy(dtype=bool)
    starts_raw = frame[event.start_col]
    ends_raw = frame[event.end_col]
    if _looks_like_datetimes(starts_raw) or _looks_like_datetimes(ends_raw):
        starts = _parse_timestamp_series(
            starts_raw,
            time_zone=temporal.time_zone,
            column=event.start_col,
            allow_missing=True,
        )
        ends = _parse_timestamp_series(
            ends_raw,
            time_zone=temporal.time_zone,
            column=event.end_col,
            allow_missing=True,
        )
        missing_schedule = ~id_missing & (starts.isna() | ends.isna()).to_numpy(
            dtype=bool
        )
        if missing_schedule.any():
            raise SpatialTemporalDesignError(
                "rows with an event identifier must have complete event "
                f"schedule columns {event.start_col!r} and {event.end_col!r}"
            )
        row_time = context.timestamps
        starts = starts.where(~id_missing)
        ends = ends.where(~id_missing)
        unit = event.window_unit or temporal.time_unit
        unit_seconds = _TIME_UNIT_SECONDS[unit]
        rel = (
            (row_time - starts).dt.total_seconds().to_numpy(dtype=float)
            / unit_seconds
        )
        end_rel = (
            (row_time - ends).dt.total_seconds().to_numpy(dtype=float)
            / unit_seconds
        )
        finite = np.isfinite(rel) & ~id_missing
        bad_end = (ends < starts) & ~starts.isna() & ~ends.isna()
        if bad_end.any():
            raise SpatialTemporalDesignError(
                f"event column {event.end_col!r} ends before "
                f"{event.start_col!r} on one or more rows"
            )
    else:
        starts_values = pd.to_numeric(starts_raw, errors="coerce").to_numpy(dtype=float)
        ends_values = pd.to_numeric(ends_raw, errors="coerce").to_numpy(dtype=float)
        row_numeric = context.numeric
        rel = row_numeric - starts_values
        end_rel = row_numeric - ends_values
        finite = (
            np.isfinite(rel)
            & ~id_missing
            & np.isfinite(starts_values)
        )
        bad_end = (
            (ends_values < starts_values)
            & np.isfinite(ends_values)
            & ~id_missing
        )
        if bad_end.any():
            raise SpatialTemporalDesignError(
                f"event column {event.end_col!r} ends before "
                f"{event.start_col!r} on one or more rows"
            )
    return rel, finite


def _window_contains(relative: float, window: EventWindow) -> bool:
    if not math.isfinite(relative):
        return False
    lower = -math.inf if window.start is None else float(window.start)
    upper = math.inf if window.end is None else float(window.end)
    return lower <= relative < upper


# ---------------------------------------------------------------------------
# Core compiler
# ---------------------------------------------------------------------------


def _compile_internal(
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    *,
    baseline: Optional[Mapping[str, Any]],
    fit: bool,
    include_intercept: Optional[bool],
    include_unit_effects: Optional[bool],
    unseen_level_policy: str,
    unseen_segment_policy: str,
    check_rank: bool,
    strict_rank: bool,
    drop_rank_deficient: bool,
) -> CompiledDesign:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    if not frame.empty and spec.event is not None:
        # Validate required columns without invoking the strict reference-count
        # checks, which are training-frame concerns.
        available = set(frame.columns)
        missing_columns = sorted(set(spec.required_columns()) - available)
        if missing_columns:
            raise SpatialTemporalDesignError(
                "specification is missing required column(s): "
                + ", ".join(repr(column) for column in missing_columns)
            )
    elif spec.event is None:
        available = set(frame.columns)
        missing_columns = sorted(set(spec.required_columns()) - available)
        if missing_columns:
            raise SpatialTemporalDesignError(
                "specification is missing required column(s): "
                + ", ".join(repr(column) for column in missing_columns)
            )
    if unseen_level_policy not in {"error", "zero", "reference"}:
        raise ValueError(
            "unseen_level must be 'error', 'zero' or 'reference'"
        )
    if unseen_segment_policy not in {"error", "zero", "reference", "shared"}:
        raise ValueError(
            "unseen_segment must be 'error', 'zero', 'reference' or 'shared'"
        )

    if baseline is not None:
        stored_spec_fp = baseline.get("spec_fingerprint")
        if stored_spec_fp is not None and stored_spec_fp != spec.fingerprint():
            raise SpatialTemporalDesignError(
                "baseline was compiled for a different specification fingerprint"
            )

    level_contract = _baseline_levels(
        frame, spec, fit=fit, baseline=baseline
    )

    keep_intercept = (
        bool(spec.spatial.include_intercept)
        if include_intercept is None
        else bool(include_intercept)
    )
    unit_col = spec.spatial.unit_col
    interactions_reference_unit = any(
        interaction.left == unit_col or interaction.right == unit_col
        for interaction in spec.interactions
    )
    if include_unit_effects is None:
        if baseline is not None and "include_unit_effects" in baseline:
            include_unit_effects = bool(baseline["include_unit_effects"])
        else:
            include_unit_effects = bool(
                spec.spatial.fixed_effects or interactions_reference_unit
            )
    include_unit_effects = bool(include_unit_effects or interactions_reference_unit)

    builder = _RawBuilder()
    n_rows = len(frame)
    raw_terms: dict[str, list[str]] = {}

    # Intercept -------------------------------------------------------------
    if keep_intercept:
        builder.add(
            "intercept",
            np.ones(n_rows, dtype=float),
            group="intercept",
            family="intercept",
            source_columns=(),
        )

    # Spatial fixed effects -------------------------------------------------
    for column in spec.spatial.fixed_effects:
        if column == unit_col:
            # The unit identifier is categorical segment structure, handled
            # below, never cast to a numeric fixed effect.
            continue
        contract = level_contract["categorical"].get(column)
        if contract is not None:
            series_values = _categorical_series_values(frame[column], column)
            reference = contract["reference"]
            levels = list(contract["levels"])
            unseen = sorted(
                {
                    _level_key(value)
                    for value in series_values
                    if not any(
                        _categories_equal(value, level) for level in levels
                    )
                }
            )
            if unseen:
                if unseen_level_policy == "error":
                    raise UnseenLevelError(
                        f"column {column!r} contains unseen levels: "
                        + ", ".join(key[1] for key in unseen)
                    )
                # zero/reference policy leaves unknown rows as reference zeros.
            for level in levels:
                if _categories_equal(level, reference):
                    continue
                values = np.asarray(
                    [
                        1.0
                        if (not _is_missing_scalar(item) and _categories_equal(item, level))
                        else 0.0
                        for item in series_values
                    ],
                    dtype=float,
                )
                name = f"{column}[{_format_level(level)}]"
                builder.add(
                    name,
                    values,
                    group="spatial_fixed",
                    family="spatial_categorical",
                    source_columns=(column,),
                    level=level,
                    metadata={"reference": _json_safe(reference)},
                )
        else:
            values = _numeric_values(
                frame[column], column, context="spatial fixed effect"
            )
            builder.add(
                column,
                values,
                group="spatial_fixed",
                family="spatial_numeric",
                source_columns=(column,),
            )

    # Segment indicators ----------------------------------------------------
    segment_contract = level_contract["segment"]
    segment_levels = list(segment_contract["levels"])
    segment_reference = segment_contract["reference"]
    segment_values = _categorical_series_values(frame[unit_col], unit_col)
    unseen_segment = sorted(
        {
            _level_key(value)
            for value in segment_values
            if not any(_categories_equal(value, level) for level in segment_levels)
        }
    )
    if unseen_segment:
        if unseen_segment_policy == "error":
            raise UnseenSegmentError(
                f"segment column {unit_col!r} contains unseen segments: "
                + ", ".join(key[1] for key in unseen_segment)
            )
    if include_unit_effects:
        for level in segment_levels:
            if _categories_equal(level, segment_reference):
                continue
            values = np.asarray(
                [
                    1.0
                    if (not _is_missing_scalar(item) and _categories_equal(item, level))
                    else 0.0
                    for item in segment_values
                ],
                dtype=float,
            )
            builder.add(
                f"{unit_col}[{_format_level(level)}]",
                values,
                group="segment_fixed",
                family="segment_indicator",
                source_columns=(unit_col,),
                segment_level=level,
                metadata={"reference": _json_safe(segment_reference)},
            )

    def segment_indicator_for(level: Any) -> tuple[str, np.ndarray]:
        values = np.asarray(
            [
                1.0
                if (not _is_missing_scalar(item) and _categories_equal(item, level))
                else 0.0
                for item in segment_values
            ],
            dtype=float,
        )
        name = f"{unit_col}[{_format_level(level)}]"
        if name not in builder.used_names:
            # This can occur when include_unit_effects was False but an
            # interaction required the main effect; add it for heredity.
            builder.add(
                name,
                values,
                group="segment_fixed",
                family="segment_indicator",
                source_columns=(unit_col,),
                segment_level=level,
                metadata={"reference": _json_safe(segment_reference)},
            )
        return name, values

    # Temporal context ------------------------------------------------------
    temporal = spec.temporal
    time_context = _time_context(frame, temporal)
    t_numeric = time_context.numeric
    timestamps = time_context.timestamps

    def add_temporal_basis_columns() -> None:
        """Emit shared temporal columns and register term token mapping."""
        # Trend / polynomial ------------------------------------------------
        if temporal.trend in ("linear", "quadratic"):
            linear_name = builder.add(
                "trend_linear",
                t_numeric,
                group="temporal_shared",
                family="temporal_trend",
                source_columns=(temporal.time_col,),
                temporal_term="trend",
            )
            raw_terms.setdefault("trend", []).append(linear_name)
            if temporal.trend == "quadratic":
                quad_name = builder.add(
                    "trend_quadratic",
                    np.square(t_numeric),
                    group="temporal_shared",
                    family="temporal_quadratic",
                    source_columns=(temporal.time_col,),
                    temporal_term="trend",
                    parents=(linear_name,),
                )
                raw_terms["trend"].append(quad_name)
        if temporal.polynomial_degree > 0:
            for degree in range(1, temporal.polynomial_degree + 1):
                name = builder.add(
                    f"poly_{degree}",
                    np.power(t_numeric, degree),
                    group="temporal_shared",
                    family="temporal_polynomial",
                    source_columns=(temporal.time_col,),
                    temporal_term="polynomial",
                    parents=(
                        ("poly_1",) if degree > 1 else ()
                    ),
                )
                raw_terms.setdefault("polynomial", []).append(name)

        # Cyclic terms ------------------------------------------------------
        cyclic_order = ("hour_of_day", "weekday", "weekend", "month", "quarter")
        for term in cyclic_order:
            if term not in temporal.cyclic:
                continue
            if term == "hour_of_day":
                if time_context.numeric_mode and temporal.frequency == "yearly":
                    hours = np.zeros(n_rows, dtype=float)
                else:
                    hours = timestamps.dt.hour.to_numpy(dtype=float) + (
                        timestamps.dt.minute.to_numpy(dtype=float) / 60.0
                    ) + (
                        timestamps.dt.second.to_numpy(dtype=float) / 3600.0
                    )
                bins = int(temporal.hour_bins)
                bin_values = np.floor(hours * bins / 24.0).astype(int)
                bin_values = np.clip(bin_values, 0, bins - 1)
                levels = list(range(bins))
                declared = temporal.reference_levels.get("hour_of_day")
                if declared is None:
                    reference = levels[0]
                else:
                    reference = declared
                    if reference not in levels:
                        reference = int(
                            min(
                                bins - 1,
                                max(
                                    0,
                                    math.floor(float(reference) * bins / 24.0),
                                ),
                            )
                        )
                for level in levels:
                    if level == reference:
                        continue
                    values = (bin_values == level).astype(float)
                    name = builder.add(
                        f"hour_of_day[{level}]",
                        values,
                        group="temporal_shared",
                        family="temporal_cyclic",
                        source_columns=(temporal.time_col,),
                        temporal_term="hour_of_day",
                        level=level,
                        metadata={"reference": reference, "hour_bins": bins},
                    )
                    raw_terms.setdefault("hour_of_day", []).append(name)
                continue

            if term == "weekday":
                weekdays = timestamps.dt.dayofweek.to_numpy(dtype=int)
                levels = list(range(7))
                reference = int(
                    temporal.reference_levels.get("weekday", levels[0])
                )
                for level in levels:
                    if level == reference:
                        continue
                    values = (weekdays == level).astype(float)
                    name = builder.add(
                        f"weekday[{level}]",
                        values,
                        group="temporal_shared",
                        family="temporal_cyclic",
                        source_columns=(temporal.time_col,),
                        temporal_term="weekday",
                        level=level,
                        metadata={"reference": reference},
                    )
                    raw_terms.setdefault("weekday", []).append(name)
                continue

            if term == "weekend":
                weekdays = timestamps.dt.dayofweek.to_numpy(dtype=int)
                is_weekend = (weekdays >= 5).astype(float)
                reference = int(temporal.reference_levels.get("weekend", 0))
                values = is_weekend if reference == 0 else (1.0 - is_weekend)
                name = builder.add(
                    "weekend" if reference == 0 else "weekday",
                    values,
                    group="temporal_shared",
                    family="temporal_cyclic",
                    source_columns=(temporal.time_col,),
                    temporal_term="weekend",
                    level=1 - reference,
                    metadata={"reference": reference},
                )
                raw_terms.setdefault("weekend", []).append(name)
                continue

            if term == "month":
                months = timestamps.dt.month.to_numpy(dtype=int)
                levels = list(range(1, 13))
                reference = int(temporal.reference_levels.get("month", 1))
                for level in levels:
                    if level == reference:
                        continue
                    values = (months == level).astype(float)
                    name = builder.add(
                        f"month[{level}]",
                        values,
                        group="temporal_shared",
                        family="temporal_cyclic",
                        source_columns=(temporal.time_col,),
                        temporal_term="month",
                        level=level,
                        metadata={"reference": reference},
                    )
                    raw_terms.setdefault("month", []).append(name)
                continue

            if term == "quarter":
                quarters = timestamps.dt.quarter.to_numpy(dtype=int)
                levels = list(range(1, 5))
                reference = int(temporal.reference_levels.get("quarter", 1))
                for level in levels:
                    if level == reference:
                        continue
                    values = (quarters == level).astype(float)
                    name = builder.add(
                        f"quarter[{level}]",
                        values,
                        group="temporal_shared",
                        family="temporal_cyclic",
                        source_columns=(temporal.time_col,),
                        temporal_term="quarter",
                        level=level,
                        metadata={"reference": reference},
                    )
                    raw_terms.setdefault("quarter", []).append(name)
                continue

        # Harmonics ---------------------------------------------------------
        for harmonic in temporal.harmonics:
            period = float(harmonic.period)
            for order in range(1, harmonic.order + 1):
                angle = 2.0 * math.pi * order * t_numeric / period
                sine_name = builder.add(
                    f"harmonic_{period:g}_sin_{order}",
                    np.sin(angle),
                    group="temporal_shared",
                    family="temporal_harmonic",
                    source_columns=(temporal.time_col,),
                    temporal_term="harmonic",
                    metadata={
                        "period": period,
                        "order": order,
                        "cycle": "sin",
                    },
                )
                cosine_name = builder.add(
                    f"harmonic_{period:g}_cos_{order}",
                    np.cos(angle),
                    group="temporal_shared",
                    family="temporal_harmonic",
                    source_columns=(temporal.time_col,),
                    temporal_term="harmonic",
                    metadata={
                        "period": period,
                        "order": order,
                        "cycle": "cos",
                    },
                )
                raw_terms.setdefault("harmonic", []).extend(
                    [sine_name, cosine_name]
                )

        # Piecewise linear hinges -------------------------------------------
        if temporal.piecewise_knots:
            linear_name: Optional[str] = None
            if "trend_linear" in builder.used_names:
                linear_name = "trend_linear"
            else:
                linear_name = builder.add(
                    "piecewise_linear",
                    t_numeric,
                    group="temporal_shared",
                    family="temporal_piecewise",
                    source_columns=(temporal.time_col,),
                    temporal_term="piecewise",
                )
            piecewise_names = [linear_name]
            for knot in temporal.piecewise_knots:
                name = builder.add(
                    f"piecewise_{knot:g}",
                    np.maximum(t_numeric - float(knot), 0.0),
                    group="temporal_shared",
                    family="temporal_piecewise",
                    source_columns=(temporal.time_col,),
                    temporal_term="piecewise",
                    parents=(linear_name,),
                    metadata={"knot": float(knot)},
                )
                piecewise_names.append(name)
            raw_terms.setdefault("piecewise", []).extend(piecewise_names)

        # Optional truncated-power splines ----------------------------------
        if temporal.spline_knots:
            spline_names: list[str] = []
            powers = ("linear", "quadratic", "cubic")
            for power in range(1, int(temporal.spline_degree) + 1):
                parent = (
                    (spline_names[-1],) if spline_names else ()
                )
                name = builder.add(
                    f"spline_{powers[power - 1]}",
                    np.power(t_numeric, power),
                    group="temporal_shared",
                    family="temporal_spline",
                    source_columns=(temporal.time_col,),
                    temporal_term="spline",
                    parents=parent,
                    metadata={"power": power},
                )
                spline_names.append(name)
            for knot in temporal.spline_knots:
                hinge = np.maximum(t_numeric - float(knot), 0.0) ** int(
                    temporal.spline_degree
                )
                name = builder.add(
                    f"spline_knot_{knot:g}",
                    hinge,
                    group="temporal_shared",
                    family="temporal_spline",
                    source_columns=(temporal.time_col,),
                    temporal_term="spline",
                    metadata={"knot": float(knot), "degree": int(temporal.spline_degree)},
                )
                spline_names.append(name)
            raw_terms.setdefault("spline", []).extend(spline_names)

    add_temporal_basis_columns()

    # Event terms -----------------------------------------------------------
    event_reference_window: Optional[str] = None
    event_relative: Optional[np.ndarray] = None
    event_active: Optional[np.ndarray] = None
    if spec.event is not None:
        event = spec.event
        event_reference_window = _event_reference_window(event)
        event_relative, event_finite = _event_relative_times(
            frame, event, temporal, time_context
        )
        unit = event.window_unit or temporal.time_unit
        if _looks_like_datetimes(frame[event.start_col]):
            event_relative = event_relative
        else:
            # Numeric schedule columns are interpreted in the temporal unit.
            pass
        active = np.zeros(n_rows, dtype=bool)
        for index in range(n_rows):
            if not event_finite[index]:
                continue
            rel = float(event_relative[index])
            if any(_window_contains(rel, window) for window in event.windows):
                active[index] = True
        event_active = active
        # Window indicators: reference window omitted; outside all windows and
        # rows with missing event metadata remain zero.
        window_names = [window.name for window in event.windows]
        for window in event.windows:
            if window.name == event_reference_window:
                continue
            values = np.asarray(
                [
                    1.0
                    if event_active[index]
                    and _window_contains(float(event_relative[index]), window)
                    else 0.0
                    for index in range(n_rows)
                ],
                dtype=float,
            )
            name = builder.add(
                f"event_window[{_clean_token(window.name)}]",
                values,
                group="event_shared",
                family="event_window",
                source_columns=(event.start_col, event.end_col, temporal.time_col),
                temporal_term=window.name,
                level=window.name,
                metadata={
                    "reference_window": event_reference_window,
                    "window": window.to_dict(),
                },
            )
            raw_terms.setdefault(window.name, []).append(name)
        relative_active = np.where(event_active, event_relative, 0.0)
        if event.relative_time == "linear":
            name = builder.add(
                "event_relative_time",
                relative_active,
                group="event_shared",
                family="event_relative",
                source_columns=(event.start_col, event.end_col, temporal.time_col),
                temporal_term="relative_time",
            )
            raw_terms.setdefault("relative_time", []).append(name)
        elif event.relative_time == "quadratic":
            linear_name = builder.add(
                "event_relative_time",
                relative_active,
                group="event_shared",
                family="event_relative",
                source_columns=(event.start_col, event.end_col, temporal.time_col),
                temporal_term="relative_time",
            )
            quad_name = builder.add(
                "event_relative_time_squared",
                np.square(relative_active),
                group="event_shared",
                family="event_relative",
                source_columns=(event.start_col, event.end_col, temporal.time_col),
                temporal_term="relative_time",
                parents=(linear_name,),
            )
            raw_terms.setdefault("relative_time", []).extend(
                [linear_name, quad_name]
            )
        event_present = ~frame[event.event_id_col].isna()
        for column in event.covariates:
            if column not in frame.columns:
                raise SpatialTemporalDesignError(
                    f"frame is missing event covariate column {column!r}"
                )
            contract = level_contract["event_categorical"].get(column)
            if contract is not None:
                raw_series = frame[column]
                missing = raw_series.isna()
                if (missing & event_present).any():
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} has missing values "
                        "on rows with an event identifier"
                    )
                values = [
                    None if _is_missing_scalar(value) else _normalise_scalar(value)
                    for value in raw_series.tolist()
                ]
                reference = contract["reference"]
                for level in contract["levels"]:
                    if _categories_equal(level, reference):
                        continue
                    indicator = np.asarray(
                        [
                            1.0
                            if event_active[index]
                            and values[index] is not None
                            and _categories_equal(values[index], level)
                            else 0.0
                            for index in range(n_rows)
                        ],
                        dtype=float,
                    )
                    name = builder.add(
                        f"event_covariate[{column}][{_format_level(level)}]",
                        indicator,
                        group="event_shared",
                        family="event_covariate",
                        source_columns=(column,),
                        temporal_term=column,
                        level=level,
                        metadata={"reference": _json_safe(reference)},
                    )
                    raw_terms.setdefault(column, []).append(name)
            else:
                raw_series = frame[column]
                missing = raw_series.isna()
                if (missing & event_present).any():
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} has missing values "
                        "on rows with an event identifier"
                    )
                try:
                    numeric = pd.to_numeric(
                        raw_series, errors="raise"
                    ).to_numpy(dtype=float)
                except (TypeError, ValueError) as exc:
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} must be numeric; "
                        f"got {raw_series.dtype}"
                    ) from exc
                if not np.isfinite(numeric[~missing.to_numpy(dtype=bool)]).all():
                    raise SpatialTemporalDesignError(
                        f"event covariate column {column!r} has non-finite values"
                    )
                numeric = np.where(np.isfinite(numeric), numeric, 0.0)
                values = np.where(event_active, numeric, 0.0)
                name = builder.add(
                    f"event_covariate[{column}]",
                    values,
                    group="event_shared",
                    family="event_covariate",
                    source_columns=(column,),
                    temporal_term=column,
                )
                raw_terms.setdefault(column, []).append(name)
    # Ensure window terms exist in raw_terms for interactions even when a
    # particular window was the reference window (its basis is zero).
    if spec.event is not None:
        for window in spec.event.windows:
            raw_terms.setdefault(window.name, [])
        raw_terms.setdefault("event", [])

    # Interaction expansion -------------------------------------------------
    # Helpers to build atomic spatial and temporal basis groups.
    spatial_categorical_cache: dict[str, list[tuple[str, Any, np.ndarray]]] = {}
    unsupported_terms: list[dict[str, Any]] = []

    def spatial_basis(term: str) -> list[tuple[str, Any, np.ndarray, str]]:
        """Return (name, level, values, kind) for a spatial term."""
        if term == unit_col:
            result: list[tuple[str, Any, np.ndarray, str]] = []
            for level in segment_levels:
                if _categories_equal(level, segment_reference):
                    continue
                name, values = segment_indicator_for(level)
                result.append((name, level, values, "categorical"))
            return result
        contract = level_contract["categorical"].get(term)
        if contract is not None:
            if term in spatial_categorical_cache:
                return [
                    (name, level, values, "categorical")
                    for name, level, values in spatial_categorical_cache[term]
                ]
            values_raw = _categorical_series_values(frame[term], term)
            result = []
            for level in contract["levels"]:
                if _categories_equal(level, contract["reference"]):
                    continue
                name = f"{term}[{_format_level(level)}]"
                values = np.asarray(
                    [
                        1.0
                        if (not _is_missing_scalar(item) and _categories_equal(item, level))
                        else 0.0
                        for item in values_raw
                    ],
                    dtype=float,
                )
                result.append((name, level, values, "categorical"))
            spatial_categorical_cache[term] = [
                (name, level, values) for name, level, values, _kind in result
            ]
            return result
        # Numeric fixed effect or coordinate.
        if term not in frame.columns:
            raise SpatialTemporalDesignError(
                f"interaction references missing spatial column {term!r}"
            )
        values = _numeric_values(frame[term], term, context="spatial interaction")
        return [(term, None, values, "numeric")]

    def temporal_basis(term: str) -> list[tuple[str, Any, np.ndarray, str]]:
        """Return (name, level, values, kind) for a temporal/event term."""
        if term == "trend":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.temporal_term == "trend"
            ]
        if term == "harmonic":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.temporal_term == "harmonic"
            ]
        if term == "polynomial":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.temporal_term == "polynomial"
            ]
        if term == "piecewise":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.temporal_term == "piecewise"
            ]
        if term == "spline":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.temporal_term == "spline"
            ]
        if term == "relative_time":
            return [
                (column.name, column.level, column.values, "numeric")
                for column in builder.columns
                if column.family == "event_relative"
            ]
        if term in raw_terms:
            names = raw_terms[term]
            columns_by_name = builder.by_name()
            result = []
            for name in names:
                col = columns_by_name[name]
                kind = "categorical" if col.level is not None else "numeric"
                result.append((col.name, col.level, col.values, kind))
            return result
        if spec.event is not None and term in {w.name for w in spec.event.windows}:
            # Reference window has no column; return empty so no spurious
            # interaction is invented.
            return []
        if term in {"pre", "during", "post"} and spec.event is None:
            return []
        return []

    def temporal_basis_for_term(term: str) -> list[tuple[str, Any, np.ndarray, str]]:
        # Cyclic terms are already stored under their own token.  For a
        # temporal term with a categorical basis, expose it as categorical.
        if term in temporal.cyclic or term in {"hour_of_day", "weekday", "weekend", "month", "quarter"}:
            columns_by_name = builder.by_name()
            result = []
            for name in raw_terms.get(term, []):
                col = columns_by_name[name]
                result.append((col.name, col.level, col.values, "categorical"))
            return result
        return temporal_basis(term)

    for interaction in spec.interactions:
        left_term = interaction.left
        right_term = interaction.right
        left_is_spatial = (
            left_term == unit_col
            or left_term in spec.spatial.fixed_effects
            or left_term in spec.spatial.coordinates
        )
        if not left_is_spatial:
            # Canonical validation guarantees the other orientation.
            left_term, right_term = right_term, left_term
        left_basis = spatial_basis(left_term)
        right_basis = temporal_basis_for_term(right_term)
        if not left_basis or not right_basis:
            # An interaction with a reference-only categorical or an inactive
            # basis contributes no identifiable columns; record explicitly
            # rather than silently inventing parameters.
            unsupported_terms.append(
                {
                    "interaction": interaction.name,
                    "left": left_term,
                    "right": right_term,
                    "reason": "reference_or_inactive_basis",
                    "detail": (
                        "interaction has an empty basis under reference "
                        "coding (for example an omitted reference event "
                        "window or a reference-only categorical term)"
                    ),
                }
            )
            continue
        left_is_unit = left_term == unit_col
        left_is_categorical = all(item[3] == "categorical" for item in left_basis)
        right_is_categorical = all(item[3] == "categorical" for item in right_basis)
        if left_is_unit:
            group = (
                "segment_event"
                if spec.event is not None
                and right_term
                in {
                    *(window.name for window in spec.event.windows),
                    "relative_time",
                    *spec.event.covariates,
                }
                else "segment_temporal"
            )
            family = "segment_varying_event" if group == "segment_event" else "segment_varying_temporal"
        else:
            group = "spatial_temporal_interaction"
            family = "spatial_temporal_interaction"
        for l_name, l_level, l_values, l_kind in left_basis:
            for r_name, r_level, r_values, r_kind in right_basis:
                product = l_values * r_values
                name = f"{l_name}__x__{r_name}"
                seg_level = l_level if left_is_unit else None
                segment_varying = bool(left_is_unit)
                parents = tuple(dict.fromkeys((l_name, r_name)))
                builder.add(
                    name,
                    product,
                    group=group,
                    family=family,
                    source_columns=tuple(
                        dict.fromkeys(
                            (*_source_columns(builder, l_name), *_source_columns(builder, r_name))
                        )
                    ),
                    parents=parents,
                    segment_varying=segment_varying,
                    segment_level=seg_level,
                    temporal_term=right_term,
                    level=r_level,
                    interaction_left=left_term,
                    interaction_right=right_term,
                    metadata={
                        "left": left_term,
                        "right": right_term,
                        "left_kind": l_kind,
                        "right_kind": r_kind,
                    },
                )

    if not builder.columns:
        # A design with no columns still needs a valid n_rows matrix.
        raw_columns: list[_RawColumn] = []
    else:
        raw_columns = list(builder.columns)

    generated_names = [column.name for column in raw_columns]
    if baseline is not None:
        old_dropped = dict(baseline.get("dropped", {}))
        kept_names_set = set(baseline.get("feature_names", generated_names))
        kept_columns = [
            column for column in raw_columns if column.name in kept_names_set
        ]
        dropped = old_dropped
    else:
        if check_rank and drop_rank_deficient:
            kept_columns, dropped = _rank_drop(
                raw_columns,
                keep_intercept=keep_intercept,
                check_rank=True,
            )
        elif check_rank and not drop_rank_deficient:
            kept_columns, dropped = _rank_drop(
                raw_columns,
                keep_intercept=keep_intercept,
                check_rank=True,
            )
            if dropped:
                details = ", ".join(
                    f"{name} ({reason})" for name, reason in dropped.items()
                )
                raise RankDeficiencyError(
                    "design is rank deficient: " + details
                )
        else:
            kept_columns = raw_columns
            dropped = {}
    if strict_rank and dropped and baseline is None:
        details = ", ".join(
            f"{name} ({reason})" for name, reason in dropped.items()
        )
        raise RankDeficiencyError(f"design is rank deficient: {details}")

    kept_names = tuple(column.name for column in kept_columns)
    features = pd.DataFrame(
        {column.name: column.values for column in kept_columns},
        index=frame.index,
        dtype=float,
    )
    parents = {
        column.name: tuple(
            parent for parent in column.parents if parent in set(kept_names)
        )
        for column in kept_columns
        if any(parent in set(kept_names) for parent in column.parents)
    }
    groups_mutable: dict[str, list[str]] = {}
    feature_terms: dict[str, dict[str, Any]] = {}
    for column in kept_columns:
        groups_mutable.setdefault(column.group, []).append(column.name)
        feature_terms[column.name] = {
            "group": column.group,
            "family": column.family,
            "source_columns": list(column.source_columns),
            "parents": list(column.parents),
            "segment_varying": bool(column.segment_varying),
            "segment_level": column.segment_level,
            "temporal_term": column.temporal_term,
            "level": column.level,
            "interaction_left": column.interaction_left,
            "interaction_right": column.interaction_right,
            "metadata": _json_safe(column.metadata),
        }
    groups = MappingProxyType(
        {name: tuple(members) for name, members in groups_mutable.items()}
    )
    offset, offset_name, offset_kind = _extract_offset(frame, spec)

    references: dict[str, Any] = {
        "spatial": {
            "unit_col": unit_col,
            "segment_reference": _json_safe(segment_reference),
            "segment_levels": [_json_safe(level) for level in segment_levels],
            "categorical": {
                column: {
                    "reference": _json_safe(contract["reference"]),
                    "levels": [_json_safe(level) for level in contract["levels"]],
                }
                for column, contract in level_contract["categorical"].items()
            },
        },
        "temporal": {
            "reference_origin": temporal.reference_origin,
            "time_zone": temporal.time_zone,
            "time_unit": temporal.time_unit,
            "reference_levels": _json_safe(dict(temporal.reference_levels)),
            "hour_bins": int(temporal.hour_bins),
        },
        "event": None
        if spec.event is None
        else {
            "reference_window": event_reference_window,
            "windows": [window.name for window in spec.event.windows],
            "covariates": list(spec.event.covariates),
            "event_categorical": {
                column: {
                    "reference": _json_safe(contract["reference"]),
                    "levels": [_json_safe(level) for level in contract["levels"]],
                }
                for column, contract in level_contract["event_categorical"].items()
            },
        },
        "include_intercept": keep_intercept,
        "include_unit_effects": include_unit_effects,
    }
    baseline_payload: dict[str, Any] = {
        "schema": "spatial_temporal_baseline_v1",
        "spec_fingerprint": spec.fingerprint(),
        "spec": spec.canonical_payload(),
        "levels": _json_safe(level_contract),
        "feature_names": list(kept_names),
        "generated_feature_names": generated_names,
        "dropped": dict(dropped),
        "include_unit_effects": include_unit_effects,
        "include_intercept": keep_intercept,
        "offset_kind": offset_kind,
        "offset_name": offset_name,
        "references": references,
        "event_reference_window": event_reference_window,
    }

    schema_payload = {
        "schema": "compiled_spatial_temporal_schema_v1",
        "spec_fingerprint": spec.fingerprint(),
        "feature_names": list(kept_names),
        "groups": {name: list(members) for name, members in groups.items()},
        "parents": {name: list(members) for name, members in parents.items()},
        "references": references,
        "baseline": baseline_payload,
        "offset_kind": offset_kind,
        "include_intercept": keep_intercept,
        "include_unit_effects": include_unit_effects,
        "dropped": dict(dropped),
    }
    schema_fingerprint = _stable_hash(schema_payload)
    matrix_fingerprint = _matrix_fingerprint(
        raw_columns,
        feature_names=kept_names,
        offset=offset,
        offset_kind=offset_kind,
    )
    design_fingerprint = _stable_hash(
        {
            "schema_fingerprint": schema_fingerprint,
            "matrix_fingerprint": matrix_fingerprint,
        }
    )
    metadata = {
        "compiler": "spatial_temporal.compiler.v1",
        "include_intercept": keep_intercept,
        "include_unit_effects": include_unit_effects,
        "spatial_fixed_effects": list(spec.spatial.fixed_effects),
        "coordinates_not_implicitly_compiled": list(spec.spatial.coordinates),
        "segment_column": unit_col,
        "segment_levels": [_json_safe(level) for level in segment_levels],
        "segment_reference": _json_safe(segment_reference),
        "temporal_components": _describe_temporal_components(temporal),
        "event_reference_window": event_reference_window,
        "offset": {
            "name": offset_name,
            "kind": offset_kind,
            "is_feature": False,
            "length": int(len(offset)),
        },
        "dependence_metadata": spec.stochastic_dependence_metadata,
        "adjacency_ref": spec.spatial.adjacency_ref,
        "schema_fingerprint": schema_fingerprint,
        "matrix_fingerprint": matrix_fingerprint,
        "design_fingerprint": design_fingerprint,
        "n_rows": int(n_rows),
        "n_generated": len(generated_names),
        "n_features": len(kept_names),
        "dropped": dict(dropped),
        "groups": {name: list(members) for name, members in groups.items()},
        "feature_terms": feature_terms,
        "segment_varying_columns": [
            name
            for name, term in feature_terms.items()
            if term["segment_varying"]
        ],
        "unsupported_terms": list(unsupported_terms),
        "unseen_level_policy": unseen_level_policy,
        "unseen_segment_policy": unseen_segment_policy,
    }
    rank = 0 if not kept_names else int(
        np.linalg.matrix_rank(features.to_numpy(dtype=float))
    )
    return CompiledDesign(
        spec=spec,
        features=features,
        feature_names=kept_names,
        groups=groups,
        parents=MappingProxyType(parents),
        references=MappingProxyType(references),
        baseline=MappingProxyType(baseline_payload),
        offset=offset,
        offset_name=offset_name,
        offset_kind=offset_kind,
        dropped=MappingProxyType(dropped),
        generated_feature_names=tuple(generated_names),
        metadata=MappingProxyType(metadata),
        schema_fingerprint=schema_fingerprint,
        matrix_fingerprint=matrix_fingerprint,
        design_fingerprint=design_fingerprint,
        rank=rank,
        n_rows=n_rows,
        feature_terms=MappingProxyType(
            {
                name: MappingProxyType(term)
                for name, term in feature_terms.items()
            }
        ),
    )


def _source_columns(builder: _RawBuilder, name: str) -> tuple[str, ...]:
    for column in builder.columns:
        if column.name == name:
            return column.source_columns
    return ()


def compile_design(
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    *,
    baseline: Optional[Mapping[str, Any]] = None,
    fit: Optional[bool] = None,
    include_intercept: Optional[bool] = None,
    include_unit_effects: Optional[bool] = None,
    unseen_level: str = "error",
    unseen_segment: str = "error",
    check_rank: bool = True,
    strict_rank: bool = False,
    drop_rank_deficient: bool = True,
) -> CompiledDesign:
    """Compile a deterministic design representation for ``spec``.

    Parameters
    ----------
    frame
        Input panel.  Required columns are declared by the specification.
    spec
        Canonical :class:`SpatialTemporalSpec`.
    baseline
        Training baseline returned by a previous fit.  Prediction compilation
        uses its frozen levels, references and retained column order.
    fit
        Whether this is a training compile.  Defaults to ``baseline is None``.
    include_intercept, include_unit_effects
        Optional explicit overrides.  By default the specification's
        intercept flag is used and segment indicators are included when
        spatial fixed effects or unit interactions require them.  Model
        fitting enables segment indicators explicitly for fair shared versus
        segment-varying comparison.
    unseen_level, unseen_segment
        Explicit policies for prediction-time levels.  ``"error"`` raises,
        ``"zero"``/``"reference"`` encode an unknown level as reference zeros,
        and ``"shared"`` is accepted as an alias for reference on segments.
    check_rank, strict_rank, drop_rank_deficient
        Deterministic rank diagnostics.  Dropped columns are recorded; strict
        mode raises :class:`RankDeficiencyError`.
    """

    fit_flag = baseline is None if fit is None else bool(fit)
    return _compile_internal(
        frame,
        spec,
        baseline=baseline,
        fit=fit_flag,
        include_intercept=include_intercept,
        include_unit_effects=include_unit_effects,
        unseen_level_policy=unseen_level,
        unseen_segment_policy=unseen_segment,
        check_rank=check_rank,
        strict_rank=strict_rank,
        drop_rank_deficient=drop_rank_deficient,
    )


def compile_spatial_temporal_design(
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    **kwargs: Any,
) -> CompiledDesign:
    """Alias for :func:`compile_design`."""

    return compile_design(frame, spec, **kwargs)


def transform_design(
    frame: pd.DataFrame,
    fitted_or_baseline: Any,
    *,
    unseen_level: str = "error",
    unseen_segment: str = "error",
    strict_rank: bool = False,
) -> CompiledDesign:
    """Compile a prediction frame against a frozen training baseline."""

    if hasattr(fitted_or_baseline, "baseline") and hasattr(
        fitted_or_baseline, "spec"
    ):
        baseline = fitted_or_baseline.baseline
        spec = fitted_or_baseline.spec
    elif isinstance(fitted_or_baseline, Mapping) and "spec" in fitted_or_baseline:
        baseline = fitted_or_baseline
        spec = SpatialTemporalSpec.from_dict(fitted_or_baseline["spec"])
    elif isinstance(fitted_or_baseline, CompiledDesign):
        baseline = fitted_or_baseline.baseline
        spec = fitted_or_baseline.spec
    else:
        raise TypeError(
            "fitted_or_baseline must be a fitted model, CompiledDesign or "
            "baseline mapping containing a specification"
        )
    return compile_design(
        frame,
        spec,
        baseline=baseline,
        fit=False,
        unseen_level=unseen_level,
        unseen_segment=unseen_segment,
        check_rank=False,
        strict_rank=strict_rank,
    )


def feature_schema_fingerprint(spec: SpatialTemporalSpec) -> str:
    """Return the deterministic specification-level schema fingerprint."""

    if not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    payload = {
        "schema": "spatial_temporal_schema_v1",
        "spec_fingerprint": spec.fingerprint(),
        "spatial": spec.spatial.to_dict(),
        "temporal": spec.temporal.to_dict(),
        "event": None if spec.event is None else spec.event.to_dict(),
        "interactions": [term.to_dict() for term in spec.interactions],
        "offset_kind": (
            "log_exposure"
            if spec.exposure_col is not None and spec.exposure_transform == "log"
            else "identity_exposure"
            if spec.exposure_col is not None
            else "identity"
            if spec.offset_col is not None
            else "none"
        ),
    }
    return _stable_hash(payload)


class SpatialTemporalCompiler:
    """Stateful wrapper around :func:`compile_design`/prediction transform."""

    def __init__(
        self,
        spec: SpatialTemporalSpec,
        *,
        include_intercept: Optional[bool] = None,
        include_unit_effects: Optional[bool] = None,
        unseen_level: str = "error",
        unseen_segment: str = "error",
        strict_rank: bool = False,
    ) -> None:
        if not isinstance(spec, SpatialTemporalSpec):
            raise TypeError("spec must be a SpatialTemporalSpec")
        self.spec = spec
        self.include_intercept = include_intercept
        self.include_unit_effects = include_unit_effects
        self.unseen_level = unseen_level
        self.unseen_segment = unseen_segment
        self.strict_rank = strict_rank
        self.baseline: Optional[Mapping[str, Any]] = None

    def fit(self, frame: pd.DataFrame) -> "SpatialTemporalCompiler":
        design = compile_design(
            frame,
            self.spec,
            fit=True,
            include_intercept=self.include_intercept,
            include_unit_effects=self.include_unit_effects,
            strict_rank=self.strict_rank,
        )
        self.baseline = design.baseline
        self.design_ = design
        return self

    def transform(
        self,
        frame: pd.DataFrame,
        *,
        unseen_level: Optional[str] = None,
        unseen_segment: Optional[str] = None,
    ) -> CompiledDesign:
        if self.baseline is None:
            raise RuntimeError("compiler must be fitted before transform")
        return compile_design(
            frame,
            self.spec,
            baseline=self.baseline,
            fit=False,
            unseen_level=self.unseen_level if unseen_level is None else unseen_level,
            unseen_segment=(
                self.unseen_segment if unseen_segment is None else unseen_segment
            ),
            check_rank=False,
        )

    def fit_transform(self, frame: pd.DataFrame) -> CompiledDesign:
        return self.fit(frame).design_
