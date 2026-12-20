"""Issue-time feature provenance validation for temporal forecasting.

Every temporal feature used by a forecast must be available at the forecast
issue time.  ``TemporalFeatureProvenance`` records the source information
needed for that check: the feature name, observation time, availability time,
forecast issue time and source type.  ``validate_temporal_features`` raises
``TemporalLeakageError`` when any feature is unavailable.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "TemporalFeatureProvenance",
    "TemporalLeakageError",
    "normalise_feature_provenance",
    "validate_temporal_features",
]

_REQUIRED_FIELDS = (
    "feature_name",
    "observation_time",
    "available_at",
    "forecast_issue_time",
    "source_type",
)

_DATETIME_SCALARS = (
    pd.Timestamp,
    np.datetime64,
    _dt.datetime,
    _dt.date,
)


class TemporalLeakageError(ValueError):
    """Raised when a temporal feature is not available at issue time."""


def _metadata_value(value: Any) -> Any:
    if isinstance(value, (pd.Series, pd.Index)):
        return [_metadata_value(item) for item in value.tolist()]
    if isinstance(value, np.ndarray):
        return [_metadata_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): _metadata_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_metadata_value(item) for item in value]
    return value


def _is_sequence(value: Any) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, (pd.Series, pd.Index, list, tuple))


def _sequence_length(value: Any) -> Optional[int]:
    if _is_sequence(value):
        return len(value)
    return None


def _record_from_mapping(
    payload: Mapping[str, Any],
    *,
    feature_name: Optional[str] = None,
) -> "TemporalFeatureProvenance":
    data = dict(payload)
    if feature_name is not None and "feature_name" not in data:
        data["feature_name"] = feature_name
    missing = [
        field
        for field in _REQUIRED_FIELDS
        if field != "forecast_issue_time"
        and (field not in data or data[field] is None)
    ]
    if "forecast_issue_time" not in data:
        data["forecast_issue_time"] = None
    if missing:
        raise ValueError(
            "feature provenance is missing required field(s): "
            + ", ".join(missing)
        )
    return TemporalFeatureProvenance(
        feature_name=str(data["feature_name"]),
        observation_time=data["observation_time"],
        available_at=data["available_at"],
        forecast_issue_time=data["forecast_issue_time"],
        source_type=str(data["source_type"]),
    )


@dataclass(frozen=True)
class TemporalFeatureProvenance:
    """Availability metadata for one forecast feature.

    ``observation_time`` records when the feature describes or was observed.
    ``available_at`` records when the value became usable for a forecast.
    Validation requires ``available_at <= forecast_issue_time`` for every row.
    """

    feature_name: str
    observation_time: Any
    available_at: Any
    forecast_issue_time: Any = None
    source_type: str = "observed"

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("feature_name must be a non-empty string")
        if not isinstance(self.source_type, str) or not self.source_type.strip():
            raise ValueError("source_type must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "observation_time": _metadata_value(self.observation_time),
            "available_at": _metadata_value(self.available_at),
            "forecast_issue_time": _metadata_value(self.forecast_issue_time),
            "source_type": self.source_type,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        feature_name: Optional[str] = None,
    ) -> "TemporalFeatureProvenance":
        return _record_from_mapping(payload, feature_name=feature_name)


def normalise_feature_provenance(
    provenance: Any,
) -> list[TemporalFeatureProvenance]:
    """Convert supported provenance inputs to a flat list of records."""
    if provenance is None:
        return []
    if isinstance(provenance, TemporalFeatureProvenance):
        return [provenance]
    if isinstance(provenance, Mapping):
        if "feature_name" in provenance:
            return [_record_from_mapping(provenance)]
        records: list[TemporalFeatureProvenance] = []
        for name, value in provenance.items():
            if isinstance(value, TemporalFeatureProvenance):
                if value.feature_name != str(name):
                    raise ValueError(
                        f"provenance key {name!r} does not match "
                        f"feature_name {value.feature_name!r}"
                    )
                records.append(value)
            elif isinstance(value, Mapping):
                records.append(
                    _record_from_mapping(value, feature_name=str(name))
                )
            else:
                raise TypeError(
                    "feature provenance values must be mappings or "
                    "TemporalFeatureProvenance records"
                )
        return records
    if isinstance(provenance, (str, bytes)):
        raise TypeError("feature provenance must be a record or sequence of records")
    if isinstance(provenance, Iterable):
        records = []
        for item in provenance:
            records.extend(normalise_feature_provenance(item))
        return records
    raise TypeError("feature provenance must be a record or sequence of records")


def _looks_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    if any(isinstance(value, _DATETIME_SCALARS) for value in non_null):
        return True
    if non_null.dtype == object or pd.api.types.is_string_dtype(series):
        try:
            pd.to_datetime(non_null, errors="raise")
        except (TypeError, ValueError, OverflowError):
            return False
        return True
    return False


def _as_series(
    value: Any,
    *,
    n_rows: int,
    label: str,
    feature_name: str,
) -> pd.Series:
    if isinstance(value, (pd.Series, pd.Index)):
        data = value.tolist()
    elif isinstance(value, np.ndarray):
        data = value.tolist()
    elif isinstance(value, (list, tuple)):
        data = list(value)
    else:
        data = [value]
    if len(data) == 1:
        data = data * n_rows
    elif len(data) != n_rows:
        raise ValueError(
            f"feature provenance {label} for {feature_name!r} has length "
            f"{len(data)}; expected {n_rows}"
        )
    series = pd.Series(data)
    if _looks_datetime(series):
        return pd.to_datetime(series, errors="raise")
    return pd.to_numeric(series, errors="coerce")


def _infer_n_rows(
    records: Sequence[TemporalFeatureProvenance],
    forecast_issue_time: Any,
) -> int:
    lengths: set[int] = set()
    for record in records:
        for value in (
            record.observation_time,
            record.available_at,
            record.forecast_issue_time,
        ):
            length = _sequence_length(value)
            if length is not None:
                lengths.add(length)
    issue_length = _sequence_length(forecast_issue_time)
    if issue_length is not None:
        lengths.add(issue_length)
    if len(lengths) > 1:
        raise ValueError(
            "feature provenance arrays have inconsistent lengths: "
            + ", ".join(str(item) for item in sorted(lengths))
        )
    return lengths.pop() if lengths else 1


def validate_temporal_features(
    provenance: Any,
    *,
    forecast_issue_time: Any = None,
    n_rows: Optional[int] = None,
    required_features: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Validate feature provenance and return JSON-safe metadata records.

    Every validated feature must satisfy
    ``available_at <= forecast_issue_time`` for all rows.  Missing metadata or
    a feature that is later than the forecast issue time raises
    :class:`TemporalLeakageError`.
    """
    records = normalise_feature_provenance(provenance)
    if required_features is not None:
        present = {record.feature_name for record in records}
        missing = sorted(
            str(name) for name in required_features if str(name) not in present
        )
        if missing:
            if len(missing) == 1:
                message = (
                    f"Feature {missing[0]} is unavailable at forecast issue time."
                )
            else:
                message = (
                    "Features "
                    + ", ".join(missing)
                    + " are unavailable at forecast issue time."
                )
            raise TemporalLeakageError(message)
    if not records:
        return []
    row_count = n_rows if n_rows is not None else _infer_n_rows(
        records, forecast_issue_time
    )
    if row_count < 1:
        raise ValueError("n_rows must be positive")
    metadata: list[dict[str, Any]] = []
    for record in records:
        issue_value = (
            forecast_issue_time
            if forecast_issue_time is not None
            else record.forecast_issue_time
        )
        if issue_value is None:
            raise TemporalLeakageError(
                f"Feature {record.feature_name} is unavailable at forecast issue time."
            )
        available = _as_series(
            record.available_at,
            n_rows=row_count,
            label="available_at",
            feature_name=record.feature_name,
        )
        issue = _as_series(
            issue_value,
            n_rows=row_count,
            label="forecast_issue_time",
            feature_name=record.feature_name,
        )
        observation = _as_series(
            record.observation_time,
            n_rows=row_count,
            label="observation_time",
            feature_name=record.feature_name,
        )
        if (
            available.isna().any()
            or issue.isna().any()
            or observation.isna().any()
        ):
            raise TemporalLeakageError(
                f"Feature {record.feature_name} is unavailable at forecast issue time."
            )
        try:
            unavailable = available > issue
        except TypeError as exc:
            raise ValueError(
                f"feature provenance times for {record.feature_name!r} "
                "are not comparable"
            ) from exc
        if bool(unavailable.any()):
            raise TemporalLeakageError(
                f"Feature {record.feature_name} is unavailable at forecast issue time."
            )
        metadata.append(
            {
                "feature_name": record.feature_name,
                "observation_time": _metadata_value(record.observation_time),
                "available_at": _metadata_value(record.available_at),
                "forecast_issue_time": _metadata_value(issue_value),
                "source_type": record.source_type,
            }
        )
    return metadata
