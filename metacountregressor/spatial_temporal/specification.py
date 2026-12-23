"""Family-independent spatial-temporal specification API.

This module is the configuration layer for the shared spatial-temporal feature
compiler.  It defines immutable configuration objects for spatial layout,
temporal features, event-relative windows, interactions and offset/exposure
semantics.  It deliberately contains no family, link, dispersion, optimizer or
search-penalty settings.

The canonical :class:`TemporalSpec` is defined here and is authoritative for
the shared spatial-temporal layer.  It describes general temporal effects;
:class:`EventSpec` describes event-relative effects; :class:`SpatialSpec`
describes spatial structure; and :class:`SpatialTemporalSpec` composes them.
This package is standalone: it does not import, modify or depend on legacy
temporal implementations or CMF modules.  New development uses these canonical
classes directly.

Capability negotiation contract
-------------------------------
Estimator adapters declare what they implement with
:class:`EstimatorCapabilities`.  Each adapter passes an immutable set of
capability tokens to :meth:`SpatialTemporalSpec.validate_capabilities` (or
:meth:`SpatialTemporalSpec.validate_for_estimator`).  The specification exposes
the tokens it needs through :meth:`SpatialTemporalSpec.required_capabilities`;
a missing token raises :class:`UnsupportedCapabilityError` with the exact
missing token names.  The deterministic tokens are documented in
:data:`CAPABILITY_DESCRIPTIONS`.

AR1 and CAR declarations are separate metadata in
:class:`StochasticDependenceSpec`.  They do not add deterministic dummy columns
and do not claim that a stochastic likelihood is implemented.  The PR A
capability set (:data:`PR_A_CAPABILITIES`) therefore excludes the
``dependence:ar1`` and ``dependence:car`` tokens.  An adapter may only advertise
those tokens when it implements the corresponding likelihood.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Optional
from zoneinfo import ZoneInfo

__all__ = [
    "CAPABILITY_CONTRACT",
    "CAPABILITY_DESCRIPTIONS",
    "PR_A_CAPABILITIES",
    "SPATIAL_FIXED_EFFECTS",
    "TEMPORAL_TREND",
    "TEMPORAL_CYCLIC",
    "TEMPORAL_HARMONICS",
    "TEMPORAL_POLYNOMIAL",
    "TEMPORAL_PIECEWISE",
    "TEMPORAL_SPLINES",
    "EVENT_WINDOWS",
    "EVENT_RELATIVE_TIME",
    "EVENT_COVARIATES",
    "INTERACTIONS",
    "LOG_EXPOSURE",
    "IDENTITY_EXPOSURE",
    "IDENTITY_OFFSET",
    "DEPENDENCE_AR1",
    "DEPENDENCE_CAR",
    "SpecificationError",
    "UnsupportedCapabilityError",
    "HarmonicTerm",
    "EventWindow",
    "InteractionTerm",
    "SpatialSpec",
    "TemporalSpec",
    "EventSpec",
    "StochasticDependenceSpec",
    "EstimatorCapabilities",
    "SpatialTemporalSpec",
    "default_event_windows",
]


SPATIAL_FIXED_EFFECTS = "spatial_fixed_effects"
TEMPORAL_TREND = "temporal_trend"
TEMPORAL_CYCLIC = "temporal_cyclic"
TEMPORAL_HARMONICS = "temporal_harmonics"
TEMPORAL_POLYNOMIAL = "temporal_polynomial"
TEMPORAL_PIECEWISE = "temporal_piecewise"
TEMPORAL_SPLINES = "temporal_splines"
EVENT_WINDOWS = "event_windows"
EVENT_RELATIVE_TIME = "event_relative_time"
EVENT_COVARIATES = "event_covariates"
INTERACTIONS = "interactions"
LOG_EXPOSURE = "offset:log_exposure"
IDENTITY_EXPOSURE = "offset:identity_exposure"
IDENTITY_OFFSET = "offset:identity"
DEPENDENCE_AR1 = "dependence:ar1"
DEPENDENCE_CAR = "dependence:car"

CAPABILITY_DESCRIPTIONS = MappingProxyType(
    {
        SPATIAL_FIXED_EFFECTS: (
            "Compile configuration-time spatial fixed-effect covariates and "
            "categorical references."
        ),
        TEMPORAL_TREND: "Compile a configured linear or quadratic time trend.",
        TEMPORAL_CYCLIC: (
            "Compile configured categorical temporal terms (hour_of_day, "
            "weekday, weekend, month or quarter)."
        ),
        TEMPORAL_HARMONICS: "Compile configured harmonic cycles with explicit period.",
        EVENT_WINDOWS: (
            "Compile event-relative indicator windows from a generic event "
            "schedule without future leakage."
        ),
        EVENT_RELATIVE_TIME: (
            "Compile configured continuous event-relative time terms from a "
            "generic event schedule without future leakage."
        ),
        EVENT_COVARIATES: (
            "Compile event-specific covariates associated with event identifiers."
        ),
        INTERACTIONS: (
            "Compile configured spatial-temporal or event interactions with "
            "deterministic naming and hierarchy metadata."
        ),
        LOG_EXPOSURE: (
            "Consume a strictly positive exposure vector as a log-link count "
            "offset (log(exposure))."
        ),
        IDENTITY_EXPOSURE: (
            "Consume an exposure vector with identity semantics for a "
            "non-log-link estimator."
        ),
        IDENTITY_OFFSET: (
            "Consume a finite additive offset vector on the identity scale, "
            "for example a Gaussian mean model."
        ),
        DEPENDENCE_AR1: (
            "Declare AR(1) temporal dependence metadata. This requires a "
            "separate stochastic likelihood implementation and is not "
            "provided by PR A."
        ),
        DEPENDENCE_CAR: (
            "Declare CAR spatial dependence metadata. This requires directed "
            "adjacency metadata plus a separate stochastic likelihood "
            "implementation and is not provided by PR A."
        ),
    }
)

CAPABILITY_CONTRACT = MappingProxyType(
    {
        "version": "spatial_temporal_capability_v1",
        "tokens": tuple(CAPABILITY_DESCRIPTIONS),
        "rules": (
            "Specifications carry no family, link, dispersion, optimizer or "
            "search-penalty fields.",
            "Estimator adapters advertise implemented tokens with "
            "EstimatorCapabilities.",
            "SpatialTemporalSpec.validate_capabilities raises "
            "UnsupportedCapabilityError for every missing required token.",
            "AR1 and CAR are metadata only in PR A; no estimator adapter may "
            "claim dependence:ar1 or dependence:car without an implemented "
            "stochastic likelihood.",
        ),
    }
)


class SpecificationError(ValueError):
    """Raised when a spatial-temporal specification is invalid."""


class UnsupportedCapabilityError(SpecificationError):
    """Raised when an estimator adapter lacks a required capability."""


def _check_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(
            f"{field_name} must be a non-empty string; got {value!r}"
        )
    return value


def _optional_str(value: Any, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _check_non_empty_str(value, field_name)


def _normalise_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise SpecificationError(f"{field_name} must be a mapping")
    out: dict[str, Any] = {}
    for key, item in value.items():
        out[_check_non_empty_str(key, f"{field_name} key")] = item
    return MappingProxyType(out)


def _normalise_reference_value(value: Any, field_name: str) -> Any:
    if isinstance(value, Mapping) or isinstance(value, (list, tuple, set, frozenset)):
        raise SpecificationError(f"{field_name} must be a scalar value")
    if value is None:
        raise SpecificationError(f"{field_name} cannot be None")
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        raise SpecificationError(f"{field_name} must be finite")
    try:
        hash(value)
    except TypeError as exc:
        raise SpecificationError(f"{field_name} must be hashable") from exc
    return value


def _normalise_reference_levels(value: Any, field_name: str) -> Mapping[str, Any]:
    mapping = _normalise_mapping(value, field_name)
    out = {
        key: _normalise_reference_value(item, f"{field_name}[{key!r}]")
        for key, item in mapping.items()
    }
    return MappingProxyType(out)


def _normalise_column_tuple(
    value: Any,
    field_name: str,
    *,
    allow_single_string: bool = True,
    min_length: int = 0,
) -> tuple[str, ...]:
    if value is None:
        result: tuple[str, ...] = ()
    elif isinstance(value, str):
        if not allow_single_string:
            raise SpecificationError(
                f"{field_name} must be a sequence of column names, not a string"
            )
        result = (value,)
    elif isinstance(value, Mapping):
        raise SpecificationError(f"{field_name} must be a sequence of column names")
    else:
        try:
            items = list(value)
        except TypeError as exc:
            raise SpecificationError(
                f"{field_name} must be a sequence of column names"
            ) from exc
        result = tuple(items)
    for item in result:
        _check_non_empty_str(item, f"{field_name} entry")
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in result:
        if item in seen and item not in duplicates:
            duplicates.append(item)
        seen.add(item)
    if duplicates:
        raise SpecificationError(
            f"{field_name} contains duplicate column name(s): "
            + ", ".join(repr(item) for item in duplicates)
        )
    if result and len(result) < min_length:
        raise SpecificationError(
            f"{field_name} must contain at least {min_length} column names; "
            f"got {len(result)}"
        )
    return result


_TIME_UNIT_ALIASES = {
    "s": "seconds",
    "sec": "seconds",
    "secs": "seconds",
    "second": "seconds",
    "seconds": "seconds",
    "m": "minutes",
    "min": "minutes",
    "mins": "minutes",
    "minute": "minutes",
    "minutes": "minutes",
    "h": "hours",
    "hr": "hours",
    "hrs": "hours",
    "hour": "hours",
    "hours": "hours",
    "d": "days",
    "day": "days",
    "days": "days",
    "w": "weeks",
    "wk": "weeks",
    "wks": "weeks",
    "week": "weeks",
    "weeks": "weeks",
}
_TIME_UNIT_SECONDS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
}
_CALENDAR_UNIT_WORDS = {
    "month",
    "months",
    "quarter",
    "quarters",
    "year",
    "years",
    "annual",
    "annually",
}
_FREQUENCY_FIXED_WORDS = {
    "secondly": "seconds",
    "minutely": "minutes",
    "hourly": "hours",
    "daily": "days",
    "weekly": "weeks",
}
_FREQUENCY_CALENDAR_WORDS = {
    "monthly": "monthly",
    "quarterly": "quarterly",
    "yearly": "yearly",
    "annual": "yearly",
    "annually": "yearly",
}


def _normalise_time_unit(value: Any, field_name: str = "time_unit") -> str:
    if not isinstance(value, str):
        raise SpecificationError(
            f"{field_name} must be one of seconds, minutes, hours, days or "
            f"weeks; got {value!r}"
        )
    key = value.strip().lower()
    if key in _TIME_UNIT_ALIASES:
        return _TIME_UNIT_ALIASES[key]
    if key in _CALENDAR_UNIT_WORDS:
        raise SpecificationError(
            f"{field_name} uses incompatible non-fixed time unit {value!r}; "
            "use seconds, minutes, hours, days or weeks"
        )
    raise SpecificationError(
        f"{field_name} must be one of seconds, minutes, hours, days or weeks; "
        f"got {value!r}"
    )


def _parse_frequency(
    value: Any, time_unit: str
) -> tuple[Optional[float], Optional[str]]:
    if isinstance(value, bool):
        raise SpecificationError(f"frequency must be a positive duration; got {value!r}")
    if isinstance(value, _dt.timedelta):
        seconds = value.total_seconds()
        if not math.isfinite(seconds) or seconds <= 0:
            raise SpecificationError(f"frequency must be positive and finite; got {value!r}")
        return float(seconds), None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise SpecificationError(f"frequency must be positive and finite; got {value!r}")
        return number * _TIME_UNIT_SECONDS[time_unit], None
    if not isinstance(value, str):
        raise SpecificationError(
            f"frequency must be a duration string, timedelta or positive number; got {value!r}"
        )
    text = value.strip()
    if not text:
        raise SpecificationError("frequency must be a non-empty duration")
    key = text.lower()
    if key in _FREQUENCY_CALENDAR_WORDS:
        return None, _FREQUENCY_CALENDAR_WORDS[key]
    if key in _FREQUENCY_FIXED_WORDS:
        return _TIME_UNIT_SECONDS[_FREQUENCY_FIXED_WORDS[key]], None
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([A-Za-z]+)", text)
    if match is None:
        raise SpecificationError(
            "frequency must be a positive fixed duration (for example '1h', "
            "15min or 'daily') or a calendar frequency (monthly, quarterly, "
            f"yearly); got {value!r}"
        )
    amount = float(match.group(1))
    if not math.isfinite(amount) or amount <= 0:
        raise SpecificationError(f"frequency must be positive and finite; got {value!r}")
    unit = _normalise_time_unit(match.group(2), field_name="frequency unit")
    return amount * _TIME_UNIT_SECONDS[unit], None


_CANONICAL_FIXED_FREQUENCIES = {
    1.0: "secondly",
    60.0: "minutely",
    3600.0: "hourly",
    86400.0: "daily",
    604800.0: "weekly",
}


def _normalise_frequency_value(
    value: Any, time_unit: str
) -> str:
    seconds, calendar = _parse_frequency(value, time_unit)
    if calendar is not None:
        return calendar
    assert seconds is not None
    return _CANONICAL_FIXED_FREQUENCIES.get(seconds, f"{seconds:g}s")


def _normalise_reference_origin(value: Any) -> str:
    if value is None:
        raise SpecificationError(
            "reference_origin must be a date, datetime or ISO-8601 string"
        )
    if isinstance(value, _dt.datetime):
        parsed = value
    elif isinstance(value, _dt.date):
        parsed = _dt.datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise SpecificationError("reference_origin must be non-empty")
        iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = _dt.datetime.fromisoformat(iso_text)
        except ValueError as exc:
            raise SpecificationError(
                "reference_origin must be a valid ISO-8601 date or datetime; "
                f"got {value!r}"
            ) from exc
    elif hasattr(value, "to_pydatetime"):
        parsed = value.to_pydatetime()
    else:
        raise SpecificationError(
            "reference_origin must be a date, datetime or ISO-8601 string; "
            f"got {value!r}"
        )
    return parsed.isoformat()


def _normalise_time_zone(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(
            f"time_zone must be a non-empty IANA time zone name; got {value!r}"
        )
    name = value.strip()
    try:
        ZoneInfo(name)
    except Exception as exc:
        raise SpecificationError(
            f"time_zone must be a valid IANA time zone name; got {value!r}"
        ) from exc
    return name


_CYCLIC_TERMS = ("hour_of_day", "weekday", "weekend", "month", "quarter")
_CYCLIC_ALIASES = {
    "weekday_weekend": "weekend",
    "is_weekend": "weekend",
}
_CYCLIC_REFERENCE_BOUNDS = {
    "hour_of_day": (0, 23),
    "weekday": (0, 6),
    "weekend": (0, 1),
    "month": (1, 12),
    "quarter": (1, 4),
}


def _normalise_cyclic(value: Any) -> tuple[str, ...]:
    items = _normalise_column_tuple(
        value, "cyclic", allow_single_string=True
    )
    if items == ("none",):
        return ()
    if "none" in items:
        raise SpecificationError(
            "cyclic='none' cannot be combined with other cyclic terms"
        )
    normalised: list[str] = []
    seen: set[str] = set()
    for item in items:
        canonical = _CYCLIC_ALIASES.get(item, item)
        if canonical not in _CYCLIC_TERMS:
            raise SpecificationError(
                f"cyclic term must be one of {list(_CYCLIC_TERMS)}; got {item!r}"
            )
        if canonical in seen:
            raise SpecificationError(
                f"cyclic contains duplicate term {canonical!r}"
            )
        seen.add(canonical)
        normalised.append(canonical)
    return tuple(normalised)


def _cyclic_reference_value(term: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecificationError(
            f"reference level for cyclic term {term!r} must be an integer; "
            f"got {value!r}"
        )
    if isinstance(value, float) and not value.is_integer():
        raise SpecificationError(
            f"reference level for cyclic term {term!r} must be an integer; "
            f"got {value!r}"
        )
    integer = int(value)
    low, high = _CYCLIC_REFERENCE_BOUNDS[term]
    if not low <= integer <= high:
        raise SpecificationError(
            f"reference level for cyclic term {term!r} must be in "
            f"{low}..{high}; got {integer}"
        )
    return integer


def _normalise_harmonics(value: Any) -> tuple["HarmonicTerm", ...]:
    if value is None:
        return ()
    if isinstance(value, HarmonicTerm):
        items: list[Any] = [value]
    elif isinstance(value, Mapping):
        items = [value]
    elif isinstance(value, str):
        raise SpecificationError(
            "harmonics must be a sequence of HarmonicTerm values or mappings"
        )
    else:
        try:
            items = list(value)
        except TypeError as exc:
            raise SpecificationError(
                "harmonics must be a sequence of HarmonicTerm values"
            ) from exc
    result: list[HarmonicTerm] = []
    seen_periods: set[float] = set()
    for index, item in enumerate(items):
        if isinstance(item, HarmonicTerm):
            term = item
        elif isinstance(item, Mapping):
            unknown = set(item) - {"period", "order"}
            if unknown:
                raise SpecificationError(
                    f"HarmonicTerm at index {index} has unknown field(s): "
                    + ", ".join(sorted(str(name) for name in unknown))
                )
            if "period" not in item:
                raise SpecificationError(
                    f"HarmonicTerm at index {index} is missing required field 'period'"
                )
            term = HarmonicTerm(item["period"], item.get("order", 1))
        elif isinstance(item, (tuple, list)) and len(item) in (1, 2):
            term = HarmonicTerm(
                item[0], item[1] if len(item) == 2 else 1
            )
        else:
            raise SpecificationError(
                f"HarmonicTerm at index {index} must be a HarmonicTerm, mapping "
                "or (period, order) pair"
            )
        if term.period in seen_periods:
            raise SpecificationError(
                f"duplicate harmonic period {term.period:g} in temporal specification"
            )
        seen_periods.add(term.period)
        result.append(term)
    return tuple(sorted(result, key=lambda term: (term.period, term.order)))


def _normalise_knots(value: Any, field_name: str) -> tuple[float, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)):
        raise SpecificationError(
            f"{field_name} must be a sequence of finite numeric knots"
        )
    try:
        items = list(value)
    except TypeError as exc:
        raise SpecificationError(
            f"{field_name} must be a sequence of finite numeric knots"
        ) from exc
    knots: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SpecificationError(
                f"{field_name} knots must be finite numbers; got {item!r}"
            )
        number = float(item)
        if not math.isfinite(number):
            raise SpecificationError(
                f"{field_name} knots must be finite; got {item!r}"
            )
        knots.append(number)
    if len(set(knots)) != len(knots):
        raise SpecificationError(f"{field_name} contains duplicate knots")
    if knots != sorted(knots):
        raise SpecificationError(f"{field_name} must be sorted in ascending order")
    return tuple(knots)


def _normalise_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise SpecificationError(f"{field_name} must be True or False; got {value!r}")
    return value


def _json_safe(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(item) for item in value), key=str)
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SpecificationError("specification contains a non-finite number")
        return value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


class _SpecBase:
    """JSON-compatible serialization and stable fingerprint helpers."""

    _SCHEMA: ClassVar[str] = "spatial_temporal_spec_v1"
    _FIELDS: ClassVar[tuple[str, ...]] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            name: _json_safe(getattr(self, name)) for name in self._FIELDS
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "_SpecBase":
        if not isinstance(payload, Mapping):
            raise SpecificationError(
                f"{cls.__name__} payload must be a mapping; got {type(payload).__name__}"
            )
        unknown = sorted(set(payload) - set(cls._FIELDS))
        if unknown:
            raise SpecificationError(
                f"Unknown {cls.__name__} fields: "
                + ", ".join(str(name) for name in unknown)
            )
        try:
            return cls(**dict(payload))
        except TypeError as exc:
            raise SpecificationError(f"Invalid {cls.__name__} fields: {exc}") from exc

    def canonical_payload(self) -> dict[str, Any]:
        return {"schema": self._SCHEMA, **self.to_dict()}

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def canonical_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def fingerprint(self) -> str:
        return self.canonical_hash()

    def __deepcopy__(self, memo: dict[int, Any]) -> "_SpecBase":
        clone = type(self).from_dict(self.to_dict())
        memo[id(self)] = clone
        return clone

    def __hash__(self) -> int:
        return int(self.canonical_hash(), 16)


@dataclass(frozen=True)
class HarmonicTerm(_SpecBase):
    """One harmonic cycle with an explicit period in ``time_unit`` and order."""

    period: float
    order: int = 1
    _SYMBOLS: ClassVar[tuple[str, ...]] = ("period", "order")
    _FIELDS: ClassVar[tuple[str, ...]] = _SYMBOLS
    _SCHEMA: ClassVar[str] = "harmonic_term_v1"

    def __post_init__(self) -> None:
        if isinstance(self.period, bool) or not isinstance(
            self.period, (int, float)
        ):
            raise SpecificationError(f"harmonic period must be a number; got {self.period!r}")
        period = float(self.period)
        if not math.isfinite(period) or period <= 0:
            raise SpecificationError(
                f"harmonic period must be positive and finite; got {self.period!r}"
            )
        if isinstance(self.order, bool) or not isinstance(self.order, int):
            raise SpecificationError(
                f"harmonic order must be a positive integer; got {self.order!r}"
            )
        if self.order < 1:
            raise SpecificationError(
                f"harmonic order must be a positive integer; got {self.order!r}"
            )
        object.__setattr__(self, "period", period)


@dataclass(frozen=True)
class EventWindow(_SpecBase):
    """Half-open relative-time window ``[start, end)``.

    ``start=None`` means no lower bound and ``end=None`` means no upper bound.
    Bounds use the encompassing temporal specification's fixed time unit.
    """

    name: str
    start: Optional[float]
    end: Optional[float]
    _FIELDS: ClassVar[tuple[str, ...]] = ("name", "start", "end")
    _SCHEMA: ClassVar[str] = "event_window_v1"

    def __post_init__(self) -> None:
        name = _check_non_empty_str(self.name, "event window name")
        start = self._bound(self.start, "event window start")
        end = self._bound(self.end, "event window end")
        if start is None and end is None:
            raise SpecificationError(
                f"event window {name!r} must have at least one finite bound"
            )
        if start is not None and end is not None and start >= end:
            raise SpecificationError(
                f"event window {name!r} must satisfy start < end; "
                f"got start={start:g}, end={end:g}"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @staticmethod
    def _bound(value: Any, field_name: str) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SpecificationError(
                f"{field_name} must be a finite number or None; got {value!r}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise SpecificationError(
                f"{field_name} must be finite or None; got {value!r}"
            )
        return number


def default_event_windows() -> tuple[EventWindow, ...]:
    """Return the default half-open pre/during/post relative-time windows."""

    return (
        EventWindow("pre", None, 0.0),
        EventWindow("during", 0.0, 2.0),
        EventWindow("post", 2.0, None),
    )


@dataclass(frozen=True)
class InteractionTerm(_SpecBase):
    """Configured interaction between two terms defined by the specification."""

    left: str
    right: str
    _FIELDS: ClassVar[tuple[str, ...]] = ("left", "right")
    _SCHEMA: ClassVar[str] = "interaction_term_v1"

    def __post_init__(self) -> None:
        left = _check_non_empty_str(self.left, "interaction left term")
        right = _check_non_empty_str(self.right, "interaction right term")
        if left == right:
            raise SpecificationError(
                f"interaction terms must be distinct; got {left!r} twice"
            )
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)

    @property
    def name(self) -> str:
        return f"{self.left}__x__{self.right}"


@dataclass(frozen=True)
class SpatialSpec(_SpecBase):
    """Spatial unit, coordinate, adjacency and fixed-effect configuration."""

    unit_col: str = "unit_id"
    coordinates: tuple[str, ...] = ()
    adjacency_ref: Optional[str] = None
    fixed_effects: tuple[str, ...] = ()
    categorical_terms: tuple[str, ...] = ()
    reference_levels: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    include_intercept: bool = True
    _FIELDS: ClassVar[tuple[str, ...]] = (
        "unit_col",
        "coordinates",
        "adjacency_ref",
        "fixed_effects",
        "categorical_terms",
        "reference_levels",
        "include_intercept",
    )
    _SCHEMA: ClassVar[str] = "spatial_spec_v1"

    def __post_init__(self) -> None:
        unit_col = _check_non_empty_str(self.unit_col, "unit_col")
        coordinates = _normalise_column_tuple(
            self.coordinates,
            "coordinates",
            allow_single_string=False,
            min_length=2,
        )
        adjacency_ref = _optional_str(self.adjacency_ref, "adjacency_ref")
        fixed_effects = _normalise_column_tuple(
            self.fixed_effects, "fixed_effects"
        )
        categorical_terms = _normalise_column_tuple(
            self.categorical_terms, "categorical_terms"
        )
        missing_categories = [
            term for term in categorical_terms if term not in fixed_effects
        ]
        if missing_categories:
            raise SpecificationError(
                "categorical_terms must also appear in fixed_effects; missing: "
                + ", ".join(repr(term) for term in missing_categories)
            )
        reference_levels = _normalise_reference_levels(
            self.reference_levels, "reference_levels"
        )
        categorical_set = set(categorical_terms)
        for key in reference_levels:
            if key not in fixed_effects:
                raise SpecificationError(
                    f"reference level supplied for unknown term {key!r}; "
                    "add it to fixed_effects"
                )
            # A supplied reference level is an explicit declaration that the
            # fixed effect is categorical.  Keep the term order deterministic.
            categorical_set.add(key)
        categorical_terms = tuple(
            term for term in fixed_effects if term in categorical_set
        )
        include_intercept = _normalise_bool(
            self.include_intercept, "include_intercept"
        )
        if include_intercept and categorical_terms:
            missing_refs = [
                term for term in categorical_terms if term not in reference_levels
            ]
            if missing_refs:
                raise SpecificationError(
                    "categorical term(s) require explicit reference_levels when "
                    "include_intercept=True: "
                    + ", ".join(repr(term) for term in missing_refs)
                )
        object.__setattr__(self, "unit_col", unit_col)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "adjacency_ref", adjacency_ref)
        object.__setattr__(self, "fixed_effects", fixed_effects)
        object.__setattr__(self, "categorical_terms", categorical_terms)
        object.__setattr__(self, "reference_levels", reference_levels)
        object.__setattr__(self, "include_intercept", include_intercept)

    @property
    def covariates(self) -> tuple[str, ...]:
        return self.fixed_effects

    @property
    def coordinate_cols(self) -> tuple[str, ...]:
        return self.coordinates

    @property
    def adjacency(self) -> Optional[str]:
        return self.adjacency_ref

    def __hash__(self) -> int:
        return _SpecBase.__hash__(self)


_TEMPORAL_CONFIG_FIELDS = (
    "time_col",
    "frequency",
    "time_unit",
    "time_zone",
    "reference_origin",
    "trend",
    "cyclic",
    "harmonics",
    "reference_levels",
    "hour_bins",
    "polynomial_degree",
    "piecewise_knots",
    "spline_knots",
    "spline_degree",
)


@dataclass(frozen=True)
class TemporalSpec(_SpecBase):
    """Immutable canonical general-temporal configuration.

    This class describes the general temporal component only: time axis,
    frequency, time zone, reference origin, trend and cyclic/harmonic forms.
    Event-relative effects live in :class:`EventSpec`; spatial structure lives
    in :class:`SpatialSpec`; :class:`SpatialTemporalSpec` composes them.
    Legacy search-decision fields are intentionally not part of this class.
    """

    time_col: str = "timestamp"
    frequency: Any = "hourly"
    time_unit: str = "hours"
    time_zone: str = "UTC"
    reference_origin: Any = "1970-01-01T00:00:00+00:00"
    trend: str = "none"
    cyclic: tuple[str, ...] = ()
    harmonics: tuple[HarmonicTerm, ...] = ()
    reference_levels: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    hour_bins: int = 24
    polynomial_degree: int = 0
    piecewise_knots: tuple[float, ...] = ()
    spline_knots: tuple[float, ...] = ()
    spline_degree: int = 3
    _FIELDS: ClassVar[tuple[str, ...]] = _TEMPORAL_CONFIG_FIELDS
    _SCHEMA: ClassVar[str] = "temporal_configuration_spec_v1"

    def __post_init__(self) -> None:
        time_col = _check_non_empty_str(self.time_col, "time_col")
        time_unit = _normalise_time_unit(self.time_unit)
        frequency = _normalise_frequency_value(self.frequency, time_unit)
        _seconds, calendar = _parse_frequency(frequency, time_unit)
        if not isinstance(self.trend, str):
            raise SpecificationError(
                f"trend must be one of none, linear or quadratic; got {self.trend!r}"
            )
        trend = self.trend.strip().lower()
        if trend not in ("none", "linear", "quadratic"):
            raise SpecificationError(
                f"trend must be one of none, linear or quadratic; got {self.trend!r}"
            )
        cyclic = _normalise_cyclic(self.cyclic)
        harmonics = _normalise_harmonics(self.harmonics)
        if calendar is not None and harmonics:
            raise SpecificationError(
                "incompatible time units: harmonic periods require a "
                f"fixed-duration temporal frequency; got {frequency!r}"
            )
        if isinstance(self.hour_bins, bool) or not isinstance(
            self.hour_bins, (int, float)
        ):
            raise SpecificationError(
                f"hour_bins must be an integer in 1..24; got {self.hour_bins!r}"
            )
        if isinstance(self.hour_bins, float) and not self.hour_bins.is_integer():
            raise SpecificationError(
                f"hour_bins must be an integer in 1..24; got {self.hour_bins!r}"
            )
        hour_bins = int(self.hour_bins)
        if not 1 <= hour_bins <= 24:
            raise SpecificationError(
                f"hour_bins must be an integer in 1..24; got {self.hour_bins!r}"
            )
        if isinstance(self.polynomial_degree, bool) or not isinstance(
            self.polynomial_degree, int
        ):
            raise SpecificationError(
                "polynomial_degree must be an integer in 0..6; "
                f"got {self.polynomial_degree!r}"
            )
        polynomial_degree = int(self.polynomial_degree)
        if not 0 <= polynomial_degree <= 6:
            raise SpecificationError(
                "polynomial_degree must be an integer in 0..6; "
                f"got {self.polynomial_degree!r}"
            )
        if polynomial_degree > 0 and trend != "none":
            raise SpecificationError(
                "unsupported temporal combination: configure either trend or "
                "polynomial_degree, not both"
            )
        piecewise_knots = _normalise_knots(
            self.piecewise_knots, "piecewise_knots"
        )
        spline_knots = _normalise_knots(self.spline_knots, "spline_knots")
        if isinstance(self.spline_degree, bool) or not isinstance(
            self.spline_degree, int
        ):
            raise SpecificationError(
                "spline_degree must be an integer in 1..3; "
                f"got {self.spline_degree!r}"
            )
        spline_degree = int(self.spline_degree)
        if not 1 <= spline_degree <= 3:
            raise SpecificationError(
                "spline_degree must be an integer in 1..3; "
                f"got {self.spline_degree!r}"
            )
        if not spline_knots and spline_degree != 3:
            raise SpecificationError(
                "spline_degree requires spline_knots to be configured"
            )
        if polynomial_degree > 0 and (piecewise_knots or spline_knots):
            raise SpecificationError(
                "unsupported temporal combination: polynomial_degree cannot "
                "be combined with piecewise or spline bases"
            )
        if trend != "none" and (polynomial_degree > 0):
            raise SpecificationError(
                "unsupported temporal combination: trend and polynomial_degree "
                "cannot both be enabled"
            )
        raw_reference_levels = _normalise_reference_levels(
            self.reference_levels, "reference_levels"
        )
        reference_levels_mutable: dict[str, Any] = {}
        for raw_key, value in raw_reference_levels.items():
            key = _CYCLIC_ALIASES.get(raw_key, raw_key)
            if key not in cyclic:
                raise SpecificationError(
                    f"reference level supplied for unknown cyclic term {raw_key!r}; "
                    "add it to cyclic or remove it"
                )
            if key in reference_levels_mutable:
                raise SpecificationError(
                    f"duplicate reference level term {key!r}"
                )
            reference_levels_mutable[key] = _cyclic_reference_value(key, value)
        reference_levels = MappingProxyType(reference_levels_mutable)
        time_zone = _normalise_time_zone(self.time_zone)
        reference_origin = _normalise_reference_origin(self.reference_origin)
        object.__setattr__(self, "time_col", time_col)
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "time_unit", time_unit)
        object.__setattr__(self, "time_zone", time_zone)
        object.__setattr__(self, "reference_origin", reference_origin)
        object.__setattr__(self, "trend", trend)
        object.__setattr__(self, "cyclic", cyclic)
        object.__setattr__(self, "harmonics", harmonics)
        object.__setattr__(self, "reference_levels", reference_levels)
        object.__setattr__(self, "hour_bins", hour_bins)
        object.__setattr__(self, "polynomial_degree", polynomial_degree)
        object.__setattr__(self, "piecewise_knots", piecewise_knots)
        object.__setattr__(self, "spline_knots", spline_knots)
        object.__setattr__(self, "spline_degree", spline_degree)
        self.validate()

    def validate(self) -> None:
        """Validate the general temporal configuration."""

        _check_non_empty_str(self.time_col, "time_col")
        time_unit = _normalise_time_unit(self.time_unit)
        _seconds, calendar = _parse_frequency(self.frequency, time_unit)
        if self.trend not in ("none", "linear", "quadratic"):
            raise SpecificationError(
                f"trend must be one of none, linear or quadratic; got {self.trend!r}"
            )
        cyclic = _normalise_cyclic(self.cyclic)
        harmonics = _normalise_harmonics(self.harmonics)
        if calendar is not None and harmonics:
            raise SpecificationError(
                "incompatible time units: harmonic periods require a "
                f"fixed-duration temporal frequency; got {self.frequency!r}"
            )
        if isinstance(self.hour_bins, bool) or not isinstance(
            self.hour_bins, int
        ) or not 1 <= self.hour_bins <= 24:
            raise SpecificationError(
                f"hour_bins must be an integer in 1..24; got {self.hour_bins!r}"
            )
        if isinstance(self.polynomial_degree, bool) or not isinstance(
            self.polynomial_degree, int
        ) or not 0 <= self.polynomial_degree <= 6:
            raise SpecificationError(
                "polynomial_degree must be an integer in 0..6; "
                f"got {self.polynomial_degree!r}"
            )
        if self.polynomial_degree > 0 and self.trend != "none":
            raise SpecificationError(
                "unsupported temporal combination: configure either trend or "
                "polynomial_degree, not both"
            )
        piecewise_knots = _normalise_knots(
            self.piecewise_knots, "piecewise_knots"
        )
        spline_knots = _normalise_knots(self.spline_knots, "spline_knots")
        if isinstance(self.spline_degree, bool) or not isinstance(
            self.spline_degree, int
        ) or not 1 <= self.spline_degree <= 3:
            raise SpecificationError(
                "spline_degree must be an integer in 1..3; "
                f"got {self.spline_degree!r}"
            )
        if not spline_knots and self.spline_degree != 3:
            raise SpecificationError(
                "spline_degree requires spline_knots to be configured"
            )
        if self.polynomial_degree > 0 and (piecewise_knots or spline_knots):
            raise SpecificationError(
                "unsupported temporal combination: polynomial_degree cannot "
                "be combined with piecewise or spline bases"
            )
        raw_reference_levels = _normalise_reference_levels(
            self.reference_levels, "reference_levels"
        )
        seen_reference_terms: set[str] = set()
        for raw_key, value in raw_reference_levels.items():
            key = _CYCLIC_ALIASES.get(raw_key, raw_key)
            if key not in cyclic:
                raise SpecificationError(
                    f"reference level supplied for unknown cyclic term {raw_key!r}; "
                    "add it to cyclic or remove it"
                )
            if key in seen_reference_terms:
                raise SpecificationError(
                    f"duplicate reference level term {key!r}"
                )
            seen_reference_terms.add(key)
            _cyclic_reference_value(key, value)
        _normalise_time_zone(self.time_zone)
        _normalise_reference_origin(self.reference_origin)

    @property
    def weekday_weekend(self) -> bool:
        """Return True when a weekday/weekend effect is configured."""

        return "weekend" in self.cyclic

    @property
    def frequency_seconds(self) -> Optional[float]:
        seconds, _calendar = _parse_frequency(self.frequency, self.time_unit)
        return seconds

    @property
    def is_calendar_frequency(self) -> bool:
        _seconds, calendar = _parse_frequency(self.frequency, self.time_unit)
        return calendar is not None

    def __hash__(self) -> int:
        return _SpecBase.__hash__(self)


def _normalise_event_windows(value: Any) -> tuple[EventWindow, ...]:
    if value is None:
        return default_event_windows()
    if isinstance(value, EventWindow):
        raw_items: list[Any] = [value]
    elif isinstance(value, Mapping):
        if {"name", "start", "end"} <= set(value):
            raw_items = [dict(value)]
        else:
            raw_items = []
            for name, item in value.items():
                if isinstance(item, EventWindow):
                    if item.name != name:
                        raise SpecificationError(
                            f"event window mapping key {name!r} does not match "
                            f"window name {item.name!r}"
                        )
                    raw_items.append(item)
                elif isinstance(item, Mapping):
                    unknown = set(item) - {"start", "end"}
                    if unknown:
                        raise SpecificationError(
                            f"event window {name!r} has unknown field(s): "
                            + ", ".join(sorted(str(field) for field in unknown))
                        )
                    raw_items.append(
                        {
                            "name": name,
                            "start": item.get("start"),
                            "end": item.get("end"),
                        }
                    )
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    raw_items.append(
                        {"name": name, "start": item[0], "end": item[1]}
                    )
                else:
                    raise SpecificationError(
                        f"event window {name!r} must be an EventWindow, mapping "
                        "or (start, end) pair"
                    )
    elif isinstance(value, str):
        raise SpecificationError(
            "windows must be a sequence of EventWindow values or mappings"
        )
    else:
        try:
            raw_items = list(value)
        except TypeError as exc:
            raise SpecificationError(
                "windows must be a sequence of EventWindow values or mappings"
            ) from exc
    if not raw_items:
        raise SpecificationError(
            "EventSpec.windows must contain at least one relative-time window"
        )
    result: list[EventWindow] = []
    names: set[str] = set()
    for index, item in enumerate(raw_items):
        if isinstance(item, EventWindow):
            window = item
        elif isinstance(item, Mapping):
            unknown = set(item) - {"name", "start", "end"}
            if unknown:
                raise SpecificationError(
                    f"event window at index {index} has unknown field(s): "
                    + ", ".join(sorted(str(field) for field in unknown))
                )
            if "name" not in item:
                raise SpecificationError(
                    f"event window at index {index} is missing required field 'name'"
                )
            window = EventWindow(
                item["name"], item.get("start"), item.get("end")
            )
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            window = EventWindow(item[0], item[1], item[2])
        else:
            raise SpecificationError(
                f"event window at index {index} must be an EventWindow, mapping "
                "or (name, start, end) triple"
            )
        if window.name in names:
            raise SpecificationError(
                f"duplicate event window name {window.name!r}"
            )
        names.add(window.name)
        result.append(window)
    for index, first in enumerate(result):
        first_start = -math.inf if first.start is None else first.start
        first_end = math.inf if first.end is None else first.end
        for second in result[index + 1 :]:
            second_start = -math.inf if second.start is None else second.start
            second_end = math.inf if second.end is None else second.end
            if max(first_start, second_start) < min(first_end, second_end):
                raise SpecificationError(
                    f"event windows overlap: {first.name!r} and {second.name!r}"
                )
    return tuple(
        sorted(
            result,
            key=lambda window: (
                -math.inf if window.start is None else window.start,
                math.inf if window.end is None else window.end,
                window.name,
            ),
        )
    )


_EVENT_OVERLAP_POLICIES = {
    "error",
    "allow",
    "nearest",
    "sum",
    "first",
    "last",
    "priority",
    "highest_priority",
}


@dataclass(frozen=True)
class EventSpec(_SpecBase):
    """Generic event identifier, schedule columns, windows, relative time and covariates."""

    event_id_col: str = "event_id"
    start_col: str = "event_start"
    end_col: str = "event_end"
    windows: tuple[EventWindow, ...] = field(
        default_factory=default_event_windows
    )
    overlap_policy: str = "error"
    priority_col: Optional[str] = None
    window_unit: Optional[str] = None
    relative_time: str = "none"
    covariates: tuple[str, ...] = ()
    _FIELDS: ClassVar[tuple[str, ...]] = (
        "event_id_col",
        "start_col",
        "end_col",
        "windows",
        "overlap_policy",
        "priority_col",
        "window_unit",
        "relative_time",
        "covariates",
    )
    _SCHEMA: ClassVar[str] = "event_spec_v1"

    def __post_init__(self) -> None:
        event_id_col = _check_non_empty_str(self.event_id_col, "event_id_col")
        start_col = _check_non_empty_str(self.start_col, "start_col")
        end_col = _check_non_empty_str(self.end_col, "end_col")
        if len({event_id_col, start_col, end_col}) != 3:
            raise SpecificationError(
                "event_id_col, start_col and end_col must be distinct columns"
            )
        windows = _normalise_event_windows(self.windows)
        if not isinstance(self.overlap_policy, str):
            raise SpecificationError(
                "overlap_policy must be one of "
                f"{sorted(_EVENT_OVERLAP_POLICIES)}; got {self.overlap_policy!r}"
            )
        overlap_policy = self.overlap_policy.strip().lower()
        if overlap_policy not in _EVENT_OVERLAP_POLICIES:
            raise SpecificationError(
                "overlap_policy must be one of "
                f"{sorted(_EVENT_OVERLAP_POLICIES)}; got {self.overlap_policy!r}"
            )
        priority_col = _optional_str(self.priority_col, "priority_col")
        if overlap_policy in ("priority", "highest_priority") and priority_col is None:
            raise SpecificationError(
                f"overlap_policy={overlap_policy!r} requires priority_col"
            )
        if priority_col is not None and overlap_policy not in (
            "priority",
            "highest_priority",
        ):
            raise SpecificationError(
                "priority_col is only valid when overlap_policy is 'priority' or "
                "'highest_priority'"
            )
        if priority_col is not None and priority_col in {
            event_id_col,
            start_col,
            end_col,
        }:
            raise SpecificationError(
                "priority_col must be distinct from event_id_col, start_col and end_col"
            )
        window_unit = (
            None
            if self.window_unit is None
            else _normalise_time_unit(self.window_unit, "window_unit")
        )
        if not isinstance(self.relative_time, str):
            raise SpecificationError(
                "relative_time must be one of none, linear or quadratic; "
                f"got {self.relative_time!r}"
            )
        relative_time = self.relative_time.strip().lower()
        if relative_time not in ("none", "linear", "quadratic"):
            raise SpecificationError(
                "relative_time must be one of none, linear or quadratic; "
                f"got {self.relative_time!r}"
            )
        covariates = _normalise_column_tuple(self.covariates, "covariates")
        event_columns = {event_id_col, start_col, end_col}
        if priority_col is not None:
            event_columns.add(priority_col)
        overlapping_covariates = [
            column for column in covariates if column in event_columns
        ]
        if overlapping_covariates:
            raise SpecificationError(
                "event covariates must be distinct from event identifier, schedule "
                "and priority columns: "
                + ", ".join(repr(column) for column in overlapping_covariates)
            )
        object.__setattr__(self, "event_id_col", event_id_col)
        object.__setattr__(self, "start_col", start_col)
        object.__setattr__(self, "end_col", end_col)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "overlap_policy", overlap_policy)
        object.__setattr__(self, "priority_col", priority_col)
        object.__setattr__(self, "window_unit", window_unit)
        object.__setattr__(self, "relative_time", relative_time)
        object.__setattr__(self, "covariates", covariates)

    @property
    def has_relative_time(self) -> bool:
        return self.relative_time != "none"


@dataclass(frozen=True)
class StochasticDependenceSpec(_SpecBase):
    """Separate metadata for stochastic temporal and spatial dependence.

    AR1 and CAR declarations are metadata only in PR A.  They do not claim a
    likelihood implementation and do not add deterministic dummy columns.
    """

    temporal: str = "none"
    spatial: str = "none"
    _FIELDS: ClassVar[tuple[str, ...]] = ("temporal", "spatial")
    _SCHEMA: ClassVar[str] = "stochastic_dependence_spec_v1"

    def __post_init__(self) -> None:
        if not isinstance(self.temporal, str) or self.temporal.strip().lower() not in (
            "none",
            "ar1",
        ):
            raise SpecificationError(
                "temporal dependence must be 'none' or 'ar1'; "
                f"got {self.temporal!r}"
            )
        if not isinstance(self.spatial, str) or self.spatial.strip().lower() not in (
            "none",
            "car",
        ):
            raise SpecificationError(
                "spatial dependence must be 'none' or 'car'; "
                f"got {self.spatial!r}"
            )
        object.__setattr__(self, "temporal", self.temporal.strip().lower())
        object.__setattr__(self, "spatial", self.spatial.strip().lower())

    @property
    def ar1(self) -> bool:
        return self.temporal == "ar1"

    @property
    def car(self) -> bool:
        return self.spatial == "car"

    @property
    def declared(self) -> bool:
        return self.ar1 or self.car

    def to_metadata(self) -> dict[str, Any]:
        """Return separate dependence metadata without a likelihood claim."""

        return {
            "temporal": self.temporal,
            "spatial": self.spatial,
            "deterministic_features": False,
            "likelihood_implemented": False,
            "note": (
                "AR1/CAR declarations are metadata only; no stochastic "
                "likelihood implementation is claimed."
            ),
        }


@dataclass(frozen=True)
class EstimatorCapabilities(_SpecBase):
    """Capability tokens advertised by a later estimator adapter."""

    name: str = "unspecified"
    supported: frozenset[str] = field(default_factory=frozenset)
    _FIELDS: ClassVar[tuple[str, ...]] = ("name", "supported")
    _SCHEMA: ClassVar[str] = "estimator_capabilities_v1"

    def __post_init__(self) -> None:
        name = _check_non_empty_str(self.name, "estimator capability name")
        if self.supported is None:
            supported: frozenset[str] = frozenset()
        elif isinstance(self.supported, str):
            supported = frozenset(
                {_check_non_empty_str(self.supported, "capability token")}
            )
        else:
            try:
                items = list(self.supported)
            except TypeError as exc:
                raise SpecificationError(
                    "supported capabilities must be an iterable of tokens"
                ) from exc
            supported = frozenset(
                _check_non_empty_str(item, "capability token") for item in items
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "supported", supported)

    def supports(self, capability: str) -> bool:
        return capability in self.supported


# PR A provides deterministic feature compilation only.  This capability set
# is not a claim that a particular estimator family or stochastic likelihood
# is implemented.
PR_A_CAPABILITIES = EstimatorCapabilities(
    name="pr_a_deterministic_spatial_temporal",
    supported=frozenset(
        {
            SPATIAL_FIXED_EFFECTS,
            TEMPORAL_TREND,
            TEMPORAL_CYCLIC,
            TEMPORAL_HARMONICS,
            TEMPORAL_POLYNOMIAL,
            TEMPORAL_PIECEWISE,
            TEMPORAL_SPLINES,
            EVENT_WINDOWS,
            EVENT_RELATIVE_TIME,
            EVENT_COVARIATES,
            INTERACTIONS,
            LOG_EXPOSURE,
            IDENTITY_EXPOSURE,
            IDENTITY_OFFSET,
        }
    ),
)


def _normalise_interactions(value: Any) -> tuple[InteractionTerm, ...]:
    if value is None:
        return ()
    if isinstance(value, InteractionTerm):
        raw_items: list[Any] = [value]
    elif isinstance(value, Mapping):
        raw_items = [dict(value)]
    elif isinstance(value, str):
        raw_items = [value]
    else:
        try:
            raw_items = list(value)
        except TypeError as exc:
            raise SpecificationError(
                "interactions must be a sequence of InteractionTerm values, "
                "pairs or 'left:right' strings"
            ) from exc
    result: list[InteractionTerm] = []
    seen: set[frozenset[str]] = set()
    for index, item in enumerate(raw_items):
        if isinstance(item, InteractionTerm):
            term = item
        elif isinstance(item, Mapping):
            unknown = set(item) - {"left", "right"}
            if unknown:
                raise SpecificationError(
                    f"interaction at index {index} has unknown field(s): "
                    + ", ".join(sorted(str(name) for name in unknown))
                )
            if "left" not in item or "right" not in item:
                raise SpecificationError(
                    f"interaction at index {index} requires 'left' and 'right'"
                )
            term = InteractionTerm(item["left"], item["right"])
        elif isinstance(item, str):
            parts = re.split(r"\s*(?::|\*|__x__)\s*", item)
            if len(parts) != 2 or not all(part.strip() for part in parts):
                raise SpecificationError(
                    f"interaction string must be 'left:right'; got {item!r}"
                )
            term = InteractionTerm(parts[0].strip(), parts[1].strip())
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            term = InteractionTerm(item[0], item[1])
        else:
            raise SpecificationError(
                f"interaction at index {index} must be an InteractionTerm, "
                "mapping, pair or 'left:right' string"
            )
        key = frozenset({term.left, term.right})
        if key in seen:
            raise SpecificationError(f"duplicate interaction term {term.name!r}")
        seen.add(key)
        result.append(term)
    return tuple(result)


def _validate_interactions(
    interactions: tuple[InteractionTerm, ...],
    *,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    event: Optional[EventSpec],
) -> None:
    spatial_terms = set(spatial.fixed_effects) | set(spatial.coordinates)
    spatial_terms.add(spatial.unit_col)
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
    non_spatial_terms = temporal_terms | event_terms
    allowed = spatial_terms | non_spatial_terms
    for interaction in interactions:
        for term in (interaction.left, interaction.right):
            if term in allowed:
                continue
            if event is None and term in {
                "event",
                "pre",
                "during",
                "post",
                "pre_game",
                "post_game",
                "relative_time",
            }:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: term {term!r} "
                    "requires an EventSpec"
                )
            if term in _CYCLIC_TERMS and term not in temporal.cyclic:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    f"cyclic term {term!r} is not enabled"
                )
            if term == "trend" and temporal.trend == "none":
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    "trend is not enabled"
                )
            if term == "harmonic" and not temporal.harmonics:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    "harmonics are not enabled"
                )
            if term == "polynomial" and not temporal.polynomial_degree:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    "polynomial is not enabled"
                )
            if term == "piecewise" and not temporal.piecewise_knots:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    "piecewise is not enabled"
                )
            if term == "spline" and not temporal.spline_knots:
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: temporal "
                    "spline is not enabled"
                )
            if (
                term == "relative_time"
                and event is not None
                and event.relative_time == "none"
            ):
                raise SpecificationError(
                    f"unsupported interaction {interaction.name!r}: event-relative "
                    "time is not enabled"
                )
            raise SpecificationError(
                f"unsupported interaction term {term!r} in {interaction.name!r}; "
                "term is not defined by the specification"
            )
        left_is_spatial = interaction.left in spatial_terms
        right_is_spatial = interaction.right in spatial_terms
        if not (
            (left_is_spatial and interaction.right in non_spatial_terms)
            or (right_is_spatial and interaction.left in non_spatial_terms)
        ):
            raise SpecificationError(
                f"unsupported interaction {interaction.name!r}: interactions must "
                "combine one spatial term with one temporal or event term"
            )


@dataclass(frozen=True)
class SpatialTemporalSpec(_SpecBase):
    """Complete immutable, family-independent spatial-temporal specification."""

    spatial: SpatialSpec = field(default_factory=SpatialSpec)
    temporal: TemporalSpec = field(default_factory=TemporalSpec)
    event: Optional[EventSpec] = None
    interactions: tuple[InteractionTerm, ...] = ()
    exposure_col: Optional[str] = None
    exposure_transform: str = "log"
    offset_col: Optional[str] = None
    dependence: StochasticDependenceSpec = field(
        default_factory=StochasticDependenceSpec
    )
    _FIELDS: ClassVar[tuple[str, ...]] = (
        "spatial",
        "temporal",
        "event",
        "interactions",
        "exposure_col",
        "exposure_transform",
        "offset_col",
        "dependence",
    )
    _SCHEMA: ClassVar[str] = "spatial_temporal_spec_v1"

    def __post_init__(self) -> None:
        if isinstance(self.spatial, Mapping):
            spatial = SpatialSpec.from_dict(self.spatial)
        elif isinstance(self.spatial, SpatialSpec):
            spatial = self.spatial
        else:
            raise SpecificationError("spatial must be a SpatialSpec or mapping")
        if isinstance(self.temporal, Mapping):
            temporal = TemporalSpec.from_dict(self.temporal)
        elif isinstance(self.temporal, TemporalSpec):
            temporal = self.temporal
        else:
            raise SpecificationError("temporal must be a TemporalSpec or mapping")
        if self.event is None:
            event: Optional[EventSpec] = None
        elif isinstance(self.event, Mapping):
            event = EventSpec.from_dict(self.event)
        elif isinstance(self.event, EventSpec):
            event = self.event
        else:
            raise SpecificationError("event must be an EventSpec, mapping or None")
        if isinstance(self.dependence, Mapping):
            dependence = StochasticDependenceSpec.from_dict(self.dependence)
        elif isinstance(self.dependence, StochasticDependenceSpec):
            dependence = self.dependence
        else:
            raise SpecificationError(
                "dependence must be a StochasticDependenceSpec or mapping"
            )
        interactions = _normalise_interactions(self.interactions)
        exposure_col = _optional_str(self.exposure_col, "exposure_col")
        offset_col = _optional_str(self.offset_col, "offset_col")
        if not isinstance(self.exposure_transform, str):
            raise SpecificationError(
                "exposure_transform must be 'log' or 'identity'; "
                f"got {self.exposure_transform!r}"
            )
        exposure_transform = self.exposure_transform.strip().lower()
        if exposure_transform not in ("log", "identity"):
            raise SpecificationError(
                "exposure_transform must be 'log' or 'identity'; "
                f"got {self.exposure_transform!r}"
            )
        if exposure_col is not None and offset_col is not None:
            raise SpecificationError(
                "cannot define both exposure_col and offset_col; choose one "
                "offset/exposure semantics"
            )
        if exposure_col is None and exposure_transform != "log":
            raise SpecificationError(
                "exposure_transform requires exposure_col"
            )
        feature_cols = set(spatial.fixed_effects) | set(spatial.coordinates)
        feature_cols.add(spatial.unit_col)
        reserved = feature_cols | {temporal.time_col}
        if event is not None:
            reserved.update(
                {
                    event.event_id_col,
                    event.start_col,
                    event.end_col,
                    *event.covariates,
                }
            )
            if event.priority_col is not None:
                reserved.add(event.priority_col)
        if exposure_col is not None and exposure_col in reserved:
            raise SpecificationError(
                f"invalid offset: exposure column {exposure_col!r} cannot also "
                "be a spatial identifier, feature or time column"
            )
        if offset_col is not None and offset_col in reserved:
            raise SpecificationError(
                f"invalid offset: offset column {offset_col!r} cannot also be a "
                "spatial identifier, feature or time column"
            )
        overlap = set(spatial.reference_levels) & set(temporal.reference_levels)
        if overlap:
            raise SpecificationError(
                "duplicate reference level term(s) defined in both spatial and "
                "temporal specifications: "
                + ", ".join(repr(term) for term in sorted(overlap))
            )
        if event is not None:
            if temporal.is_calendar_frequency:
                raise SpecificationError(
                    "incompatible time units: event windows require a "
                    "fixed-duration temporal frequency; got "
                    f"{temporal.frequency!r}"
                )
            if event.window_unit is not None and event.window_unit != temporal.time_unit:
                raise SpecificationError(
                    "incompatible time units: EventSpec.window_unit "
                    f"{event.window_unit!r} does not match TemporalSpec.time_unit "
                    f"{temporal.time_unit!r}"
                )
        if dependence.car and spatial.adjacency_ref is None:
            raise SpecificationError(
                "CAR stochastic dependence requires a directed adjacency "
                "reference in SpatialSpec.adjacency_ref"
            )
        _validate_interactions(
            interactions, spatial=spatial, temporal=temporal, event=event
        )
        object.__setattr__(self, "spatial", spatial)
        object.__setattr__(self, "temporal", temporal)
        object.__setattr__(self, "event", event)
        object.__setattr__(self, "interactions", interactions)
        object.__setattr__(self, "exposure_col", exposure_col)
        object.__setattr__(self, "exposure_transform", exposure_transform)
        object.__setattr__(self, "offset_col", offset_col)
        object.__setattr__(self, "dependence", dependence)

    @property
    def reference_levels(self) -> Mapping[str, Any]:
        merged = dict(self.spatial.reference_levels)
        merged.update(self.temporal.reference_levels)
        return MappingProxyType(merged)

    @property
    def stochastic_dependence_metadata(self) -> dict[str, Any]:
        return self.dependence.to_metadata()

    def required_columns(self) -> tuple[str, ...]:
        columns: list[str] = [self.spatial.unit_col]
        columns.extend(self.spatial.coordinates)
        columns.extend(self.spatial.fixed_effects)
        columns.append(self.temporal.time_col)
        if self.event is not None:
            columns.extend(
                [
                    self.event.event_id_col,
                    self.event.start_col,
                    self.event.end_col,
                ]
            )
            if self.event.priority_col is not None:
                columns.append(self.event.priority_col)
            columns.extend(self.event.covariates)
        if self.exposure_col is not None:
            columns.append(self.exposure_col)
        if self.offset_col is not None:
            columns.append(self.offset_col)
        return tuple(dict.fromkeys(columns))

    def required_capabilities(self) -> frozenset[str]:
        tokens: set[str] = set()
        if self.spatial.fixed_effects or self.spatial.categorical_terms:
            tokens.add(SPATIAL_FIXED_EFFECTS)
        if self.temporal.trend != "none":
            tokens.add(TEMPORAL_TREND)
        if self.temporal.cyclic:
            tokens.add(TEMPORAL_CYCLIC)
        if self.temporal.harmonics:
            tokens.add(TEMPORAL_HARMONICS)
        if self.temporal.polynomial_degree:
            tokens.add(TEMPORAL_POLYNOMIAL)
        if self.temporal.piecewise_knots:
            tokens.add(TEMPORAL_PIECEWISE)
        if self.temporal.spline_knots:
            tokens.add(TEMPORAL_SPLINES)
        if self.event is not None:
            tokens.add(EVENT_WINDOWS)
            if self.event.relative_time != "none":
                tokens.add(EVENT_RELATIVE_TIME)
            if self.event.covariates:
                tokens.add(EVENT_COVARIATES)
        if self.interactions:
            tokens.add(INTERACTIONS)
        if self.exposure_col is not None:
            tokens.add(
                LOG_EXPOSURE
                if self.exposure_transform == "log"
                else IDENTITY_EXPOSURE
            )
        if self.offset_col is not None:
            tokens.add(IDENTITY_OFFSET)
        if self.dependence.ar1:
            tokens.add(DEPENDENCE_AR1)
        if self.dependence.car:
            tokens.add(DEPENDENCE_CAR)
        return frozenset(tokens)

    def capability_report(
        self, capabilities: Any = None
    ) -> dict[str, Any]:
        caps = _coerce_capabilities(capabilities)
        required = self.required_capabilities()
        missing = required - caps.supported
        return {
            "estimator": caps.name,
            "required": sorted(required),
            "supported": sorted(required & caps.supported),
            "missing": sorted(missing),
            "ok": not missing,
        }

    def validate_capabilities(self, capabilities: Any = None) -> None:
        report = self.capability_report(capabilities)
        if report["missing"]:
            raise UnsupportedCapabilityError(
                "estimator capabilities do not support required "
                "spatial-temporal capability: "
                + ", ".join(report["missing"])
            )

    def validate_for_estimator(self, capabilities: Any = None) -> None:
        self.validate_capabilities(capabilities)

    def validate(self, frame: Any = None, *, columns: Any = None) -> None:
        if frame is None and columns is None:
            return
        if columns is not None:
            available = set(columns)
        else:
            available = set(_frame_columns(frame))
        missing = sorted(set(self.required_columns()) - available)
        if missing:
            raise SpecificationError(
                "specification is missing required column(s): "
                + ", ".join(repr(column) for column in missing)
            )
        if frame is not None:
            self._validate_frame_values(frame)

    def validate_columns(self, columns: Any) -> None:
        self.validate(columns=columns)

    def validate_frame(self, frame: Any) -> None:
        self.validate(frame=frame)

    def _validate_frame_values(self, frame: Any) -> None:
        if self.exposure_col is not None:
            values = _column_values(frame, self.exposure_col)
            for index, value in enumerate(values):
                if _is_missing(value):
                    raise SpecificationError(
                        f"exposure column {self.exposure_col!r} has a missing "
                        f"value at row {index}"
                    )
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise SpecificationError(
                        f"exposure column {self.exposure_col!r} must be numeric; "
                        f"got {value!r} at row {index}"
                    ) from exc
                if not math.isfinite(number):
                    raise SpecificationError(
                        f"exposure column {self.exposure_col!r} must be finite; "
                        f"got {value!r} at row {index}"
                    )
                if self.exposure_transform == "log" and number <= 0:
                    raise SpecificationError(
                        "invalid offset: exposure column "
                        f"{self.exposure_col!r} must be strictly positive for "
                        f"log exposure semantics; got {number:g} at row {index}"
                    )
        if self.offset_col is not None:
            values = _column_values(frame, self.offset_col)
            for index, value in enumerate(values):
                if _is_missing(value):
                    raise SpecificationError(
                        f"offset column {self.offset_col!r} has a missing value "
                        f"at row {index}"
                    )
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise SpecificationError(
                        f"offset column {self.offset_col!r} must be numeric; "
                        f"got {value!r} at row {index}"
                    ) from exc
                if not math.isfinite(number):
                    raise SpecificationError(
                        f"offset column {self.offset_col!r} must be finite; "
                        f"got {value!r} at row {index}"
                    )
        for column, reference in self.spatial.reference_levels.items():
            values = _column_values(frame, column)
            observed = [
                _normalise_scalar(value)
                for value in values
                if not _is_missing(value)
            ]
            if not observed:
                raise SpecificationError(
                    f"unidentifiable reference level {reference!r} for column "
                    f"{column!r}: column has no observed values"
                )
            if not any(_values_equal(value, reference) for value in observed):
                raise SpecificationError(
                    f"unidentifiable reference level {reference!r} for column "
                    f"{column!r}: level is not present in the data"
                )
            distinct: list[Any] = []
            for value in observed:
                if not any(_values_equal(value, existing) for existing in distinct):
                    distinct.append(value)
            if len(distinct) < 2:
                raise SpecificationError(
                    f"unidentifiable reference level {reference!r} for column "
                    f"{column!r}: fewer than two observed levels"
                )

    def __hash__(self) -> int:
        return _SpecBase.__hash__(self)


def _frame_columns(frame: Any) -> list[Any]:
    if isinstance(frame, Mapping):
        return list(frame.keys())
    columns = getattr(frame, "columns", None)
    if columns is None:
        raise SpecificationError(
            "frame must be a pandas DataFrame or mapping with columns"
        )
    return list(columns)


def _column_values(frame: Any, column: str) -> list[Any]:
    if isinstance(frame, Mapping):
        if column not in frame:
            raise SpecificationError(
                f"specification is missing required column(s): {column!r}"
            )
        values = frame[column]
    else:
        columns = getattr(frame, "columns", None)
        if columns is None:
            raise SpecificationError(
                "frame must be a pandas DataFrame or mapping with columns"
            )
        if column not in columns:
            raise SpecificationError(
                f"specification is missing required column(s): {column!r}"
            )
        values = frame[column]
    if hasattr(values, "tolist"):
        values = values.tolist()
    elif isinstance(values, (str, bytes)):
        values = [values]
    else:
        try:
            values = list(values)
        except TypeError:
            values = [values]
    return list(values)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    try:
        if bool(value != value):
            return True
    except Exception:
        pass
    return False


def _normalise_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _values_equal(left: Any, right: Any) -> bool:
    left = _normalise_scalar(left)
    right = _normalise_scalar(right)
    try:
        return bool(left == right)
    except Exception:
        return False


def _coerce_capabilities(value: Any) -> EstimatorCapabilities:
    if value is None:
        return PR_A_CAPABILITIES
    if isinstance(value, EstimatorCapabilities):
        return value
    if isinstance(value, Mapping):
        if set(value) <= {"name", "supported"} and "supported" in value:
            return EstimatorCapabilities(
                name=str(value.get("name", "provided")),
                supported=value["supported"],
            )
        supported = [str(token) for token, enabled in value.items() if enabled]
        return EstimatorCapabilities(name="provided", supported=supported)
    if isinstance(value, str):
        return EstimatorCapabilities(name="provided", supported=value)
    if hasattr(value, "supported"):
        supported = getattr(value, "supported")
        name = str(getattr(value, "name", "provided"))
        return EstimatorCapabilities(name=name, supported=supported)
    if isinstance(value, Iterable):
        return EstimatorCapabilities(name="provided", supported=value)
    raise SpecificationError(
        "capabilities must be EstimatorCapabilities, a mapping or an iterable "
        "of capability tokens"
    )
