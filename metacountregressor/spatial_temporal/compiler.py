"""Deterministic, family-neutral spatial-temporal feature compiler (issue #62).

:class:`SpatialTemporalCompiler` turns a :class:`SpatialTemporalSpec` and a
data frame into a :class:`CompiledDesign`:

* a numeric design matrix with deterministic column names and ordering,
  named parameter groups and per-column metadata;
* the offset/exposure kept as separately *typed* vectors, never as design
  columns (log exposure for log-link count families is distinguished from
  identity exposure and from an additive identity offset);
* rank / collinearity diagnostics with explicit intercept and reference
  constraints;
* stochastic dependence (AR1, CAR) and adjacency carried as metadata only --
  no dummy columns approximate dependence;
* a schema fingerprint over the feature definitions and fitted vocabulary.

The same compiled representation is meant to be consumed unchanged by later
Poisson, NB1/NB2 and Gaussian adapters (PR B); nothing here depends on a
family, link or optimizer.

Scope
-----
Spatial fixed effects, general temporal terms (trend, cyclic categoricals,
harmonics), event-relative terms (window indicators, piecewise relative time,
event covariates) and spatial x temporal/event interactions. Every column
carries a provenance tag -- ``spatial``, ``general_temporal``, ``event`` or
``interaction`` (``intercept`` for the constant) -- for search and inference.

Event schedule contract (generic; not specific to any venue or study)
--------------------------------------------------------------------
The frame carries the schedule in ``EventSpec.event_id_col``, ``start_col``
and ``end_col`` (plus ``priority_col`` and covariates when configured). The
schedule is the set of distinct events found there; rows whose event id is
missing just carry no schedule information. Each row's relative time is then
measured against *every* scheduled event (``t = row time - event start`` in
``window_unit``, default the temporal ``time_unit``), so a row can fall in the
post window of one event and the pre window of the next. Events apply to all
units; segment- or covariate-specific event effects are expressed with
interactions. ``end_col`` must not precede ``start_col``; it is validated and
recorded but windows are defined relative to the start.

Overlap attribution (``EventSpec.overlap_policy``), when a row falls in the
windows of several events: ``error`` raises; ``sum``/``allow`` add the
contributions of all events; ``nearest`` keeps the event with the smallest
``|t|``; ``first``/``last`` the earliest/latest start; ``priority`` the
lowest ``priority_col`` value (rank 1 first); ``highest_priority`` the
highest. Ties break on start time, then event id. Outside every window all
event terms are exactly zero.

Conventions
-----------
* Rows are aligned on the key ``(unit_col, time_col)`` and sorted by it, so
  the compiled design does not depend on input row order. Duplicate keys are
  an error. ``CompiledDesign.row_index`` maps compiled rows back to the input
  index.
* Times are interpreted on the local wall clock of ``TemporalSpec.time_zone``:
  timezone-aware timestamps are converted to it; naive timestamps (and a naive
  ``reference_origin``) are taken to already be local. Elapsed time ``t`` is
  measured from ``reference_origin`` on that wall clock, in ``time_unit``, so
  a 24-hour harmonic stays aligned with local time of day across DST.
* ``weekday`` uses Monday = 0 ... Sunday = 6 (Python / pandas convention, as
  in :mod:`metacountregressor.temporal_design`); ``weekend`` is 1 on
  Saturday/Sunday; ``month`` is 1..12; ``quarter`` is 1..4.
* Harmonics follow the package convention
  ``sin(2*pi*k*t/P)``, ``cos(2*pi*k*t/P)`` for ``k = 1..order``.
* Cyclic terms always use their full fixed domain (e.g. 24 hour levels), so
  the column set does not depend on which levels a sample happens to contain.
  Spatial categorical vocabularies are learned by :meth:`fit`.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..temporal_validation import (
    TemporalFeatureProvenance,
    TemporalLeakageError,
    validate_temporal_features,
)
from .specification import (
    EVENT_COVARIATES,
    EVENT_RELATIVE_TIME,
    EVENT_WINDOWS,
    INTERACTIONS,
    DEPENDENCE_AR1,
    DEPENDENCE_CAR,
    IDENTITY_EXPOSURE,
    IDENTITY_OFFSET,
    LOG_EXPOSURE,
    SPATIAL_FIXED_EFFECTS,
    TEMPORAL_CYCLIC,
    TEMPORAL_HARMONICS,
    TEMPORAL_TREND,
    EstimatorCapabilities,
    SpatialTemporalSpec,
    SpecificationError,
    UnsupportedCapabilityError,
)

__all__ = [
    "COMPILER_CAPABILITIES",
    "SOURCE_TYPES",
    "TemporalLeakageError",
    "CompiledDesign",
    "CompiledOffset",
    "RankDeficiencyError",
    "SchemaMismatchError",
    "SpatialTemporalCompiler",
    "UnseenCategoryError",
    "compile_design",
]

COMPILER_SCHEMA_VERSION = "spatial_temporal_design_v1"

#: Deterministic capabilities this compiler implements.
COMPILER_CAPABILITIES = EstimatorCapabilities(
    name="spatial_temporal_compiler_v1",
    supported=frozenset({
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
    }),
)

_CYCLIC_DOMAINS = {
    "hour_of_day": tuple(range(24)),
    "weekday": tuple(range(7)),
    "weekend": (0, 1),
    "month": tuple(range(1, 13)),
    "quarter": (1, 2, 3, 4),
}

_TIME_UNIT_SECONDS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
}

_RANK_POLICIES = ("error", "warn", "drop")

#: Provenance source types accepted for issue-time compilation.
#: ``static``: a segment attribute that does not change over time (checked to
#: be constant within each unit); ``scheduled``: information published ahead
#: (e.g. a fixture schedule) -- its ``available_at`` is the publication time;
#: ``forecast``: a pre-issued forecast -- ``available_at`` is when it was
#: issued; ``observed``: a measurement -- ``available_at`` is when it was
#: recorded and usable. Calendar terms derived from the target timestamp need
#: no declaration.
SOURCE_TYPES = ("static", "scheduled", "forecast", "observed")
_UNAVAILABLE_EVENT_POLICIES = ("error", "exclude")
_MISSING_EVENT_POLICIES = ("error", "zero")
_UNSEEN_POLICIES = ("error", "reference")


class RankDeficiencyError(SpecificationError):
    """The compiled design is not of full column rank."""


class UnseenCategoryError(SpecificationError):
    """A categorical level at transform time was not seen when fitting."""


class SchemaMismatchError(SpecificationError):
    """Rows, a reloaded state or a specification do not match the fitted schema."""


# ----------------------------------------------------------------------
# results
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CompiledOffset:
    """A typed offset/exposure vector.

    ``kind`` is one of ``"log_exposure"`` (strictly positive exposure used as
    ``log(exposure)`` by log-link count families), ``"identity_exposure"``
    (exposure with identity semantics, for non-log-link estimators) or
    ``"identity_offset"`` (an additive term on the linear-predictor scale).
    ``values`` are the raw supplied values, aligned to the compiled rows.
    """

    kind: str
    source_col: str
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.kind not in ("log_exposure", "identity_exposure", "identity_offset"):
            raise SpecificationError(f"unknown offset kind {self.kind!r}")
        arr = np.asarray(self.values, dtype=float).reshape(-1)
        arr.setflags(write=False)
        object.__setattr__(self, "values", arr)


@dataclass(frozen=True)
class CompiledDesign:
    """Output of :meth:`SpatialTemporalCompiler.transform`.

    Attributes
    ----------
    X : (n, p) float array, read-only.
    columns : deterministic column names, in order.
    groups : parameter group -> column names (ordered).
    column_info : per-column metadata (``group``, ``source``, ``kind``,
        ``level``/``period``/``order``/``part`` where relevant).
    keys : data frame of ``(unit_col, time_col)`` for each compiled row.
    row_index : input-frame index label of each compiled row.
    exposure, offset : :class:`CompiledOffset` or ``None``; never columns of X.
    dependence : stochastic-dependence metadata (AR1 / CAR declarations and
        adjacency reference); no columns are derived from it.
    diagnostics : rank, condition number and aliased / dropped columns.
    spec_fingerprint : fingerprint of the specification.
    schema : canonical schema payload (features, vocabulary, offsets).
    schema_fingerprint : sha256 of the canonical schema JSON.
    """

    X: np.ndarray
    columns: tuple
    groups: Mapping[str, tuple]
    column_info: Mapping[str, Mapping[str, Any]]
    keys: pd.DataFrame
    row_index: tuple
    exposure: Optional[CompiledOffset]
    offset: Optional[CompiledOffset]
    dependence: Mapping[str, Any]
    diagnostics: Mapping[str, Any]
    spec_fingerprint: str
    schema: Mapping[str, Any]
    schema_fingerprint: str

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_columns(self) -> int:
        return int(self.X.shape[1])

    def to_frame(self) -> pd.DataFrame:
        """Design matrix as a data frame indexed like ``row_index``."""
        return pd.DataFrame(np.array(self.X), columns=list(self.columns),
                            index=pd.Index(self.row_index))

    def linear_offset(self, link: str) -> Optional[np.ndarray]:
        """Total additive offset on the linear-predictor scale for ``link``.

        * ``"log"``: ``log(exposure)`` (log-exposure only) plus any identity
          offset. Identity-semantics exposure is rejected for a log link.
        * ``"identity"``: the identity offset only. Log-exposure is rejected
          (its meaning is multiplicative on the mean); identity exposure is
          returned separately as :attr:`exposure` for the adapter to use
          (e.g. as weights or a rate denominator), not added here.
        """
        link = str(link).lower()
        if link not in ("log", "identity"):
            raise SpecificationError(f"link must be 'log' or 'identity'; got {link!r}")
        total = None
        if self.exposure is not None:
            if link == "log":
                if self.exposure.kind != "log_exposure":
                    raise SpecificationError(
                        "identity-semantics exposure cannot be used as a log-link offset")
                total = np.log(self.exposure.values)
            elif self.exposure.kind == "log_exposure":
                raise SpecificationError(
                    "log exposure is a log-link offset; it has no additive meaning "
                    "for an identity link")
        if self.offset is not None:
            total = self.offset.values.copy() if total is None else total + self.offset.values
        return total


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _level_sort_key(value: Any):
    """Type-stable sort key for categorical levels (numbers before text)."""
    if isinstance(value, (bool, np.bool_)):
        return (0, float(value), "")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return (0, float(value), "")
    return (1, 0.0, str(value))


def _level_token(value: Any) -> str:
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, (np.integer,)):
        return str(int(value))
    return str(value)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def _encode_level(value: Any) -> Any:
    """JSON-safe level value (numpy scalars -> Python scalars)."""
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _typed_level(value: Any) -> dict:
    """Level with its type, so JSON round-trips keep 1 != 1.0 != '1'."""
    value = _encode_level(value)
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": value}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    raise SpecificationError(
        f"categorical level {value!r} of type {type(value).__name__} cannot be "
        "serialised; use str, int, float or bool levels")


def _untyped_level(payload: Mapping[str, Any]) -> Any:
    kind, value = payload.get("type"), payload.get("value")
    caster = {"bool": bool, "int": int, "float": float, "str": str}.get(kind)
    if caster is None:
        raise SchemaMismatchError(f"unknown serialised level type {kind!r}")
    return caster(value)


def _jsonable(value: Any) -> Any:
    """Recursively convert to plain JSON types (tuples -> lists, numpy -> Python)."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.generic,)):
        return _encode_level(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _local_wall_clock(values: pd.Series, tz: str, context: str) -> pd.Series:
    """Timestamps as naive local wall-clock datetimes in ``tz``."""
    try:
        ts = pd.to_datetime(values)
    except (ValueError, TypeError) as exc:
        raise SpecificationError(f"{context} must contain datetimes: {exc}") from exc
    if ts.isna().any():
        raise SpecificationError(
            f"{context} has {int(ts.isna().sum())} missing timestamp(s)")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(tz).dt.tz_localize(None)
    return ts


def _to_utc_naive(values: Any, tz: str) -> Any:
    """Absolute instants as naive UTC: aware values are converted; naive
    values are local wall-clock times in ``tz`` (ambiguous/nonexistent local
    times raise). Accepts a scalar or a Series."""
    if isinstance(values, pd.Series):
        ts = pd.to_datetime(values)
        if getattr(ts.dt, "tz", None) is None:
            ts = ts.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise")
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    stamp = pd.Timestamp(values)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(tz, ambiguous="raise", nonexistent="raise")
    return stamp.tz_convert("UTC").tz_localize(None)


def _origin_wall_clock(origin: str, tz: str) -> pd.Timestamp:
    stamp = pd.Timestamp(origin)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(tz).tz_localize(None)
    return stamp


# ----------------------------------------------------------------------
# compiler
# ----------------------------------------------------------------------
class SpatialTemporalCompiler:
    """Compile a :class:`SpatialTemporalSpec` into a family-neutral design.

    Parameters
    ----------
    spec : the specification (validated on construction).
    rank_policy : ``"error"`` (default) raises :class:`RankDeficiencyError`
        for an aliased design; ``"warn"`` keeps every column and warns;
        ``"drop"`` removes aliased columns (recorded in diagnostics).
    unseen_policy : behaviour for spatial categorical levels at transform time
        that were not seen by :meth:`fit`: ``"error"`` (default) or
        ``"reference"`` (all of that term's indicators are zero, i.e. the row
        is coded at the reference level; requires a reference level).
    rank_tol : relative singular-value tolerance for the rank test.
    unseen_unit_policy : like ``unseen_policy`` but for the unit (segment)
        identifier when it is a categorical fixed effect; defaults to
        ``unseen_policy``.
    impute : missing numeric fixed effects: ``"none"`` (error, default),
        ``"mean"`` or ``"median"`` -- the value is learned by :meth:`fit` on
        training rows and reused unchanged for every later transform.
    scale_numeric : standardise numeric fixed effects with the training mean
        and SD (fitted once; recorded in the schema).
    missing_event_metadata : an event covariate missing for a scheduled event:
        ``"error"`` (default) or ``"zero"`` (that event contributes 0 to the
        covariate's event term; recorded in diagnostics). A missing event start
        is always an error.
    """

    def __init__(self, spec: SpatialTemporalSpec, *, rank_policy: str = "error",
                 unseen_policy: str = "error", rank_tol: float = 1e-10,
                 missing_event_metadata: str = "error",
                 unseen_unit_policy: Optional[str] = None,
                 impute: str = "none", scale_numeric: bool = False):
        if not isinstance(spec, SpatialTemporalSpec):
            raise SpecificationError(
                f"spec must be a SpatialTemporalSpec; got {type(spec).__name__}")
        if rank_policy not in _RANK_POLICIES:
            raise SpecificationError(f"rank_policy must be one of {_RANK_POLICIES}")
        if unseen_policy not in _UNSEEN_POLICIES:
            raise SpecificationError(f"unseen_policy must be one of {_UNSEEN_POLICIES}")
        if missing_event_metadata not in _MISSING_EVENT_POLICIES:
            raise SpecificationError(
                f"missing_event_metadata must be one of {_MISSING_EVENT_POLICIES}")
        # AR1/CAR declarations are not deterministic features: they pass
        # through as metadata (the estimator adapter, not the compiler, must
        # support them). Anything else unsupported is refused, never dropped.
        missing = sorted(set(spec.required_capabilities())
                         - set(COMPILER_CAPABILITIES.supported)
                         - {DEPENDENCE_AR1, DEPENDENCE_CAR})
        if missing:
            raise UnsupportedCapabilityError(
                "the spatial-temporal compiler does not compile: " + ", ".join(missing))
        self.missing_event_metadata = missing_event_metadata
        unseen_unit_policy = unseen_policy if unseen_unit_policy is None else unseen_unit_policy
        if unseen_unit_policy not in _UNSEEN_POLICIES:
            raise SpecificationError(f"unseen_unit_policy must be one of {_UNSEEN_POLICIES}")
        if impute not in ("none", "mean", "median"):
            raise SpecificationError("impute must be 'none', 'mean' or 'median'")
        self.unseen_unit_policy = unseen_unit_policy
        self.impute = impute
        self.scale_numeric = bool(scale_numeric)
        self.impute_values_: dict = {}
        self.scaling_: dict = {}
        self.columns_ = None
        self.spec = spec
        self.rank_policy = rank_policy
        self.unseen_policy = unseen_policy
        self.rank_tol = float(rank_tol)
        self._validate_reference_constraints()
        self._validate_events_and_interactions()
        self.vocabulary_: Optional[dict[str, tuple]] = None
        self.dropped_columns_: tuple = ()

    # -- validation -------------------------------------------------------
    def _validate_reference_constraints(self) -> None:
        sp, tp = self.spec.spatial, self.spec.temporal
        intercept = sp.include_intercept
        cats = list(sp.categorical_terms) + list(tp.cyclic)
        refs = dict(sp.reference_levels)
        refs.update(tp.reference_levels)
        # With an intercept every categorical needs a reference. Without one,
        # the first categorical term may keep all levels; every later term
        # needs an explicit reference so the design is identified.
        need = cats if intercept else cats[1:]
        missing = [c for c in need if c not in refs]
        if missing:
            raise SpecificationError(
                "explicit reference levels are required for categorical term(s) "
                + ", ".join(repr(m) for m in missing)
                + (" (include_intercept=True)" if intercept else
                   " (only the first categorical term may omit a reference when "
                   "include_intercept=False)"))
        for term in tp.cyclic:
            if term in refs and refs[term] not in _CYCLIC_DOMAINS[term]:
                raise SpecificationError(
                    f"reference level {refs[term]!r} is outside the domain of {term!r}")

    def _validate_events_and_interactions(self) -> None:
        sp, tp, ev = self.spec.spatial, self.spec.temporal, self.spec.event
        if ev is not None and sp.include_intercept:
            ws = ev.windows                                     # sorted by start
            covers = (ws[0].start is None and ws[-1].end is None and all(
                a.end is not None and b.start is not None and a.end == b.start
                for a, b in zip(ws, ws[1:])))
            if covers:
                raise SpecificationError(
                    "event windows cover the whole relative-time axis, so once any "
                    "event is scheduled the window indicators sum to the intercept; "
                    "bound the windows (outside-window rows are the reference) or "
                    "set include_intercept=False")
        refs = dict(sp.reference_levels)
        for it in self.spec.interactions:
            left, right = it.left, it.right
            spatial_terms = set(sp.fixed_effects) | set(sp.coordinates) | {sp.unit_col}
            s_term = left if left in spatial_terms else right
            # main-effect hierarchy: the spatial term must be compiled as a
            # main effect (coordinates / unit id only via fixed_effects)
            if s_term not in sp.fixed_effects:
                raise SpecificationError(
                    f"interaction {it.name!r} violates the main-effect hierarchy: "
                    f"{s_term!r} must also be a spatial fixed effect")
            if s_term in sp.categorical_terms and s_term not in refs:
                raise SpecificationError(
                    f"interaction {it.name!r} needs a reference level for "
                    f"categorical term {s_term!r} (its main effect and the other "
                    "term's main effect would otherwise be aliased)")

    # -- frame preparation -------------------------------------------------
    def _prepare(self, frame: pd.DataFrame, *, training: bool) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise SpecificationError("frame must be a pandas DataFrame")
        # Training rows get the specification's full data validation (e.g.
        # reference levels must be identifiable). Prediction rows -- possibly a
        # single deployment row -- only need the required columns.
        if training:
            self.spec.validate(frame)
        else:
            self.spec.validate(columns=list(frame.columns))
        sp, tp = self.spec.spatial, self.spec.temporal
        unit, tcol = sp.unit_col, tp.time_col
        work = frame.copy()
        work["__row_index__"] = list(frame.index)
        raw = pd.to_datetime(work[tcol])
        work["__wall__"] = _local_wall_clock(work[tcol], tp.time_zone, f"{tcol!r}").values
        # Identity/order use the absolute instant when it is known (aware
        # input), so the repeated wall-clock hour at a DST fall-back is not a
        # false duplicate; naive input is already local wall-clock time.
        if getattr(raw.dt, "tz", None) is not None:
            work["__abs__"] = raw.dt.tz_convert("UTC").dt.tz_localize(None).values
        else:
            work["__abs__"] = work["__wall__"].values
        if work[unit].isna().any():
            raise SpecificationError(f"{unit!r} has missing unit identifiers")
        dup = work.duplicated(subset=[unit, "__abs__"], keep=False)
        if dup.any():
            raise SpecificationError(
                f"duplicate ({unit!r}, {tcol!r}) keys in {int(dup.sum())} row(s); "
                "rows must be unique per unit and time")
        abs_ns = pd.DatetimeIndex(work["__abs__"]).as_unit("ns").asi8
        order = sorted(range(len(work)),
                       key=lambda i: (_level_sort_key(work[unit].iloc[i]), int(abs_ns[i])))
        return work.iloc[order].reset_index(drop=True)

    # -- fit / transform ----------------------------------------------------
    def fit(self, frame: pd.DataFrame) -> "SpatialTemporalCompiler":
        """Fit every data-dependent part of the feature mapping on ``frame``.

        Learns spatial categorical vocabularies, optional numeric imputation
        and scaling values, builds the training design, applies the rank
        policy, and freezes the resulting column list and schema. Nothing is
        re-learned by :meth:`transform`.
        """
        work = self._prepare(frame, training=True)
        sp = self.spec.spatial
        vocab = {}
        for term in sp.categorical_terms:
            col = work[term]
            if col.isna().any():
                raise SpecificationError(f"categorical term {term!r} has missing values")
            levels = sorted(set(col.tolist()), key=_level_sort_key)
            ref = sp.reference_levels.get(term)
            if ref is not None and ref not in levels:
                raise SpecificationError(
                    f"reference level {ref!r} for {term!r} does not occur in the data")
            vocab[term] = tuple(levels)
        impute, scaling = {}, {}
        for term in sp.fixed_effects:
            if term in sp.categorical_terms:
                continue
            x = pd.to_numeric(work[term], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(x)
            if self.impute != "none":
                if not ok.any():
                    raise SpecificationError(f"cannot impute {term!r}: no observed values")
                impute[term] = float(np.mean(x[ok]) if self.impute == "mean"
                                     else np.median(x[ok]))
                x = np.where(ok, x, impute[term])
            elif not ok.all():
                raise SpecificationError(
                    f"fixed effect {term!r} has {int((~ok).sum())} missing or non-numeric "
                    "value(s); clean them or set impute='mean'|'median'")
            if self.scale_numeric:
                sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
                scaling[term] = (float(np.mean(x)), sd if sd > 0 else 1.0)
        self.vocabulary_ = vocab
        self.impute_values_ = impute
        self.scaling_ = scaling
        # latest training observation, as a naive-UTC ISO string: a mapping
        # fitted on rows after an issue time must not serve that forecast
        through = _to_utc_naive(work[self.spec.temporal.time_col],
                                self.spec.temporal.time_zone).max()
        self.fitted_through_ = through.isoformat()

        blocks, cols, info, groups, event_diag = self._build(work)
        X = np.hstack(blocks) if blocks else np.zeros((len(work), 0))
        diagnostics = self._rank_diagnostics(X, cols)
        dropped: list = []
        if diagnostics["aliased_columns"]:
            msg = ("design is rank deficient (rank %d < %d columns); aliased: %s"
                   % (diagnostics["rank"], len(cols),
                      ", ".join(diagnostics["aliased_columns"])))
            if self.rank_policy == "error":
                raise RankDeficiencyError(msg)
            if self.rank_policy == "warn":
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            else:
                dropped = list(diagnostics["aliased_columns"])
                keep = [i for i, c in enumerate(cols) if c not in set(dropped)]
                diagnostics = dict(diagnostics, dropped_columns=tuple(dropped),
                                   rank_after_drop=self._rank_diagnostics(
                                       X[:, keep], [cols[i] for i in keep])["rank"])
        if event_diag:
            diagnostics = dict(diagnostics, events=event_diag)
        kept = [c for c in cols if c not in set(dropped)]
        self.columns_ = tuple(kept)
        self.dropped_columns_ = tuple(dropped)
        self.fit_diagnostics_ = MappingProxyType(dict(diagnostics, rank_policy_applied=True))
        self.schema_ = self._make_schema(kept, info, groups)
        self.schema_fingerprint_ = _canonical_hash(self.schema_)
        return self

    def transform(self, frame: pd.DataFrame, *, forecast_issue_time: Any = None,
                  provenance: Optional[Mapping[str, Any]] = None,
                  unavailable_events: str = "error",
                  _diagnostics=None) -> CompiledDesign:
        """Apply the fitted mapping to ``frame`` (training, held-out or
        deployment rows) without re-fitting anything.

        The returned design has exactly the fitted columns, in the fitted
        order, and the fitted schema. Rank diagnostics on these rows are
        reported for information; the rank policy is a fit-time decision.

        Issue-time compilation (``forecast_issue_time``): every data-derived
        input -- spatial fixed effects, the event schedule (``start_col``),
        event covariates, ``priority_col``, exposure and offset -- must have
        declared ``provenance`` (column -> mapping with ``source_type`` in
        :data:`SOURCE_TYPES` and ``available_at``, a column name or a
        timestamp; or a :class:`TemporalFeatureProvenance`). Each is checked
        with :func:`metacountregressor.temporal_validation.validate_temporal_features`
        (``available_at <= forecast_issue_time`` on every row it is used);
        violations raise :class:`TemporalLeakageError`. Calendar terms need
        no declaration. Events announced after the issue time raise
        (``unavailable_events="error"``) or are left out of the schedule
        (``"exclude"``). A mapping fitted on rows later than the issue time
        is rejected. The returned diagnostics carry an ``issue_time`` block
        with a snapshot fingerprint for cache keys.
        """
        if self.vocabulary_ is None or getattr(self, "columns_", None) is None:
            raise SpecificationError("compiler is not fitted; call fit() or compile()")
        work = self._prepare(frame, training=False)
        issue_block = None
        if forecast_issue_time is not None:
            work, issue_block = self._apply_issue_time(
                work, forecast_issue_time, provenance or {}, unavailable_events)
        elif provenance:
            raise SpecificationError("provenance given without forecast_issue_time")
        blocks, cols, info, groups, event_diag = self._build(work)
        index = {c: i for i, c in enumerate(cols)}
        missing = [c for c in self.columns_ if c not in index]
        if missing:
            raise SchemaMismatchError(
                "rows do not reproduce the fitted feature schema; missing: "
                + ", ".join(missing))
        for c in self.columns_:
            if _jsonable(info[c]) != self.schema_["column_info"][c]:
                raise SchemaMismatchError(f"column definition changed for {c!r}")
        n = len(work)
        X = (np.hstack([blocks[index[c]] for c in self.columns_]) if self.columns_
             else np.zeros((n, 0)))
        X = np.ascontiguousarray(X, dtype=float)
        X.setflags(write=False)
        if _diagnostics is not None:
            diagnostics = dict(_diagnostics)
        else:
            diagnostics = dict(self._rank_diagnostics(X, list(self.columns_)),
                               rank_policy_applied=False,
                               dropped_columns=self.dropped_columns_)
            if event_diag:
                diagnostics["events"] = event_diag
        if issue_block is not None:
            issue_block["snapshot_fingerprint"] = _canonical_hash({
                "schema_fingerprint": self.schema_fingerprint_,
                "effective_spec_fingerprint": self.effective_spec_fingerprint,
                "issue_time": issue_block["forecast_issue_time"],
                "features": issue_block["validated_features"],
                "excluded_events": issue_block["excluded_events"],
            })
            diagnostics["issue_time"] = issue_block

        exposure = offset = None
        if self.spec.exposure_col is not None:
            ev = pd.to_numeric(work[self.spec.exposure_col], errors="coerce").to_numpy(float)
            if not np.isfinite(ev).all():
                raise SpecificationError(f"exposure {self.spec.exposure_col!r} has non-finite values")
            if self.spec.exposure_transform == "log":
                if (ev <= 0).any():
                    raise SpecificationError(
                        f"log exposure {self.spec.exposure_col!r} must be strictly positive")
                exposure = CompiledOffset("log_exposure", self.spec.exposure_col, ev)
            else:
                exposure = CompiledOffset("identity_exposure", self.spec.exposure_col, ev)
        if self.spec.offset_col is not None:
            ov = pd.to_numeric(work[self.spec.offset_col], errors="coerce").to_numpy(float)
            if not np.isfinite(ov).all():
                raise SpecificationError(f"offset {self.spec.offset_col!r} has non-finite values")
            offset = CompiledOffset("identity_offset", self.spec.offset_col, ov)

        sp, tp = self.spec.spatial, self.spec.temporal
        # identity columns keep their original dtypes (e.g. tz-aware times)
        id_cols = [sp.unit_col, tp.time_col]
        if self.spec.event is not None:
            id_cols.append(self.spec.event.event_id_col)
        keys = work[id_cols].copy()
        kept_groups = {g: tuple(c for c in v if c in set(self.columns_))
                       for g, v in groups.items()}
        return CompiledDesign(
            X=X, columns=self.columns_,
            groups=MappingProxyType({g: v for g, v in kept_groups.items() if v}),
            column_info=MappingProxyType({c: MappingProxyType(info[c]) for c in self.columns_}),
            keys=keys, row_index=tuple(work["__row_index__"].tolist()),
            exposure=exposure, offset=offset,
            dependence=MappingProxyType(self._dependence()),
            diagnostics=MappingProxyType(diagnostics),
            spec_fingerprint=self.spec.fingerprint(),
            schema=MappingProxyType(self.schema_),
            schema_fingerprint=self.schema_fingerprint_,
        )

    def _issue_inputs(self) -> list:
        """Data-derived input columns that need issue-time provenance."""
        sp, ev = self.spec.spatial, self.spec.event
        cols = list(sp.fixed_effects)
        if ev is not None:
            cols.append(ev.start_col)
            if ev.priority_col:
                cols.append(ev.priority_col)
            cols.extend(ev.covariates)
        for c in (self.spec.exposure_col, self.spec.offset_col):
            if c is not None:
                cols.append(c)
        return list(dict.fromkeys(cols))

    def _apply_issue_time(self, work, issue, provenance, unavailable_events):
        if unavailable_events not in _UNAVAILABLE_EVENT_POLICIES:
            raise SpecificationError(
                f"unavailable_events must be one of {_UNAVAILABLE_EVENT_POLICIES}")
        sp, tp, ev = self.spec.spatial, self.spec.temporal, self.spec.event
        T = _to_utc_naive(issue, tp.time_zone)
        through = getattr(self, "fitted_through_", None)
        if through is not None and pd.Timestamp(through) > T:
            raise TemporalLeakageError(
                f"the feature mapping was fitted on rows up to {through} (UTC), after "
                f"the forecast issue time {T.isoformat()} (UTC); its vocabulary, "
                "imputation and scaling could carry future information -- fit on rows "
                "available by the issue time")
        needed = self._issue_inputs()
        missing = [c for c in needed if c not in provenance]
        if missing:
            raise TemporalLeakageError(
                "declare issue-time provenance for: " + ", ".join(missing)
                + f" (source_type one of {SOURCE_TYPES})")
        unknown = sorted(set(provenance) - set(needed))
        if unknown:
            raise SpecificationError(
                "provenance given for columns the specification does not use: "
                + ", ".join(unknown))
        work = work.copy()
        n = len(work)
        row_time = _to_utc_naive(work[tp.time_col], tp.time_zone).reset_index(drop=True)

        def resolve(value, label, col):
            if isinstance(value, str) and value in work.columns:
                return _to_utc_naive(work[value], tp.time_zone).reset_index(drop=True)
            if value is None:
                return None
            try:
                stamp = _to_utc_naive(value, tp.time_zone)
            except (ValueError, TypeError) as exc:
                raise SpecificationError(
                    f"provenance {label} for {col!r} must be a column name or a "
                    f"timestamp; got {value!r}") from exc
            return pd.Series([stamp] * n)

        specs = {}
        for col in needed:
            raw = provenance[col]
            if isinstance(raw, TemporalFeatureProvenance):
                raw = raw.to_dict()
            if not isinstance(raw, Mapping):
                raise SpecificationError(f"provenance for {col!r} must be a mapping")
            src = str(raw.get("source_type", "")).lower()
            if src not in SOURCE_TYPES:
                raise SpecificationError(
                    f"provenance source_type for {col!r} must be one of {SOURCE_TYPES}; "
                    f"got {raw.get('source_type')!r}")
            if src == "static":
                per_unit = work.groupby(sp.unit_col)[col].nunique(dropna=False)
                if (per_unit > 1).any():
                    raise TemporalLeakageError(
                        f"{col!r} is declared static but varies over time within "
                        f"unit(s) {sorted(per_unit[per_unit > 1].index.tolist())[:5]!r}; "
                        "declare its availability instead")
                avail = pd.Series([pd.Timestamp.min.ceil("s")] * n)
            else:
                if "available_at" not in raw:
                    raise TemporalLeakageError(
                        f"provenance for {col!r} ({src}) needs available_at")
                avail = resolve(raw["available_at"], "available_at", col)
            obs = resolve(raw.get("observation_time"), "observation_time", col)
            specs[col] = (src, avail, row_time if obs is None else obs)

        excluded = []
        event_rows = None
        if ev is not None:
            has_event = work[ev.event_id_col].notna().reset_index(drop=True)
            src, avail, _ = specs[ev.start_col]
            late = has_event & (avail > T)
            if late.any():
                late_ids = sorted(set(work.loc[late.values, ev.event_id_col].tolist()),
                                  key=_level_sort_key)
                if unavailable_events == "error":
                    raise TemporalLeakageError(
                        f"event(s) {late_ids!r} were not scheduled by the forecast issue "
                        f"time {T.isoformat()} (UTC); use unavailable_events='exclude' "
                        "to leave them out of the schedule")
                drop = work[ev.event_id_col].isin(late_ids)
                schedule_cols = [ev.event_id_col, ev.start_col, ev.end_col]
                if ev.priority_col:
                    schedule_cols.append(ev.priority_col)
                work.loc[drop, schedule_cols + list(ev.covariates)] = None
                excluded = late_ids
            event_rows = work[ev.event_id_col].notna().reset_index(drop=True)

        records, meta = [], []
        event_cols = set()
        if ev is not None:
            event_cols = {ev.start_col, *ev.covariates}
            if ev.priority_col:
                event_cols.add(ev.priority_col)
        for col, (src, avail, obs) in specs.items():
            use = event_rows if col in event_cols else pd.Series([True] * n)
            if not bool(use.any()):
                meta.append({"feature_name": col, "source_type": src, "rows_checked": 0})
                continue
            records.append(TemporalFeatureProvenance(
                feature_name=col, observation_time=obs[use.values].tolist(),
                available_at=avail[use.values].tolist(), forecast_issue_time=T,
                source_type=src))
            meta.append({"feature_name": col, "source_type": src,
                         "rows_checked": int(use.sum()),
                         "latest_available_at": None if src == "static"
                         else avail[use.values].max().isoformat()})
        for rec in records:          # one feature at a time: per-feature lengths
            validate_temporal_features(rec, forecast_issue_time=T,
                                       n_rows=len(rec.available_at))
        block = {"forecast_issue_time": T.isoformat(), "validated_features": meta,
                 "calendar_terms_need_no_provenance": True,
                 "excluded_events": [_encode_level(e) for e in excluded],
                 "fitted_through": through}
        return work, block

    def _dependence(self) -> dict:
        sp = self.spec.spatial
        dependence = dict(self.spec.stochastic_dependence_metadata)
        dependence["adjacency_ref"] = sp.adjacency_ref
        dependence["coordinates"] = tuple(sp.coordinates)
        dependence["compiled_as_columns"] = False
        return dependence

    def _make_schema(self, cols, info, groups) -> dict:
        exp = self.spec.exposure_col
        return _jsonable({
            "version": COMPILER_SCHEMA_VERSION,
            "spec_fingerprint": self.spec.fingerprint(),
            "columns": list(cols),
            "column_info": {c: info[c] for c in cols},
            "groups": {g: [c for c in v if c in set(cols)] for g, v in groups.items()
                       if any(c in set(cols) for c in v)},
            "vocabulary": {k: [_encode_level(x) for x in v] for k, v in self.vocabulary_.items()},
            "impute_values": dict(self.impute_values_),
            "scaling": {k: list(v) for k, v in self.scaling_.items()},
            "exposure": None if exp is None else {
                "kind": "log_exposure" if self.spec.exposure_transform == "log"
                else "identity_exposure", "source": exp},
            "offset": None if self.spec.offset_col is None else {
                "kind": "identity_offset", "source": self.spec.offset_col},
            "dependence": self._dependence(),
            "dropped_columns": list(self.dropped_columns_) if hasattr(self, "dropped_columns_") else [],
        })

    def _build(self, work: pd.DataFrame):
        """All candidate columns for ``work`` with the fitted state."""
        blocks, cols, info = [], [], {}
        groups: dict[str, list] = {}

        def add(name, values, group, **meta):
            if name in info:
                raise SpecificationError(f"duplicate feature name {name!r}")
            blocks.append(np.asarray(values, dtype=float).reshape(-1, 1))
            cols.append(name)
            if group == "intercept":
                prov = "intercept"
            elif group.startswith("spatial"):
                prov = "spatial"
            elif group.startswith("temporal"):
                prov = "general_temporal"
            elif group.startswith("event"):
                prov = "event"
            else:
                prov = "interaction"
            info[name] = {"group": group, "provenance": prov, **meta}
            groups.setdefault(group, []).append(name)
            return name

        n = len(work)
        sp, tp = self.spec.spatial, self.spec.temporal
        refs = dict(sp.reference_levels)
        refs.update(tp.reference_levels)
        first_cat = (list(sp.categorical_terms) + list(tp.cyclic) or [None])[0]

        if sp.include_intercept:
            add("intercept", np.ones(n), "intercept", source=None, kind="intercept")

        for term in sp.fixed_effects:
            if term in sp.categorical_terms:
                levels = self.vocabulary_[term]
                ref = refs.get(term)
                vals = work[term].tolist()
                if any(pd.isna(v) for v in vals):
                    raise SpecificationError(f"categorical term {term!r} has missing values")
                unseen = sorted({v for v in vals if v not in set(levels)}, key=_level_sort_key)
                if unseen:
                    policy = (self.unseen_unit_policy if term == sp.unit_col
                              else self.unseen_policy)
                    if policy == "error" or ref is None:
                        kind = "segment(s)" if term == sp.unit_col else "level(s)"
                        raise UnseenCategoryError(
                            f"{term!r} has {kind} not seen when fitting: "
                            + ", ".join(repr(u) for u in unseen)
                            + ("" if ref is not None else " (no reference level to map to)"))
                keep = [lv for lv in levels if not (ref is not None and lv == ref)]
                if ref is None and term != first_cat:      # defensive; validated
                    raise SpecificationError(f"{term!r} needs a reference level")
                arr = np.asarray(vals, dtype=object)
                for lv in keep:
                    add(f"spatial:{term}[{_level_token(lv)}]", (arr == lv).astype(float),
                        f"spatial:{term}", source=term, kind="categorical",
                        level=_encode_level(lv),
                        reference=None if ref is None else _encode_level(ref))
            else:
                x = pd.to_numeric(work[term], errors="coerce").to_numpy(dtype=float)
                bad = ~np.isfinite(x)
                if bad.any():
                    if term not in self.impute_values_:
                        raise SpecificationError(
                            f"fixed effect {term!r} has {int(bad.sum())} missing or "
                            "non-numeric value(s); clean them or fit with impute=")
                    x = np.where(bad, self.impute_values_[term], x)
                meta = {}
                if term in self.scaling_:
                    mu, sd = self.scaling_[term]
                    x = (x - mu) / sd
                    meta = {"scaled": True}
                add(f"spatial:{term}", x, "spatial:numeric", source=term, kind="numeric", **meta)

        wall = pd.DatetimeIndex(work["__wall__"])
        origin = _origin_wall_clock(tp.reference_origin, tp.time_zone)
        t = (wall - origin).total_seconds().to_numpy(dtype=float) / _TIME_UNIT_SECONDS[tp.time_unit]
        if tp.trend in ("linear", "quadratic"):
            add("temporal:trend", t, "temporal:trend", source=tp.time_col, kind="trend",
                power=1, time_unit=tp.time_unit)
        if tp.trend == "quadratic":
            add("temporal:trend^2", t ** 2, "temporal:trend", source=tp.time_col,
                kind="trend", power=2, time_unit=tp.time_unit)
        cyc_values = {
            "hour_of_day": wall.hour.to_numpy(),
            "weekday": wall.dayofweek.to_numpy(),
            "weekend": (wall.dayofweek.to_numpy() >= 5).astype(int),
            "month": wall.month.to_numpy(),
            "quarter": wall.quarter.to_numpy(),
        }
        for term in tp.cyclic:
            ref = refs.get(term)
            vals = cyc_values[term]
            for lv in _CYCLIC_DOMAINS[term]:
                if ref is not None and lv == ref:
                    continue
                add(f"temporal:{term}[{lv}]", (vals == lv).astype(float),
                    f"temporal:{term}", source=tp.time_col, kind="cyclic", level=int(lv),
                    reference=ref)
        for h in tp.harmonics:
            for k in range(1, h.order + 1):
                angle = 2.0 * math.pi * k * t / h.period
                for part, fn in (("sin", np.sin), ("cos", np.cos)):
                    add(f"temporal:harmonic[P={_level_token(h.period)},k={k}]:{part}",
                        fn(angle), "temporal:harmonic", source=tp.time_col,
                        kind="harmonic", period=float(h.period), order=k, part=part,
                        time_unit=tp.time_unit)

        term_cols: dict[str, list] = {}
        for c in cols:
            meta = info[c]
            src = meta.get("source")
            if meta["provenance"] == "spatial":
                term_cols.setdefault(src, []).append(c)
            elif meta["kind"] == "trend":
                term_cols.setdefault("trend", []).append(c)
            elif meta["kind"] == "cyclic":
                term_cols.setdefault(meta["group"].split(":", 1)[1], []).append(c)
            elif meta["kind"] == "harmonic":
                term_cols.setdefault("harmonic", []).append(c)

        event_diag = {}
        if self.spec.event is not None:
            event_diag = self._add_event_terms(work, wall, add, term_cols)

        values = {c: blocks[i][:, 0] for i, c in enumerate(cols)}
        for it in self.spec.interactions:
            sp_terms = set(sp.fixed_effects)
            s_term, o_term = ((it.left, it.right) if it.left in sp_terms
                              else (it.right, it.left))
            s_cols = term_cols.get(s_term, [])
            o_cols = term_cols.get(o_term, [])
            if not s_cols or not o_cols:
                raise SpecificationError(
                    f"interaction {it.name!r} has no compiled columns for "
                    f"{s_term if not s_cols else o_term!r}")
            for a_ in s_cols:
                for b_ in o_cols:
                    nm = add(f"{a_}__x__{b_}", values[a_] * values[b_],
                             f"interaction:{it.name}", source=[a_, b_],
                             kind="interaction", terms=[s_term, o_term])
                    values[nm] = blocks[-1][:, 0]
        info = {c: _jsonable(m) for c, m in info.items()}
        return blocks, cols, info, groups, event_diag

    # -- events -------------------------------------------------------------
    def _event_schedule(self, work: pd.DataFrame) -> pd.DataFrame:
        ev, tp = self.spec.event, self.spec.temporal
        cols = [ev.event_id_col, ev.start_col, ev.end_col]
        if ev.priority_col:
            cols.append(ev.priority_col)
        cols += list(ev.covariates)
        rows = work.loc[work[ev.event_id_col].notna(), cols]
        if rows[[ev.start_col]].isna().any().any():
            raise SpecificationError("scheduled event(s) with a missing start time")
        sched = []
        for eid, grp in rows.groupby(ev.event_id_col, sort=False):
            first = grp.iloc[0]
            for c in cols[1:]:
                vals = grp[c]
                distinct = set(vals.dropna().tolist())
                if len(distinct) > 1:
                    raise SpecificationError(
                        f"event {eid!r} has inconsistent {c!r} values across rows: "
                        + ", ".join(sorted(map(repr, distinct))))
            rec = {"event_id": eid}
            for c in cols[1:]:
                nn = grp[c].dropna()
                rec[c] = nn.iloc[0] if len(nn) else np.nan
            sched.append(rec)
        if not sched:
            return pd.DataFrame(columns=["event_id", "start", "end"])
        sched = pd.DataFrame(sched)
        sched["start"] = _local_wall_clock(sched[ev.start_col], tp.time_zone, f"{ev.start_col!r}").values
        if sched[ev.end_col].isna().any():
            raise SpecificationError("scheduled event(s) with a missing end time")
        sched["end"] = _local_wall_clock(sched[ev.end_col], tp.time_zone, f"{ev.end_col!r}").values
        if (sched["end"] < sched["start"]).any():
            bad = sched.loc[sched["end"] < sched["start"], "event_id"].tolist()
            raise SpecificationError(f"event end precedes start for: {bad!r}")
        sched["_key"] = [_level_sort_key(e) for e in sched["event_id"]]
        sched = sched.sort_values(["start", "_key"], kind="mergesort").reset_index(drop=True)
        return sched.drop(columns="_key")

    def _add_event_terms(self, work, wall, add, term_cols) -> dict:
        ev, tp = self.spec.event, self.spec.temporal
        n = len(work)
        sched = self._event_schedule(work)
        E = len(sched)
        unit = ev.window_unit or tp.time_unit
        windows = ev.windows
        if E:
            # normalise both to nanoseconds: pandas may store different
            # resolutions (us vs ns), and asi8 returns the native unit
            starts = pd.DatetimeIndex(sched["start"]).as_unit("ns").asi8
            rows_ns = pd.DatetimeIndex(wall).as_unit("ns").asi8
            T = (rows_ns[:, None] - starts[None, :]) / 1e9 / _TIME_UNIT_SECONDS[unit]
            widx = np.full((n, E), -1, dtype=int)
            for k, w in enumerate(windows):
                lo = -np.inf if w.start is None else w.start
                hi = np.inf if w.end is None else w.end
                widx[(T >= lo) & (T < hi)] = k
            inside = widx >= 0
        else:
            T = np.zeros((n, 0)); widx = np.zeros((n, 0), int); inside = widx >= 0
        n_in = inside.sum(axis=1)
        policy = ev.overlap_policy
        W = inside.astype(float)
        overlapping = int((n_in > 1).sum())
        if overlapping:
            if policy == "error":
                raise SpecificationError(
                    f"{overlapping} row(s) fall in the windows of more than one event; "
                    "choose an EventSpec.overlap_policy (sum, nearest, first, last, "
                    "priority, highest_priority) or narrow the windows")
            if policy not in ("sum", "allow"):
                order = np.arange(E)                    # sched sorted by start, id
                if policy == "nearest":
                    score = np.where(inside, np.abs(T), np.inf)
                    key = score * (E + 1) + order[None, :]  # tie: earlier start/id
                elif policy == "first":
                    key = np.where(inside, order[None, :].astype(float), np.inf)
                elif policy == "last":
                    key = np.where(inside, -order[None, :].astype(float), np.inf)
                else:
                    pr = pd.to_numeric(sched[ev.priority_col], errors="coerce").to_numpy(float)
                    if np.isnan(pr).any():
                        raise SpecificationError("priority_col missing for scheduled event(s)")
                    sign = 1.0 if policy == "priority" else -1.0
                    key = np.where(inside, sign * pr[None, :] * (E + 1) + order[None, :], np.inf)
                best = np.argmin(key, axis=1)
                W = np.zeros((n, E))
                rows = np.where(n_in > 0)[0]
                W[rows, best[rows]] = 1.0
        for k, w in enumerate(windows):
            ind = (W * (widx == k)).sum(axis=1) if E else np.zeros(n)
            c = add(f"event:window[{w.name}]", ind, "event:window", source="event",
                    kind="event_window", window=w.name, start=w.start, end=w.end,
                    window_unit=unit)
            term_cols.setdefault(w.name, []).append(c)
            term_cols.setdefault("event", []).append(c)
        if ev.relative_time != "none":
            powers = (1,) if ev.relative_time == "linear" else (1, 2)
            for k, w in enumerate(windows):
                for pw in powers:
                    vals = (W * (widx == k) * (T ** pw)).sum(axis=1) if E else np.zeros(n)
                    suffix = "" if pw == 1 else f"^{pw}"
                    c = add(f"event:relative_time{suffix}[{w.name}]", vals,
                            "event:relative_time", source="event", kind="event_relative_time",
                            window=w.name, power=pw, window_unit=unit)
                    term_cols.setdefault("relative_time", []).append(c)
        missing_meta = {}
        for cov in ev.covariates:
            v = pd.to_numeric(sched[cov], errors="coerce").to_numpy(float) if E else np.zeros(0)
            bad = ~np.isfinite(v)
            if bad.any():
                ids = sched.loc[bad, "event_id"].tolist()
                if self.missing_event_metadata == "error":
                    raise SpecificationError(
                        f"event covariate {cov!r} is missing for event(s) {ids!r}; "
                        "supply it or use missing_event_metadata='zero'")
                missing_meta[cov] = ids
                v = np.where(bad, 0.0, v)
            vals = (W * inside * v[None, :]).sum(axis=1) if E else np.zeros(n)
            c = add(f"event:{cov}", vals, "event:covariate", source=cov, kind="event_covariate")
            term_cols.setdefault(cov, []).append(c)
        return {"n_events": int(E), "overlap_policy": policy,
                "rows_in_multiple_windows": overlapping,
                "rows_in_any_window": int((n_in > 0).sum()),
                "missing_event_metadata": missing_meta}

    # -- serialization ------------------------------------------------------
    STATE_FORMAT = "metacountregressor.spatial_temporal.fitted_compiler"
    STATE_VERSION = 1

    def _options(self) -> dict:
        return {
            "rank_policy": self.rank_policy,
            "unseen_policy": self.unseen_policy,
            "unseen_unit_policy": self.unseen_unit_policy,
            "rank_tol": self.rank_tol,
            "missing_event_metadata": self.missing_event_metadata,
            "impute": self.impute,
            "scale_numeric": self.scale_numeric,
        }

    def _fitted_payload(self) -> dict:
        return {
            "vocabulary": {k: [_typed_level(x) for x in v] for k, v in self.vocabulary_.items()},
            "impute_values": dict(self.impute_values_),
            "scaling": {k: list(v) for k, v in self.scaling_.items()},
            "columns": list(self.columns_),
            "dropped_columns": list(self.dropped_columns_),
            "fitted_through": getattr(self, "fitted_through_", None),
        }

    @property
    def effective_spec_fingerprint(self) -> str:
        """Fingerprint of the complete fitted feature mapping (spec, options and
        fitted state), computed with the package's search-cache contract
        (:func:`metacountregressor.search_fingerprint.spec_fingerprint`), so it
        can key the same caches as decoded model specifications."""
        self._require_fitted()
        from ..search_fingerprint import spec_fingerprint
        return spec_fingerprint({"spatial_temporal_spec": self.spec.to_dict(),
                                 "compiler_options": self._options(),
                                 "fitted": self._fitted_payload()})

    def _require_fitted(self) -> None:
        if self.vocabulary_ is None or self.columns_ is None:
            raise SpecificationError("compiler is not fitted; call fit() or compile()")

    def to_dict(self) -> dict:
        """Versioned, JSON-compatible fitted state.

        Contains only data -- the serialised specification, options, fitted
        vocabulary/imputation/scaling values, the frozen column list and the
        feature schema with its fingerprint -- never executable callables.
        """
        self._require_fitted()
        try:
            from .._version import __version__ as pkg_version
        except Exception:  # pragma: no cover
            pkg_version = None
        state = {
            "format": self.STATE_FORMAT,
            "format_version": self.STATE_VERSION,
            "package_version": pkg_version,
            "spec": _jsonable(self.spec.to_dict()),
            "spec_fingerprint": self.spec.fingerprint(),
            "options": self._options(),
            "fitted": self._fitted_payload(),
            "schema": self.schema_,
            "schema_fingerprint": self.schema_fingerprint_,
            "effective_spec_fingerprint": self.effective_spec_fingerprint,
        }
        json.dumps(state, allow_nan=False)        # fail loudly if not pure JSON
        return state

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, **kwargs)

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "SpatialTemporalCompiler":
        """Rebuild a fitted compiler; verifies format, version and integrity."""
        if not isinstance(state, Mapping):
            raise SchemaMismatchError("fitted state must be a mapping")
        if state.get("format") != cls.STATE_FORMAT:
            raise SchemaMismatchError(
                f"not a fitted spatial-temporal compiler state (format={state.get('format')!r})")
        if state.get("format_version") != cls.STATE_VERSION:
            raise SchemaMismatchError(
                f"unsupported state format_version {state.get('format_version')!r}; "
                f"this release reads version {cls.STATE_VERSION}")
        spec = SpatialTemporalSpec.from_dict(state["spec"])
        if spec.fingerprint() != state.get("spec_fingerprint"):
            raise SchemaMismatchError(
                "specification does not match its stored fingerprint (edited or "
                "produced by an incompatible specification version)")
        schema = state.get("schema")
        if _canonical_hash(schema) != state.get("schema_fingerprint"):
            raise SchemaMismatchError("feature schema does not match its stored fingerprint")
        comp = cls(spec, **dict(state["options"]))
        fitted = state["fitted"]
        comp.vocabulary_ = {k: tuple(_untyped_level(x) for x in v)
                            for k, v in fitted["vocabulary"].items()}
        comp.impute_values_ = {k: float(v) for k, v in fitted["impute_values"].items()}
        comp.scaling_ = {k: (float(v[0]), float(v[1])) for k, v in fitted["scaling"].items()}
        comp.columns_ = tuple(fitted["columns"])
        comp.dropped_columns_ = tuple(fitted["dropped_columns"])
        comp.fitted_through_ = fitted.get("fitted_through")
        comp.schema_ = dict(schema)
        comp.schema_fingerprint_ = state["schema_fingerprint"]
        comp.fit_diagnostics_ = MappingProxyType({})
        if list(comp.columns_) != list(schema["columns"]):
            raise SchemaMismatchError("fitted columns disagree with the stored schema")
        expected = state.get("effective_spec_fingerprint")
        if expected is not None and comp.effective_spec_fingerprint != expected:
            raise SchemaMismatchError("effective-spec fingerprint mismatch after reload")
        return comp

    @classmethod
    def from_json(cls, text: str) -> "SpatialTemporalCompiler":
        return cls.from_dict(json.loads(text))

    def compile(self, frame: pd.DataFrame) -> CompiledDesign:
        """``fit(frame).transform(frame)``, reporting the fit-time diagnostics."""
        self.fit(frame)
        return self.transform(frame, _diagnostics=self.fit_diagnostics_)

    # -- diagnostics ----------------------------------------------------------
    def _rank_diagnostics(self, X: np.ndarray, cols: Sequence[str]) -> dict:
        p = X.shape[1]
        out = {"n_rows": int(X.shape[0]), "n_columns": int(p), "rank": int(p),
               "condition_number": 1.0, "aliased_columns": (), "dropped_columns": ()}
        if p == 0:
            return out
        if X.shape[0] == 0:
            out.update(rank=0, aliased_columns=tuple(cols))
            return out
        # scale columns to unit norm so the test is not driven by units
        norms = np.linalg.norm(X, axis=0)
        zero = norms == 0
        Xs = X / np.where(zero, 1.0, norms)
        s = np.linalg.svd(Xs, compute_uv=False)
        tol = self.rank_tol * max(X.shape) * (s[0] if s.size else 0.0)
        rank = int(np.sum(s > tol))
        out["rank"] = rank
        out["condition_number"] = float(s[0] / s[-1]) if s.size and s[-1] > 0 else float("inf")
        if rank < p:
            # greedy, deterministic: a column is aliased if it adds no rank
            # to the columns kept before it (in compiled order)
            kept, aliased = [], []
            for j in range(p):
                if zero[j]:
                    aliased.append(cols[j])
                    continue
                trial = Xs[:, kept + [j]]
                sv = np.linalg.svd(trial, compute_uv=False)
                r = int(np.sum(sv > self.rank_tol * max(trial.shape) * sv[0]))
                if r == len(kept) + 1:
                    kept.append(j)
                else:
                    aliased.append(cols[j])
            out["aliased_columns"] = tuple(aliased)
        return out


def compile_design(spec: SpatialTemporalSpec, frame: pd.DataFrame, **kwargs) -> CompiledDesign:
    """One-shot: ``SpatialTemporalCompiler(spec, **kwargs).compile(frame)``."""
    return SpatialTemporalCompiler(spec, **kwargs).compile(frame)
