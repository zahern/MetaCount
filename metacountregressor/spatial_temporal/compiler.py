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
This module compiles spatial fixed effects and general temporal terms
(trend, cyclic categoricals, harmonics). Event-relative terms and
spatial-temporal interactions are compiled by the event/interaction layer
(issue #63); a specification that requires them is rejected with
:class:`UnsupportedCapabilityError` instead of being silently truncated.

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

from .specification import (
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
    "CompiledDesign",
    "CompiledOffset",
    "RankDeficiencyError",
    "SpatialTemporalCompiler",
    "UnseenCategoryError",
    "compile_design",
]

COMPILER_SCHEMA_VERSION = "spatial_temporal_design_v1"

#: Capabilities this compiler implements (events/interactions: issue #63).
COMPILER_CAPABILITIES = EstimatorCapabilities(
    name="spatial_temporal_compiler_v1",
    supported=frozenset({
        SPATIAL_FIXED_EFFECTS,
        TEMPORAL_TREND,
        TEMPORAL_CYCLIC,
        TEMPORAL_HARMONICS,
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
_UNSEEN_POLICIES = ("error", "reference")


class RankDeficiencyError(SpecificationError):
    """The compiled design is not of full column rank."""


class UnseenCategoryError(SpecificationError):
    """A categorical level at transform time was not seen when fitting."""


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
    """

    def __init__(self, spec: SpatialTemporalSpec, *, rank_policy: str = "error",
                 unseen_policy: str = "error", rank_tol: float = 1e-10):
        if not isinstance(spec, SpatialTemporalSpec):
            raise SpecificationError(
                f"spec must be a SpatialTemporalSpec; got {type(spec).__name__}")
        if rank_policy not in _RANK_POLICIES:
            raise SpecificationError(f"rank_policy must be one of {_RANK_POLICIES}")
        if unseen_policy not in _UNSEEN_POLICIES:
            raise SpecificationError(f"unseen_policy must be one of {_UNSEEN_POLICIES}")
        # Events / interactions are compiled by the #63 layer: refuse rather
        # than silently produce a truncated design. AR1/CAR declarations are
        # not deterministic features: they pass through as metadata (the
        # estimator adapter, not the compiler, must support them).
        missing = sorted(set(spec.required_capabilities())
                         - set(COMPILER_CAPABILITIES.supported)
                         - {DEPENDENCE_AR1, DEPENDENCE_CAR})
        if missing:
            raise UnsupportedCapabilityError(
                "the spatial-temporal compiler does not compile: "
                + ", ".join(missing)
                + " (event-relative terms and interactions are compiled by the "
                "event/interaction layer, issue #63)")
        self.spec = spec
        self.rank_policy = rank_policy
        self.unseen_policy = unseen_policy
        self.rank_tol = float(rank_tol)
        self._validate_reference_constraints()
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

    # -- frame preparation -------------------------------------------------
    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise SpecificationError("frame must be a pandas DataFrame")
        self.spec.validate(frame)            # required columns present
        sp, tp = self.spec.spatial, self.spec.temporal
        unit, tcol = sp.unit_col, tp.time_col
        work = frame.copy()
        work["__row_index__"] = list(frame.index)
        work["__wall__"] = _local_wall_clock(work[tcol], tp.time_zone, f"{tcol!r}").values
        if work[unit].isna().any():
            raise SpecificationError(f"{unit!r} has missing unit identifiers")
        dup = work.duplicated(subset=[unit, "__wall__"], keep=False)
        if dup.any():
            raise SpecificationError(
                f"duplicate ({unit!r}, {tcol!r}) keys in {int(dup.sum())} row(s); "
                "rows must be unique per unit and time")
        order = sorted(range(len(work)),
                       key=lambda i: (_level_sort_key(work[unit].iloc[i]),
                                      work["__wall__"].iloc[i].value))
        return work.iloc[order].reset_index(drop=True)

    # -- fit / transform ----------------------------------------------------
    def fit(self, frame: pd.DataFrame) -> "SpatialTemporalCompiler":
        """Learn spatial categorical vocabularies (sorted, type-stable)."""
        work = self._prepare(frame)
        vocab = {}
        for term in self.spec.spatial.categorical_terms:
            col = work[term]
            if col.isna().any():
                raise SpecificationError(f"categorical term {term!r} has missing values")
            levels = sorted(set(col.tolist()), key=_level_sort_key)
            ref = self.spec.spatial.reference_levels.get(term)
            if ref is not None and ref not in levels:
                raise SpecificationError(
                    f"reference level {ref!r} for {term!r} does not occur in the data")
            vocab[term] = tuple(levels)
        self.vocabulary_ = vocab
        return self

    def transform(self, frame: pd.DataFrame) -> CompiledDesign:
        """Compile ``frame`` with the fitted vocabulary (no refitting)."""
        if self.vocabulary_ is None:
            raise SpecificationError("compiler is not fitted; call fit() or compile()")
        work = self._prepare(frame)
        blocks, cols, info = [], [], {}
        groups: dict[str, list] = {}

        def add(name, values, group, **meta):
            if name in info:
                raise SpecificationError(f"duplicate feature name {name!r}")
            blocks.append(np.asarray(values, dtype=float).reshape(-1, 1))
            cols.append(name)
            info[name] = {"group": group, **meta}
            groups.setdefault(group, []).append(name)

        n = len(work)
        sp, tp = self.spec.spatial, self.spec.temporal
        refs = dict(sp.reference_levels)
        refs.update(tp.reference_levels)
        first_cat = (list(sp.categorical_terms) + list(tp.cyclic) or [None])[0]

        if sp.include_intercept:
            add("intercept", np.ones(n), "intercept", source=None, kind="intercept")

        # spatial fixed effects, in spec order
        for term in sp.fixed_effects:
            if term in sp.categorical_terms:
                levels = self.vocabulary_[term]
                ref = refs.get(term)
                vals = work[term].tolist()
                unseen = sorted({v for v in vals if v not in set(levels)}, key=_level_sort_key)
                if unseen:
                    if self.unseen_policy == "error" or ref is None:
                        raise UnseenCategoryError(
                            f"{term!r} has level(s) not seen when fitting: "
                            + ", ".join(repr(u) for u in unseen))
                keep = [lv for lv in levels if not (ref is not None and lv == ref)]
                if ref is None and term != first_cat:      # defensive; validated
                    raise SpecificationError(f"{term!r} needs a reference level")
                arr = np.asarray(vals, dtype=object)
                for lv in keep:
                    add(f"spatial:{term}[{_level_token(lv)}]", (arr == lv).astype(float),
                        f"spatial:{term}", source=term, kind="categorical",
                        level=_json_default(lv) if not isinstance(lv, str) else lv,
                        reference=_json_default(ref) if ref is not None and not isinstance(ref, str) else ref)
            else:
                x = pd.to_numeric(work[term], errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(x).all():
                    raise SpecificationError(
                        f"fixed effect {term!r} has {int((~np.isfinite(x)).sum())} "
                        "missing or non-numeric value(s)")
                add(f"spatial:{term}", x, "spatial:numeric", source=term, kind="numeric")

        # temporal terms on the local wall clock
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

        X = np.hstack(blocks) if blocks else np.zeros((n, 0))
        diagnostics = self._rank_diagnostics(X, cols)
        if diagnostics["aliased_columns"]:
            msg = ("design is rank deficient (rank %d < %d columns); aliased: %s"
                   % (diagnostics["rank"], len(cols),
                      ", ".join(diagnostics["aliased_columns"])))
            if self.rank_policy == "error":
                raise RankDeficiencyError(msg)
            if self.rank_policy == "warn":
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            else:
                keep_idx = [i for i, c in enumerate(cols)
                            if c not in set(diagnostics["aliased_columns"])]
                X = X[:, keep_idx]
                dropped = [c for c in cols if c in set(diagnostics["aliased_columns"])]
                cols = [cols[i] for i in keep_idx]
                for c in dropped:
                    info.pop(c)
                groups = {g: [c for c in v if c not in set(dropped)] for g, v in groups.items()}
                groups = {g: v for g, v in groups.items() if v}
                diagnostics = dict(diagnostics, dropped_columns=tuple(dropped),
                                   rank_after_drop=self._rank_diagnostics(X, cols)["rank"])
        X = np.ascontiguousarray(X, dtype=float)
        X.setflags(write=False)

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

        dependence = dict(self.spec.stochastic_dependence_metadata)
        dependence["adjacency_ref"] = sp.adjacency_ref
        dependence["coordinates"] = tuple(sp.coordinates)
        dependence["compiled_as_columns"] = False

        schema = {
            "version": COMPILER_SCHEMA_VERSION,
            "spec_fingerprint": self.spec.fingerprint(),
            "columns": list(cols),
            "column_info": {c: info[c] for c in cols},
            "groups": {g: list(v) for g, v in groups.items()},
            "vocabulary": {k: [_json_default(x) if not isinstance(x, str) else x for x in v]
                           for k, v in self.vocabulary_.items()},
            "exposure": None if exposure is None else {"kind": exposure.kind, "source": exposure.source_col},
            "offset": None if offset is None else {"kind": offset.kind, "source": offset.source_col},
            "dependence": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dependence.items()},
            "dropped_columns": list(diagnostics.get("dropped_columns", ())),
        }
        keys = work[[sp.unit_col]].copy()
        keys[tp.time_col] = work[tp.time_col].values
        return CompiledDesign(
            X=X, columns=tuple(cols),
            groups=MappingProxyType({g: tuple(v) for g, v in groups.items()}),
            column_info=MappingProxyType({c: MappingProxyType(info[c]) for c in cols}),
            keys=keys, row_index=tuple(work["__row_index__"].tolist()),
            exposure=exposure, offset=offset,
            dependence=MappingProxyType(dependence),
            diagnostics=MappingProxyType(diagnostics),
            spec_fingerprint=self.spec.fingerprint(),
            schema=MappingProxyType(schema),
            schema_fingerprint=_canonical_hash(schema),
        )

    def compile(self, frame: pd.DataFrame) -> CompiledDesign:
        """``fit(frame).transform(frame)``."""
        return self.fit(frame).transform(frame)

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
