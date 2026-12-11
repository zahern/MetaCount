"""Searchable, non-spline temporal functional forms for count and proportion models.

The package search chooses a *role* and a *distribution* for each column.  It
does not know what shape an effect has: the shape is whatever the column is.
This module therefore materialises temporal candidate columns and hands them to
the existing search.  It does not fork an estimator and it does not change the
likelihood, ``ModelSpec`` or solver decision vector.

Supported forms
---------------
* **Event phase** - pre / during / post indicators, with an explicit reference
  phase.  Event-start and event-end relative times are available.  A post
  indicator is only switched on when the finish time is known at the forecast
  issue time.
* **Time of day** - configurable categories, including 15-minute bins
  (``bins=96``), with an explicit reference category.
* **Daily harmonics** - sine/cosine pairs for a documented period.  The
  default period is 1440 minutes.
* **Linear relative event time** - a benchmark trend, in hours after the start.
* **Segment interactions** - optional segment-by-time or road-class-by-time
  products.  Strong heredity is recorded, and :meth:`TemporalDesign.with_heredity`
  restores parent terms after a search drops a child.
* **Causal lags** - lagged outcomes or exposure and rolling summaries.  Only
  past buckets are used, and a bucket after the forecast issue time is left
  missing.  Without an issue time, the build is marked retrospective.
* **Directed upstream lags** - neighbour values from an explicit directed map.
  The default uses the previous bucket, and values after the forecast issue
  time are left missing.  Without an issue time, the build is marked
  retrospective.

No spline basis is created by this module.  Interaction blocks are bounded by
``max_interaction_levels`` and the rank check; the existing BIC-guided search
makes the final inclusion decision.

Typical use
-----------
    from metacountregressor import TemporalFormsConfig, build_temporal_forms
    cfg = TemporalFormsConfig(
        time_col="minutes",
        event_start_col="event_start",
        event_end_col="event_end",
        issue_time_col="issue_time",
        time_of_day_bins=96,
        harmonics=2,
        segment_col="segment",
        segment_interactions=True,
    )
    design = build_temporal_forms(df, cfg)
    variables = design.columns                  # offer to the existing search
    selected = design.with_heredity(search_result.variables)
    X = design.matrix(selected)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import erfc, sqrt
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "DEFAULT_HARMONIC_PERIOD_MINUTES",
    "PHASE_LEVELS",
    "TEMPORAL_STAGES",
    "ExposureReport",
    "IdentifiabilityReport",
    "TemporalDesign",
    "TemporalFormsConfig",
    "build_temporal_forms",
    "check_identifiability",
    "enforce_strong_heredity",
    "event_time_features",
    "harmonic_features",
    "lagged_features",
    "phase_contrasts",
    "predicted_profile",
    "spatial_lag_features",
    "time_of_day_features",
    "validate_exposure_counts",
]

PHASE_LEVELS = ("pre", "during", "post")
DEFAULT_HARMONIC_PERIOD_MINUTES = 1440.0

TEMPORAL_STAGES = {
    "ST0_static": "Static segment baseline; no temporal candidate.",
    "ST1_phase": "Pre/during/post indicators and linear relative event time.",
    "ST1_time_of_day": "Time-of-day categories with an explicit reference.",
    "ST2_harmonics": "Sine/cosine harmonics with a documented period.",
    "ST3_lags": "Causal lags and rolling summaries of outcomes or exposure.",
    "ST4_spatial_lags": "Directed upstream neighbour lags.",
    "ST5_interactions": "Segment/road-class time interactions with strong heredity.",
}

_TIME_FACTORS = {
    "minutes": 1.0,
    "minute": 1.0,
    "min": 1.0,
    "hours": 60.0,
    "hour": 60.0,
    "h": 60.0,
    "seconds": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "s": 1.0 / 60.0,
}


def _clean_token(value: Any) -> str:
    token = "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")
    return token or "level"


def _as_minutes(values: Any, unit: str) -> np.ndarray:
    key = str(unit).strip().lower()
    try:
        factor = _TIME_FACTORS[key]
    except KeyError as exc:
        raise ValueError(
            "time_unit must be minutes, hours or seconds; got "
            f"{unit!r}"
        ) from exc
    numeric = pd.to_numeric(pd.Series(values), errors="raise")
    return numeric.to_numpy(dtype=float) * factor


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    missing = [str(c) for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{context} is missing column(s): {', '.join(missing)}")


def _unique_name(base: str, used: set[str]) -> str:
    name = base
    suffix = 2
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


@dataclass(frozen=True)
class TemporalFormsConfig:
    """Configuration for :func:`build_temporal_forms`.

    All time columns are converted with ``time_unit``.  ``time_col`` is the
    clock or relative time axis.  Set ``time_of_day_col`` when the time axis is
    not a clock axis (for example, when ``time_col`` is relative event time).
    Event phase is built only when ``event_start_col`` is set; relative-event
    time requires it.  For causal lags, set ``lag_time_col`` and
    ``lag_issue_time_col`` when ``issue_time_col`` is set.  For spatial
    features, set ``spatial_time_col`` and ``spatial_issue_time_col``.  Each
    pair must use the same time axis.  The build fails if either member of a
    required pair is missing, so an unverified source axis cannot pass.  A
    source issue time at or after the source bucket keeps the value; a later
    source is missing.  Without ``issue_time_col``, a causal build is marked
    retrospective.
    """

    time_col: str = "time_min"
    time_unit: str = "minutes"

    event_start_col: Optional[str] = None
    event_end_col: Optional[str] = None
    issue_time_col: Optional[str] = None
    phase_levels: tuple[str, ...] = PHASE_LEVELS
    phase_reference: str = "pre"
    include_phase: bool = True
    include_linear_event_time: bool = False

    time_of_day_col: Optional[str] = None
    time_of_day_bins: int = 0
    time_of_day_reference: int = 0

    harmonics: int = 0
    harmonic_period_minutes: float = DEFAULT_HARMONIC_PERIOD_MINUTES

    segment_col: Optional[str] = None
    segment_reference: Optional[Any] = None
    segment_interactions: bool = False
    road_class_col: Optional[str] = None
    road_class_reference: Optional[Any] = None
    road_class_interactions: bool = False
    interaction_time_columns: Optional[tuple[str, ...]] = None
    max_interaction_levels: int = 12

    lag_columns: tuple[str, ...] = ()
    lag_unit_col: Optional[str] = None
    lag_time_col: Optional[str] = None
    lag_issue_time_col: Optional[str] = None
    lags: tuple[int, ...] = (1, 2, 3, 4)
    rolling_windows: tuple[int, ...] = ()

    spatial_columns: tuple[str, ...] = ()
    spatial_unit_col: Optional[str] = None
    spatial_time_col: Optional[str] = None
    spatial_issue_time_col: Optional[str] = None
    spatial_upstream: Mapping[Any, Sequence[Any]] = field(default_factory=dict)
    spatial_lags: tuple[int, ...] = (1,)
    include_same_bucket_spatial: bool = False

    standardise_continuous: bool = False
    drop_constant: bool = True
    check_rank: bool = True


@dataclass
class TemporalDesign:
    """Temporal candidate columns plus their search metadata.

    ``columns`` is ready for the existing candidate-variable list.  ``groups``
    maps a stage in :data:`TEMPORAL_STAGES` to its columns.  ``parents`` maps an
    interaction column to the main-effect columns that strong heredity requires.
    """

    frame: pd.DataFrame
    columns: list[str]
    groups: dict[str, list[str]]
    stage_of: dict[str, str]
    kind_of: dict[str, str]
    parents: dict[str, tuple[str, ...]]
    references: dict[str, Any]
    dropped: dict[str, str]
    rank: Optional[int]
    metadata: dict[str, Any]
    config: TemporalFormsConfig

    def matrix(
        self,
        terms: Optional[Sequence[str]] = None,
        *,
        add_intercept: bool = True,
        frame: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Return a numeric design matrix for ``terms``.

        ``terms`` defaults to every temporal candidate column.  Missing terms
        raise a ``ValueError`` rather than silently dropping a parent.  Pass
        ``frame`` to build the same columns on a forecast grid.
        """
        if terms is None:
            terms = list(self.columns)
        elif isinstance(terms, str):
            terms = [terms]
        selected = list(terms)
        data = self.frame if frame is None else frame
        missing = [term for term in selected if term not in data.columns]
        if missing:
            raise ValueError(f"Unknown temporal terms: {', '.join(missing)}")
        pieces = []
        if add_intercept:
            pieces.append(np.ones((len(data), 1), dtype=float))
        for term in selected:
            values = pd.to_numeric(data[term], errors="raise")
            pieces.append(values.to_numpy(dtype=float).reshape(-1, 1))
        if not pieces:
            return np.empty((len(data), 0), dtype=float)
        return np.column_stack(pieces)

    def complete_cases(
        self,
        terms: Optional[Sequence[str]] = None,
        *,
        frame: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """Return a boolean mask of rows with finite values for ``terms``.

        Causal lags are missing in the first buckets of each unit.  They are
        left missing, never filled with zero, so this mask tells a fitting step
        which rows are usable.
        """
        if terms is None:
            terms = list(self.columns)
        elif isinstance(terms, str):
            terms = [terms]
        data = self.frame if frame is None else frame
        missing = [term for term in terms if term not in data.columns]
        if missing:
            raise ValueError(f"Unknown temporal terms: {', '.join(missing)}")
        mask = np.ones(len(data), dtype=bool)
        for term in terms:
            values = pd.to_numeric(data[term], errors="raise").to_numpy(dtype=float)
            mask &= np.isfinite(values)
        return mask

    def with_heredity(self, selected: Iterable[str]) -> list[str]:
        """Add required parent terms to a selected set.

        The parent main effect is added before its interaction.  Terms that are
        not temporal candidates are kept unchanged, so the method is safe to
        call on a full model selection.
        """
        return enforce_strong_heredity(selected, self.parents)

    def repair(self, selected: Iterable[str]) -> list[str]:
        """Restore strong heredity and keep non-temporal terms.

        Non-temporal terms (for example AADT) pass through unchanged, so a
        repaired full model selection does not lose its ordinary covariates.
        """
        selected = list(selected)
        known = set(self.columns)
        temporal = [term for term in selected if term in known]
        other = [term for term in selected if term not in known]
        repaired = set(enforce_strong_heredity(temporal, self.parents))
        order = {term: index for index, term in enumerate(self.columns)}
        ordered_temporal = sorted(
            repaired, key=lambda term: order.get(term, len(order))
        )
        return ordered_temporal + list(dict.fromkeys(other))

    def summary(self) -> pd.DataFrame:
        """Return one row per candidate column with its stage and parent."""
        rows = []
        for column in self.columns:
            rows.append({
                "column": column,
                "stage": self.stage_of.get(column, ""),
                "kind": self.kind_of.get(column, ""),
                "parent": ", ".join(self.parents.get(column, ())),
            })
        return pd.DataFrame(rows, columns=["column", "stage", "kind", "parent"])


@dataclass(frozen=True)
class ExposureReport:
    """Counts and rates from :func:`validate_exposure_counts`."""

    n_rows: int
    eligible_total: float
    speeding_total: float
    episode_total: Optional[float]
    speeding_rate: float
    missing: dict[str, int]
    observed_zeros: dict[str, int]
    n_paired_rows: int = -1
    n_unique_traversals: Optional[int] = None
    n_unique_vehicles: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "eligible_total": self.eligible_total,
            "speeding_total": self.speeding_total,
            "episode_total": self.episode_total,
            "speeding_rate": self.speeding_rate,
            "missing": dict(self.missing),
            "observed_zeros": dict(self.observed_zeros),
            "n_paired_rows": self.n_paired_rows,
            "n_unique_traversals": self.n_unique_traversals,
            "n_unique_vehicles": self.n_unique_vehicles,
        }


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Rank result for a candidate design matrix."""

    n_rows: int
    n_columns: int
    rank: int
    constant: tuple[str, ...]
    dependent: tuple[str, ...]
    ok: bool
    n_complete: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "rank": self.rank,
            "constant": list(self.constant),
            "dependent": list(self.dependent),
            "ok": self.ok,
            "n_complete": self.n_complete,
        }


def event_time_features(
    frame: pd.DataFrame,
    *,
    time_col: str,
    start_col: str,
    end_col: Optional[str] = None,
    issue_time_col: Optional[str] = None,
    unit: str = "minutes",
    phase_levels: Sequence[str] = PHASE_LEVELS,
    phase_reference: str = "pre",
    include_dummies: bool = True,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add event-relative times and identifiable phase indicators.

    A row is ``pre`` before the start, ``during`` from the start until a known
    finish, and ``post`` only when the finish is known and reached.  When
    ``issue_time_col`` is given, a finish later than the issue time is treated
    as unknown: the row cannot claim ``post`` and its event-end relative time is
    missing.  This is the only safe behaviour for a forecast issued before the
    event finishes.
    """
    levels = tuple(str(level) for level in phase_levels)
    if len(levels) != 3:
        raise ValueError(
            "phase_levels must contain exactly three labels for pre, during and post"
        )
    pre_label, during_label, post_label = levels
    reference = str(phase_reference)
    if reference not in levels:
        raise ValueError(
            f"phase_reference {phase_reference!r} is not in phase_levels {levels}"
        )
    _require_columns(frame, [time_col, start_col], "event_time_features")
    if end_col is not None:
        _require_columns(frame, [end_col], "event_time_features")
    if issue_time_col is not None:
        _require_columns(frame, [issue_time_col], "event_time_features")

    out = frame.copy()
    for name in ("event_rel_start", "event_rel_end"):
        if name in out.columns:
            raise ValueError(f"Column {name!r} already exists; rename it first")

    time = _as_minutes(out[time_col], unit)
    start = _as_minutes(out[start_col], unit)
    if not np.isfinite(time).all():
        count = int(np.sum(~np.isfinite(time)))
        raise ValueError(f"time column has {count} missing or non-finite value(s)")
    if not np.isfinite(start).all():
        count = int(np.sum(~np.isfinite(start)))
        raise ValueError(f"event start has {count} missing or non-finite value(s)")

    rel_start = time - start
    phase = np.where(rel_start < 0.0, pre_label, during_label)
    phase = np.asarray(phase, dtype=object)
    out["event_rel_start"] = rel_start

    finish_available = np.zeros(len(out), dtype=bool)
    if end_col is not None:
        end = _as_minutes(out[end_col], unit)
        finish_available = np.isfinite(end)
        if issue_time_col is not None:
            issue = _as_minutes(out[issue_time_col], unit)
            finish_available &= np.isfinite(issue) & np.isfinite(end) & (end <= issue)
        post = finish_available & (time >= end)
        phase[post] = post_label
        out["event_rel_end"] = np.where(finish_available, time - end, np.nan)
        out["event_finish_known"] = finish_available.astype(float)
    out["event_phase"] = phase

    columns: list[str] = []
    if include_dummies:
        used = set(out.columns)
        for level in levels:
            if level == reference:
                continue
            token = _clean_token(level)
            column = _unique_name(f"phase_{token}", used)
            out[column] = (phase == level).astype(float)
            columns.append(column)

    counts = {level: int(np.sum(phase == level)) for level in levels}
    metadata = {
        "phase_levels": levels,
        "phase_reference": reference,
        "phase_counts": counts,
        "finish_available": int(np.sum(finish_available)),
        "finish_unknown": int(len(out) - np.sum(finish_available)),
        "event_start_col": start_col,
        "event_end_col": end_col,
        "issue_time_col": issue_time_col,
    }
    return out, columns, metadata


def time_of_day_features(
    frame: pd.DataFrame,
    *,
    minute_col: str,
    bins: int = 96,
    reference: int = 0,
    period_minutes: float = DEFAULT_HARMONIC_PERIOD_MINUTES,
    require_reference: bool = True,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add reference-coded time-of-day category indicators.

    ``minute_col`` must already be in minutes.  ``bins=96`` gives 15-minute
    buckets.  The reference bucket is omitted, so the indicators are
    identifiable with an intercept.  Set ``require_reference=False`` for a
    prediction grid that does not contain the reference bucket.
    """
    bins = int(bins)
    if bins < 2:
        raise ValueError("bins must be at least 2")
    reference = int(reference)
    if not 0 <= reference < bins:
        raise ValueError("reference must be a valid bin index")
    period = float(period_minutes)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period_minutes must be positive and finite")
    _require_columns(frame, [minute_col], "time_of_day_features")

    minutes = pd.to_numeric(frame[minute_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(minutes).all():
        count = int(np.sum(~np.isfinite(minutes)))
        raise ValueError(f"time-of-day column has {count} missing or non-finite value(s)")
    wrapped = np.mod(minutes, period)
    width = period / bins
    index = np.minimum((wrapped / width).astype(int), bins - 1)
    counts = np.bincount(index, minlength=bins)
    if counts[reference] == 0 and require_reference:
        raise ValueError(
            f"time_of_day reference bin {reference} does not occur in the data"
        )

    out = frame.copy()
    used = set(out.columns)
    pad = len(str(bins - 1))
    columns: list[str] = []
    labels: dict[int, str] = {}
    for bucket in range(bins):
        start_minute = bucket * width
        labels[bucket] = f"{int(start_minute // 60):02d}:{int(start_minute % 60):02d}"
        if bucket == reference:
            continue
        column = _unique_name(f"tod_{bucket:0{pad}d}", used)
        out[column] = (index == bucket).astype(float)
        columns.append(column)
    metadata = {
        "bins": bins,
        "reference": reference,
        "reference_label": labels[reference],
        "labels": labels,
        "period_minutes": period,
        "bin_counts": counts.tolist(),
        "reference_present": bool(counts[reference]),
    }
    return out, columns, metadata


def harmonic_features(
    frame: pd.DataFrame,
    *,
    minute_col: str,
    harmonics: int = 2,
    period_minutes: float = DEFAULT_HARMONIC_PERIOD_MINUTES,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add sine/cosine harmonics with a documented period.

    The first pair has one cycle per ``period_minutes``.  Coefficients are on
    the link scale, so the amplitude of a pair is ``sqrt(beta_sin**2 +
    beta_cos**2)``.
    """
    harmonics = int(harmonics)
    if harmonics < 1:
        raise ValueError("harmonics must be at least 1")
    period = float(period_minutes)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period_minutes must be positive and finite")
    _require_columns(frame, [minute_col], "harmonic_features")

    minutes = pd.to_numeric(frame[minute_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(minutes).all():
        count = int(np.sum(~np.isfinite(minutes)))
        raise ValueError(f"harmonic time column has {count} missing or non-finite value(s)")
    angle = 2.0 * np.pi * np.mod(minutes, period) / period

    out = frame.copy()
    used = set(out.columns)
    columns: list[str] = []
    for order in range(1, harmonics + 1):
        for part, values in (
            ("sin", np.sin(order * angle)),
            ("cos", np.cos(order * angle)),
        ):
            column = _unique_name(f"harmonic_{part}_{order}", used)
            out[column] = values.astype(float)
            columns.append(column)
    metadata = {
        "harmonics": harmonics,
        "period_minutes": period,
        "amplitude_note": "amplitude = sqrt(beta_sin**2 + beta_cos**2)",
    }
    return out, columns, metadata

def interaction_features(
    frame: pd.DataFrame,
    *,
    time_columns: Sequence[str],
    group_col: str,
    reference: Optional[Any] = None,
    max_levels: int = 12,
    name_prefix: Optional[str] = None,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, tuple[str, ...]], dict[str, Any]]:
    """Add group main effects and group-by-time products.

    Strong heredity is recorded for every product: ``parents`` names the time
    column and the group main-effect column.  Levels above ``max_levels`` are
    collapsed into an explicit ``__other`` category, so no row is dropped and
    the design stays bounded.
    """
    time_columns = [str(column) for column in time_columns]
    if not time_columns:
        raise ValueError("time_columns must contain at least one column")
    _require_columns(frame, time_columns + [group_col], "interaction_features")
    max_levels = int(max_levels)
    if max_levels < 2:
        raise ValueError("max_levels must be at least 2")

    series = frame[group_col]
    if series.isna().any():
        count = int(series.isna().sum())
        raise ValueError(f"group column {group_col!r} has {count} missing value(s)")
    levels = sorted(
        pd.unique(series),
        key=lambda value: (type(value).__name__, str(value)),
    )
    if reference is None:
        reference = levels[0]
    if reference not in levels:
        raise ValueError(f"reference {reference!r} is not a level of {group_col!r}")

    collapsed: list[Any] = []
    if len(levels) > max_levels:
        if max_levels < 3:
            raise ValueError("max_levels must be at least 3 when levels are collapsed")
        non_reference = [level for level in levels if level != reference]
        keep = non_reference[: max_levels - 2]
        other_label: Any = "__other"
        while other_label in levels:
            other_label = f"{other_label}_"
        lookup = {
            level: (level if level == reference or level in keep else other_label)
            for level in levels
        }
        collapsed = [level for level in non_reference if level not in keep]
        final_levels = [reference] + keep + [other_label]
        group_values = np.asarray([lookup[value] for value in series], dtype=object)
    else:
        final_levels = levels
        group_values = series.to_numpy()

    out = frame.copy()
    used = set(out.columns)
    prefix = _clean_token(name_prefix if name_prefix is not None else group_col)
    main_columns: list[str] = []
    for level in final_levels:
        if level == reference:
            continue
        token = _clean_token(level)
        column = _unique_name(f"{prefix}_{token}", used)
        out[column] = (group_values == level).astype(float)
        main_columns.append(column)

    interaction_columns: list[str] = []
    parents: dict[str, tuple[str, ...]] = {}
    for main_column in main_columns:
        for time_column in time_columns:
            column = _unique_name(f"{time_column}__x__{main_column}", used)
            out[column] = (
                pd.to_numeric(out[time_column], errors="raise").to_numpy(dtype=float)
                * out[main_column].to_numpy(dtype=float)
            )
            interaction_columns.append(column)
            parents[column] = (time_column, main_column)

    metadata = {
        "group_col": group_col,
        "reference": reference,
        "levels": final_levels,
        "main_columns": main_columns,
        "interaction_columns": interaction_columns,
        "collapsed_levels": collapsed,
        "max_levels": max_levels,
    }
    return out, main_columns, interaction_columns, parents, metadata


def lagged_features(
    frame: pd.DataFrame,
    *,
    unit_col: str,
    time_col: str,
    columns: Sequence[str],
    lags: Sequence[int] = (1, 2, 3, 4),
    rolling_windows: Sequence[int] = (),
    issue_time_col: Optional[str] = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add causal lags and rolling summaries within each unit.

    Only previous buckets are used.  Lag 1 at time *t* is the value at *t-1*;
    a rolling window excludes the current bucket.  The first rows of each unit
    stay missing, so a missing lag is never confused with an observed zero.

    When ``issue_time_col`` is given, a lag is also missing if its source
    bucket is later than that row's forecast issue time.  A rolling window is
    missing unless every bucket in the window is known at the issue time.  The
    issue-time column must use the same axis and units as ``time_col``.
    """
    required = [unit_col, time_col] + list(columns)
    if issue_time_col is not None:
        required.append(issue_time_col)
    _require_columns(frame, required, "lagged_features")
    lag_values = sorted({int(lag) for lag in lags})
    if not lag_values:
        raise ValueError("lags must contain at least one value")
    if any(lag < 1 for lag in lag_values):
        raise ValueError("lags must be positive; a contemporaneous lag is not causal")
    windows = sorted({int(window) for window in rolling_windows})
    if any(window < 1 for window in windows):
        raise ValueError("rolling_windows must be positive")

    work = frame.reset_index(drop=True).copy()
    unit_values = work[unit_col]
    time_values = pd.to_numeric(work[time_col], errors="raise")
    if unit_values.isna().any():
        raise ValueError(f"unit column {unit_col!r} has missing values")
    if not np.isfinite(time_values.to_numpy(dtype=float)).all():
        raise ValueError(f"time column {time_col!r} has non-finite values")
    duplicated = work.duplicated([unit_col, time_col])
    if duplicated.any():
        sample = work.loc[duplicated, [unit_col, time_col]].head(3).to_dict("records")
        raise ValueError(f"duplicate unit-time keys, for example {sample}")
    work[time_col] = time_values

    work["__temporal_position"] = np.arange(len(work))
    sorted_work = work.sort_values([unit_col, time_col], kind="mergesort").copy()
    grouped = sorted_work.groupby(unit_col, sort=False, dropna=False)
    used = set(sorted_work.columns)
    issue_values = None
    if issue_time_col is not None:
        numeric_issue = pd.to_numeric(
            sorted_work[issue_time_col], errors="raise"
        )
        issue_values = numeric_issue.where(np.isfinite(numeric_issue))
    rolling_source_end: dict[int, pd.Series] = {}
    if issue_values is not None:
        for window in windows:
            rolling_source_end[window] = grouped[time_col].transform(
                lambda values, w=window: values.shift(1).rolling(
                    w, min_periods=w
                ).max()
            )
    new_columns: list[str] = []

    for column in columns:
        token = _clean_token(column)
        for lag in lag_values:
            name = _unique_name(f"{token}__lag{lag}", used)
            lagged = grouped[column].shift(lag)
            if issue_values is not None:
                source_time = grouped[time_col].shift(lag)
                lagged = lagged.where(source_time <= issue_values)
            sorted_work[name] = lagged
            new_columns.append(name)
        for window in windows:
            name = _unique_name(f"{token}__roll{window}", used)
            rolled = grouped[column].transform(
                lambda values, w=window: values.shift(1).rolling(
                    w, min_periods=w
                ).mean()
            )
            if issue_values is not None:
                rolled = rolled.where(
                    rolling_source_end[window] <= issue_values
                )
            sorted_work[name] = rolled
            new_columns.append(name)

    sorted_work = sorted_work.sort_values("__temporal_position")
    out = frame.copy()
    for name in new_columns:
        out[name] = sorted_work[name].to_numpy(dtype=float)
    metadata = {
        "unit_col": unit_col,
        "time_col": time_col,
        "base_columns": list(columns),
        "lags": lag_values,
        "rolling_windows": windows,
        "issue_time_col": issue_time_col,
        "issue_time_checked": issue_time_col is not None,
        "issue_time_missing": (
            int(pd.isna(issue_values).sum()) if issue_values is not None else 0
        ),
        "missing_by_column": {
            name: int(pd.isna(out[name]).sum()) for name in new_columns
        },
    }
    return out, new_columns, metadata


def spatial_lag_features(
    frame: pd.DataFrame,
    *,
    unit_col: str,
    time_col: str,
    columns: Sequence[str],
    upstream: Mapping[Any, Sequence[Any]],
    lags: Sequence[int] = (1,),
    include_same_bucket: bool = False,
    issue_time_col: Optional[str] = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Add directed upstream neighbour summaries.

    ``upstream`` maps a target unit to its upstream units.  Only those edges are
    used; the reverse edge is not created.  By default the neighbour value comes
    from the previous bucket, so a forecast cannot read a future outcome.  Set
    ``include_same_bucket=True`` for an observed same-bucket exposure summary.

    When ``issue_time_col`` is given, a neighbour value is missing if its
    source bucket is later than that row's forecast issue time.  This also
    applies to the same-bucket summary: a bucket after the issue time is
    missing.  The issue-time column must use the same axis and units as
    ``time_col``.
    """
    required = [unit_col, time_col] + list(columns)
    if issue_time_col is not None:
        required.append(issue_time_col)
    _require_columns(frame, required, "spatial_lag_features")
    if not isinstance(upstream, Mapping) or not upstream:
        raise ValueError("upstream must be a non-empty mapping of target -> upstream units")
    lag_values = sorted({int(lag) for lag in lags})
    if any(lag < 0 for lag in lag_values):
        raise ValueError("spatial lags must be zero or positive")
    if include_same_bucket and 0 not in lag_values:
        lag_values = sorted(set(lag_values) | {0})

    work = frame.reset_index(drop=True).copy()
    unit_values = work[unit_col].to_numpy(dtype=object)
    time_values = pd.to_numeric(work[time_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(time_values).all():
        raise ValueError(f"time column {time_col!r} has non-finite values")
    if pd.isna(work[unit_col]).any():
        raise ValueError(f"unit column {unit_col!r} has missing values")
    issue_values = None
    if issue_time_col is not None:
        issue_values = pd.to_numeric(
            work[issue_time_col], errors="raise"
        ).to_numpy(dtype=float)
        issue_values = np.where(np.isfinite(issue_values), issue_values, np.nan)
    duplicated = work.duplicated([unit_col, time_col])
    if duplicated.any():
        sample = work.loc[duplicated, [unit_col, time_col]].head(3).to_dict("records")
        raise ValueError(f"duplicate unit-time keys, for example {sample}")
    units = list(pd.unique(work[unit_col]))
    edges: dict[Any, tuple[Any, ...]] = {}
    for target, sources in upstream.items():
        sources = tuple(dict.fromkeys(sources))
        if target in sources:
            raise ValueError(f"unit {target!r} cannot be its own upstream neighbour")
        unknown = [source for source in sources if source not in units]
        if unknown:
            raise ValueError(f"upstream units not in the data: {unknown}")
        edges[target] = sources

    out = frame.copy()
    used = set(out.columns)
    new_columns: list[str] = []
    n_edges = sum(len(sources) for sources in edges.values())
    time_index = pd.Index(sorted(work[time_col].unique()))
    source_time_by_lag: dict[int, pd.Series] = {}
    for lag in lag_values:
        source_times = pd.Series(time_index, index=time_index)
        if lag:
            source_times = source_times.shift(lag)
        source_time_by_lag[lag] = source_times
    for column in columns:
        pivot = work.pivot(index=time_col, columns=unit_col, values=column)
        token = _clean_token(column)
        for lag in lag_values:
            values = np.full(len(work), np.nan, dtype=float)
            source_times = source_time_by_lag[lag]
            for target, sources in edges.items():
                available = [source for source in sources if source in pivot.columns]
                if not available:
                    continue
                series = pivot.loc[:, available].sum(axis=1, min_count=1)
                if lag:
                    series = series.shift(lag)
                positions = np.flatnonzero(unit_values == target)
                target_times = time_values[positions]
                selected = series.reindex(target_times).to_numpy(dtype=float)
                if issue_values is not None:
                    source_time = source_times.reindex(target_times).to_numpy(
                        dtype=float
                    )
                    selected = np.where(
                        source_time <= issue_values[positions], selected, np.nan
                    )
                values[positions] = selected
            suffix = "upstream" if lag == 0 else f"upstream_lag{lag}"
            name = _unique_name(f"{token}__{suffix}", used)
            out[name] = values
            new_columns.append(name)
    metadata = {
        "unit_col": unit_col,
        "time_col": time_col,
        "base_columns": list(columns),
        "lags": lag_values,
        "directed_edges": n_edges,
        "units_with_upstream": sorted(str(unit) for unit in edges),
        "issue_time_col": issue_time_col,
        "issue_time_checked": issue_time_col is not None,
        "issue_time_missing": (
            int(np.sum(~np.isfinite(issue_values))) if issue_values is not None else 0
        ),
        "missing_by_column": {
            name: int(pd.isna(out[name]).sum()) for name in new_columns
        },
    }
    return out, new_columns, metadata


def validate_exposure_counts(
    frame: pd.DataFrame,
    *,
    eligible_col: str,
    speeding_col: str,
    episode_col: Optional[str] = None,
    key_cols: Optional[Sequence[str]] = None,
    strict_missing: bool = True,
    traversal_id_col: Optional[str] = None,
    vehicle_id_col: Optional[str] = None,
) -> ExposureReport:
    """Validate distinct denominators for count and proportion models.

    The eligible traversals, speeding traversals and harsh-kinematic episodes
    must be separate columns.  Speeding traversals cannot exceed eligible
    traversals.  Duplicate segment-time keys are rejected.  Missing and observed
    zeros are counted separately; they are never filled.

    Pass aggregated counts, one row per unique segment-time bucket.  Raw GPS
    samples must be reduced to unique eligible traversals before this call.
    """
    roles = [eligible_col, speeding_col]
    if episode_col is not None:
        roles.append(episode_col)
    if len(set(roles)) != len(roles):
        raise ValueError("eligible, speeding and episode columns must be distinct")
    _require_columns(frame, roles, "validate_exposure_counts")
    if key_cols:
        _require_columns(frame, list(key_cols), "validate_exposure_counts")
        duplicated = frame.duplicated(list(key_cols))
        if duplicated.any():
            sample = frame.loc[duplicated, list(key_cols)].head(3).to_dict("records")
            raise ValueError(f"duplicate segment-time keys, for example {sample}")

    n_unique_traversals: Optional[int] = None
    if traversal_id_col is not None:
        _require_columns(frame, [traversal_id_col], "validate_exposure_counts")
        n_unique_traversals = int(frame[traversal_id_col].nunique(dropna=False))
        if n_unique_traversals != len(frame):
            raise ValueError(
                "duplicate traversal ids; aggregate repeated GPS samples to one "
                "row per vehicle traversal"
            )
    n_unique_vehicles: Optional[int] = None
    if vehicle_id_col is not None:
        _require_columns(frame, [vehicle_id_col], "validate_exposure_counts")
        n_unique_vehicles = int(frame[vehicle_id_col].nunique(dropna=False))

    missing: dict[str, int] = {}
    zeros: dict[str, int] = {}
    totals: dict[str, float] = {}
    for column in roles:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        missing[column] = int(np.sum(~np.isfinite(values)))
        zeros[column] = int(np.sum(np.isfinite(values) & (values == 0.0)))
        if strict_missing and missing[column]:
            raise ValueError(
                f"column {column!r} has {missing[column]} missing value(s); "
                "missing is not an observed zero"
            )
        finite = values[np.isfinite(values)]
        if (finite < 0).any():
            raise ValueError(f"column {column!r} has negative counts")
        if not np.allclose(finite, np.round(finite), atol=1e-8):
            raise ValueError(f"column {column!r} has non-integer counts")
        totals[column] = float(np.nansum(values))

    eligible = pd.to_numeric(frame[eligible_col], errors="raise").to_numpy(dtype=float)
    speeding = pd.to_numeric(frame[speeding_col], errors="raise").to_numpy(dtype=float)
    bad = np.isfinite(eligible) & np.isfinite(speeding) & (
        speeding > eligible + 1e-9
    )
    if bad.any():
        positions = np.flatnonzero(bad)[:3]
        examples = [
            {
                "row": int(position),
                eligible_col: float(eligible[position]),
                speeding_col: float(speeding[position]),
            }
            for position in positions
        ]
        raise ValueError(
            "speeding traversals exceed eligible traversals; examples: "
            f"{examples}"
        )

    paired = np.isfinite(eligible) & np.isfinite(speeding)
    paired_eligible = float(np.sum(eligible[paired]))
    paired_speeding = float(np.sum(speeding[paired]))
    rate = (
        paired_speeding / paired_eligible
        if paired_eligible > 0
        else float("nan")
    )
    episode_total = totals[episode_col] if episode_col is not None else None
    return ExposureReport(
        n_rows=len(frame),
        eligible_total=totals[eligible_col],
        speeding_total=totals[speeding_col],
        episode_total=episode_total,
        speeding_rate=float(rate),
        missing=missing,
        observed_zeros=zeros,
        n_paired_rows=int(paired.sum()),
        n_unique_traversals=n_unique_traversals,
        n_unique_vehicles=n_unique_vehicles,
    )


def check_identifiability(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    add_intercept: bool = True,
    tol: float = 1e-8,
) -> IdentifiabilityReport:
    """Check rank and name constant or dependent candidate columns.

    Rank is computed on the rows where every candidate is finite.  Structural
    missingness, such as the first lag of each unit, is reported through
    ``n_complete`` and is never filled.  Detection uses a deterministic
    Gram-Schmidt pass on centred and scaled columns.
    """
    columns = list(columns)
    _require_columns(frame, columns, "check_identifiability")
    n_rows = len(frame)
    if not columns:
        return IdentifiabilityReport(
            n_rows=n_rows,
            n_columns=0,
            rank=1 if add_intercept and n_rows else 0,
            constant=(),
            dependent=(),
            ok=True,
            n_complete=n_rows,
        )

    arrays: dict[str, np.ndarray] = {}
    complete = np.ones(n_rows, dtype=bool)
    for column in columns:
        array = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        arrays[column] = array
        complete &= np.isfinite(array)
    n_complete = int(complete.sum())
    if n_complete < 2:
        raise ValueError(
            "fewer than two complete rows across the candidate columns; "
            "check the lag or neighbour settings"
        )
    usable = {column: array[complete] for column, array in arrays.items()}

    constant = tuple(
        column for column, array in usable.items()
        if float(np.std(array)) <= tol
    )
    basis: list[np.ndarray] = []
    if add_intercept:
        basis.append(np.ones(n_complete, dtype=float) / sqrt(n_complete))
    dependent: list[str] = []
    for column, array in usable.items():
        if column in constant:
            continue
        vector = array - float(np.mean(array))
        scale = float(np.std(vector))
        if scale <= tol:
            continue
        vector = vector / scale
        for direction in basis:
            vector = vector - float(np.dot(vector, direction)) * direction
        length = float(np.linalg.norm(vector))
        if length <= tol:
            dependent.append(column)
        else:
            basis.append(vector / length)

    return IdentifiabilityReport(
        n_rows=n_rows,
        n_columns=len(columns),
        rank=len(basis),
        constant=constant,
        dependent=tuple(dependent),
        ok=not constant and not dependent,
        n_complete=n_complete,
    )


def enforce_strong_heredity(
    selected: Iterable[str],
    parents: Mapping[str, Sequence[str]],
) -> list[str]:
    """Return a selection with every interaction's parent terms added.

    Parents are added before their child.  A cycle in ``parents`` raises a
    ``ValueError`` instead of looping.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    visiting: set[str] = set()

    def add(term: str) -> None:
        if term in seen:
            return
        if term in visiting:
            raise ValueError(f"cycle in temporal parent map at {term!r}")
        visiting.add(term)
        required = parents.get(term, ())
        if isinstance(required, str):
            required = (required,)
        for parent in required:
            add(parent)
        visiting.discard(term)
        seen.add(term)
        ordered.append(term)

    for term in selected:
        add(str(term))
    return ordered

def build_temporal_forms(
    frame: pd.DataFrame,
    config: Optional[TemporalFormsConfig] = None,
    **overrides: Any,
) -> TemporalDesign:
    """Build all configured temporal candidates for the existing search.

    The returned :class:`TemporalDesign` holds the expanded frame, the candidate
    column names, stage groups, reference levels and strong-heredity parents.
    Constant and rank-deficient candidates are dropped and recorded in
    ``dropped`` so the search never receives an unidentifiable design.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame is empty")
    cfg = config if config is not None else TemporalFormsConfig()
    if not isinstance(cfg, TemporalFormsConfig):
        raise TypeError("config must be a TemporalFormsConfig")
    if overrides:
        cfg = replace(cfg, **overrides)
    _require_columns(frame, [cfg.time_col], "build_temporal_forms")
    if cfg.issue_time_col is not None:
        _require_columns(frame, [cfg.issue_time_col], "build_temporal_forms")

    out = frame.copy()
    columns: list[str] = []
    groups: dict[str, list[str]] = {}
    stage_of: dict[str, str] = {}
    kind_of: dict[str, str] = {}
    parents: dict[str, tuple[str, ...]] = {}
    references: dict[str, Any] = {}
    metadata: dict[str, Any] = {}

    def add(stage: str, names: Sequence[str], kind: str) -> None:
        for name in names:
            if name not in out.columns or name in stage_of:
                continue
            columns.append(name)
            groups.setdefault(stage, []).append(name)
            stage_of[name] = stage
            kind_of[name] = kind

    lag_source_time_col = cfg.lag_time_col or cfg.time_col
    lag_issue_time_col = None
    if cfg.lag_columns and cfg.issue_time_col is not None:
        if cfg.lag_time_col is None:
            raise ValueError(
                "lag_time_col is required when issue_time_col is set; "
                "set it to the source time axis"
            )
        if cfg.lag_issue_time_col is None:
            raise ValueError(
                "lag_issue_time_col is required when issue_time_col is set; "
                "set it to an issue time on the lag_time_col axis"
            )
        _require_columns(
            frame,
            [cfg.lag_time_col, cfg.lag_issue_time_col],
            "build_temporal_forms",
        )
        lag_issue_time_col = cfg.lag_issue_time_col

    spatial_source_time_col = cfg.spatial_time_col or cfg.time_col
    spatial_issue_time_col = None
    if cfg.spatial_columns and cfg.issue_time_col is not None:
        if cfg.spatial_time_col is None:
            raise ValueError(
                "spatial_time_col is required when issue_time_col is set; "
                "set it to the source time axis"
            )
        if cfg.spatial_issue_time_col is None:
            raise ValueError(
                "spatial_issue_time_col is required when issue_time_col is set; "
                "set it to an issue time on the spatial_time_col axis"
            )
        _require_columns(
            frame,
            [cfg.spatial_time_col, cfg.spatial_issue_time_col],
            "build_temporal_forms",
        )
        spatial_issue_time_col = cfg.spatial_issue_time_col

    retrospective = bool(
        cfg.issue_time_col is None
        and (cfg.lag_columns or cfg.spatial_columns)
    )

    phase_columns: list[str] = []
    if cfg.include_linear_event_time and cfg.event_start_col is None:
        raise ValueError(
            "event_start_col is required when relative-event time is requested"
        )
    if (cfg.include_phase and cfg.event_start_col is not None) or cfg.include_linear_event_time:
        out, phase_columns, phase_metadata = event_time_features(
            out,
            time_col=cfg.time_col,
            start_col=cfg.event_start_col,
            end_col=cfg.event_end_col,
            issue_time_col=cfg.issue_time_col,
            unit=cfg.time_unit,
            phase_levels=cfg.phase_levels,
            phase_reference=cfg.phase_reference,
            include_dummies=cfg.include_phase,
        )
        add("ST1_phase", phase_columns, "phase_indicator")
        references["phase_reference"] = phase_metadata["phase_reference"]
        references["phase_levels"] = phase_metadata["phase_levels"]
        metadata["phase"] = phase_metadata
        metadata["phase_columns"] = list(phase_columns)
        if cfg.include_linear_event_time:
            name = "event_rel_start_hours"
            if name in out.columns:
                raise ValueError(f"Column {name!r} already exists")
            out[name] = out["event_rel_start"].to_numpy(dtype=float) / 60.0
            add("ST1_phase", [name], "linear_benchmark")
            metadata["linear_event_time_column"] = name

    clock_temp = "__temporal_clock_minutes"
    if cfg.time_of_day_bins or cfg.harmonics:
        clock_col = cfg.time_of_day_col or cfg.time_col
        _require_columns(out, [clock_col], "build_temporal_forms")
        if clock_temp in out.columns:
            raise ValueError(f"Column {clock_temp!r} is reserved")
        out[clock_temp] = _as_minutes(out[clock_col], cfg.time_unit)

    if cfg.time_of_day_bins:
        out, tod_columns, tod_metadata = time_of_day_features(
            out,
            minute_col=clock_temp,
            bins=cfg.time_of_day_bins,
            reference=cfg.time_of_day_reference,
        )
        add("ST1_time_of_day", tod_columns, "time_of_day_indicator")
        references["time_of_day_reference"] = tod_metadata["reference"]
        references["time_of_day_reference_label"] = tod_metadata["reference_label"]
        references["time_of_day_bins"] = tod_metadata["bins"]
        metadata["time_of_day"] = tod_metadata

    harmonic_columns: list[str] = []
    if cfg.harmonics:
        out, harmonic_columns, harmonic_metadata = harmonic_features(
            out,
            minute_col=clock_temp,
            harmonics=cfg.harmonics,
            period_minutes=cfg.harmonic_period_minutes,
        )
        add("ST2_harmonics", harmonic_columns, "harmonic")
        references["harmonic_period_minutes"] = harmonic_metadata["period_minutes"]
        metadata["harmonics"] = harmonic_metadata

    if cfg.lag_columns:
        if cfg.lag_unit_col is None:
            raise ValueError("lag_unit_col is required when lag_columns are given")
        out, lag_columns, lag_metadata = lagged_features(
            out,
            unit_col=cfg.lag_unit_col,
            time_col=lag_source_time_col,
            columns=cfg.lag_columns,
            lags=cfg.lags,
            rolling_windows=cfg.rolling_windows,
            issue_time_col=lag_issue_time_col,
        )
        add("ST3_lags", lag_columns, "lag")
        metadata["lags"] = lag_metadata

    if cfg.spatial_columns:
        if cfg.spatial_unit_col is None:
            raise ValueError(
                "spatial_unit_col is required when spatial_columns are given"
            )
        if not cfg.spatial_upstream:
            raise ValueError("spatial_upstream is required when spatial_columns are given")
        out, spatial_columns, spatial_metadata = spatial_lag_features(
            out,
            unit_col=cfg.spatial_unit_col,
            time_col=spatial_source_time_col,
            columns=cfg.spatial_columns,
            upstream=cfg.spatial_upstream,
            lags=cfg.spatial_lags,
            include_same_bucket=cfg.include_same_bucket_spatial,
            issue_time_col=spatial_issue_time_col,
        )
        add("ST4_spatial_lags", spatial_columns, "spatial_lag")
        metadata["spatial_lags"] = spatial_metadata

    interaction_time = list(cfg.interaction_time_columns or ())
    if not interaction_time:
        interaction_time = list(phase_columns) + list(harmonic_columns)
    if cfg.segment_interactions:
        if cfg.segment_col is None:
            raise ValueError("segment_col is required for segment_interactions")
        if not interaction_time:
            raise ValueError(
                "segment_interactions needs phase or harmonic terms, or an explicit "
                "interaction_time_columns list"
            )
        out, segment_main, segment_products, segment_parents, segment_metadata = (
            interaction_features(
                out,
                time_columns=interaction_time,
                group_col=cfg.segment_col,
                reference=cfg.segment_reference,
                max_levels=cfg.max_interaction_levels,
                name_prefix=cfg.segment_col,
            )
        )
        add("ST5_interactions", segment_main, "segment_main")
        add("ST5_interactions", segment_products, "segment_interaction")
        parents.update(segment_parents)
        references["segment_reference"] = segment_metadata["reference"]
        metadata["segment_interactions"] = segment_metadata

    if cfg.road_class_interactions:
        if cfg.road_class_col is None:
            raise ValueError("road_class_col is required for road_class_interactions")
        if not interaction_time:
            raise ValueError(
                "road_class_interactions needs phase or harmonic terms, or an explicit "
                "interaction_time_columns list"
            )
        out, road_main, road_products, road_parents, road_metadata = interaction_features(
            out,
            time_columns=interaction_time,
            group_col=cfg.road_class_col,
            reference=cfg.road_class_reference,
            max_levels=cfg.max_interaction_levels,
            name_prefix=cfg.road_class_col,
        )
        add("ST5_interactions", road_main, "road_class_main")
        add("ST5_interactions", road_products, "road_class_interaction")
        parents.update(road_parents)
        references["road_class_reference"] = road_metadata["reference"]
        metadata["road_class_interactions"] = road_metadata

    if clock_temp in out.columns:
        out = out.drop(columns=[clock_temp])

    if cfg.issue_time_col is not None:
        _require_columns(out, [cfg.issue_time_col], "build_temporal_forms")
    if cfg.issue_time_col is not None and cfg.event_start_col is not None:
        issue_values = _as_minutes(out[cfg.issue_time_col], cfg.time_unit)
        start_values = _as_minutes(out[cfg.event_start_col], cfg.time_unit)
        forecast_mode = (
            "pre_event" if np.all(issue_values <= start_values) else "rolling"
        )
    elif cfg.issue_time_col is not None:
        forecast_mode = "rolling"
    elif cfg.lag_columns or cfg.spatial_columns:
        forecast_mode = (
            "retrospective_causal" if retrospective else "rolling_causal"
        )
    else:
        forecast_mode = "unspecified"
    metadata["forecast_mode"] = forecast_mode
    metadata["retrospective"] = retrospective
    metadata["finish_time_checked"] = cfg.issue_time_col is not None

    if cfg.standardise_continuous:
        for column in columns:
            if kind_of.get(column) != "linear_benchmark":
                continue
            values = pd.to_numeric(out[column], errors="raise").to_numpy(dtype=float)
            scale = float(np.std(values))
            if np.isfinite(scale) and scale > 1e-12:
                out[column] = (values - float(np.mean(values))) / scale

    dropped: dict[str, str] = {}
    rank: Optional[int] = None
    if columns:
        report = check_identifiability(out, columns)
        metadata["identifiability"] = report.to_dict()
        if cfg.drop_constant:
            for column in report.constant:
                dropped[column] = "constant"
        if cfg.check_rank:
            for column in report.dependent:
                dropped[column] = "dependent"
        kept = [column for column in columns if column not in dropped]
        if dropped:
            underscore = set(kept)
            groups = {
                stage: [column for column in names if column in underscore]
                for stage, names in groups.items()
            }
            groups = {stage: names for stage, names in groups.items() if names}
            stage_of = {column: stage for column, stage in stage_of.items() if column in underscore}
            kind_of = {column: kind for column, kind in kind_of.items() if column in underscore}
            parents = {
                column: tuple(
                    parent for parent in required if parent in underscore
                )
                for column, required in parents.items() if column in underscore
            }
            parents = {column: required for column, required in parents.items() if required}
            columns = kept
        if cfg.check_rank:
            final = check_identifiability(out, columns) if columns else None
            if final is not None and not final.ok:
                raise RuntimeError(
                    "temporal design is still rank deficient after dropping: "
                    f"constant={final.constant}, dependent={final.dependent}"
                )
            rank = final.rank if final is not None else (1 if len(out) else 0)
        else:
            rank = report.rank

    metadata.update({
        "n_rows": int(len(out)),
        "n_candidates": int(len(columns)),
        "n_dropped": int(len(dropped)),
        "dropped": dict(dropped),
        "stages": {stage: len(names) for stage, names in groups.items()},
    })
    return TemporalDesign(
        frame=out,
        columns=columns,
        groups=groups,
        stage_of=stage_of,
        kind_of=kind_of,
        parents=parents,
        references=references,
        dropped=dropped,
        rank=rank,
        metadata=metadata,
        config=cfg,
    )


def _beta_vector(beta: Any, columns: Sequence[str]) -> np.ndarray:
    if isinstance(beta, Mapping):
        return np.asarray([float(beta.get(column, 0.0)) for column in columns], dtype=float)
    array = np.asarray(beta, dtype=float).ravel()
    if array.size == len(columns):
        return array
    if array.size == len(columns) + 1:
        return array[1:]
    raise ValueError(
        f"beta has {array.size} values; expected {len(columns)} or {len(columns) + 1}"
    )


def _full_beta(beta: Any, columns: Sequence[str]) -> np.ndarray:
    if isinstance(beta, Mapping):
        intercept = beta.get("Intercept", beta.get("intercept", 0.0))
        return np.asarray(
            [float(intercept)] + [float(beta.get(column, 0.0)) for column in columns],
            dtype=float,
        )
    array = np.asarray(beta, dtype=float).ravel()
    if array.size == len(columns) + 1:
        return array
    if array.size == len(columns):
        return np.concatenate([[0.0], array])
    raise ValueError(
        f"beta has {array.size} values; expected {len(columns)} or {len(columns) + 1}"
    )


def _covariance_matrix(
    covariance: Any,
    columns: Sequence[str],
    *,
    include_intercept: bool = False,
) -> np.ndarray:
    names = (["Intercept"] if include_intercept else []) + list(columns)
    size = len(names)
    if isinstance(covariance, pd.DataFrame):
        matrix = covariance.reindex(index=names, columns=names).to_numpy(dtype=float)
    elif isinstance(covariance, Mapping):
        matrix = np.zeros((size, size), dtype=float)
        for row, first in enumerate(names):
            row_values = covariance.get(first, {})
            if not isinstance(row_values, Mapping):
                continue
            for column, second in enumerate(names):
                matrix[row, column] = float(row_values.get(second, 0.0))
    else:
        matrix = np.asarray(covariance, dtype=float)
        if matrix.shape == (size + 1, size + 1) and not include_intercept:
            matrix = matrix[1:, 1:]
        if matrix.shape == (size - 1, size - 1) and include_intercept:
            matrix = np.pad(matrix, ((1, 0), (1, 0)), mode="constant")
        if matrix.shape != (size, size):
            raise ValueError(
                f"covariance has shape {matrix.shape}; expected {(size, size)}"
            )
    if not np.isfinite(matrix).all():
        raise ValueError("covariance contains non-finite values")
    return matrix


def phase_contrasts(
    design: TemporalDesign,
    beta: Any,
    *,
    link: str = "log",
    covariance: Any = None,
    level: float = 0.95,
) -> pd.DataFrame:
    """Return phase contrasts against the reference phase.

    For ``link='log'`` the ratio is an incidence-rate ratio.  For
    ``link='logit'`` it is an odds ratio.  ``link='identity'`` reports a
    difference.  Confidence intervals use the supplied covariance, or are left
    missing when it is not supplied.
    """
    link = str(link).lower()
    if link not in {"log", "logit", "identity"}:
        raise ValueError("link must be log, logit or identity")
    columns = list(design.columns)
    phase_metadata = design.metadata.get("phase", {})
    levels = tuple(phase_metadata.get("phase_levels", design.references.get("phase_levels", PHASE_LEVELS)))
    reference = str(
        design.references.get("phase_reference", phase_metadata.get("phase_reference", "pre"))
    )
    phase_columns = [
        column for column in columns
        if design.kind_of.get(column) == "phase_indicator"
    ]
    non_reference = [str(phase) for phase in levels if str(phase) != reference]
    if not phase_columns:
        return pd.DataFrame(
            columns=["phase", "contrast", "ratio", "std_error", "ci_lower", "ci_upper", "p_value"]
        )

    def column_for(phase: str) -> Optional[str]:
        exact = f"phase_{_clean_token(phase)}"
        if exact in columns:
            return exact
        prefix = exact + "_"
        for candidate in phase_columns:
            if candidate.startswith(prefix):
                return candidate
        return None

    beta_vector = _beta_vector(beta, columns)
    covariance_matrix = (
        _covariance_matrix(covariance, columns) if covariance is not None else None
    )
    z_value = float(norm.ppf(1.0 - (1.0 - float(level)) / 2.0))
    rows = []
    for phase in non_reference:
        column = column_for(phase)
        if column is None:
            continue
        contrast = np.zeros(len(columns), dtype=float)
        contrast[columns.index(column)] = 1.0
        reference_column = f"phase_{_clean_token(reference)}"
        if reference_column in columns:
            contrast[columns.index(reference_column)] = -1.0
        difference = float(contrast @ beta_vector)
        if covariance_matrix is None:
            standard_error = float("nan")
            lower = upper = p_value = float("nan")
        else:
            variance = float(contrast @ covariance_matrix @ contrast)
            standard_error = sqrt(max(variance, 0.0))
            if standard_error > 0:
                lower = difference - z_value * standard_error
                upper = difference + z_value * standard_error
                p_value = erfc(abs(difference / standard_error) / sqrt(2.0))
            else:
                lower = upper = difference
                p_value = 0.0 if difference else 1.0
        if link == "identity":
            ratio = difference
            ci_lower, ci_upper = lower, upper
        else:
            ratio = float(np.exp(difference))
            ci_lower = float(np.exp(lower)) if np.isfinite(lower) else float("nan")
            ci_upper = float(np.exp(upper)) if np.isfinite(upper) else float("nan")
        rows.append({
            "phase": phase,
            "contrast": f"{phase} vs {reference}",
            "ratio": ratio,
            "std_error": standard_error,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "p_value": p_value,
        })
    return pd.DataFrame(rows)


def predicted_profile(
    design: TemporalDesign,
    beta: Any,
    frame: Optional[pd.DataFrame] = None,
    *,
    link: str = "log",
    covariance: Any = None,
    level: float = 0.95,
    reference_row: int = 0,
) -> pd.DataFrame:
    """Return a predicted temporal profile with interval bands.

    The response is a rate for ``link='log'`` and a probability for
    ``link='logit'``.  ``ratio`` compares each row with ``reference_row``.
    """
    link = str(link).lower()
    if link not in {"log", "logit", "identity"}:
        raise ValueError("link must be log, logit or identity")
    data = design.frame if frame is None else frame
    if not 0 <= int(reference_row) < len(data):
        raise ValueError("reference_row is outside the frame")
    columns = list(design.columns)
    matrix = design.matrix(frame=data)
    beta_full = _full_beta(beta, columns)
    if matrix.shape[1] != beta_full.size:
        raise ValueError("design matrix and beta have different widths")
    eta = matrix @ beta_full

    if covariance is None:
        standard_error = np.full(len(data), np.nan)
        lower_link = np.full(len(data), np.nan)
        upper_link = np.full(len(data), np.nan)
    else:
        cov = _covariance_matrix(covariance, columns, include_intercept=True)
        variance = np.einsum("ij,jk,ik->i", matrix, cov, matrix)
        standard_error = np.sqrt(np.maximum(variance, 0.0))
        z_value = float(norm.ppf(1.0 - (1.0 - float(level)) / 2.0))
        lower_link = eta - z_value * standard_error
        upper_link = eta + z_value * standard_error

    if link == "log":
        response = np.exp(np.clip(eta, -50.0, 50.0))
        lower = np.exp(np.clip(lower_link, -50.0, 50.0))
        upper = np.exp(np.clip(upper_link, -50.0, 50.0))
    elif link == "logit":
        response = 1.0 / (1.0 + np.exp(-np.clip(eta, -50.0, 50.0)))
        lower = 1.0 / (1.0 + np.exp(-np.clip(lower_link, -50.0, 50.0)))
        upper = 1.0 / (1.0 + np.exp(-np.clip(upper_link, -50.0, 50.0)))
    else:
        response = eta
        lower = lower_link
        upper = upper_link

    reference_value = float(response[int(reference_row)])
    if link == "identity":
        ratio = response - reference_value
    else:
        ratio = response / reference_value if reference_value != 0 else np.full(len(data), np.nan)

    output: dict[str, Any] = {"row": np.arange(len(data))}
    for source, target in (
        (design.config.time_col, "time"),
        ("event_phase", "phase"),
        ("event_rel_start", "relative_start"),
        ("event_rel_end", "relative_end"),
        (design.config.segment_col, "segment"),
        (design.config.road_class_col, "road_class"),
    ):
        if source is not None and source in data.columns and target not in output:
            output[target] = data[source].to_numpy()
    output.update({
        "eta": eta,
        "std_error": standard_error,
        "response": response,
        "ci_lower": lower,
        "ci_upper": upper,
        "ratio": ratio,
        "link": link,
    })
    return pd.DataFrame(output)
