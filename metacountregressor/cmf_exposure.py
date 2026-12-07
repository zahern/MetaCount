"""AADT definitions for CMF models.

A CMF is a ratio of predictions, so the exposure basis is part of the model,
not a detail of the data preparation.  The same design contrast fitted on a
segment two-way AADT, a roundabout total entering AADT, an approach entering
AADT or a circulating AADT is a different CMF: the exposure exponent changes,
and the ratio between two designs changes with it.

The module supplies four bases and one guard:

``segment_two_way``
    The FDOT segment count: both directions on one roadway.
``roundabout_total_entering``
    NCHRP 672/888: the sum of the entering AADT over all legs.
``roundabout_approach_entering``
    One leg's inbound AADT (NCHRP 572's AADTE).
``roundabout_circulating``
    The flow in the circulatory lane in front of an entry (AADTC).

For a four-leg roundabout on two roads, each road's two-way AADT equals the
volume that enters from that road's two legs, so the total entering AADT is
the sum of the two road AADTs.  For a three-leg site one road has a single
entering leg, so half of its two-way count enters; ``two_way_roads_to_entering``
implements that split and returns the rule it used.

``guard_aadt_basis`` refuses to apply a CMF fitted on one basis to another.
It mirrors the project-level ``cmf.guard_exposure``: the guard is not a
formality, because the same coefficient is not a CMF under a different
exposure definition.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AADT_BASES = (
    "segment_two_way",
    "roundabout_total_entering",
    "roundabout_approach_entering",
    "roundabout_circulating",
)

ROUNDABOUT_BASES = (
    "roundabout_total_entering",
    "roundabout_approach_entering",
    "roundabout_circulating",
)

#: AADTs at which a CM-function is usually reported.
AADT_GRID = (5_000, 10_000, 25_000, 50_000)

_BASIS_TEXT = {
    "segment_two_way": (
        "a two-way FDOT segment count; the CMF is the ratio of segment "
        "predictions at the same segment AADT"
    ),
    "roundabout_total_entering": (
        "the sum of entering AADT over all legs; the CMF is the ratio of "
        "roundabout predictions at the same total entering AADT"
    ),
    "roundabout_approach_entering": (
        "one leg's inbound AADT; the CMF is the ratio of approach "
        "predictions at the same entering AADT"
    ),
    "roundabout_circulating": (
        "the circulating AADT in front of an entry; the CMF is the ratio of "
        "approach predictions at the same circulating AADT"
    ),
}


def describe_basis(basis: str) -> str:
    """One sentence naming what the exposure means for this CMF."""
    if basis not in AADT_BASES:
        raise ValueError(
            f"unknown AADT basis {basis!r}; expected one of {AADT_BASES}")
    return _BASIS_TEXT[basis]


def guard_aadt_basis(fit_basis: str, apply_basis: str) -> None:
    """Refuse to present a CMF under an exposure it was not fitted on.

    The CMF is a ratio of predictions.  Changing total entering AADT to an
    approach entering AADT (or to a segment count) changes both the exposure
    exponent and the ratio, so the fitted coefficient is not transferable.
    """
    for name in (fit_basis, apply_basis):
        if name not in AADT_BASES:
            raise ValueError(
                f"unknown AADT basis {name!r}; expected one of {AADT_BASES}")
    if fit_basis == apply_basis:
        return
    raise ValueError(
        f"a CMF fitted on {fit_basis!r} cannot be applied to "
        f"{apply_basis!r}. {describe_basis(fit_basis)}. "
        f"{describe_basis(apply_basis)}. Refit on the application basis.")


def two_way_roads_to_entering(road_aadts, approaches: int | None = None):
    """Total entering AADT from the two-way counts of the roads at a site.

    A road with two legs contributes its full two-way AADT (one direction
    enters on each leg).  Each extra leg beyond one per road is the second
    leg of a through road, so
    ``through = max(0, min(n_roads, approaches - n_roads))`` roads contribute
    their full count and the remaining one-leg roads contribute half.  That
    is the NCHRP 888 directional-share rule with a 50/50 split.

    With no approach count the rule assumes every road is a through road and
    returns the sum.  A single road is a segment count, not a total-entering
    count, and is returned as ``single_road``.

    Returns ``(total, rule)`` where rule is ``sum_of_roads``,
    ``major_plus_half_minor``, ``half_of_roads``, ``single_road`` or
    ``missing``.
    """
    roads = sorted((float(q) for q in road_aadts if np.isfinite(q) and q > 0),
                   reverse=True)
    if not roads:
        return float("nan"), "missing"
    if len(roads) == 1:
        return roads[0], "single_road"
    if approaches is None or not np.isfinite(approaches):
        through = len(roads)
    else:
        through = max(0, min(len(roads), int(approaches) - len(roads)))
    total = float(sum(roads[:through])) + 0.5 * float(sum(roads[through:]))
    if through == len(roads):
        return total, "sum_of_roads"
    if through == 0:
        return total, "half_of_roads"
    return total, "major_plus_half_minor"


def total_entering_from_roads(
    df: pd.DataFrame,
    *,
    site_col: str,
    road_aadt_col: str,
    approaches_col: str | None = None,
) -> pd.DataFrame:
    """Site-level total entering AADT from one row per road at each site.

    Returns ``site_col``, ``AADT``, ``aadt_roads`` and ``aadt_rule``.  The
    result is one row per site; merge it onto a site table rather than
    assigning it row by row.
    """
    for col in (site_col, road_aadt_col):
        if col not in df.columns:
            raise ValueError(f"column {col!r} is not in the dataframe")
    rows = []
    for site, part in df.groupby(site_col, sort=False):
        roads = part[road_aadt_col].to_numpy(dtype=float)
        approaches = None
        if approaches_col is not None and approaches_col in part.columns:
            values = pd.to_numeric(part[approaches_col], errors="coerce")
            approaches = int(values.dropna().iloc[0]) if values.notna().any() \
                else None
        total, rule = two_way_roads_to_entering(roads, approaches)
        rows.append({
            site_col: site,
            "AADT": total,
            "aadt_roads": int(np.isfinite(roads).sum()),
            "aadt_rule": rule,
        })
    return pd.DataFrame(rows)


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise ValueError(f"column {col!r} is not in the dataframe")
    values = pd.to_numeric(df[col], errors="coerce")
    if values.isna().any():
        raise ValueError(
            f"column {col!r} has {int(values.isna().sum())} missing or "
            "non-numeric values; drop those rows before deriving the AADT")
    if (values <= 0).any():
        raise ValueError(
            f"column {col!r} has {int((values <= 0).sum())} non-positive "
            "values; AADT must be positive")
    return values.astype(float)


@dataclass
class AADTDefinition:
    """A named exposure basis and the columns that produce it.

    ``derive`` returns the input frame with ``column`` filled.  For a total
    entering basis the value is repeated on every row of a site (a grouped
    transform), so a site table and a row-level table both work.
    """

    basis: str
    column: str = "AADT"
    site_col: str | None = None
    approach_col: str | None = None
    entering_col: str | None = None
    two_way_col: str | None = None
    approaches_col: str | None = None
    directional_share: float = 0.5
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.basis not in AADT_BASES:
            raise ValueError(
                f"basis must be one of {AADT_BASES}, got {self.basis!r}")
        if not 0.0 < float(self.directional_share) <= 1.0:
            raise ValueError("directional_share must lie in (0, 1]")

    def _require(self, df: pd.DataFrame, col: str | None,
                 what: str) -> str:
        if col is None:
            raise ValueError(f"{self.basis} needs {what}")
        if col not in df.columns:
            raise ValueError(
                f"{what} column {col!r} is not in the dataframe")
        return col

    def derive(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with the AADT column filled for this basis."""
        out = df.copy()
        if self.basis in ("segment_two_way", "roundabout_circulating"):
            out[self.column] = _numeric(out, self.column)
        elif self.basis == "roundabout_approach_entering":
            self._require(out, self.approach_col, "an approach id")
            if self.entering_col is not None:
                entering = _numeric(out, self.entering_col)
            elif self.two_way_col is not None:
                entering = (_numeric(out, self.two_way_col)
                            * float(self.directional_share))
            else:
                raise ValueError(
                    "roundabout_approach_entering needs entering_col or "
                    "two_way_col")
            out[self.column] = entering
        elif self.basis == "roundabout_total_entering":
            site = self._require(out, self.site_col, "a site id")
            if self.entering_col is not None:
                entering = _numeric(out, self.entering_col)
            elif self.two_way_col is not None and self.approach_col is not None:
                entering = (_numeric(out, self.two_way_col)
                            * float(self.directional_share))
            else:
                raise ValueError(
                    "roundabout_total_entering needs entering_col, or "
                    "two_way_col together with approach_col; a single "
                    "two-way major-road count is not a total entering AADT. "
                    "Use two_way_roads_to_entering for a road table, or "
                    "declare the segment_two_way basis.")
            out[self.column] = entering.groupby(out[site]).transform("sum")
        else:  # pragma: no cover - guarded in __post_init__
            raise ValueError(f"unsupported basis {self.basis!r}")
        values = out[self.column]
        if values.isna().any() or (values <= 0).any():
            raise ValueError(
                f"derived {self.column!r} has "
                f"{int((values.isna() | (values <= 0)).sum())} missing or "
                "non-positive values")
        out.attrs["aadt_definition"] = {
            "basis": self.basis,
            "column": self.column,
            "directional_share": float(self.directional_share),
            **self.metadata,
        }
        return out

    def validate(self, df: pd.DataFrame) -> None:
        """Raise unless ``derive`` can produce a positive finite AADT."""
        self.derive(df)

    def summary(self) -> dict:
        return {
            "basis": self.basis,
            "column": self.column,
            "site_col": self.site_col,
            "approach_col": self.approach_col,
            "entering_col": self.entering_col,
            "two_way_col": self.two_way_col,
            "approaches_col": self.approaches_col,
            "directional_share": float(self.directional_share),
            **self.metadata,
        }


def cmf_at(level: float, gradient: float, aadt: float, ref: float = 1.0):
    """The CM-function at one AADT: ``exp(level + gradient*ln(A/ref))``."""
    if aadt <= 0 or ref <= 0:
        raise ValueError("aadt and ref must be positive")
    return float(np.exp(level + gradient * float(np.log(aadt / ref))))


def cmf_grid(level: float, gradient: float, ref: float,
             grid=AADT_GRID) -> dict[str, float]:
    """The CM-function on the reporting grid, keyed by AADT."""
    return {str(int(a)): cmf_at(level, gradient, a, ref) for a in grid}
