"""
FeatureContract: the one place that turns fixture rows into a design matrix.

It owns the covariate vocabulary for RiskPredictor:

- which column supplies the kickoff date, and what happens when it is absent,
- cyclic time-of-day, day-of-week, month and day-of-year terms,
- the fixture-type one-hot block,
- the interaction terms.

A fitted contract also owns the column order and the columns dropped because
they carry no information across the fitted fixtures, plus the interactions
that depend on them. Predictions go through the same fitted contract, so the
column set cannot drift between fit and predict.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


class FeatureContract:
    """
    Fit the covariate vocabulary on a fixture table, then transform fixture
    tables with it.

    Parameters
    ----------
    fixture_types : fixture-type strings for the one-hot block. If omitted,
                    the types observed in the fit table are used.
    """

    # Every interaction and the two terms it is built from. If either term is
    # dropped for zero variance, the interaction is dropped too: a product with
    # a constant is just a rescaled copy of the other term.
    _INTERACTIONS = {
        "log_att_x_tod_sin": ("log_attendance", "tod_sin"),
        "log_att_x_tod_cos": ("log_attendance", "tod_cos"),
        "log_att_x_dow_sin": ("log_attendance", "dow_sin"),
        "log_att_x_dow_cos": ("log_attendance", "dow_cos"),
        "log_att_x_is_weekend": ("log_attendance", "is_weekend"),
        "log_att_x_month_sin": ("log_attendance", "month_sin"),
        "log_att_x_month_cos": ("log_attendance", "month_cos"),
        "tod_sin_x_dow_sin": ("tod_sin", "dow_sin"),
        "tod_cos_x_dow_cos": ("tod_cos", "dow_cos"),
    }

    def __init__(self, fixture_types: Optional[Sequence[str]] = None):
        self.fixture_types: Optional[List[str]] = (
            list(fixture_types) if fixture_types is not None else None
        )
        self.feature_names: Optional[List[str]] = None
        self.dropped_columns: List[str] = []
        self.fitted_ = False

    @property
    def n_features(self) -> int:
        if self.feature_names is None:
            raise RuntimeError("Call fit() first")
        return len(self.feature_names)

    @staticmethod
    def _require_columns(df: pd.DataFrame) -> None:
        missing = [
            column
            for column in ("attendance", "kickoff_hour", "fixture_type")
            if column not in df.columns
        ]
        if missing:
            raise ValueError(
                f"fixtures table is missing required column(s): {missing}"
            )

    # ------------------------------------------------------------------ dates
    def _dates(self, df: pd.DataFrame) -> pd.Series:
        """Parse the kickoff date for every row; never invent one."""
        if "kickoff_iso" in df.columns:
            raw = df["kickoff_iso"]
        elif "fixture_id" in df.columns:
            raw = df["fixture_id"].astype(str).str.extract(
                r"(\d{4}-\d{2}-\d{2})", expand=False
            )
        else:
            raise ValueError(
                "FeatureContract needs a date for every fixture: pass kickoff_iso, "
                "or include a YYYY-MM-DD date in fixture_id."
            )

        # Fixture tables mix date-only and second-precision ISO strings;
        # parse each element instead of inferring one format from the first row.
        # format="mixed" requires pandas >= 2.0.
        dates = pd.to_datetime(raw, errors="coerce", format="mixed")
        missing = np.flatnonzero(dates.isna().to_numpy())
        if missing.size:
            raise ValueError(
                "FeatureContract needs a parsable date for every fixture; "
                f"row(s) {missing.tolist()} have none. Pass kickoff_iso or include "
                "a YYYY-MM-DD date in fixture_id."
            )
        return dates

    # --------------------------------------------------------------- features
    def _raw_features(
        self, df: pd.DataFrame, fixture_types: List[str]
    ) -> Dict[str, np.ndarray]:
        attendance = pd.to_numeric(df["attendance"], errors="raise").to_numpy(
            dtype=float
        )
        kickoff_hour = pd.to_numeric(df["kickoff_hour"], errors="raise").to_numpy(
            dtype=float
        )
        if not np.isfinite(attendance).all() or (attendance < 0).any():
            raise ValueError("attendance must be finite and non-negative")
        if not np.isfinite(kickoff_hour).all():
            raise ValueError("kickoff_hour must be finite")

        n_fixtures = len(df)
        dates = self._dates(df)
        dow = dates.dt.day_of_week.to_numpy()
        month = dates.dt.month.to_numpy()
        day_of_year = dates.dt.day_of_year.to_numpy()

        log_att = np.log1p(attendance)
        tod_sin = np.sin(2 * np.pi * kickoff_hour / 24)
        tod_cos = np.cos(2 * np.pi * kickoff_hour / 24)
        dow_sin = np.sin(2 * np.pi * dow / 7)
        dow_cos = np.cos(2 * np.pi * dow / 7)
        is_weekend = (dow >= 5).astype(float)
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        doy_sin = np.sin(2 * np.pi * day_of_year / 365.25)
        doy_cos = np.cos(2 * np.pi * day_of_year / 365.25)

        features: Dict[str, np.ndarray] = {
            "intercept": np.ones(n_fixtures),
            "log_attendance": log_att,
            "tod_sin": tod_sin,
            "tod_cos": tod_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "is_weekend": is_weekend,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
        }

        type_values = df["fixture_type"].astype(str).to_numpy()
        unknown = sorted(set(type_values) - set(fixture_types))
        if unknown:
            raise ValueError(
                f"fixture type(s) {unknown} are not among the contract's fixture types "
                f"{sorted(fixture_types)}; add them or refit with them"
            )
        for fixture_type in fixture_types:
            features[f"type_{fixture_type}"] = (
                type_values == fixture_type
            ).astype(float)

        for name, (left, right) in self._INTERACTIONS.items():
            features[name] = features[left] * features[right]

        return features

    @staticmethod
    def _is_constant(values: np.ndarray) -> bool:
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return True
        return bool(np.all(values == values[0]))

    # ------------------------------------------------------------- interface
    def fit(self, df: pd.DataFrame) -> "FeatureContract":
        """
        Learn the one-hot levels, column order and zero-variance drops.

        A declared type may have no rows in this fit frame (for example, a
        leave-one-out fold); its constant one-hot column is dropped, and rows
        with that type can still be transformed against the fitted levels.
        """
        if len(df) == 0:
            raise ValueError("Cannot fit FeatureContract on an empty fixture table")
        self._require_columns(df)

        if self.fixture_types:
            fixture_types = list(self.fixture_types)
        else:
            fixture_types = sorted(df["fixture_type"].astype(str).unique())

        features = self._raw_features(df, fixture_types)

        dropped = {
            name
            for name, values in features.items()
            if name != "intercept" and self._is_constant(values)
        }
        while True:
            dependents = {
                name
                for name, parents in self._INTERACTIONS.items()
                if name not in dropped
                and any(parent in dropped for parent in parents)
            }
            if not dependents:
                break
            dropped |= dependents

        self.fixture_types = fixture_types
        self.dropped_columns = sorted(dropped)
        self.feature_names = sorted(
            name for name in features if name not in dropped
        )
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Emit the fitted columns for a new fixture table."""
        if (
            not self.fitted_
            or self.feature_names is None
            or self.fixture_types is None
        ):
            raise RuntimeError("Call fit() before transform()")
        self._require_columns(df)
        features = self._raw_features(df, self.fixture_types)
        return np.column_stack([features[name] for name in self.feature_names])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
