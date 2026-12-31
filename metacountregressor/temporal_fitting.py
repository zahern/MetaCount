"""Production count-model fitting and held-out temporal search."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Callable, Hashable, Mapping, Optional, Sequence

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
    from .temporal_design import (
        TemporalBaseline,
        TemporalDesignConfig,
        TemporalFamilyDesign,
        TemporalSpec,
        _json_safe,
        _stable_hash,
        build_temporal_design,
        default_temporal_specs,
        no_game_rows,
        temporal_neighbours,
        without_game,
    )
    from .temporal_history import TemporalModelHistory, WarmStartState
    from .temporal_segments import fit_segment_model, segment_log_mean
    from .temporal_shares import (
        SHARE_FAMILIES, check_trials, fit_share, share_deviance, share_interval, share_log_pmf,
    )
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
    from temporal_design import (
        TemporalBaseline,
        TemporalDesignConfig,
        TemporalFamilyDesign,
        TemporalSpec,
        _json_safe,
        _stable_hash,
        build_temporal_design,
        default_temporal_specs,
        no_game_rows,
        temporal_neighbours,
        without_game,
    )
    from temporal_history import TemporalModelHistory, WarmStartState
    from temporal_segments import fit_segment_model, segment_log_mean
    from temporal_shares import (
        SHARE_FAMILIES, check_trials, fit_share, share_deviance, share_interval, share_log_pmf,
    )
    from validation import ValidationFolds, make_folds

try:
    from .temporal_validation import (
        TemporalFeatureProvenance,
        normalise_feature_provenance,
        validate_temporal_features,
    )
except ImportError:  # flat module imports
    from temporal_validation import (
        TemporalFeatureProvenance,
        normalise_feature_provenance,
        validate_temporal_features,
    )

try:
    from ._version import __version__ as _SOFTWARE_VERSION
except ImportError:  # flat module imports
    try:
        from _version import __version__ as _SOFTWARE_VERSION
    except ImportError:  # pragma: no cover
        _SOFTWARE_VERSION = "unknown"

__all__ = [
    "TemporalFittedModel",
    "TemporalSearchResult",
    "fit_temporal_model",
    "fit_temporal_search",
]


_MODEL_ROOT = "__temporal_row_id__"


_LOG_EXPOSURE = "__temporal_log_exposure__"


_COUNT_FAMILIES = ("poisson", "nb", "nb1")


_NB_FAMILIES = ("nb", "nb1")

_UNSET = object()


@dataclass
class TemporalFittedModel:
    """A fitted temporal model.

    Counts are fitted through the production likelihood.  For the share
    families (``binomial``, ``beta_binomial``) the exposure column holds the
    trials, and predictions are expected counts out of those trials.
    """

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

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> np.ndarray:
        """Predict expected counts on a row-level forecast frame.

        When ``forecast_issue_time`` or ``feature_provenance`` is supplied,
        feature availability is validated before the design is built.

        Rows without a game get the ordinary daily pattern only.
        """
        frame = _name_ordinary_days(frame, self.config, self.fixture_col)
        design = build_temporal_design(
            frame,
            self.spec,
            self.config,
            baseline=self.baseline,
            drop_constant=False,
            check_rank=False,
            forecast_issue_time=forecast_issue_time,
            target_time=target_time,
            feature_provenance=feature_provenance,
            required_features=self.base_terms,
        )
        return _active_predict_from_state()(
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
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return observation-level predictive intervals for counts."""
        mean = self.predict(
            frame,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            target_time=target_time,
        )
        if self.state.family in SHARE_FAMILIES:
            trials = _trials(frame, self.exposure_col)
            return share_interval(
                trials, _share(mean, trials), level, _precision(self.state)
            )
        return _predictive_interval(mean, self.state, level=level)

    def predict_components(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Split each prediction into the ordinary day and the game.

        ``ordinary_day`` is the prediction for the same place, clock time and
        weekday without a game; ``game_extra`` is what the game adds to it and
        ``game_multiplier`` the ratio (1 without a game).  With
        ``heterogeneity="segment_event"``, ``segment_game_multiplier`` says how
        the game multiplier of this segment compares with the average segment.
        Share models add ``share`` and ``share_ordinary_day``.

        The model must have been fitted on data with days without a game, or
        have no event terms.
        """
        predicted = self.predict(frame)
        ordinary = self.predict(without_game(frame, self.config))

        def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
            return np.divide(
                top, bottom, out=np.ones(len(top)), where=bottom > 0
            )

        out = pd.DataFrame(
            {
                "predicted": predicted,
                "ordinary_day": ordinary,
                "game_extra": predicted - ordinary,
                "game_multiplier": ratio(predicted, ordinary),
            },
            index=frame.index,
        )
        if self.spec.heterogeneity == "segment_event":
            average = replace(
                self, state=replace(self.state, segment_effects={})
            )
            out["segment_game_multiplier"] = ratio(
                predicted, average.predict(frame)
            )
        if self.state.family in SHARE_FAMILIES:
            # From the model rather than the ratio, so that rows without
            # trials have a share as well.
            one = frame.copy()
            one[self.exposure_col] = 1
            out["share"] = self.predict(one)
            out["share_ordinary_day"] = self.predict(
                without_game(one, self.config)
            )
        return out

    def average_ordinary_day(
        self,
        frame: pd.DataFrame,
        *,
        day_col: Optional[str] = None,
        by: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Average daily predicted events on a day without a game.

        ``frame`` has the rows of one or more whole days.  Predictions are made
        as if none of those days had a game, summed over each day and averaged
        over the days.  ``day_col`` names the day (the configured ``day_col``
        by default); without one the frame is taken to be a single day.
        ``by``: one row per group, the segment by default; ``()`` for the total.
        """
        day_col = day_col or self.config.day_col
        if by is None:
            by = [self.segment_col] if self.segment_col in frame.columns else []
        by = [by] if isinstance(by, str) else list(by)
        missing = [
            name for name in by + ([day_col] if day_col else [])
            if name not in frame.columns
        ]
        if missing:
            raise ValueError(f"frame is missing column(s) {missing}")
        work = frame[by].reset_index(drop=True).copy()
        work["__day__"] = frame[day_col].to_numpy() if day_col else 0
        if work["__day__"].isna().any():
            raise ValueError(f"day column {day_col!r} has missing values")
        work["predicted_per_day"] = self.predict(
            without_game(frame, self.config)
        )
        daily = work.groupby(by + ["__day__"], observed=True)[
            "predicted_per_day"
        ].sum()
        if not by:
            return pd.DataFrame(
                {"predicted_per_day": [daily.mean()], "n_days": [len(daily)]}
            )
        return (
            daily.groupby(level=by, observed=True)
            .agg(predicted_per_day="mean", n_days="size")
            .reset_index()
        )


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

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> np.ndarray:
        return self._require_fitted_model().predict(
            frame,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            target_time=target_time,
        )

    def predict_interval(
        self,
        frame: pd.DataFrame,
        *,
        level: float = 0.90,
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._require_fitted_model().predict_interval(
            frame,
            level=level,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            target_time=target_time,
        )


def _name_ordinary_days(
    frame: pd.DataFrame, config: TemporalDesignConfig, fixture_col: str
) -> pd.DataFrame:
    """Give rows without a game their day as fixture identifier."""
    if config.day_col is None:
        return frame
    ordinary = no_game_rows(frame, config)
    if not ordinary.any():
        return frame
    if config.day_col not in frame.columns:
        raise ValueError(f"frame is missing day column {config.day_col!r}")
    day = frame[config.day_col]
    if day[ordinary].isna().any():
        raise ValueError(f"day column {config.day_col!r} has missing values")
    out = frame.copy()
    fixture = (
        frame[fixture_col]
        if fixture_col in frame.columns
        else pd.Series(np.nan, index=frame.index)
    )
    names = fixture.astype(object).to_numpy().copy()
    names[ordinary] = [f"no game {value}" for value in day[ordinary]]
    names[~ordinary] = [
        value if pd.isna(value) else str(value) for value in names[~ordinary]
    ]
    out[fixture_col] = names
    return out


def _game_and_ordinary_folds(
    frame: pd.DataFrame,
    ordinary: np.ndarray,
    fixture_col: str,
    n_splits: int,
    random_state: int,
) -> ValidationFolds:
    """Whole fixtures and whole ordinary days, both kinds in every fold."""
    labels = np.zeros(len(frame), dtype=int)
    for rows, kind in ((~ordinary, "games"), (ordinary, "days without a game")):
        groups = frame.loc[rows, fixture_col]
        if groups.nunique() < n_splits:
            raise ValueError(
                f"{n_splits} folds need at least {n_splits} different {kind}; "
                f"{fixture_col!r} names {groups.nunique()}. Set day_col in "
                "TemporalDesignConfig to hold out days without a game by day."
            )
        labels[rows] = make_folds(
            frame.index[rows], groups=groups.to_numpy(), n_splits=n_splits,
            random_state=random_state,
        ).assignments
    return make_folds(
        frame, fold_ids=labels, groups=frame[fixture_col].to_numpy()
    )


def _trials(frame: pd.DataFrame, exposure_col: Optional[str]) -> np.ndarray:
    if exposure_col is None:
        raise ValueError("share families need exposure_col, the number of trials")
    if exposure_col not in frame.columns:
        raise ValueError(f"frame is missing trials column {exposure_col!r}")
    trials = pd.to_numeric(frame[exposure_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(trials).all() or (trials < 0).any():
        raise ValueError(f"trials column {exposure_col!r} must be finite and non-negative")
    return trials


def _share(mean: np.ndarray, trials: np.ndarray) -> np.ndarray:
    return np.divide(mean, trials, out=np.zeros(len(trials)), where=trials > 0)


def _precision(state: WarmStartState) -> Optional[float]:
    if state.family != "beta_binomial":
        return None
    return float(np.exp(state.params[int(state.param_index["log_precision"])]))


def _log_score(
    y: np.ndarray, mean: np.ndarray, state: WarmStartState, trials: np.ndarray
) -> float:
    """Log probability of held-out outcomes at the predicted means."""
    if state.family in SHARE_FAMILIES:
        return float(
            share_log_pmf(
                y, trials, np.clip(_share(mean, trials), 1e-12, 1 - 1e-12),
                _precision(state),
            ).sum()
        )
    positive = mean > 0
    if (y[~positive] > 0).any():
        return float("-inf")
    y, mu = y[positive], mean[positive]
    alpha = _fit_alpha_from_state(state)
    if state.family == "nb" and alpha > 1e-10:
        score = scipy_stats.nbinom.logpmf(y, 1 / alpha, 1 / (1 + alpha * mu))
    elif state.family == "nb1" and alpha > 1e-10:
        score = scipy_stats.nbinom.logpmf(y, mu / alpha, 1 / (1 + alpha))
    else:
        score = scipy_stats.poisson.logpmf(y, mu)
    return float(np.sum(score))


def _segment_parts(
    state: WarmStartState, work: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linear predictor at the mean coefficients, the varying columns, their SDs and the segments."""
    index, params = state.param_index, np.asarray(state.params, dtype=float)
    fixed = [str(name) for name in state.model_spec.fixed_names]
    grouped = [str(name) for name in state.model_spec.grouped_names]

    def columns(names: Sequence[str]) -> np.ndarray:
        return np.column_stack(
            [
                np.ones(len(work))
                if name == "__INTERCEPT__"
                else work[name].to_numpy(dtype=float)
                for name in names
            ]
            or [np.zeros((len(work), 0))]
        )

    beta = params[slice(*index["fixed"])]
    if len(beta) != len(fixed):
        raise RuntimeError("fixed coefficients do not match their names")
    varying = columns(grouped)
    eta = columns(fixed) @ beta + varying @ params[slice(*index["group_mean"])]
    eta = eta + work[_LOG_EXPOSURE].to_numpy(dtype=float)
    segments = work[state.manual_spec["group_id_col"]].to_numpy()
    return eta, varying, np.exp(params[slice(*index["group_sd"])]), segments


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
        if exposure_col == outcome_col:
            raise ValueError(
                f"exposure column {exposure_col!r} is the outcome column; "
                "the response cannot also be the exposure (self-prediction)"
            )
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
        # A zero-exposure row may legitimately have outcome zero.  Treat
        # identity as self-prediction only when the outcome has positive values.
        if (
            len(y)
            and np.any(y > 0)
            and np.allclose(exposure, y, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError(
                f"outcome {outcome_col!r} and exposure {exposure_col!r} are "
                "numerically identical; the response cannot be its own "
                "exposure (self-prediction)"
            )
        # An exposure that is an exact affine function of the observed outcome
        # is derived from that outcome.  Two distinct points always define a
        # line, so require at least three rows before flagging affine leakage.
        if (
            len(y) >= 3
            and float(np.std(y)) > 1e-12
            and float(np.std(exposure)) > 1e-12
        ):
            slope, intercept = np.polyfit(y, exposure, 1)
            if abs(float(slope)) > 1e-12:
                fitted_exposure = slope * y + intercept
                if np.allclose(
                    exposure, fitted_exposure, rtol=1e-9, atol=1e-12
                ):
                    raise ValueError(
                        f"exposure column {exposure_col!r} is an exact "
                        f"function of outcome {outcome_col!r}; an "
                        "outcome-derived exposure is not allowed"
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
    event_columns: Sequence[str] = (),
) -> dict[str, Any]:
    if temporal_spec.heterogeneity == "none":
        fixed = list(base_terms) + list(design_columns)
        grouped: list[str] = []
        random_terms: list[str] = []
    elif temporal_spec.heterogeneity in ("grouped", "segment_effects"):
        fixed = list(base_terms)
        grouped = [f"{column}:normal" for column in design_columns]
        random_terms = []
    elif temporal_spec.heterogeneity == "segment_event":
        varying = set(event_columns)
        fixed = list(base_terms) + [
            column for column in design_columns if column not in varying
        ]
        grouped = [
            f"{column}:normal" for column in design_columns if column in varying
        ]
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
    if temporal_spec.heterogeneity in ("segment_effects", "segment_event"):
        if segment_col is None:
            raise ValueError(
                f"{temporal_spec.heterogeneity} requires segment_col to be set"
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


def _cache_identity_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool, pd.Timestamp, np.datetime64)):
        return _json_safe(value)
    if isinstance(value, np.generic):
        return _json_safe(value)
    if isinstance(value, (pd.Series, pd.Index)):
        values = _json_safe(value.tolist())
        return {
            "length": int(len(value)),
            "value_hash": _stable_hash(values),
        }
    safe = _json_safe(value)
    if isinstance(safe, (list, tuple)) and len(safe) <= 16:
        return list(safe)
    return {"value_hash": _stable_hash(safe)}


def _slice_temporal_field(
    value: Any, positions: np.ndarray, n_total: int
) -> Any:
    if value is None or isinstance(value, (str, bytes)):
        return value
    if isinstance(value, pd.Series):
        if len(value) == n_total:
            return value.iloc[positions].reset_index(drop=True)
        return value
    if isinstance(value, pd.Index):
        if len(value) == n_total:
            return value.take(positions)
        return value
    if isinstance(value, np.ndarray):
        if value.ndim > 0 and value.shape[0] == n_total:
            return value[positions]
        return value
    if isinstance(value, (list, tuple)):
        if len(value) == n_total:
            return [value[int(index)] for index in positions]
        return value
    return value


def _slice_feature_provenance(
    provenance: Any, positions: np.ndarray, n_total: int
) -> Any:
    if provenance is None:
        return None
    records = normalise_feature_provenance(provenance)
    if not records:
        return provenance
    sliced: list[TemporalFeatureProvenance] = []
    for record in records:
        sliced.append(
            TemporalFeatureProvenance(
                feature_name=record.feature_name,
                observation_time=_slice_temporal_field(
                    record.observation_time, positions, n_total
                ),
                available_at=_slice_temporal_field(
                    record.available_at, positions, n_total
                ),
                forecast_issue_time=_slice_temporal_field(
                    record.forecast_issue_time, positions, n_total
                ),
                source_type=record.source_type,
            )
        )
    if isinstance(provenance, TemporalFeatureProvenance):
        return sliced[0]
    return sliced


def _validation_subset(
    forecast_issue_time: Any,
    feature_provenance: Any,
    positions: np.ndarray,
    n_total: int,
) -> tuple[Any, Any]:
    return (
        _slice_temporal_field(forecast_issue_time, positions, n_total),
        _slice_feature_provenance(feature_provenance, positions, n_total),
    )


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
    if state.family in SHARE_FAMILIES:
        trials = _trials(frame, exposure_col)
        eta = np.zeros(len(frame))
        for name, value in zip(state.model_spec.fixed_names, state.params):
            source = design.features if name in design.features else frame
            eta += value * (
                1.0
                if name == "__INTERCEPT__"
                else source[name].to_numpy(dtype=float)
            )
        prediction = trials / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        if not np.isfinite(prediction).all():
            raise RuntimeError("temporal model produced non-finite predictions")
        return prediction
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
    if (
        state.temporal_spec.heterogeneity == "segment_event"
        and state.model_spec.grouped_names
    ):
        eta, varying, sd, segments = _segment_parts(state, work)
        prediction = np.exp(
            eta + segment_log_mean(varying, segments, state.segment_effects, sd)
        )
        prediction[exposure == 0.0] = 0.0
        if not np.isfinite(prediction).all():
            raise RuntimeError("temporal model produced non-finite predictions")
        return prediction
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


_ORIGINAL_PREDICT_FROM_STATE = _predict_from_state


def _active_predict_from_state() -> Callable[..., np.ndarray]:
    """Return the active prediction hook, including a facade monkeypatch."""
    name = (
        f"{__package__}.temporal_families"
        if __package__
        else "temporal_families"
    )
    facade_hook = getattr(sys.modules.get(name), "_predict_from_state", None)
    if callable(facade_hook) and facade_hook is not _ORIGINAL_PREDICT_FROM_STATE:
        return facade_hook
    return _predict_from_state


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
    attempts = (
        (init_params, True, False),
        (None, False, False),
        (None, True, True),
    )
    for attempt, (attempt_init, attempt_prefit, fallback_slsqp) in enumerate(
        attempts, start=1
    ):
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
                _fallback_slsqp=fallback_slsqp,
            )
            return fit, attempt
        except Exception as fit_error:
            if attempt < len(attempts) and _is_convergence_failure(fit_error):
                # Retry once from a fresh non-prefit start, then use SLSQP as
                # a bounded fallback if LBFGS still stalls at max iterations.
                continue
            raise
    raise RuntimeError("temporal fit did not run")  # pragma: no cover


def _terms_matrix(frame: pd.DataFrame, terms: Sequence[Any]) -> tuple[list[str], np.ndarray]:
    names = [str(term).split(":")[0] for term in terms if term != "__INTERCEPT__"]
    columns = [frame[name].to_numpy(dtype=float) for name in names]
    return names, np.column_stack(columns or [np.zeros((len(frame), 0))])


def _summary(
    fit: Mapping[str, Any], n_obs: int, names: Sequence[str]
) -> dict[str, Any]:
    """Fit statistics, and ``coefficients``: name -> [estimate, standard error]."""
    n_params = len(fit["params"])
    errors = np.sqrt(np.maximum(np.diag(fit["cov"]), 0.0))
    return {
        "loglik": fit["loglik"],
        "num_parm": n_params,
        "n_obs": n_obs,
        "aic": 2 * n_params - 2 * fit["loglik"],
        "bic": float(np.log(n_obs) * n_params - 2 * fit["loglik"]),
        "coefficients": {
            name: [float(value), float(error)]
            for name, value, error in zip(names, fit["params"], errors)
        },
    }


def _fit_segment_event_model(
    frame: pd.DataFrame,
    manual_spec: Mapping[str, Any],
    outcome_col: str,
    family: str,
) -> dict[str, Any]:
    """Fit game effects that differ between segments, in the count engine's format."""
    fixed, X = _terms_matrix(frame, manual_spec["fixed_terms"])
    grouped, Z = _terms_matrix(frame, manual_spec["grouped_terms"])
    fit = fit_segment_model(
        frame[outcome_col], frame[_LOG_EXPOSURE],
        np.column_stack([np.ones(len(frame)), X]), Z,
        frame[manual_spec["group_id_col"]], family,
    )
    names, k = ("__INTERCEPT__", *fixed), len(fixed) + 1
    p, q = k + len(grouped), k + 2 * len(grouped)
    index: dict[str, Any] = {
        "fixed": (0, k), "group_mean": (k, p), "group_sd": (p, q),
        "total_params": len(fit["params"]),
    }
    if family in _NB_FAMILIES:
        index["dispersion"] = q
    return {
        "result": SimpleNamespace(params=fit["params"]),
        "spec": ModelSpec(
            Kf=k, Kr_ind=0, Kr_cor=0, Kg=len(grouped), Kh=0, model=family,
            fixed_names=names, grouped_names=tuple(grouped),
            grouped_dists=("normal",) * len(grouped),
        ),
        "param_index": index,
        "segment_effects": fit["segment_effects"],
        "summary": _summary(
            fit, len(frame),
            [*names, *grouped, *(f"log_sd:{name}" for name in grouped)],
        ),
    }


def _fit_share_model(
    frame: pd.DataFrame,
    manual_spec: Mapping[str, Any],
    outcome_col: str,
    trials_col: str,
    family: str,
) -> dict[str, Any]:
    """Fit a share model and describe it the way the count engine does."""
    terms, X = _terms_matrix(frame, manual_spec["fixed_terms"])
    names, k = ("__INTERCEPT__", *terms), len(terms) + 1
    fit = fit_share(
        np.column_stack([np.ones(len(frame)), X]),
        frame[outcome_col], frame[trials_col], family,
    )
    params = fit["params"]
    index: dict[str, Any] = {"fixed": (0, k), "total_params": len(params)}
    if family == "beta_binomial":
        index["log_precision"] = k
    return {
        "result": SimpleNamespace(params=params),
        "spec": ModelSpec(
            Kf=k, Kr_ind=0, Kr_cor=0, Kg=0, Kh=0, model=family, fixed_names=names
        ),
        "param_index": index,
        "summary": {
            **_summary(fit, fit["n_obs"], names),
            "precision": fit["precision"],
            "precision_at_limit": fit["precision_at_limit"],
        },
    }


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
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
    forecast_horizon: Any = None,
    test_forecast_issue_time: Any = _UNSET,
    test_feature_provenance: Any = _UNSET,
) -> _OutcomeFitResult:
    spec.validate()
    shares = family in SHARE_FAMILIES
    if family not in _COUNT_FAMILIES and not shares:
        raise ValueError(
            "family must be 'poisson', 'nb' or 'nb1' for counts, or "
            "'binomial' or 'beta_binomial' for shares"
        )
    if shares and spec.heterogeneity != "none":
        raise ValueError(
            f"family {family!r} supports heterogeneity='none' only; got "
            f"{spec.heterogeneity!r}"
        )
    train_frame = _name_ordinary_days(train_frame, design_config, fixture_col)
    if test_frame is not None:
        test_frame = _name_ordinary_days(test_frame, design_config, fixture_col)
    if outcome_col in base_terms:
        raise ValueError(
            f"outcome column {outcome_col!r} cannot also be a base term; "
            "this would self-predict the response"
        )
    if exposure_col is not None and exposure_col in base_terms:
        raise ValueError(
            f"exposure column {exposure_col!r} cannot also be a base term; "
            "exposure enters as the offset, not as a free predictor"
        )
    if shares:
        if outcome_col not in train_frame.columns:
            raise ValueError(f"frame is missing outcome column {outcome_col!r}")
        if exposure_col == outcome_col:
            raise ValueError("the outcome cannot also be the number of trials")
        exposure = _trials(train_frame, exposure_col)
        y = pd.to_numeric(train_frame[outcome_col], errors="raise").to_numpy(float)
        check_trials(y, exposure, outcome_col, str(exposure_col))
    else:
        y, exposure = _validate_outcome_and_exposure(
            train_frame, outcome_col, exposure_col, fork="fit"
        )
    design = build_temporal_design(
        train_frame,
        spec,
        design_config,
        baseline=None,
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        required_features=tuple(base_terms),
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
    design_signature = design.signature()
    provenance_metadata = design.metadata.get("feature_provenance")
    test_fingerprint = (
        _frame_fingerprint(test_frame, list(test_frame.columns))
        if test_frame is not None
        else "full-fit"
    )
    if fixture_col in train_frame.columns:
        train_fixtures = sorted(
            {
                str(value)
                for value in train_frame[fixture_col].dropna().unique().tolist()
            }
        )
    else:
        train_fixtures = []
    training_partition = {
        "n_rows": int(len(train_frame)),
        "fixture_ids": train_fixtures,
        "fingerprint": _stable_hash(
            [str(label) for label in train_frame.index.tolist()]
        ),
    }
    # ``information_snapshot`` fingerprints the validation/forecast frame
    # supplied with this fit.  Provenance metadata has a separate fingerprint
    # so changed feature availability always produces a distinct cache entry.
    cache_identity = {
        "model_specification": spec.canonical_payload(),
        "training_data_fingerprint": train_fingerprint,
        "training_partition": training_partition,
        "feature_transformation": {
            "design_config": design_config.to_dict(),
            "design_signature": design_signature,
        },
        "feature_provenance": (
            _stable_hash(provenance_metadata)
            if provenance_metadata is not None
            else None
        ),
        "forecast_issue_time": _cache_identity_value(forecast_issue_time),
        "forecast_horizon": _cache_identity_value(forecast_horizon),
        "likelihood_settings": {
            "family": family,
            "R": int(R),
            "outcome": outcome_col,
            "exposure": exposure_col or "none",
        },
        "software_version": _SOFTWARE_VERSION,
        "information_snapshot": test_fingerprint,
    }
    cache_payload = {
        "warm_context": warm_context,
        "cache_identity": cache_identity,
        "role": role,
    }
    cache_key = _stable_hash(cache_payload)
    if use_cache and history is not None:
        cached = history.get(cache_key)
        if cached is not None:
            # Cache hits reuse stored predictions; they do not call the
            # active prediction hook.  use_cache=False reruns the hook.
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
        event_columns=design.groups.get("event", ()),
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
    if warm_start and history is not None and not shares:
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
        "cache_identity": cache_identity,
        "forecast_issue_time": cache_identity["forecast_issue_time"],
        "forecast_horizon": cache_identity["forecast_horizon"],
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
        if shares:
            fit, fit_attempts = _fit_share_model(
                fit_frame, manual_spec, outcome_col, exposure_col, family
            ), 1
        elif spec.heterogeneity == "segment_event" and manual_spec["grouped_terms"]:
            fit, fit_attempts = _fit_segment_event_model(
                fit_frame, manual_spec, outcome_col, family
            ), 1
        else:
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
            segment_effects=dict(fit.get("segment_effects", {})),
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
            if shares:
                test_exposure = _trials(test_frame, exposure_col)
                test_y = pd.to_numeric(
                    test_frame[outcome_col], errors="raise"
                ).to_numpy(float)
                check_trials(test_y, test_exposure, outcome_col, str(exposure_col))
            else:
                test_y, test_exposure = _validate_outcome_and_exposure(
                    test_frame, outcome_col, exposure_col, fork="predict"
                )
            test_issue = (
                forecast_issue_time
                if test_forecast_issue_time is _UNSET
                else test_forecast_issue_time
            )
            test_provenance = (
                feature_provenance
                if test_feature_provenance is _UNSET
                else test_feature_provenance
            )
            test_design = build_temporal_design(
                test_frame,
                spec,
                design_config,
                baseline=design.baseline,
                drop_constant=False,
                check_rank=False,
                forecast_issue_time=test_issue,
                feature_provenance=test_provenance,
                required_features=tuple(base_terms),
            )
            prediction = _active_predict_from_state()(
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
            if shares:
                deviance = share_deviance(
                    test_y, test_exposure, _share(prediction, test_exposure)
                )
            else:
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
                "held_out_log_score": _log_score(
                    test_y, prediction, state, test_exposure
                ),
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
    forecast_issue_time: Any = None
    feature_provenance: Any = None
    forecast_horizon: Any = None

    def fit(
        self,
        train_frame: pd.DataFrame,
        *,
        spec: TemporalSpec,
        test_frame: Optional[pd.DataFrame] = None,
        fold_id: Optional[Hashable] = None,
        role: str,
        test_forecast_issue_time: Any = _UNSET,
        test_feature_provenance: Any = _UNSET,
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
            forecast_issue_time=self.forecast_issue_time,
            feature_provenance=self.feature_provenance,
            forecast_horizon=self.forecast_horizon,
            test_forecast_issue_time=test_forecast_issue_time,
            test_feature_provenance=test_feature_provenance,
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
        "held_out_log_score": float("nan"),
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
                "held_out_log_score": float(
                    sum(
                        float(entry.get("held_out_log_score", float("nan")))
                        for entry in fold_records
                    )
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
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
    forecast_horizon: Any = None,
) -> TemporalFittedModel:
    """Fit one temporal specification with the production count likelihood.

    When ``forecast_issue_time`` or ``feature_provenance`` is supplied, all
    model features must be available at the forecast issue time.
    """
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
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        forecast_horizon=forecast_horizon,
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
    min_improvement: Optional[float] = None,
    expand_neighbours: bool = False,
    strategy: str = "inventory",
    criterion: Optional[str] = None,
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
    forecast_horizon: Any = None,
    _default_specs_fn: Optional[Callable[..., list[TemporalSpec]]] = None,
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

    ``strategy="stepwise"`` searches instead of comparing a fixed list.  It
    starts from no temporal terms (or from ``specs``) and changes one decision
    at a time - the clock pattern, the weekday, the game pattern or an
    interaction - keeping the best change until none improves held-out
    prediction by more than ``min_improvement`` (2 by default here, so that
    noise in the held-out score adds no terms).  Coefficients that vary
    (heterogeneity) are then compared once for the patterns found.

    ``criterion``: ``"deviance"`` (the default for the inventory) or
    ``"log_score"``, the held-out log probability (the default for stepwise).
    Prefer the log score with a negative binomial: each candidate has its own
    dispersion, and a larger dispersion lowers the deviance by itself.

    Days without a game may be among the rows, see
    :class:`TemporalDesignConfig`; every fold then holds out both whole
    fixtures and whole days without a game.

    A cache hit reuses the stored fold predictions and fitted state without
    calling ``_predict_from_state``.  Pass ``use_cache=False`` or a fresh
    history to run a patched prediction hook on held-out predictions again.
    """
    cfg = design_config if design_config is not None else TemporalDesignConfig()
    default_specs = (
        default_temporal_specs
        if _default_specs_fn is None
        else _default_specs_fn
    )
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if min_improvement is None:
        min_improvement = 2.0 if strategy == "stepwise" else 1e-9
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
    if strategy not in ("inventory", "stepwise"):
        raise ValueError("strategy must be 'inventory' or 'stepwise'")
    criterion = criterion or (
        "log_score" if strategy == "stepwise" else "deviance"
    )
    if criterion not in ("deviance", "log_score"):
        raise ValueError("criterion must be 'deviance' or 'log_score'")
    frame = _name_ordinary_days(frame, cfg, fixture_col)
    if fixture_col not in frame.columns:
        raise ValueError(f"frame is missing fixture column {fixture_col!r}")
    if frame[fixture_col].isna().any():
        raise ValueError(f"fixture column {fixture_col!r} has missing values")
    if history is None:
        history = TemporalModelHistory()
    working = frame.reset_index(drop=True).copy()
    # Preserve original row labels for returned held-out predictions.
    original_index = frame.index.copy()
    if forecast_issue_time is not None or feature_provenance is not None:
        validate_temporal_features(
            feature_provenance,
            forecast_issue_time=forecast_issue_time,
            n_rows=len(working),
            required_features=tuple(base_terms),
        )
    ordinary = (
        no_game_rows(working, cfg)
        if cfg.relative_hour_col in working.columns
        else np.zeros(len(working), dtype=bool)
    )
    if folds is None and ordinary.any() and not ordinary.all():
        folds = _game_and_ordinary_folds(
            working, ordinary, fixture_col, int(n_splits), random_state
        )
    elif folds is None:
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
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        forecast_horizon=forecast_horizon,
    )

    if specs is None and strategy == "stepwise":
        candidate_specs = [
            TemporalSpec("none", calendar="none", event="none")
        ]
    elif specs is None:
        candidate_specs = default_specs(
            working,
            fixture_col=fixture_col,
            segment_col=segment_col,
            group_col=group_col,
            config=cfg,
        )
        if family in SHARE_FAMILIES:
            candidate_specs = [
                spec for spec in candidate_specs if spec.heterogeneity == "none"
            ]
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

    def admit(spec: TemporalSpec) -> bool:
        """Reject a specification that repeats an earlier one."""
        canonical = spec.canonical_hash()
        if canonical in seen_canonical:
            history.add_rejected(spec, "duplicate_canonical_spec")
            return False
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
            return False
        seen_canonical.add(canonical)
        seen_designs[model_signature] = canonical
        return True

    for spec in sorted(candidate_specs, key=lambda item: item.complexity_key()):
        if admit(spec):
            unique_specs.append(spec)
    if not unique_specs:
        raise ValueError(
            "No valid, non-duplicate temporal specifications remain."
        )

    candidate_summaries: list[dict[str, Any]] = []
    selected_predictions: dict[str, pd.Series] = {}
    candidate_frame_rows: list[dict[str, Any]] = []

    def evaluate(spec: TemporalSpec) -> dict[str, Any]:
        """Fit one specification on every training fold and score it."""
        fold_records: list[dict[str, Any]] = []
        fold_predictions: list[pd.Series] = []
        all_ok = True
        for fold in folds:
            train_frame = working.iloc[fold.train_positions].reset_index(drop=True)
            test_frame = working.iloc[fold.test_positions].reset_index(drop=True)
            # Keep original labels in predictions for the caller.
            test_labels = original_index.take(fold.test_positions)
            fold_context = fit_context
            test_issue_time: Any = _UNSET
            test_provenance: Any = _UNSET
            if (
                fit_context.forecast_issue_time is not None
                or fit_context.feature_provenance is not None
            ):
                n_total = len(working)
                train_issue, train_provenance = _validation_subset(
                    fit_context.forecast_issue_time,
                    fit_context.feature_provenance,
                    np.asarray(fold.train_positions, dtype=int),
                    n_total,
                )
                test_issue_time, test_provenance = _validation_subset(
                    fit_context.forecast_issue_time,
                    fit_context.feature_provenance,
                    np.asarray(fold.test_positions, dtype=int),
                    n_total,
                )
                fold_context = replace(
                    fit_context,
                    forecast_issue_time=train_issue,
                    feature_provenance=train_provenance,
                )
            record, state, _, predictions, _ = fold_context.fit(
                train_frame,
                test_frame=test_frame,
                spec=spec,
                fold_id=fold.fold_id,
                role="fold",
                test_forecast_issue_time=test_issue_time,
                test_feature_provenance=test_provenance,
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
                    "held_out_log_score",
                    "mean_bic",
                )
            }
        )
        return summary

    def loss(summary: Mapping[str, Any]) -> float:
        """Smaller is better; infinite when the candidate failed."""
        if summary["fit_status"] != "ok":
            return float("inf")
        value = (
            float(summary["held_out_deviance"])
            if criterion == "deviance"
            else -float(summary["held_out_log_score"])
        )
        return value if np.isfinite(value) else float("inf")

    evaluated = [(loss(evaluate(spec)), spec) for spec in unique_specs]
    if strategy == "stepwise":
        grouped_by = group_col or fixture_col
        allowed = {"none"}
        if family in _COUNT_FAMILIES:
            allowed.add("random_coefficients")
            if grouped_by in working and working[grouped_by].nunique() >= 8:
                allowed.add("grouped")
            if segment_col in working and working[segment_col].nunique() >= 2:
                allowed |= {"segment_effects", "segment_event"}
        best_loss, current = min(evaluated, key=lambda item: item[0])

        def best_change(varying: bool) -> Optional[tuple[float, TemporalSpec]]:
            """Score the neighbours of the current model."""
            step = []
            for proposal in temporal_neighbours(current):
                changes = proposal.heterogeneity != current.heterogeneity
                if (
                    changes != varying
                    or proposal.heterogeneity not in allowed
                    or proposal.canonical_hash() in seen_canonical
                ):
                    continue
                try:
                    fresh = admit(proposal)
                except ValueError:
                    continue  # needs a column that this panel lacks
                if fresh:
                    step.append((loss(evaluate(proposal)), proposal))
            return min(step, key=lambda item: item[0]) if step else None

        # The varying coefficients cost several times more to fit, so they
        # are compared once, for the time patterns that were found.
        for varying in (False, True):
            while True:
                change = best_change(varying)
                if change is None or not (
                    change[0] < best_loss - float(min_improvement)
                ):
                    break
                best_loss, current = change
                if varying:
                    break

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
        if np.isfinite(loss(item))
    ]
    if not finite_deviance:
        raise RuntimeError(
            f"No temporal candidate produced a finite held-out {criterion}."
        )
    best_deviance = min(loss(item) for item in finite_deviance)
    tolerance = float(min_improvement)
    eligible = [
        item
        for item in finite_deviance
        if loss(item) <= best_deviance + tolerance + 1e-12
    ]
    best = min(
        eligible,
        key=lambda item: (
            int(item["n_features"]),
            item["heterogeneity"] != "none",
            loss(item),
            item["spec_hash"],
        ),
    )
    selected_spec = TemporalSpec.from_dict(best["spec"])
    selected_hash = str(best["spec_hash"])
    selected_groups = dict(best.get("selected_groups", {}))
    selected_provenance: Optional[list[dict[str, Any]]] = None
    if forecast_issue_time is not None or feature_provenance is not None:
        selected_design_for_provenance = build_temporal_design(
            working,
            selected_spec,
            cfg,
            baseline=None,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            required_features=tuple(base_terms),
        )
        selected_provenance = selected_design_for_provenance.metadata.get(
            "feature_provenance"
        )
        best["feature_provenance"] = selected_provenance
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
        if selected_provenance is not None:
            final_design.metadata["feature_provenance"] = selected_provenance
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
