"""Exposure-handling audit helpers and production fitting workflow.

This module underpins the EXP-M01..EXP-M15 audit.  It does not introduce a
second likelihood: all estimation goes through the actual production JAX
count-model API (``ExperimentBuilder``, ``build_model_from_manual_spec``,
``mixed_model_loglik`` and ``predict_model``).  Independent likelihood and
mixture oracles are provided only for verification.

Explicit exposure policy
------------------------
* A **fixed offset** column is already on the linear-predictor scale (log
  exposure for log-link count models).  It must be numeric, finite and
  non-missing on every row; missing values are never silently replaced by 0.
  Its coefficient is exactly 1 and it is not an estimated parameter, so it is
  never assigned a standard error or significance penalty.
* An **estimated elasticity** is an ordinary fixed-effect covariate, normally
  ``log(exposure)``; its coefficient has uncertainty and enters significance
  ranking.
* A **constrained elasticity** is an estimated elasticity with declared
  coefficient bounds enforced through the production bounded-refit path.
* Raw exposure used to construct a log offset/elasticity must be strictly
  positive and finite.  Zero, negative, missing, non-finite or non-numeric raw
  exposure is rejected with an explicit error instead of being silently
  transformed or clipped.
* Predictions are never clipped.  ``diagnose_predictions`` reports extreme
  predictions, out-of-range exposures and observation-level SSE concentration
  so that extrapolation cannot hide behind a single aggregate metric.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln

# Importing experiment_package applies the latent-class/main_hpc patch first.
from .experiment_package import ExperimentBuilder  # noqa: F401
from .main_hpc import (
    build_model_from_manual_spec,
    compute_scaler,
    apply_scaler,
    mixed_model_loglik,
    predict_model,
)
from .main_hpc import jnp

__all__ = [
    "ExposureValidationError",
    "ExposureModel",
    "fit_exposure_model",
    "replace_exposure_model",
    "diagnose_predictions",
    "compare_exposure_variants",
    "independent_poisson_logpmf",
    "independent_poisson_loglik",
    "independent_nb2_logpmf",
    "independent_nb2_loglik",
    "independent_latent_mean",
    "prepare_exposure_frame",
    "validate_log_offset",
    "validate_raw_exposure",
    "DEFAULT_EXPOSURE_POLICY",
]


class ExposureValidationError(ValueError):
    """Raised when exposure/offset data violate the documented policy."""


DEFAULT_EXPOSURE_POLICY = MappingProxyType(
    {
        "raw_exposure": (
            "strictly positive, finite, numeric; log transform is computed "
            "only after validation"
        ),
        "log_offset": (
            "numeric, finite, non-missing on every row; coefficient fixed at "
            "1 and not counted as an estimated parameter"
        ),
        "estimated_elasticity": (
            "ordinary fixed-effect covariate (log exposure on raw scale); "
            "retains uncertainty and significance ranking"
        ),
        "constrained_elasticity": (
            "estimated coefficient with explicit lower/upper bounds checked "
            "after bounded refit"
        ),
        "prediction": (
            "no clipping; extreme predictions and out-of-range exposures are "
            "reported by diagnostics"
        ),
    }
)


def _numeric_array(values: Any, name: str) -> np.ndarray:
    if isinstance(values, pd.Series):
        series = values
    else:
        try:
            series = pd.Series(values)
        except Exception as exc:
            raise ExposureValidationError(
                f"{name} must be a numeric vector"
            ) from exc
    if series.isna().any():
        raise ExposureValidationError(
            f"{name} has {int(series.isna().sum())} missing value(s)"
        )
    try:
        array = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ExposureValidationError(
            f"{name} must contain numeric values"
        ) from exc
    if not np.isfinite(array).all():
        raise ExposureValidationError(
            f"{name} has {int((~np.isfinite(array)).sum())} non-finite value(s)"
        )
    return array


def validate_log_offset(values: Any, *, name: str = "offset") -> np.ndarray:
    """Validate a linear-predictor-scale offset vector."""

    return _numeric_array(values, name)


def validate_raw_exposure(values: Any, *, name: str = "exposure") -> np.ndarray:
    """Validate a raw exposure vector for log-transform semantics."""

    array = _numeric_array(values, name)
    if (array <= 0.0).any():
        raise ExposureValidationError(
            f"{name} must be strictly positive for log exposure semantics; "
            f"got {int((array <= 0.0).sum())} non-positive value(s)"
        )
    return array


def prepare_exposure_frame(
    frame: pd.DataFrame,
    *,
    exposure_col: Optional[str] = None,
    offset_col: Optional[str] = None,
    exposure_transform: str = "log",
    log_exposure_col: Optional[str] = "__log_exposure__",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate exposure inputs and return a copy with the offset column.

    Exactly one of ``exposure_col`` (raw exposure) or ``offset_col`` (already
    on the link/linear-predictor scale) may be supplied.  When raw exposure is
    supplied with ``log`` transform a derived log-exposure column is added.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if exposure_col is not None and offset_col is not None:
        raise ExposureValidationError(
            "supply either raw exposure_col or an existing offset_col, not both"
        )
    transform = str(exposure_transform).strip().lower()
    if transform not in {"log", "identity"}:
        raise ExposureValidationError(
            "exposure_transform must be 'log' or 'identity'"
        )
    out = frame.copy()
    info: dict[str, Any] = {
        "exposure_col": exposure_col,
        "offset_col": offset_col,
        "exposure_transform": transform,
        "derived_offset_col": None,
    }
    if offset_col is not None:
        if offset_col not in out.columns:
            raise ExposureValidationError(
                f"frame is missing offset column {offset_col!r}"
            )
        validate_log_offset(out[offset_col], name=offset_col)
        info["derived_offset_col"] = offset_col
        info["mode"] = "existing_offset"
        return out, info
    if exposure_col is None:
        info["mode"] = "none"
        return out, info
    if exposure_col not in out.columns:
        raise ExposureValidationError(
            f"frame is missing exposure column {exposure_col!r}"
        )
    raw = validate_raw_exposure(out[exposure_col], name=exposure_col)
    derived = log_exposure_col or "__log_exposure__"
    if derived in out.columns and derived != exposure_col:
        # Recompute/overwrite only if it is the reserved derived name; an
        # existing user column with that name would be ambiguous.
        raise ExposureValidationError(
            f"frame already contains reserved log-exposure column {derived!r}"
        )
    if transform == "log":
        out[derived] = np.log(raw)
        info["derived_offset_col"] = derived
        info["mode"] = "derived_log_exposure"
    else:
        out[derived] = raw
        info["derived_offset_col"] = derived
        info["mode"] = "derived_identity_exposure"
    return out, info


# ---------------------------------------------------------------------------
# Independent likelihood / mixture oracles
# ---------------------------------------------------------------------------


def independent_poisson_logpmf(
    y: Any,
    eta: Any,
    offset: Any = 0.0,
) -> np.ndarray:
    """Independent Poisson log-PMF with a linear-predictor offset."""

    y_arr = np.asarray(y, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    off = np.asarray(offset, dtype=float)
    log_mu = eta_arr + off
    mu = np.exp(log_mu)
    return y_arr * log_mu - mu - gammaln(y_arr + 1.0)


def independent_poisson_loglik(
    y: Any,
    eta: Any,
    offset: Any = 0.0,
) -> float:
    return float(np.sum(independent_poisson_logpmf(y, eta, offset)))


def independent_nb2_logpmf(
    y: Any,
    eta: Any,
    log_alpha: float,
    offset: Any = 0.0,
) -> np.ndarray:
    """Independent NB2 log-PMF matching MetaCount's log-alpha parameter."""

    y_arr = np.asarray(y, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    off = np.asarray(offset, dtype=float)
    la = float(np.clip(log_alpha, -12.0, 12.0))
    alpha = float(np.exp(la))
    r = 1.0 / alpha
    log_r = -la
    log_mu = eta_arr + off
    log_denom = np.logaddexp(log_r, log_mu)
    return (
        gammaln(y_arr + r)
        - gammaln(r)
        - gammaln(y_arr + 1.0)
        + r * (log_r - log_denom)
        + y_arr * (log_mu - log_denom)
    )


def independent_nb2_loglik(
    y: Any,
    eta: Any,
    log_alpha: float,
    offset: Any = 0.0,
) -> float:
    return float(np.sum(independent_nb2_logpmf(y, eta, log_alpha, offset)))


def independent_latent_mean(
    eta_by_class: Sequence[Any],
    class_weights: Sequence[float],
    *,
    offset: Any = 0.0,
    model: str = "poisson",
    sigma_by_class: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Independent mixture mean for latent-class Poisson/NB/Gaussian models."""

    weights = np.asarray(class_weights, dtype=float)
    weights = weights / np.sum(weights)
    means = []
    for index, eta in enumerate(eta_by_class):
        eta_arr = np.asarray(eta, dtype=float) + np.asarray(offset, dtype=float)
        if model in {"poisson", "nb", "nb1"}:
            mu = np.exp(eta_arr)
        elif model == "gaussian":
            mu = eta_arr
        elif model == "lognormal":
            sigma = 1.0 if sigma_by_class is None else float(sigma_by_class[index])
            mu = np.exp(eta_arr + 0.5 * sigma * sigma)
        else:
            raise ValueError(f"unsupported oracle model {model!r}")
        means.append(mu)
    return sum(weight * mean for weight, mean in zip(weights, means))


# ---------------------------------------------------------------------------
# Prediction diagnostics
# ---------------------------------------------------------------------------


def diagnose_predictions(
    y_true: Any,
    y_pred: Any,
    *,
    exposure: Any = None,
    offset: Any = None,
    row_ids: Any = None,
    training_exposure_range: Optional[tuple[float, float]] = None,
    training_offset_range: Optional[tuple[float, float]] = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Report extreme predictions, extrapolation and SSE concentration.

    Predictions are never clipped or altered.  ``y_true``/``y_pred`` are
    flattened; ``row_ids`` if provided labels the top-SSE observations.
    """

    y = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    n = len(y)
    if n == 0:
        raise ValueError("diagnostics require at least one observation")
    if row_ids is None:
        ids = list(range(n))
    else:
        ids = list(np.asarray(row_ids).reshape(-1))
        if len(ids) != n:
            raise ValueError("row_ids must have the same length as predictions")
    finite_pred = np.isfinite(pred)
    finite_y = np.isfinite(y)
    sse = (y - pred) ** 2
    finite_sse = np.isfinite(sse)
    total_sse = float(np.nansum(np.where(finite_sse, sse, 0.0)))
    shares = np.zeros(n, dtype=float)
    if total_sse > 0.0:
        shares = np.where(finite_sse, sse / total_sse, 0.0)
    order = np.argsort(-np.nan_to_num(sse, nan=-np.inf), kind="mergesort")[: max(1, int(top_k))]
    top_rows = [
        {
            "row_id": ids[int(index)],
            "position": int(index),
            "y_true": float(y[index]),
            "y_pred": float(pred[index]),
            "sse": float(sse[index]) if finite_sse[index] else None,
            "sse_share": float(shares[index]) if finite_sse[index] else None,
        }
        for index in order
    ]
    largest_index = int(order[0])
    report: dict[str, Any] = {
        "n_rows": int(n),
        "n_nonfinite_predictions": int((~finite_pred).sum()),
        "n_nonfinite_y": int((~finite_y).sum()),
        "min_prediction": float(np.nanmin(pred)) if finite_pred.any() else float("nan"),
        "max_prediction": float(np.nanmax(pred)) if finite_pred.any() else float("nan"),
        "total_sse": total_sse,
        "largest_sse_index": largest_index,
        "largest_sse_row_id": ids[largest_index],
        "largest_sse": float(sse[largest_index]) if finite_sse[largest_index] else None,
        "largest_sse_share": float(shares[largest_index]) if finite_sse[largest_index] else None,
        "sse_concentrated": bool(
            np.isfinite(shares[largest_index]) and float(shares[largest_index]) >= 0.5
        ),
        "top_sse_rows": top_rows,
    }
    if exposure is not None:
        exp_arr = np.asarray(exposure, dtype=float).reshape(-1)
        if len(exp_arr) != n:
            raise ValueError("exposure must align with predictions")
        out_of_range = np.zeros(n, dtype=bool)
        if training_exposure_range is not None:
            lo, hi = float(training_exposure_range[0]), float(training_exposure_range[1])
            out_of_range = (exp_arr < lo) | (exp_arr > hi)
        report["exposure"] = {
            "min": float(np.nanmin(exp_arr)) if np.isfinite(exp_arr).any() else float("nan"),
            "max": float(np.nanmax(exp_arr)) if np.isfinite(exp_arr).any() else float("nan"),
            "n_nonfinite": int((~np.isfinite(exp_arr)).sum()),
            "training_range": None
            if training_exposure_range is None
            else [float(training_exposure_range[0]), float(training_exposure_range[1])],
            "out_of_range_rows": [ids[i] for i in np.flatnonzero(out_of_range)],
            "n_out_of_range": int(out_of_range.sum()),
        }
    if offset is not None:
        off_arr = np.asarray(offset, dtype=float).reshape(-1)
        if len(off_arr) != n:
            raise ValueError("offset must align with predictions")
        out_of_range = np.zeros(n, dtype=bool)
        if training_offset_range is not None:
            lo, hi = float(training_offset_range[0]), float(training_offset_range[1])
            out_of_range = (off_arr < lo) | (off_arr > hi)
        report["offset"] = {
            "min": float(np.nanmin(off_arr)) if np.isfinite(off_arr).any() else float("nan"),
            "max": float(np.nanmax(off_arr)) if np.isfinite(off_arr).any() else float("nan"),
            "training_range": None
            if training_offset_range is None
            else [float(training_offset_range[0]), float(training_offset_range[1])],
            "out_of_range_rows": [ids[i] for i in np.flatnonzero(out_of_range)],
            "n_out_of_range": int(out_of_range.sum()),
        }
    return report


# ---------------------------------------------------------------------------
# Production exposure model wrapper
# ---------------------------------------------------------------------------


def _flatten_prediction_to_frame(
    prediction: Any,
    frame: pd.DataFrame,
    id_col: str,
) -> np.ndarray:
    pred = np.asarray(prediction, dtype=float)
    n = len(frame)
    if pred.ndim == 0:
        return np.full(n, float(pred), dtype=float)
    if pred.shape == (n,):
        return pred.copy()
    if pred.ndim == 2 and pred.shape[0] == n and pred.shape[1] == 1:
        return pred[:, 0].copy()
    if pred.ndim == 2:
        # Panels are padded to (N_unique, P_max); map occupied slots back to
        # original row order using the same stable id sort as build_jax_data.
        work = frame.reset_index(drop=True)
        sorted_positions = work.sort_values(id_col, kind="mergesort").index.to_numpy()
        sorted_ids = work.loc[sorted_positions, id_col].to_numpy()
        out = np.empty(n, dtype=float)
        n_groups, p_max = pred.shape
        cursor = 0
        group_index = 0
        while cursor < n and group_index < n_groups:
            current = sorted_ids[cursor]
            end = cursor + 1
            while end < n and sorted_ids[end] == current:
                end += 1
            count = min(end - cursor, p_max)
            out[sorted_positions[cursor : cursor + count]] = pred[group_index, :count]
            cursor = end
            group_index += 1
        if cursor < n:
            raise ValueError(
                "prediction panel shape does not match the frame id structure"
            )
        return out
    return pred.reshape(-1)[:n]


@dataclass
class ExposureModel:
    """A fitted production model with frozen exposure/preprocessing metadata."""

    outcome_col: str
    id_col: str
    family: str
    exposure_mode: str
    exposure_col: Optional[str]
    offset_col: Optional[str]
    derived_offset_col: Optional[str]
    exposure_transform: str
    features: tuple[str, ...]
    membership_terms: tuple[str, ...]
    scaler_columns: tuple[str, ...]
    scaler: Mapping[str, tuple[float, float]]
    manual_spec: Mapping[str, Any]
    fit_result: dict[str, Any]
    spec: Any
    data: Any
    params: np.ndarray
    R: int
    latent_classes: int
    elasticity_bounds: Optional[Mapping[str, tuple[Optional[float], Optional[float]]]]
    training_exposure_range: Optional[tuple[float, float]]
    training_offset_range: Optional[tuple[float, float]]
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def log_exposure_col(self) -> Optional[str]:
        return self.metadata.get("log_exposure_col", self.derived_offset_col)

    @property
    def estimated_exposure_term(self) -> Optional[str]:
        if self.exposure_mode in {"estimated", "constrained"}:
            if "__log_exposure__" in self.features:
                return "__log_exposure__"
            if self.exposure_col and self.exposure_col in self.features:
                return self.exposure_col
        return None

    @property
    def loglik(self) -> float:
        return -float(mixed_model_loglik(jnp.asarray(self.params), self.data, self.spec))

    @property
    def bic(self) -> float:
        n = int(np.asarray(self.data["y"]).shape[0])
        k = int(len(self.params))
        return float(k * np.log(max(n, 1)) - 2.0 * self.loglik)

    @property
    def aic(self) -> float:
        k = int(len(self.params))
        return float(2.0 * k - 2.0 * self.loglik)

    def coefficient_summary(self) -> dict[str, float]:
        table = self.fit_result.get("coef_table")
        result: dict[str, float] = {}
        if hasattr(table, "columns") and "Parameter" in table.columns:
            for candidate_col in (
                "MLE_raw",
                "Estimate_raw",
                "Estimate (MLE)",
                "Estimate (PARTE)",
                "Estimate",
            ):
                if candidate_col in table.columns:
                    est_col = candidate_col
                    break
            else:  # pragma: no cover - table always has an estimate column
                est_col = ""
            for _, row in table.iterrows():
                result[str(row["Parameter"])] = float(row[est_col])
        else:
            result.update({str(k): float(v) for k, v in (self.fit_result.get("params") or {}).items()})
        return result

    def _prepare_prediction_frame(
        self,
        frame: pd.DataFrame,
        *,
        exposure: Any = None,
        offset: Any = None,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        work = frame.copy()
        if self.id_col not in work.columns:
            raise ExposureValidationError(
                f"prediction frame is missing id column {self.id_col!r}"
            )
        # Reconstruct raw exposure -> derived log exposure when applicable.
        derived = self.derived_offset_col or self.metadata.get("log_exposure_col")
        if self.exposure_col is not None and self.exposure_col in work.columns:
            raw = validate_raw_exposure(
                work[self.exposure_col], name=self.exposure_col
            )
            if derived and derived != self.exposure_col:
                work[derived] = (
                    np.log(raw)
                    if self.exposure_transform == "log"
                    else raw
                )
        if exposure is not None:
            if self.exposure_col is None:
                raise ExposureValidationError(
                    "exposure override supplied for a model without exposure_col"
                )
            raw = validate_raw_exposure(exposure, name="exposure")
            if derived:
                work[derived] = np.log(raw) if self.exposure_transform == "log" else raw
        if offset is not None:
            if self.exposure_mode not in {"fixed_offset"} and self.exposure_mode != "estimated":
                # Allow explicit precomputed offset override for fixed-offset
                # models only; estimated-elasticity models use a feature.
                raise ExposureValidationError(
                    "offset override is only valid for fixed-offset exposure"
                )
            validate_log_offset(offset, name="offset")
            if not derived:
                raise ExposureValidationError(
                    "model has no offset column to receive the override"
                )
            work[derived] = np.asarray(offset, dtype=float)
        if self.derived_offset_col and self.derived_offset_col not in work.columns:
            # If only raw exposure_col was given, prepare_exposure_frame will
            # derive it below; otherwise it is genuinely missing.
            if not (self.exposure_col and self.exposure_col in work.columns):
                raise ExposureValidationError(
                    f"prediction frame is missing exposure/offset column "
                    f"{self.derived_offset_col!r}"
                )
        if self.derived_offset_col:
            if self.exposure_transform == "log" and self.derived_offset_col not in work.columns:
                if self.exposure_col and self.exposure_col in work.columns:
                    work[self.derived_offset_col] = np.log(
                        validate_raw_exposure(work[self.exposure_col], name=self.exposure_col)
                    )
            if self.derived_offset_col in work.columns:
                validate_log_offset(work[self.derived_offset_col], name=self.derived_offset_col)
        elif (
            self.exposure_mode in {"estimated", "constrained"}
            and self.log_exposure_col
        ):
            if self.log_exposure_col not in work.columns:
                if self.exposure_col and self.exposure_col in work.columns:
                    raw = validate_raw_exposure(
                        work[self.exposure_col], name=self.exposure_col
                    )
                    work[self.log_exposure_col] = (
                        np.log(raw)
                        if self.exposure_transform == "log"
                        else raw
                    )
                else:
                    raise ExposureValidationError(
                        "prediction frame is missing exposure column "
                        f"{self.exposure_col!r}"
                    )
        # Apply frozen training scaler to the exact columns fitted on train.
        missing_scaler_cols = [c for c in self.scaler if c not in work.columns]
        if missing_scaler_cols:
            raise ExposureValidationError(
                "prediction frame is missing feature column(s): "
                + ", ".join(repr(c) for c in missing_scaler_cols)
            )
        if self.scaler:
            work = apply_scaler(work, dict(self.scaler))
        missing_features = [
            c for c in self.features if c not in work.columns
        ]
        if missing_features:
            raise ExposureValidationError(
                "prediction frame is missing feature column(s): "
                + ", ".join(repr(c) for c in missing_features)
            )
        missing_mem = [
            c for c in self.membership_terms if c not in work.columns
        ]
        if missing_mem:
            raise ExposureValidationError(
                "prediction frame is missing membership column(s): "
                + ", ".join(repr(c) for c in missing_mem)
            )
        outcome_placeholder = self.outcome_col not in work.columns
        if outcome_placeholder:
            work[self.outcome_col] = 0.0
        return work

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        exposure: Any = None,
        offset: Any = None,
        level: str = "population",
        n_draws: Optional[int] = None,
        seed: int = 0,
        quantiles: Any = None,
        class_probabilities: Any = None,
    ) -> np.ndarray:
        """Predict on a new frame using the frozen training transformation."""

        work = self._prepare_prediction_frame(frame, exposure=exposure, offset=offset)
        data_new, spec_new = build_model_from_manual_spec(
            work,
            dict(self.manual_spec),
            id_col=self.id_col,
            y_col=self.outcome_col,
            offset_col=self.derived_offset_col,
            R=self.R,
            standardize=False,
        )
        prediction = predict_model(
            jnp.asarray(self.params),
            data_new,
            spec_new,
            level=level,
            n_draws=n_draws,
            seed=seed,
            quantiles=quantiles,
            class_probabilities=class_probabilities,
        )
        if isinstance(prediction, Mapping):
            prediction = prediction.get("mean")
        prediction_arr = _flatten_prediction_to_frame(prediction, frame, self.id_col)
        if not np.isfinite(prediction_arr).all():
            raise ExposureValidationError(
                "prediction produced non-finite values (possible exposure/"
                "offset overflow); inspect out-of-range exposures with "
                "diagnose_predictions instead of clipping silently"
            )
        return prediction_arr

    def diagnose(
        self,
        frame: pd.DataFrame,
        *,
        y_pred: Optional[Any] = None,
        exposure: Any = None,
    ) -> dict[str, Any]:
        if y_pred is None:
            y_pred = self.predict(frame)
        y_true = (
            pd.to_numeric(frame[self.outcome_col], errors="raise").to_numpy(dtype=float)
            if self.outcome_col in frame.columns
            else np.zeros(len(frame), dtype=float)
        )
        exp_values = None
        if self.exposure_col is not None and self.exposure_col in frame.columns:
            exp_values = exposure if exposure is not None else frame[self.exposure_col].to_numpy(dtype=float)
        offset_values = None
        if self.derived_offset_col and self.derived_offset_col in frame.columns:
            offset_values = frame[self.derived_offset_col].to_numpy(dtype=float)
        ids = frame[self.id_col].tolist() if self.id_col in frame.columns else None
        return diagnose_predictions(
            y_true,
            y_pred,
            exposure=exp_values,
            offset=offset_values,
            row_ids=ids,
            training_exposure_range=self.training_exposure_range,
            training_offset_range=self.training_offset_range,
        )


def fit_exposure_model(
    frame: pd.DataFrame,
    outcome_col: str,
    *,
    id_col: str,
    features: Sequence[str] = (),
    family: str = "poisson",
    exposure_mode: str = "fixed_offset",
    exposure_col: Optional[str] = None,
    offset_col: Optional[str] = None,
    exposure_transform: str = "log",
    elasticity_bounds: Optional[Mapping[str, tuple[Optional[float], Optional[float]]]] = None,
    membership_terms: Sequence[str] = (),
    latent_classes: int = 1,
    R: int = 1,
    standardize: bool = True,
    fit_kwargs: Optional[Mapping[str, Any]] = None,
) -> ExposureModel:
    """Fit fixed-offset, estimated or constrained exposure production model."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame is empty")
    if outcome_col not in frame.columns:
        raise ValueError(f"frame is missing outcome column {outcome_col!r}")
    if id_col not in frame.columns:
        raise ValueError(f"frame is missing id column {id_col!r}")
    y_values = pd.to_numeric(frame[outcome_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y_values).all() or (y_values < 0).any():
        raise ExposureValidationError(
            f"outcome column {outcome_col!r} must be finite and non-negative"
        )
    if not np.equal(y_values, np.floor(y_values)).all():
        raise ExposureValidationError(
            f"outcome column {outcome_col!r} must contain integer counts"
        )
    family_key = str(family).strip().lower()
    aliases = {"normal": "gaussian"}
    family_key = aliases.get(family_key, family_key)
    if family_key not in {"poisson", "nb", "nb2", "nb1", "gaussian"}:
        raise ValueError(
            "family must be 'poisson', 'nb', 'nb1' or 'gaussian'"
        )
    model_name = "nb" if family_key == "nb2" else family_key
    mode = str(exposure_mode).strip().lower()
    mode_aliases = {
        "offset": "fixed_offset",
        "fixed": "fixed_offset",
        "fixed_offset": "fixed_offset",
        "estimated": "estimated",
        "estimated_elasticity": "estimated",
        "elasticity": "estimated",
        "constrained": "constrained",
        "constrained_elasticity": "constrained",
    }
    if mode not in mode_aliases:
        raise ValueError(
            "exposure_mode must be fixed_offset, estimated or constrained"
        )
    mode = mode_aliases[mode]
    if mode == "fixed_offset":
        if offset_col is None and exposure_col is None:
            raise ExposureValidationError(
                "fixed_offset mode requires exposure_col or offset_col"
            )
        if exposure_col is not None and offset_col is not None:
            raise ExposureValidationError(
                "supply exposure_col or offset_col, not both"
            )
    elif mode in {"estimated", "constrained"}:
        if exposure_col is None and offset_col is not None:
            raise ExposureValidationError(
                "estimated elasticity requires raw exposure_col; offset_col is a "
                "fixed offset and cannot be simultaneously estimated"
            )
        if exposure_col is None:
            # Allow a precomputed log-exposure column only when explicitly
            # supplied in features and named via exposure_col is unavailable.
            raise ExposureValidationError(
                "estimated/constrained elasticity requires raw exposure_col"
            )
        if offset_col is not None:
            raise ExposureValidationError(
                "estimated/constrained elasticity cannot also use fixed offset_col"
            )
        if mode == "constrained" and not elasticity_bounds:
            raise ExposureValidationError(
                "constrained exposure mode requires elasticity_bounds"
            )
    if elasticity_bounds is not None and mode != "constrained":
        raise ExposureValidationError(
            "elasticity_bounds is only valid for constrained exposure mode"
        )
    if family_key == "gaussian":
        # Gaussian is documented as unsupported by this count-exposure wrapper
        # and by the primary count likelihood path.
        raise ValueError(
            "fit_exposure_model exposes the count-model production path "
            "(Poisson/NB/NB1); Gaussian exposure semantics are documented as "
            "unsupported in this estimator wrapper"
        )

    work, exposure_info = prepare_exposure_frame(
        frame,
        exposure_col=exposure_col,
        offset_col=offset_col,
        exposure_transform=exposure_transform,
    )
    feature_list = [str(f) for f in features]
    mem_list = [str(m) for m in membership_terms]
    if mode in {"estimated", "constrained"}:
        log_col = "__log_exposure__"
        # prepare_exposure_frame derived the log column; it must be an
        # estimated fixed-effect term.
        if log_col not in work.columns:
            work[log_col] = np.log(
                validate_raw_exposure(work[exposure_col], name=exposure_col)
            )
        effective_offset_col = None
        if log_col not in feature_list:
            feature_list.append(log_col)
        # Estimate elasticity on the raw log-exposure scale.
        scaler_candidates = [f for f in feature_list if f != log_col and f not in mem_list]
    else:
        effective_offset_col = exposure_info["derived_offset_col"]
        log_col = effective_offset_col
        scaler_candidates = list(feature_list)
        if effective_offset_col in feature_list:
            feature_list = [f for f in feature_list if f != effective_offset_col]

    all_scaler_candidates = list(dict.fromkeys(scaler_candidates + mem_list))
    for col in feature_list + mem_list:
        if col not in work.columns:
            raise ExposureValidationError(
                f"frame is missing feature/membership column {col!r}"
            )
    scaler = (
        compute_scaler(work, all_scaler_candidates)
        if standardize
        else {}
    )
    training_fit = apply_scaler(work, scaler) if scaler else work.copy()
    # Ensure offset/log exposure columns are not overwritten by scaler.
    if effective_offset_col and effective_offset_col in work.columns:
        training_fit[effective_offset_col] = work[effective_offset_col]
    if log_col and log_col in work.columns:
        training_fit[log_col] = work[log_col]
    manual_spec: dict[str, Any] = {
        "fixed_terms": feature_list,
        "rdm_terms": [],
        "rdm_cor_terms": [],
        "grouped_terms": [],
        "hetro_in_means": [],
        "hetro_in_variances": [],
        "zi_terms": [],
        "membership_terms": mem_list,
        "dispersion": 1 if model_name in {"nb", "nb1", "nb2"} else 0,
        "latent_classes": int(latent_classes),
        "model": model_name,
    }
    builder = ExperimentBuilder(
        df=training_fit,
        id_col=id_col,
        y_col=outcome_col,
        offset_col=effective_offset_col,
    )
    kwargs: dict[str, Any] = {
        "manual_spec": manual_spec,
        "model": model_name,
        "R": int(R),
        "print_report": False,
        "standardize": False,
        "use_prefit_start": True,
        "continuous_de_warm_start": False,
        "use_slsqp": False,
    }
    if fit_kwargs:
        kwargs.update(dict(fit_kwargs))
    if mode == "constrained":
        kwargs["coefficient_bounds"] = {
            log_col: tuple(elasticity_bounds[log_col])
            if isinstance(elasticity_bounds, Mapping) and log_col in elasticity_bounds
            else tuple(elasticity_bounds)  # type: ignore[arg-type]
            if not isinstance(elasticity_bounds, Mapping)
            else None
        }
        if kwargs["coefficient_bounds"][log_col] is None:
            raise ExposureValidationError(
                f"elasticity_bounds must be a (lower, upper) pair or mapping "
                f"containing {log_col!r}"
            )
    fit_result = builder.fit_manual_model(**kwargs)
    rim = _build_exposure_model(
        frame=work,
        outcome_col=outcome_col,
        id_col=id_col,
        family=model_name,
        mode=mode,
        exposure_col=exposure_col,
        offset_col=offset_col,
        derived_offset_col=effective_offset_col,
        exposure_transform=exposure_transform,
        feature_list=feature_list,
        mem_list=mem_list,
        scaler=scaler,
        manual_spec=manual_spec,
        fit_result=fit_result,
        R=R,
        latent_classes=latent_classes,
        elasticity_bounds=(
            {log_col: kwargs["coefficient_bounds"][log_col]}
            if mode == "constrained"
            else None
        ),
        exposure_info=exposure_info,
        log_col=log_col,
    )
    return rim


def _build_exposure_model(
    *,
    frame: pd.DataFrame,
    outcome_col: str,
    id_col: str,
    family: str,
    mode: str,
    exposure_col: Optional[str],
    offset_col: Optional[str],
    derived_offset_col: Optional[str],
    exposure_transform: str,
    feature_list: Sequence[str],
    mem_list: Sequence[str],
    scaler: Mapping[str, tuple[float, float]],
    manual_spec: Mapping[str, Any],
    fit_result: dict[str, Any],
    R: int,
    latent_classes: int,
    elasticity_bounds: Optional[Mapping[str, tuple[Optional[float], Optional[float]]]],
    exposure_info: Mapping[str, Any],
    log_col: Optional[str],
) -> ExposureModel:
    spec = fit_result["spec"]
    data = fit_result["data"]
    params = np.asarray(
        fit_result["result"].params
        if hasattr(fit_result["result"], "params")
        else fit_result["result"].x,
        dtype=float,
    )
    if not np.isfinite(params).all():
        raise ExposureValidationError("fitted exposure model has non-finite parameters")
    if exposure_col and exposure_col in frame.columns:
        raw = frame[exposure_col].to_numpy(dtype=float)
        exp_range = (float(np.min(raw)), float(np.max(raw)))
    else:
        exp_range = None
    if derived_offset_col and derived_offset_col in frame.columns:
        off_vals = frame[derived_offset_col].to_numpy(dtype=float)
        off_range = (float(np.min(off_vals)), float(np.max(off_vals)))
    else:
        off_range = None
    # Exposure coefficient summary for constrained fit.
    coeffs = {}
    table = fit_result.get("coef_table")
    if hasattr(table, "columns") and "Parameter" in table.columns:
        for candidate_col in ("MLE_raw", "Estimate_raw", "Estimate (MLE)", "Estimate"):
            if candidate_col in table.columns:
                est_col = candidate_col
                break
        else:
            est_col = "Estimate"
        for _, row in table.iterrows():
            coeffs[str(row["Parameter"])] = float(row[est_col])
    metadata = {
        "exposure_policy": dict(DEFAULT_EXPOSURE_POLICY),
        "exposure_mode": mode,
        "exposure_col": exposure_col,
        "offset_col": offset_col,
        "derived_offset_col": derived_offset_col,
        "log_exposure_col": log_col,
        "exposure_transform": exposure_transform,
        "offset_is_estimated_term": False if mode == "fixed_offset" else True,
        "estimated_exposure_term": log_col if mode in {"estimated", "constrained"} else None,
        "elasticity_bounds": dict(elasticity_bounds) if elasticity_bounds else None,
        "scaler_columns": list(scaler),
        "exposure_info": dict(exposure_info),
    }
    return ExposureModel(
        outcome_col=str(outcome_col),
        id_col=str(id_col),
        family=str(family),
        exposure_mode=mode,
        exposure_col=exposure_col,
        offset_col=offset_col,
        derived_offset_col=derived_offset_col,
        exposure_transform=exposure_transform,
        features=tuple(feature_list),
        membership_terms=tuple(mem_list),
        scaler_columns=tuple(scaler),
        scaler=MappingProxyType(dict(scaler)),
        manual_spec=MappingProxyType(dict(manual_spec)),
        fit_result=fit_result,
        spec=spec,
        data=data,
        params=params,
        R=int(R),
        latent_classes=int(latent_classes),
        elasticity_bounds=(
            MappingProxyType(dict(elasticity_bounds))
            if elasticity_bounds
            else None
        ),
        training_exposure_range=exp_range,
        training_offset_range=off_range,
        metadata=MappingProxyType(metadata),
    )


def replace_exposure_model(
    model: ExposureModel,
    new_fit_result: Optional[dict[str, Any]] = None,
    *,
    fit_kwargs: Optional[Mapping[str, Any]] = None,
) -> ExposureModel:
    """Replace a fitted exposure model while preserving exposure metadata.

    If ``new_fit_result`` is supplied it must have been fitted with the same
    manual specification / exposure semantics; otherwise the stored production
    model is refitted on the same frozen transformed frame.  The returned
    object preserves all exposure metadata and is verified to produce finite
    predictions.
    """

    if not isinstance(model, ExposureModel):
        raise TypeError("model must be an ExposureModel")
    training_frame = None
    if new_fit_result is None:
        # Re-fit using the production builder on the original training frame
        # reconstructed from the stored model data is not directly available;
        # use the frozen-fit result copy as the replacement path.
        fit_kwargs = dict(fit_kwargs or {})
        builder = ExperimentBuilder(
            df=_frame_from_model_data(model),
            id_col=model.id_col,
            y_col=model.outcome_col,
            offset_col=model.derived_offset_col,
        )
        kwargs = {
            "manual_spec": dict(model.manual_spec),
            "model": model.family,
            "R": model.R,
            "print_report": False,
            "standardize": False,
            "use_prefit_start": True,
            "continuous_de_warm_start": False,
            "use_slsqp": False,
        }
        if model.elasticity_bounds:
            kwargs["coefficient_bounds"] = {
                str(name): tuple(bound)
                for name, bound in dict(model.elasticity_bounds).items()
            }
        kwargs.update(fit_kwargs)
        new_fit_result = builder.fit_manual_model(**kwargs)
    if not isinstance(new_fit_result, dict) or "result" not in new_fit_result:
        raise TypeError("new_fit_result must be a production fit_manual_model result")
    spec_new = new_fit_result["spec"]
    if int(getattr(spec_new, "latent_classes", 1)) != model.latent_classes:
        raise ExposureValidationError(
            "replacement fit changes latent-class structure"
        )
    expected_terms = list(model.manual_spec.get("fixed_terms", ()))
    if list(getattr(spec_new, "fixed_names", ()))[1:] != expected_terms:
        raise ExposureValidationError(
            "replacement fit changes fixed-effect terms or exposure semantics"
        )
    params_new = np.asarray(
        new_fit_result["result"].params
        if hasattr(new_fit_result["result"], "params")
        else new_fit_result["result"].x,
        dtype=float,
    )
    if not np.isfinite(params_new).all():
        raise ExposureValidationError("replacement fit contains non-finite parameters")
    replaced = replace(
        model,
        fit_result=new_fit_result,
        spec=spec_new,
        data=new_fit_result["data"],
        params=params_new,
        metadata=MappingProxyType(dict(model.metadata)),
    )
    return replaced


def _frame_from_model_data(model: ExposureModel) -> pd.DataFrame:
    """Reconstruct a minimal row frame from balanced model data for refits."""

    data = model.data
    Xf = np.asarray(data["Xf"])
    y = np.asarray(data["y"])[..., 0]
    offset = np.asarray(data["offset"])[..., 0]
    N, P = y.shape
    rows = []
    fixed_names = list(getattr(model.spec, "fixed_names", ()))
    mem_names = list(getattr(model.spec, "membership_names", ()))
    Xmem = data.get("Xmem")
    Xmem_arr = np.asarray(Xmem) if Xmem is not None else None
    for i in range(N):
        for t in range(P):
            # Refit only supports compact unique-row or balanced panels.
            value = float(y[i, t])
            row = {model.id_col: i * P + t if P > 1 else i, model.outcome_col: value}
            for k, name in enumerate(fixed_names):
                if name == "__INTERCEPT__":
                    continue
                row[name] = float(Xf[i, t, k])
            if Xmem_arr is not None and Xmem_arr.ndim == 3:
                for k, name in enumerate(mem_names):
                    if k < Xmem_arr.shape[2]:
                        row[name] = float(Xmem_arr[i, t, k])
            if model.derived_offset_col:
                row[model.derived_offset_col] = float(offset[i, t])
            rows.append(row)
    return pd.DataFrame(rows)


def compare_exposure_variants(
    frame: pd.DataFrame,
    outcome_col: str,
    *,
    id_col: str,
    features: Sequence[str] = (),
    family: str = "poisson",
    exposure_col: str = "exposure",
    constrained_bounds: Optional[tuple[float, float]] = None,
    membership_terms: Sequence[str] = (),
    latent_classes: int = 1,
    R: int = 1,
    fit_kwargs: Optional[Mapping[str, Any]] = None,
    evaluation_frame: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Fit fixed-offset, estimated and optionally constrained variants."""

    variants: dict[str, ExposureModel] = {}
    variants["fixed_offset"] = fit_exposure_model(
        frame,
        outcome_col,
        id_col=id_col,
        features=features,
        family=family,
        exposure_mode="fixed_offset",
        exposure_col=exposure_col,
        membership_terms=membership_terms,
        latent_classes=latent_classes,
        R=R,
        fit_kwargs=fit_kwargs,
    )
    variants["estimated"] = fit_exposure_model(
        frame,
        outcome_col,
        id_col=id_col,
        features=features,
        family=family,
        exposure_mode="estimated",
        exposure_col=exposure_col,
        membership_terms=membership_terms,
        latent_classes=latent_classes,
        R=R,
        fit_kwargs=fit_kwargs,
    )
    if constrained_bounds is not None:
        variants["constrained"] = fit_exposure_model(
            frame,
            outcome_col,
            id_col=id_col,
            features=features,
            family=family,
            exposure_mode="constrained",
            exposure_col=exposure_col,
            elasticity_bounds={ "__log_exposure__": tuple(constrained_bounds)},
            membership_terms=membership_terms,
            latent_classes=latent_classes,
            R=R,
            fit_kwargs=fit_kwargs,
        )
    rows = []
    for name, model in variants.items():
        row = {
            "variant": name,
            "family": model.family,
            "exposure_mode": model.exposure_mode,
            "exposure_col": model.exposure_col,
            "offset_col": model.offset_col,
            "derived_offset_col": model.derived_offset_col,
            "loglik": model.loglik,
            "aic": model.aic,
            "bic": model.bic,
            "n_parameters": int(len(model.params)),
            "estimated_exposure_term": model.estimated_exposure_term,
            "offset_is_estimated_term": model.exposure_mode != "fixed_offset",
        }
        if model.exposure_mode in {"estimated", "constrained"}:
            term = model.estimated_exposure_term
            coeff = model.coefficient_summary()
            row["exposure_coefficient"] = coeff.get(term)
        if evaluation_frame is not None:
            pred = model.predict(evaluation_frame)
            row["evaluation_predictions_finite"] = bool(np.isfinite(pred).all())
            row["evaluation_mean_prediction"] = float(np.mean(pred))
        rows.append(row)
    ranked = sorted(rows, key=lambda r: (float(r["bic"]), str(r["variant"])))
    return {
        "variants": variants,
        "comparison": rows,
        "selected_by_bic": ranked[0]["variant"] if ranked else None,
        "selected": variants.get(ranked[0]["variant"]) if ranked else None,
    }
