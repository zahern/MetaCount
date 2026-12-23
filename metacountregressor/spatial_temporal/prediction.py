"""Prediction helpers for fitted spatial-temporal models.

Thin public wrappers around :class:`~metacountregressor.spatial_temporal.estimator.SpatialTemporalFit`
prediction methods.  All validation is performed against the frozen training
baseline in the fitted model.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from .estimator import (
    SpatialTemporalFit,
    SpatialTemporalFittedModel,
    validate_prediction_frame,
)

__all__ = [
    "predict",
    "predict_interval",
    "predict_segment_time",
    "export_segment_time_predictions",
    "validate_prediction_frame",
]


def _coerce_model(model: Any) -> SpatialTemporalFit:
    if isinstance(model, SpatialTemporalFit):
        return model
    if hasattr(model, "selected_model") and isinstance(
        model.selected_model, SpatialTemporalFit
    ):
        return model.selected_model
    if hasattr(model, "fitted_model") and isinstance(
        model.fitted_model, SpatialTemporalFit
    ):
        return model.fitted_model
    raise TypeError(
        "model must be a SpatialTemporalFit or a fitted search result"
    )


def predict(model: Any, frame: pd.DataFrame, **kwargs: Any) -> np.ndarray:
    """Predicted response mean for each row of ``frame``."""

    return _coerce_model(model).predict(frame, **kwargs)


def predict_interval(
    model: Any, frame: pd.DataFrame, **kwargs: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Observation-level predictive interval for each row of ``frame``."""

    return _coerce_model(model).predict_interval(frame, **kwargs)


def predict_segment_time(
    model: Any, frame: pd.DataFrame, **kwargs: Any
) -> pd.DataFrame:
    """Segment-by-time prediction table with link-scale components."""

    return _coerce_model(model).predict_segment_time(frame, **kwargs)


def export_segment_time_predictions(
    frame: pd.DataFrame,
    model: Any,
    *,
    segment_col: Optional[str] = None,
    time_col: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Export a validated segment-time prediction table.

    ``segment_col`` and ``time_col`` default to the columns declared by the
    fitted model's canonical specification.
    """

    fitted = _coerce_model(model)
    segment = segment_col or fitted.spec.spatial.unit_col
    time = time_col or fitted.spec.temporal.time_col
    missing = [column for column in (segment, time) if column not in frame.columns]
    if missing:
        raise ValueError(
            "export frame is missing required column(s): "
            + ", ".join(repr(column) for column in missing)
        )
    return fitted.predict_segment_time(frame, **kwargs)
