"""Convenience fitting/search facade for the spatial-temporal package."""

from __future__ import annotations

from .estimator import (
    SpatialTemporalFit,
    SpatialTemporalFitError,
    SpatialTemporalFittedModel,
    fit_segment_temporal_model,
    fit_spatial_temporal_model,
)
from .search import (
    SpatialTemporalSearchResult,
    fit_segment_temporal_search,
    fit_spatial_temporal_search,
    search_spatial_temporal_models,
)

__all__ = [
    "SpatialTemporalFit",
    "SpatialTemporalFitError",
    "SpatialTemporalFittedModel",
    "SpatialTemporalSearchResult",
    "fit_segment_temporal_model",
    "fit_segment_temporal_search",
    "fit_spatial_temporal_model",
    "fit_spatial_temporal_search",
    "search_spatial_temporal_models",
]
