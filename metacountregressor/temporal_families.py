"""Separable general, event-relative and segment-varying temporal families.

This module integrates the temporal handoff design with MetaCountRegressor's
production count-model path.  It builds deterministic design matrices for
separable temporal decisions, then fits and compares candidate specifications
through :class:`metacountregressor.ExperimentBuilder` with fixture-disjoint
held-out predictions.

The temporal decisions are explicit and independently selectable:

* ``general`` -- none, hour-of-day dummies, or Fourier order 1..3.
* ``calendar`` -- none or weekday indicators.
* ``event`` -- none, event phases, linear relative time, or piecewise relative
  time.  Event phases use ``pre_game`` and ``post_game`` indicators with the
  in-game period as reference.
* ``interaction`` -- none, distance-by-phase, lanes-by-clock,
  road-class-by-phase, or speed-limit-by-postgame.
* ``heterogeneity`` -- none, grouped coefficients, segment effects, or random
  coefficients.  These are fitted as fixed, grouped, or random terms by the
  existing count-model likelihood.

The design builder records parent terms and reference levels.  The search
rejects invalid specifications, duplicate canonical specifications and
equivalent (aliased) design matrices.  It caches estimates and aligns warm
starts by coefficient name.  A cache hit returns stored held-out predictions
without calling the prediction hook; pass ``use_cache=False`` or a fresh
history to run a patched hook again.  All synthetic examples in the test
suite are clearly labelled as synthetic.

Downstream comparison boundary
------------------------------
:func:`compare_temporal_forecast_surfaces` compares exported
``fixture_id, segment_id, bin`` forecast surfaces with one fixed,
deterministic decision rule.  It fixes the post network, shift length, travel
rule, squad size and objective weights across surfaces.  It is not a MIP
solver.  A full MIP model needs external post-network, shift, travel and
optimizer inputs, so it remains downstream of MetaCount; MetaCount owns the
count-model fit and forecast export.

The implementation lives in focused modules: :mod:`temporal_design`,
:mod:`temporal_fitting`, :mod:`temporal_history` and
:mod:`temporal_predictions`.  This module keeps the public API and the
original import path.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import pandas as pd

try:
    from .experiment_package import ExperimentBuilder
    from .temporal_design import (
        CALENDAR_FAMILIES,
        EVENT_FAMILIES,
        GENERAL_FAMILIES,
        HETEROGENEITY_FAMILIES,
        INTERACTION_FAMILIES,
        TemporalBaseline,
        TemporalDesignConfig,
        TemporalFamilyDesign,
        TemporalSpec,
        build_temporal_design,
        candidates,
        default_temporal_specs,
        design,
        extended_candidates,
        temporal_neighbours,
    )
    from .temporal_fitting import (
        TemporalFittedModel,
        TemporalSearchResult,
        _predict_from_state,  # monkeypatch hook kept on this facade
        fit_temporal_model as _fit_temporal_model,
        fit_temporal_search as _fit_temporal_search,
    )
    from .temporal_history import TemporalModelHistory
    from .temporal_predictions import (
        compare_temporal_forecast_surfaces,
        compare_temporal_model_surfaces,
        export_segment_bin_predictions,
    )
    from .validation import ValidationFolds
    from .temporal_validation import (
        TemporalFeatureProvenance,
        TemporalLeakageError,
        validate_temporal_features,
    )
except ImportError:  # flat module imports
    from experiment_package import ExperimentBuilder
    from temporal_design import (
        CALENDAR_FAMILIES,
        EVENT_FAMILIES,
        GENERAL_FAMILIES,
        HETEROGENEITY_FAMILIES,
        INTERACTION_FAMILIES,
        TemporalBaseline,
        TemporalDesignConfig,
        TemporalFamilyDesign,
        TemporalSpec,
        build_temporal_design,
        candidates,
        default_temporal_specs,
        design,
        extended_candidates,
        temporal_neighbours,
    )
    from temporal_fitting import (
        TemporalFittedModel,
        TemporalSearchResult,
        _predict_from_state,  # monkeypatch hook kept on this facade
        fit_temporal_model as _fit_temporal_model,
        fit_temporal_search as _fit_temporal_search,
    )
    from temporal_history import TemporalModelHistory
    from temporal_predictions import (
        compare_temporal_forecast_surfaces,
        compare_temporal_model_surfaces,
        export_segment_bin_predictions,
    )
    from validation import ValidationFolds
    from temporal_validation import (
        TemporalFeatureProvenance,
        TemporalLeakageError,
        validate_temporal_features,
    )

__all__ = [
    "GENERAL_FAMILIES",
    "CALENDAR_FAMILIES",
    "EVENT_FAMILIES",
    "INTERACTION_FAMILIES",
    "HETEROGENEITY_FAMILIES",
    "TemporalBaseline",
    "TemporalDesignConfig",
    "TemporalFamilyDesign",
    "TemporalFeatureProvenance",
    "TemporalLeakageError",
    "TemporalSpec",
    "TemporalModelHistory",
    "TemporalSearchResult",
    "TemporalFittedModel",
    "build_temporal_design",
    "candidates",
    "compare_temporal_forecast_surfaces",
    "compare_temporal_model_surfaces",
    "default_temporal_specs",
    "design",
    "export_segment_bin_predictions",
    "extended_candidates",
    "fit_temporal_model",
    "fit_temporal_search",
    "temporal_neighbours",
    "validate_temporal_features",
]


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
    """Fit one temporal specification.

    ``family``: ``poisson``, ``nb`` or ``nb1`` for counts, fitted with the
    production count likelihood; ``binomial`` or ``beta_binomial`` for a share,
    with the number of trials in ``exposure_col``.

    When ``forecast_issue_time`` or ``feature_provenance`` is supplied, model
    features must be available at the forecast issue time.
    """
    return _fit_temporal_model(
        frame,
        outcome_col,
        spec,
        exposure_col=exposure_col,
        base_terms=base_terms,
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        family=family,
        R=R,
        design_config=design_config,
        history=history,
        use_cache=use_cache,
        warm_start=warm_start,
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        forecast_horizon=forecast_horizon,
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

    ``strategy="stepwise"`` searches instead of comparing a fixed list: from no
    temporal terms (or from ``specs``) it changes one decision at a time - the
    clock pattern, the weekday, the game pattern or an interaction - until
    held-out prediction stops improving, and then compares the heterogeneity
    options once for the patterns found.  ``criterion`` is ``"deviance"`` (default for the inventory) or ``"log_score"``, the
    held-out log probability (default for stepwise; prefer it for negative
    binomials, whose deviance also falls when the dispersion grows).

    Rows without a game have a missing relative hour, see
    :class:`TemporalDesignConfig`.  Every fold then holds out both whole
    fixtures and whole days without a game.

    A cache hit reuses the stored fold predictions and fitted state without
    calling ``_predict_from_state``.  Pass ``use_cache=False`` or a fresh
    history to run a patched prediction hook on held-out predictions again.
    """
    return _fit_temporal_search(
        frame,
        outcome_col,
        specs=specs,
        exposure_col=exposure_col,
        base_terms=base_terms,
        fixture_col=fixture_col,
        segment_col=segment_col,
        group_col=group_col,
        family=family,
        R=R,
        n_splits=n_splits,
        random_state=random_state,
        folds=folds,
        design_config=design_config,
        history=history,
        use_cache=use_cache,
        warm_start=warm_start,
        refit=refit,
        min_improvement=min_improvement,
        expand_neighbours=expand_neighbours,
        strategy=strategy,
        criterion=criterion,
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        forecast_horizon=forecast_horizon,
        _default_specs_fn=default_temporal_specs,
    )
