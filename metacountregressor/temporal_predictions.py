"""Prediction export and deterministic forecast-surface comparison."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from .temporal_fitting import (
        TemporalFittedModel,
        TemporalSearchResult,
        _predictive_interval,
    )
    from .temporal_shares import SHARE_FAMILIES
except ImportError:  # flat module imports
    from temporal_fitting import (
        TemporalFittedModel,
        TemporalSearchResult,
        _predictive_interval,
    )
    from temporal_shares import SHARE_FAMILIES

__all__ = [
    "compare_temporal_forecast_surfaces",
    "compare_temporal_model_surfaces",
    "export_segment_bin_predictions",
]


def _coerce_fitted_model(
    model: TemporalFittedModel | TemporalSearchResult,
    *,
    role: str,
) -> TemporalFittedModel:
    if isinstance(model, TemporalSearchResult):
        if model.fitted_model is None:
            raise ValueError(
                f"{role} search result has no refitted model; enable refit=True"
            )
        return model.fitted_model
    if isinstance(model, TemporalFittedModel):
        return model
    raise TypeError(
        f"{role} must be a TemporalSearchResult or TemporalFittedModel"
    )


def _broadcast_export_column(
    value: Any, n_rows: int, label: str
) -> Any:
    if isinstance(value, pd.Series):
        if len(value) != n_rows:
            raise ValueError(
                f"{label} has length {len(value)}; expected {n_rows}"
            )
        return value.reset_index(drop=True).to_numpy()
    if isinstance(value, pd.Index):
        if len(value) != n_rows:
            raise ValueError(
                f"{label} has length {len(value)}; expected {n_rows}"
            )
        return value.to_numpy()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return [value.item()] * n_rows
        flat = value.reshape(-1)
        if flat.size != n_rows:
            raise ValueError(
                f"{label} has length {flat.size}; expected {n_rows}"
            )
        return flat
    if isinstance(value, (list, tuple)):
        if len(value) != n_rows:
            raise ValueError(
                f"{label} has length {len(value)}; expected {n_rows}"
            )
        return list(value)
    return [value] * n_rows


def export_segment_bin_predictions(
    frame: pd.DataFrame,
    *,
    speeding_model: TemporalSearchResult | TemporalFittedModel,
    braking_model: TemporalSearchResult | TemporalFittedModel,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    level: float = 0.90,
    include_uncertainty: bool = True,
    include_components: bool = False,
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
    target_time: Any = None,
    forecast_horizon: Any = None,
) -> pd.DataFrame:
    """Export segment-by-bin speeding and hard-braking predictions.

    The returned table contains ``fixture_id,segment_id,bin,pred_speeding,
    pred_braking`` plus observation-level predictive bounds when requested.
    Zero-exposure rows receive zero predictions; exposure is never used as a
    predictor.  When ``forecast_issue_time`` or ``feature_provenance`` is
    supplied, each model validates feature availability before prediction.
    Supplying ``forecast_issue_time``, ``target_time`` or
    ``forecast_horizon`` adds the corresponding forecast metadata columns to
    the export; existing calls without these arguments keep the old columns.

    ``include_components`` adds, for each outcome, the prediction for the same
    row without a game (``pred_speeding_ordinary_day``) and what the game adds
    (``pred_speeding_game_extra``); see
    :meth:`TemporalFittedModel.predict_components`.
    """
    speeding = _coerce_fitted_model(speeding_model, role="speeding")
    braking = _coerce_fitted_model(braking_model, role="braking")
    for column in (fixture_col, segment_col, bin_col):
        if column not in frame.columns:
            raise ValueError(
                f"export frame is missing required column {column!r}"
            )
    if speeding.outcome_col == braking.outcome_col:
        raise ValueError(
            "speeding_model and braking_model must fit different outcome columns"
        )
    output = frame[[fixture_col, segment_col, bin_col]].reset_index(drop=True).copy()
    metadata_columns = (
        ("forecast_issue_time", forecast_issue_time),
        ("forecast_target_time", target_time),
        ("forecast_horizon", forecast_horizon),
    )
    for name, value in metadata_columns:
        if value is not None:
            output[name] = _broadcast_export_column(
                value, len(frame), name
            )
    speeding_mean = speeding.predict(
        frame,
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        target_time=target_time,
    )
    braking_mean = braking.predict(
        frame,
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
        target_time=target_time,
    )
    output["pred_speeding"] = speeding_mean
    output["pred_braking"] = braking_mean
    if include_uncertainty:
        def interval(model: TemporalFittedModel, mean: np.ndarray):
            if model.state.family in SHARE_FAMILIES:
                return model.predict_interval(frame, level=level)
            return _predictive_interval(mean, model.state, level=level)

        speeding_lower, speeding_upper = interval(speeding, speeding_mean)
        braking_lower, braking_upper = interval(braking, braking_mean)
        output["pred_speeding_lower"] = speeding_lower
        output["pred_speeding_upper"] = speeding_upper
        output["pred_braking_lower"] = braking_lower
        output["pred_braking_upper"] = braking_upper
    if include_components:
        for name, model in (("speeding", speeding), ("braking", braking)):
            parts = model.predict_components(frame)
            for part in ("ordinary_day", "game_extra"):
                output[f"pred_{name}_{part}"] = parts[part].to_numpy()
    return output


def _normalise_forecast_surface(
    surface: pd.DataFrame,
    label: str,
    *,
    fixture_col: str,
    segment_col: str,
    bin_col: str,
) -> pd.DataFrame:
    if not isinstance(surface, pd.DataFrame):
        raise TypeError(f"surface {label!r} must be a pandas DataFrame")
    if surface.empty:
        raise ValueError(f"surface {label!r} is empty")
    required = (
        fixture_col,
        segment_col,
        bin_col,
        "pred_speeding",
        "pred_braking",
    )
    missing = [column for column in required if column not in surface.columns]
    if missing:
        raise ValueError(
            f"surface {label!r} is missing required column(s): "
            + ", ".join(missing)
        )
    work = surface[list(required)].copy()
    if work[[fixture_col, segment_col]].isna().any().any():
        raise ValueError(f"surface {label!r} has missing fixture/segment values")
    bins = pd.to_numeric(work[bin_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(bins).all() or not np.allclose(bins, np.round(bins)):
        raise ValueError(f"surface {label!r} bin column must contain integers")
    work[bin_col] = bins.astype(int)
    for column in ("pred_speeding", "pred_braking"):
        values = pd.to_numeric(work[column], errors="raise").to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(
                f"surface {label!r} column {column!r} has non-finite values"
            )
        if (values < 0).any():
            raise ValueError(
                f"surface {label!r} column {column!r} has negative values"
            )
        work[column] = values
    if work.duplicated(subset=[fixture_col, segment_col, bin_col]).any():
        raise ValueError(
            f"surface {label!r} has duplicate fixture/segment/bin rows"
        )
    return work


def _shift_candidates(
    work: pd.DataFrame,
    *,
    fixture_col: str,
    segment_col: str,
    bin_col: str,
    shift_bins: int,
    speeding_weight: float,
    braking_weight: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for (fixture, segment), group in work.groupby(
        [fixture_col, segment_col], sort=False, observed=True
    ):
        group = group.sort_values(bin_col)
        bins = group[bin_col].to_numpy(dtype=int)
        speeding = group["pred_speeding"].to_numpy(dtype=float)
        braking = group["pred_braking"].to_numpy(dtype=float)
        for start_index in range(0, len(bins) - shift_bins + 1):
            window_bins = bins[start_index : start_index + shift_bins]
            if int(window_bins[-1] - window_bins[0]) != shift_bins - 1:
                continue
            stop_index = start_index + shift_bins
            speeding_total = float(speeding[start_index:stop_index].sum())
            braking_total = float(braking[start_index:stop_index].sum())
            candidates.append(
                {
                    fixture_col: fixture,
                    segment_col: segment,
                    "start_bin": int(window_bins[0]),
                    "end_bin": int(window_bins[-1]),
                    "pred_speeding": speeding_total,
                    "pred_braking": braking_total,
                    "score": float(
                        speeding_weight * speeding_total
                        + braking_weight * braking_total
                    ),
                }
            )
    return candidates


def _select_shift_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    fixture_col: str,
    segment_col: str,
    squad_size: int,
) -> list[dict[str, Any]]:
    by_fixture: dict[Any, list[Mapping[str, Any]]] = {}
    for candidate in candidates:
        by_fixture.setdefault(candidate[fixture_col], []).append(candidate)
    selected: list[dict[str, Any]] = []
    for fixture in sorted(by_fixture, key=str):
        chosen: list[Mapping[str, Any]] = []
        ordered = sorted(
            by_fixture[fixture],
            key=lambda item: (
                -float(item["score"]),
                str(item[segment_col]),
                int(item["start_bin"]),
                int(item["end_bin"]),
            ),
        )
        for candidate in ordered:
            if float(candidate["score"]) <= 0.0:
                break
            if any(
                int(candidate["start_bin"]) <= int(existing["end_bin"])
                and int(existing["start_bin"]) <= int(candidate["end_bin"])
                for existing in chosen
            ):
                continue
            chosen.append(candidate)
            if len(chosen) >= squad_size:
                break
        selected.extend(dict(candidate) for candidate in chosen)
    return selected


def compare_temporal_forecast_surfaces(
    surfaces: Mapping[str, pd.DataFrame],
    *,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    shift_bins: int = 2,
    squad_size: int = 2,
    speeding_weight: float = 1.0,
    braking_weight: float = 1.0,
    baseline: Optional[str] = None,
) -> dict[str, Any]:
    """Compare exported forecast surfaces with one fixed decision rule.

    Each surface must be an exported segment-bin table, for example from
    :func:`export_segment_bin_predictions`, with ``fixture_id``, ``segment_id``,
    ``bin``, ``pred_speeding`` and ``pred_braking`` columns.  Typical labels are
    ``M0`` (spatial), ``M1`` (general temporal), ``M2`` (event temporal) and
    ``M3`` (segment-event).

    This is a lightweight, deterministic greedy comparison, not a MIP solver.
    It fixes the same post network (all exported fixture/segment/bin cells),
    shift length (``shift_bins`` contiguous bins), travel rule (shifts stay in
    one fixture and segment and cannot overlap in bins inside a fixture),
    squad size (up to ``squad_size`` positive-score shifts per fixture) and
    objective weights (``speeding_weight`` and ``braking_weight``) across
    surfaces.  A
    full MIP model needs external post-network, shift, travel and optimizer
    inputs, so it remains downstream of MetaCount.

    Returns a dictionary with ``baseline``, ``policy``, ``summary``,
    ``selected_shifts`` and ``comparison``.  ``comparison`` reports selected
    shift overlap and changed decisions against ``baseline``.
    """
    if not isinstance(surfaces, Mapping):
        raise TypeError("surfaces must be a mapping of label to DataFrame")
    if not surfaces:
        raise ValueError("surfaces must contain at least one surface")
    if isinstance(shift_bins, bool) or not isinstance(
        shift_bins, (int, np.integer)
    ):
        raise ValueError("shift_bins must be a positive integer")
    if isinstance(squad_size, bool) or not isinstance(
        squad_size, (int, np.integer)
    ):
        raise ValueError("squad_size must be a positive integer")
    shift_bins = int(shift_bins)
    squad_size = int(squad_size)
    if shift_bins < 1 or squad_size < 1:
        raise ValueError("shift_bins and squad_size must be positive integers")
    speeding_weight = float(speeding_weight)
    braking_weight = float(braking_weight)
    if (
        not np.isfinite(speeding_weight)
        or not np.isfinite(braking_weight)
        or speeding_weight < 0
        or braking_weight < 0
    ):
        raise ValueError("objective weights must be finite and non-negative")
    if speeding_weight == 0 and braking_weight == 0:
        raise ValueError("at least one objective weight must be positive")

    if baseline is None:
        baseline = "M0" if "M0" in surfaces else next(iter(surfaces))
    if baseline not in surfaces:
        raise ValueError(f"baseline {baseline!r} is not in surfaces")

    normalised: dict[str, pd.DataFrame] = {}
    grid: Optional[set[tuple[Any, ...]]] = None
    for label, surface in surfaces.items():
        work = _normalise_forecast_surface(
            surface,
            str(label),
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
        )
        keys = set(
            work[[fixture_col, segment_col, bin_col]].itertuples(
                index=False, name=None
            )
        )
        if grid is None:
            grid = keys
        elif keys != grid:
            raise ValueError(
                "all surfaces must use the same post network "
                "(fixture, segment, bin rows)"
            )
        normalised[label] = work

    selected_columns = [
        "surface",
        fixture_col,
        segment_col,
        "start_bin",
        "end_bin",
        "pred_speeding",
        "pred_braking",
        "score",
    ]
    summary_columns = [
        "surface",
        "n_shifts",
        "selected_speeding",
        "selected_braking",
        "selected_score",
        "predicted_speeding_total",
        "predicted_braking_total",
        "selected_speeding_share",
        "selected_braking_share",
    ]
    comparison_columns = [
        "surface",
        "baseline",
        "n_shifts",
        "n_common_shifts",
        "n_new_shifts",
        "n_dropped_shifts",
        "n_changed_shifts",
        "jaccard",
        "same_decision",
        "selected_score",
        "score_delta_vs_baseline",
    ]

    selected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    selected_keys: dict[str, set[tuple[Any, ...]]] = {}
    selected_scores: dict[str, float] = {}
    for label in surfaces:
        work = normalised[label]
        candidates = _shift_candidates(
            work,
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
            shift_bins=shift_bins,
            speeding_weight=speeding_weight,
            braking_weight=braking_weight,
        )
        selected = _select_shift_candidates(
            candidates,
            fixture_col=fixture_col,
            segment_col=segment_col,
            squad_size=squad_size,
        )
        selected_rows.extend(
            {"surface": label, **row} for row in selected
        )
        selected_keys[label] = {
            (
                row[fixture_col],
                row[segment_col],
                int(row["start_bin"]),
                int(row["end_bin"]),
            )
            for row in selected
        }
        selected_speeding = float(
            sum(float(row["pred_speeding"]) for row in selected)
        )
        selected_braking = float(
            sum(float(row["pred_braking"]) for row in selected)
        )
        selected_score = float(
            sum(float(row["score"]) for row in selected)
        )
        selected_scores[label] = selected_score
        predicted_speeding = float(work["pred_speeding"].sum())
        predicted_braking = float(work["pred_braking"].sum())
        summary_rows.append(
            {
                "surface": label,
                "n_shifts": int(len(selected)),
                "selected_speeding": selected_speeding,
                "selected_braking": selected_braking,
                "selected_score": selected_score,
                "predicted_speeding_total": predicted_speeding,
                "predicted_braking_total": predicted_braking,
                "selected_speeding_share": (
                    selected_speeding / predicted_speeding
                    if predicted_speeding > 0
                    else float("nan")
                ),
                "selected_braking_share": (
                    selected_braking / predicted_braking
                    if predicted_braking > 0
                    else float("nan")
                ),
            }
        )

    baseline_keys = selected_keys[baseline]
    baseline_score = selected_scores[baseline]
    comparison_rows: list[dict[str, Any]] = []
    for label in surfaces:
        keys = selected_keys[label]
        common = len(keys & baseline_keys)
        new = len(keys - baseline_keys)
        dropped = len(baseline_keys - keys)
        union = len(keys | baseline_keys)
        comparison_rows.append(
            {
                "surface": label,
                "baseline": baseline,
                "n_shifts": len(keys),
                "n_common_shifts": common,
                "n_new_shifts": new,
                "n_dropped_shifts": dropped,
                "n_changed_shifts": new + dropped,
                "jaccard": common / union if union else 1.0,
                "same_decision": keys == baseline_keys,
                "selected_score": selected_scores[label],
                "score_delta_vs_baseline": (
                    selected_scores[label] - baseline_score
                ),
            }
        )

    return {
        "baseline": baseline,
        "policy": {
            "fixture_col": fixture_col,
            "segment_col": segment_col,
            "bin_col": bin_col,
            "shift_bins": shift_bins,
            "squad_size": squad_size,
            "speeding_weight": speeding_weight,
            "braking_weight": braking_weight,
            "post_network_size": int(len(grid) if grid is not None else 0),
            "selection_rule": "greedy positive weighted predicted count",
            "travel_rule": (
                "shifts stay in one fixture and segment; no overlapping "
                "shift bins within a fixture"
            ),
        },
        "summary": pd.DataFrame(summary_rows, columns=summary_columns),
        "selected_shifts": pd.DataFrame(
            selected_rows, columns=selected_columns
        ),
        "comparison": pd.DataFrame(
            comparison_rows, columns=comparison_columns
        ),
    }


def compare_temporal_model_surfaces(
    frame: pd.DataFrame,
    models: Mapping[str, Any],
    *,
    fixture_col: str = "fixture_id",
    segment_col: str = "segment_id",
    bin_col: str = "bin",
    level: float = 0.90,
    include_uncertainty: bool = False,
    shift_bins: int = 2,
    squad_size: int = 2,
    speeding_weight: float = 1.0,
    braking_weight: float = 1.0,
    baseline: Optional[str] = None,
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
    target_time: Any = None,
    forecast_horizon: Any = None,
) -> dict[str, Any]:
    """Export fitted model pairs and compare their forecast decisions.

    ``models`` maps each surface label, such as ``M0``, ``M1``, ``M2`` or
    ``M3``, to a ``(speeding_model, braking_model)`` pair or a mapping with
    keys ``speeding_model`` and ``braking_model``.  Each model may be a
    :class:`TemporalFittedModel` or a refitted :class:`TemporalSearchResult`.
    Each pair is exported with :func:`export_segment_bin_predictions`, then
    compared with :func:`compare_temporal_forecast_surfaces` using the same
    decision policy.  Pass a held-out frame and models fitted on training data
    to compare held-out decisions; this helper does not refit models.  When
    supplied, issue-time and provenance arguments are forwarded to every
    exported surface's production prediction path.
    """
    if not isinstance(models, Mapping):
        raise TypeError(
            "models must be a mapping of label to model pairs"
        )
    exported: dict[Any, pd.DataFrame] = {}
    for label, entry in models.items():
        if isinstance(entry, Mapping):
            if (
                "speeding_model" not in entry
                or "braking_model" not in entry
            ):
                raise ValueError(
                    f"model surface {label!r} must provide "
                    "speeding_model and braking_model"
                )
            speeding_model = entry["speeding_model"]
            braking_model = entry["braking_model"]
        elif isinstance(entry, Sequence) and not isinstance(
            entry, (str, bytes)
        ):
            if len(entry) != 2:
                raise ValueError(
                    f"model surface {label!r} must be a "
                    "(speeding_model, braking_model) pair"
                )
            speeding_model, braking_model = entry
        else:
            raise TypeError(
                f"model surface {label!r} must be a pair or mapping"
            )
        exported[label] = export_segment_bin_predictions(
            frame,
            speeding_model=speeding_model,
            braking_model=braking_model,
            fixture_col=fixture_col,
            segment_col=segment_col,
            bin_col=bin_col,
            level=level,
            include_uncertainty=include_uncertainty,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            target_time=target_time,
            forecast_horizon=forecast_horizon,
        )
    return compare_temporal_forecast_surfaces(
        exported,
        fixture_col=fixture_col,
        segment_col=segment_col,
        bin_col=bin_col,
        shift_bins=shift_bins,
        squad_size=squad_size,
        speeding_weight=speeding_weight,
        braking_weight=braking_weight,
        baseline=baseline,
    )
