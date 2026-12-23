"""Capability-checked candidate search for shared versus segment-varying models.

The search consumes canonical :class:`SpatialTemporalSpec` candidates, validates
each requested feature combination against the selected family's advertised
capabilities *before* estimation, eliminates duplicate canonical specs and
aliased design matrices, fits the surviving candidates with the production
estimator, and ranks them by BIC and/or held-out predictive deviance.  Optional
grouped significance penalties are recorded explicitly and are exploratory
model-selection diagnostics, not post-selection inference.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .capabilities import (
    SUPPORTED_FAMILIES,
    validate_capabilities_for_family,
)
from .candidates import (
    SpatialTemporalCandidate,
    generate_candidates_with_report,
)
from .compiler import (
    CompiledDesign,
    compile_design,
)
from .estimator import (
    SpatialTemporalFit,
    _apply_spec_overrides,
    _canonical_family,
    fit_spatial_temporal_model,
)
from .specification import (
    SpatialTemporalSpec,
    SpecificationError,
    UnsupportedCapabilityError,
)

__all__ = [
    "SpatialTemporalSearchResult",
    "fit_spatial_temporal_search",
    "fit_segment_temporal_search",
    "search_spatial_temporal_models",
]


_CRITERIA = {"bic", "predictive", "bic_predictive", "auto"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _as_candidate(item: Any, index: int) -> SpatialTemporalCandidate:
    if isinstance(item, SpatialTemporalCandidate):
        return item
    if isinstance(item, SpatialTemporalSpec):
        has_segment = any(
            interaction.left == item.spatial.unit_col
            or interaction.right == item.spatial.unit_col
            for interaction in item.interactions
        )
        form = "segment_varying" if has_segment else "shared"
        return SpatialTemporalCandidate(
            spec=item,
            label=f"{form}:provided_{index}",
            form=form,
            temporal_family="provided",
            segment_varying=has_segment,
            metadata={"source": "provided_spec"},
        )
    raise TypeError(
        "candidate items must be SpatialTemporalCandidate or "
        "SpatialTemporalSpec instances"
    )


def _time_block_folds(
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    *,
    n_splits: int,
) -> list[dict[str, np.ndarray]]:
    n = len(frame)
    if n < 2:
        raise ValueError("at least two rows are required for predictive folds")
    splits = max(2, int(n_splits))
    if splits > n:
        splits = n
    time_col = spec.temporal.time_col
    if time_col in frame.columns:
        try:
            order = np.argsort(
                pd.to_datetime(frame[time_col], errors="raise").to_numpy(),
                kind="mergesort",
            )
        except Exception:
            order = np.argsort(
                pd.to_numeric(frame[time_col], errors="raise").to_numpy(),
                kind="mergesort",
            )
    else:
        order = np.arange(n)
    blocks = np.array_split(order, splits)
    folds: list[dict[str, np.ndarray]] = []
    all_positions = np.arange(n)
    for fold_index, test_positions in enumerate(blocks):
        test_mask = np.zeros(n, dtype=bool)
        test_mask[test_positions] = True
        train_positions = all_positions[~test_mask]
        folds.append(
            {
                "fold_id": fold_index,
                "train_positions": train_positions,
                "test_positions": test_positions,
            }
        )
    return folds


def _normalise_folds(
    folds: Any,
    frame: pd.DataFrame,
    spec: SpatialTemporalSpec,
    *,
    n_splits: int,
) -> list[dict[str, np.ndarray]]:
    if folds is None:
        return _time_block_folds(frame, spec, n_splits=n_splits)
    normalised: list[dict[str, np.ndarray]] = []
    for index, fold in enumerate(folds):
        if isinstance(fold, Mapping):
            train = fold.get("train_positions", fold.get("train"))
            test = fold.get("test_positions", fold.get("test"))
            fold_id = fold.get("fold_id", index)
        else:
            if not hasattr(fold, "train_positions") or not hasattr(
                fold, "test_positions"
            ):
                raise TypeError(
                    "each fold must provide train_positions and test_positions"
                )
            train = fold.train_positions
            test = fold.test_positions
            fold_id = getattr(fold, "fold_id", index)
        train_arr = np.asarray(train, dtype=int).reshape(-1)
        test_arr = np.asarray(test, dtype=int).reshape(-1)
        if train_arr.size == 0 or test_arr.size == 0:
            raise ValueError("predictive folds must have non-empty train and test sets")
        if ((train_arr < 0) | (train_arr >= len(frame))).any() or (
            (test_arr < 0) | (test_arr >= len(frame))
        ).any():
            raise ValueError("predictive fold positions are out of range")
        if set(train_arr.tolist()) & set(test_arr.tolist()):
            raise ValueError("predictive folds must be disjoint")
        normalised.append(
            {
                "fold_id": fold_id,
                "train_positions": train_arr,
                "test_positions": test_arr,
            }
        )
    return normalised


def _count_deviance(
    y: np.ndarray,
    mu: np.ndarray,
    *,
    family: str,
    dispersion: Optional[float] = None,
) -> float:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    if family == "gaussian":
        return float(np.sum((y - mu) ** 2))
    positive = y > 0
    contribution = np.zeros_like(y, dtype=float)
    contribution[positive] = y[positive] * np.log(y[positive] / mu[positive])
    alpha = float(dispersion or 0.0)
    if family in ("nb", "nb2") and alpha > 1e-10:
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


def _grouped_significance_details(
    fit: SpatialTemporalFit,
    *,
    alpha: float,
    groups: Optional[Sequence[str]],
    mode: str,
    penalty_per_unit: float,
) -> dict[str, Any]:
    all_groups = list(fit.design.groups)
    wanted = (
        [group for group in all_groups if group != "intercept"]
        if groups is None
        else [str(group) for group in groups]
    )
    wanted = [group for group in wanted if group in fit.design.groups]
    group_tests = fit.group_inference(alpha=alpha)
    insignificant_groups: list[str] = []
    penalty_total = 0.0
    details: dict[str, Any] = {}
    if mode == "term":
        feature_names = list(fit.design.feature_names)
        for group in wanted:
            members = [
                member
                for member in fit.design.groups.get(group, ())
                if member in feature_names
            ]
            if not members:
                continue
            pvals = np.asarray(
                [
                    fit.p_values[feature_names.index(member)]
                    for member in members
                ],
                dtype=float,
            )
            insignificant_terms = [
                member
                for member, pval in zip(members, pvals)
                if not math.isfinite(float(pval)) or float(pval) >= float(alpha)
            ]
            penalty = float(len(insignificant_terms)) * float(penalty_per_unit)
            if insignificant_terms:
                insignificant_groups.append(group)
            penalty_total += penalty
            details[group] = {
                "mode": "term",
                "terms": members,
                "insignificant_terms": insignificant_terms,
                "penalty": penalty,
                "p_value": group_tests.get(group, {}).get("p_value"),
            }
    else:
        for group in wanted:
            test = group_tests.get(group)
            if test is None:
                continue
            pvalue = test.get("p_value")
            insignificant = (
                pvalue is None
                or not math.isfinite(float(pvalue))
                or float(pvalue) >= float(alpha)
            )
            penalty = float(penalty_per_unit) if insignificant else 0.0
            if insignificant:
                insignificant_groups.append(group)
            penalty_total += penalty
            details[group] = {
                "mode": "group",
                "penalty": penalty,
                **test,
            }
    return {
        "alpha": float(alpha),
        "mode": mode,
        "groups": details,
        "insignificant_groups": insignificant_groups,
        "penalty": float(penalty_total),
    }


@dataclass
class SpatialTemporalSearchResult:
    """Selected model plus complete candidate/ranking audit trail."""

    outcome_col: str
    family: str
    selected_candidate: SpatialTemporalCandidate
    selected_model: SpatialTemporalFit
    records: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    unsupported: list[dict[str, Any]]
    criterion: str
    significance_settings: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    candidate_fits: Mapping[str, SpatialTemporalFit] = field(
        default_factory=lambda: MappingProxyType({})
    )
    held_out_predictions: Mapping[str, pd.Series] = field(
        default_factory=lambda: MappingProxyType({})
    )
    folds: tuple[Mapping[str, Any], ...] = ()
    ranking_policy: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def fitted_model(self) -> SpatialTemporalFit:
        return self.selected_model

    @property
    def selected(self) -> SpatialTemporalFit:
        return self.selected_model

    @property
    def best_model(self) -> SpatialTemporalFit:
        return self.selected_model

    @property
    def model(self) -> SpatialTemporalFit:
        return self.selected_model

    @property
    def selected_spec(self) -> SpatialTemporalSpec:
        return self.selected_model.spec

    @property
    def selected_form(self) -> dict[str, Any]:
        form = dict(self.selected_model.selected_form)
        form.setdefault("label", self.selected_candidate.label)
        form.setdefault("form", self.selected_candidate.form)
        form.setdefault(
            "segment_varying", self.selected_candidate.segment_varying
        )
        form.setdefault(
            "temporal_family", self.selected_candidate.temporal_family
        )
        return form

    @property
    def selected_groups(self) -> dict[str, list[str]]:
        return {
            group: list(members)
            for group, members in self.selected_model.design.groups.items()
        }

    @property
    def selected_terms(self) -> tuple[str, ...]:
        return self.selected_model.design.feature_names

    @property
    def selected_form_metadata(self) -> Mapping[str, Any]:
        return self.selected_model.fit_metadata

    @property
    def candidate_inventory(self) -> pd.DataFrame:
        return self.summary()

    @property
    def unsupported_terms(self) -> list[dict[str, Any]]:
        return self.unsupported

    @property
    def rejected_candidates(self) -> list[dict[str, Any]]:
        return self.rejected

    def summary(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        rows = []
        for record in self.records:
            rows.append(
                {
                    key: value
                    for key, value in record.items()
                    if not str(key).startswith("_")
                    and key not in {"fit", "fold_details", "significance"}
                }
            )
        return pd.DataFrame(rows)

    def predict(self, frame: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        return self.selected_model.predict(frame, **kwargs)

    def predict_interval(
        self, frame: pd.DataFrame, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.selected_model.predict_interval(frame, **kwargs)

    def predict_segment_time(
        self, frame: pd.DataFrame, **kwargs: Any
    ) -> pd.DataFrame:
        return self.selected_model.predict_segment_time(frame, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        exported_records = []
        for record in self.records:
            item = {
                key: value
                for key, value in record.items()
                if key not in {"fit", "_effective_spec"}
            }
            if "fit" in record and hasattr(record["fit"], "to_dict"):
                item["model_hash"] = record["fit"].model_hash
            exported_records.append(item)
        return {
            "schema": "spatial_temporal_search_v1",
            "outcome": self.outcome_col,
            "family": self.family,
            "criterion": self.criterion,
            "selected_candidate": self.selected_candidate.to_dict(),
            "selected_form": self.selected_form,
            "selected_model": self.selected_model.to_dict(),
            "records": _json_safe(exported_records),
            "rejected": _json_safe(self.rejected),
            "unsupported": _json_safe(self.unsupported),
            "significance_settings": _json_safe(dict(self.significance_settings)),
            "ranking_policy": _json_safe(dict(self.ranking_policy)),
            "n_folds": len(self.folds),
        }


def fit_spatial_temporal_search(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: Optional[SpatialTemporalSpec] = None,
    *,
    candidates: Optional[Sequence[Any]] = None,
    specs: Optional[Sequence[SpatialTemporalSpec]] = None,
    families: Optional[Sequence[str]] = None,
    family: str = "poisson",
    exposure_col: Optional[str] = None,
    offset_col: Optional[str] = None,
    include_unit_effects: Optional[bool] = True,
    include_intercept: Optional[bool] = None,
    regularization: str = "none",
    penalty_strength: float = 0.0,
    penalty_groups: Sequence[str] = ("segment_temporal", "segment_event"),
    criterion: str = "bic",
    ranking: Optional[str] = None,
    ranking_metric: Optional[str] = None,
    n_splits: int = 2,
    folds: Optional[Sequence[Any]] = None,
    predictive_folds: Optional[Sequence[Any]] = None,
    significance_penalty: float = 0.0,
    grouped_significance_penalty: Optional[float] = None,
    significance_alpha: float = 0.05,
    significance_groups: Optional[Sequence[str]] = None,
    significance_penalty_groups: Optional[Sequence[str]] = None,
    significance_penalty_mode: str = "group",
    significance_constrained: bool = False,
    predictive_unseen_level: str = "reference",
    predictive_unseen_segment: str = "shared",
    min_improvement: float = 1e-9,
    ridge_penalty: Optional[float] = None,
    l2_penalty: Optional[float] = None,
    max_iter: int = 400,
    tol: float = 1e-10,
) -> SpatialTemporalSearchResult:
    """Search over shared and segment-varying temporal candidates.

    The function is the public speculative-discovery path corresponding to
    ``SpatialTemporalSpec -> candidate generation -> capability validation ->
    compile -> fit -> score -> rank -> selected model -> prediction``.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame is empty")
    if outcome_col not in frame.columns:
        raise ValueError(f"frame is missing outcome column {outcome_col!r}")
    if spec is not None and not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    if spec is None and candidates is None and specs is None:
        raise ValueError("provide spec, specs or candidates")
    canonical_family = _canonical_family(family)
    if ranking is None and ranking_metric is not None:
        ranking = ranking_metric
    elif ranking is not None and ranking_metric is not None and ranking != ranking_metric:
        raise ValueError("ranking and ranking_metric disagree")
    if ranking is not None:
        criterion = str(ranking)
    criterion = str(criterion).strip().lower()
    criterion_aliases = {
        "held_out": "predictive",
        "predictive_deviance": "predictive",
        "predictive_score": "predictive",
        "combined": "bic_predictive",
        "bic+predictive": "bic_predictive",
    }
    criterion = criterion_aliases.get(criterion, criterion)
    if criterion == "auto":
        criterion = "bic_predictive"
    if criterion not in _CRITERIA:
        raise ValueError(
            "criterion must be one of 'bic', 'predictive', 'bic_predictive' or 'auto'"
        )
    if folds is None and predictive_folds is not None:
        folds = predictive_folds
    if significance_groups is None and significance_penalty_groups is not None:
        significance_groups = significance_penalty_groups
    if grouped_significance_penalty is not None:
        significance_penalty = grouped_significance_penalty
    for alias_value in (ridge_penalty, l2_penalty):
        if alias_value is not None:
            penalty_strength = alias_value
            if str(regularization).strip().lower() == "none":
                regularization = "ridge"
            break
    sig_penalty = float(significance_penalty)
    if not math.isfinite(sig_penalty) or sig_penalty < 0.0:
        raise ValueError("significance_penalty must be finite and non-negative")
    sig_alpha = float(significance_alpha)
    if not 0.0 < sig_alpha < 1.0:
        raise ValueError("significance_alpha must be between 0 and 1")
    if significance_penalty_mode not in {"group", "term"}:
        raise ValueError("significance_penalty_mode must be 'group' or 'term'")
    if not math.isfinite(float(min_improvement)) or float(min_improvement) < 0:
        raise ValueError("min_improvement must be finite and non-negative")
    if float(penalty_strength) < 0.0 or not math.isfinite(float(penalty_strength)):
        raise ValueError("penalty_strength must be finite and non-negative")

    working = frame.reset_index(drop=True).copy()
    original_index = frame.index.copy()
    candidates_list: list[SpatialTemporalCandidate] = []
    unsupported: list[dict[str, Any]] = []
    if candidates is not None:
        for index, item in enumerate(candidates):
            candidates_list.append(_as_candidate(item, index))
    elif specs is not None:
        for index, item in enumerate(specs):
            if not isinstance(item, SpatialTemporalSpec):
                raise TypeError("specs entries must be SpatialTemporalSpec instances")
            candidates_list.append(_as_candidate(item, index))
    else:
        assert spec is not None
        candidates_list, generation_unsupported = generate_candidates_with_report(
            spec,
            frame=working,
            families=families,
        )
        unsupported.extend(generation_unsupported)

    if not candidates_list:
        raise RuntimeError("No candidates were generated for the specification.")

    # Effective specs with optional exposure/offset overrides.
    effective_candidates: list[tuple[SpatialTemporalCandidate, SpatialTemporalSpec]] = []
    used_labels: set[str] = set()
    for candidate_index, candidate in enumerate(candidates_list):
        label = candidate.label
        if label in used_labels:
            label = f"{label}#{candidate_index}"
        used_labels.add(label)
        try:
            effective_spec = _apply_spec_overrides(
                candidate.spec,
                exposure_col=exposure_col,
                offset_col=offset_col,
            )
            effective_candidates.append(
                (
                    SpatialTemporalCandidate(
                        spec=effective_spec,
                        label=label,
                        form=candidate.form,
                        temporal_family=candidate.temporal_family,
                        segment_varying=candidate.segment_varying,
                        metadata=candidate.metadata,
                    ),
                    effective_spec,
                )
            )
        except Exception as exc:
            unsupported.append(
                {
                    "label": label,
                    "spec_fingerprint": candidate.spec.fingerprint(),
                    "reason": "invalid_specification",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

    rejected: list[dict[str, Any]] = []
    seen_canonical: dict[str, str] = {}
    seen_matrices: dict[str, str] = {}
    compiled_designs: dict[str, CompiledDesign] = {}
    valid_candidates: list[tuple[SpatialTemporalCandidate, SpatialTemporalSpec, CompiledDesign]] = []

    for candidate, effective_spec in effective_candidates:
        spec_fp = effective_spec.fingerprint()
        if spec_fp in seen_canonical:
            record = {
                "label": candidate.label,
                "form": candidate.form,
                "spec_fingerprint": spec_fp,
                "reason": "duplicate_canonical_spec",
                "duplicate_of": seen_canonical[spec_fp],
                "detail": "canonical specification fingerprint already evaluated",
            }
            rejected.append(record)
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": "duplicate_specification",
                    "reason": "duplicate_canonical_spec",
                    "detail": record["detail"],
                }
            )
            continue
        # Capability validation BEFORE compilation/estimation.
        try:
            validate_capabilities_for_family(effective_spec, canonical_family)
        except UnsupportedCapabilityError as exc:
            record = {
                "label": candidate.label,
                "form": candidate.form,
                "spec_fingerprint": spec_fp,
                "reason": "unsupported_capability",
                "detail": str(exc),
                "missing_capabilities": [
                    token
                    for token in str(exc).split("capability: ")[-1].split(", ")
                    if token
                ],
            }
            rejected.append(record)
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": "capability",
                    "reason": "unsupported_capability",
                    "detail": str(exc),
                    "missing_capabilities": record["missing_capabilities"],
                }
            )
            continue
        except Exception as exc:
            record = {
                "label": candidate.label,
                "form": candidate.form,
                "spec_fingerprint": spec_fp,
                "reason": "capability_validation_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
            rejected.append(record)
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": "capability",
                    "reason": "capability_validation_error",
                    "detail": record["detail"],
                }
            )
            continue
        try:
            design = compile_design(
                working,
                effective_spec,
                fit=True,
                include_intercept=include_intercept,
                include_unit_effects=include_unit_effects,
            )
        except Exception as exc:
            record = {
                "label": candidate.label,
                "form": candidate.form,
                "spec_fingerprint": spec_fp,
                "reason": "design_compilation_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
            rejected.append(record)
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": "design_compilation",
                    "reason": "design_compilation_error",
                    "detail": record["detail"],
                }
            )
            continue
        matrix_fp = design.matrix_fingerprint
        if matrix_fp in seen_matrices:
            record = {
                "label": candidate.label,
                "form": candidate.form,
                "spec_fingerprint": spec_fp,
                "design_fingerprint": design.design_fingerprint,
                "matrix_fingerprint": matrix_fp,
                "reason": "duplicate_design_matrix",
                "duplicate_of": seen_matrices[matrix_fp],
                "detail": "compiled design matrix and offset are numerically aliased",
                "dropped": dict(design.dropped),
                "feature_names": list(design.feature_names),
            }
            rejected.append(record)
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": "design_matrix",
                    "reason": "duplicate_design_matrix",
                    "detail": record["detail"],
                }
            )
            continue
        seen_canonical[spec_fp] = candidate.label
        seen_matrices[matrix_fp] = candidate.label
        compiled_designs[candidate.label] = design
        valid_candidates.append((candidate, effective_spec, design))
        design_unsupported = design.metadata.get("unsupported_terms", [])
        for item in design_unsupported or ():
            unsupported.append(
                {
                    "label": candidate.label,
                    "term": item.get("interaction"),
                    "reason": item.get("reason", "unsupported_term"),
                    **{
                        key: value
                        for key, value in dict(item).items()
                        if key not in {"interaction", "reason"}
                    },
                }
            )

    if not valid_candidates:
        raise RuntimeError(
            "No valid, non-duplicate spatial-temporal candidates remain. "
            f"Rejected: {_json_safe(rejected)}"
        )

    folds_normalised: list[dict[str, Any]] = []
    if criterion in {"predictive", "bic_predictive"} or folds is not None:
        folds_normalised = _normalise_folds(
            folds,
            working,
            valid_candidates[0][2].spec,
            n_splits=n_splits,
        )

    record_rows: list[dict[str, Any]] = []
    fits: dict[str, SpatialTemporalFit] = {}
    held_out: dict[str, pd.Series] = {}
    for candidate, effective_spec, design in valid_candidates:
        fit_record: dict[str, Any] = {
            "label": candidate.label,
            "form": candidate.form,
            "temporal_family": candidate.temporal_family,
            "segment_varying": bool(candidate.segment_varying),
            "spec_fingerprint": effective_spec.fingerprint(),
            "spec": effective_spec.canonical_payload(),
            "design_fingerprint": design.design_fingerprint,
            "matrix_fingerprint": design.matrix_fingerprint,
            "schema_fingerprint": design.schema_fingerprint,
            "feature_names": list(design.feature_names),
            "groups": {group: list(members) for group, members in design.groups.items()},
            "dropped": dict(design.dropped),
            "offset_kind": design.offset_kind,
            "offset_name": design.offset_name,
            "n_features": len(design.feature_names),
            "n_rows": len(working),
            "fit_status": "failed",
        }
        try:
            fit = fit_spatial_temporal_model(
                working,
                outcome_col,
                effective_spec,
                family=canonical_family,
                include_unit_effects=include_unit_effects,
                include_intercept=include_intercept,
                regularization=regularization,
                penalty_strength=penalty_strength,
                penalty_groups=penalty_groups,
                max_iter=max_iter,
                tol=tol,
                candidate=candidate,
                strict_capabilities=False,
            )
        except Exception as exc:
            fit_record["error"] = f"{type(exc).__name__}: {exc}"
            record_rows.append(fit_record)
            rejected.append(
                {
                    "label": candidate.label,
                    "form": candidate.form,
                    "spec_fingerprint": effective_spec.fingerprint(),
                    "reason": "fit_failed",
                    "detail": fit_record["error"],
                }
            )
            continue
        if not fit.converged:
            fit_record["error"] = (
                "convergence failure: " + str(fit.optimizer_message)
            )
            record_rows.append(fit_record)
            rejected.append(
                {
                    "label": candidate.label,
                    "form": candidate.form,
                    "spec_fingerprint": effective_spec.fingerprint(),
                    "reason": "fit_not_converged",
                    "detail": fit_record["error"],
                    "fit": fit,
                }
            )
            continue
        fits[candidate.label] = fit
        fit_record.update(
            {
                "fit_status": "ok",
                "family": canonical_family,
                "loglik": fit.loglik,
                "aic": fit.aic,
                "bic": fit.bic,
                "bic_full_parameters": fit.bic_full_parameters,
                "n_parameters": fit.n_parameters,
                "effective_df": fit.effective_df,
                "dispersion": fit.dispersion,
                "penalty": fit.penalty,
                "penalty_strength": fit.penalty_strength,
                "regularization": fit.regularization,
                "converged": fit.converged,
                "iterations": fit.iterations,
                "selected_form": dict(fit.selected_form),
                "segment_varying_columns": list(fit.design.segment_varying_columns),
                "temporal_forms": list(
                    fit.fit_metadata.get("temporal_forms", [])
                ),
                "n_penalized": len(fit.penalized_columns),
                "complexity": dict(fit.fit_metadata.get("complexity", {})),
            }
        )

        # Grouped significance penalty / exploratory diagnostics.
        if (
            sig_penalty > 0.0
            or significance_groups is not None
            or significance_constrained
        ):
            sig = _grouped_significance_details(
                fit,
                alpha=sig_alpha,
                groups=significance_groups,
                mode=significance_penalty_mode,
                penalty_per_unit=sig_penalty,
            )
        else:
            # Still record compact group p-values when inexpensive; grouped
            # significance is only a penalty if configured.
            sig = {
                "alpha": sig_alpha,
                "mode": significance_penalty_mode,
                "groups": {},
                "insignificant_groups": [],
                "penalty": 0.0,
            }
        fit_record["significance"] = sig
        fit_record["significance_penalty"] = float(sig["penalty"])
        fit_record["significance_penalty_total"] = float(sig["penalty"])
        fit_record["grouped_significance_penalty"] = float(sig["penalty"])
        fit_record["insignificant_groups"] = list(sig["insignificant_groups"])

        predictive_metrics: dict[str, Any] = {}
        if criterion in {"predictive", "bic_predictive"} or folds is not None:
            total_deviance = 0.0
            total_rows = 0
            fold_errors: list[str] = []
            fold_prediction = pd.Series(
                np.nan,
                index=working.index,
                name="predicted_mean",
                dtype=float,
            )
            fold_details: list[dict[str, Any]] = []
            if folds_normalised:
                for fold in folds_normalised:
                    train_pos = np.asarray(fold["train_positions"], dtype=int)
                    test_pos = np.asarray(fold["test_positions"], dtype=int)
                    train_frame = working.iloc[train_pos].reset_index(drop=True)
                    test_frame = working.iloc[test_pos].reset_index(drop=True)
                    try:
                        fold_fit = fit_spatial_temporal_model(
                            train_frame,
                            outcome_col,
                            effective_spec,
                            family=canonical_family,
                            include_unit_effects=include_unit_effects,
                            include_intercept=include_intercept,
                            regularization=regularization,
                            penalty_strength=penalty_strength,
                            penalty_groups=penalty_groups,
                            max_iter=max_iter,
                            tol=tol,
                            candidate=candidate,
                            strict_capabilities=False,
                        )
                        prediction = fold_fit.predict(
                            test_frame,
                            unseen_level=predictive_unseen_level,
                            unseen_segment=predictive_unseen_segment,
                        )
                        y_test = pd.to_numeric(
                            test_frame[outcome_col], errors="raise"
                        ).to_numpy(dtype=float)
                        deviance = _count_deviance(
                            y_test,
                            prediction,
                            family=canonical_family,
                            dispersion=fold_fit.dispersion,
                        )
                        if not math.isfinite(deviance):
                            raise RuntimeError("non-finite predictive deviance")
                        total_deviance += deviance
                        total_rows += len(test_frame)
                        fold_prediction.iloc[test_pos] = prediction
                        fold_details.append(
                            {
                                "fold_id": fold["fold_id"],
                                "n_train": int(len(train_frame)),
                                "n_test": int(len(test_frame)),
                                "predictive_deviance": float(deviance),
                                "predictive_deviance_per_row": float(
                                    deviance / max(len(test_frame), 1)
                                ),
                                "prediction_success": True,
                            }
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        fold_errors.append(error)
                        fold_details.append(
                            {
                                "fold_id": fold["fold_id"],
                                "n_train": int(len(train_frame)),
                                "n_test": int(len(test_frame)),
                                "prediction_success": False,
                                "error": error,
                            }
                        )
            if total_rows > 0 and not fold_errors:
                predictive_metrics = {
                    "predictive_deviance": float(total_deviance),
                    "predictive_deviance_per_row": float(
                        total_deviance / total_rows
                    ),
                    "predictive_n_rows": int(total_rows),
                    "predictive_success": True,
                    "fold_details": fold_details,
                }
                held_out[candidate.label] = fold_prediction
            else:
                predictive_metrics = {
                    "predictive_deviance": float("inf"),
                    "predictive_deviance_per_row": float("inf"),
                    "predictive_n_rows": int(total_rows),
                    "predictive_success": False,
                    "predictive_error": "; ".join(fold_errors)
                    if fold_errors
                    else "no predictive folds",
                    "fold_details": fold_details,
                }
            fit_record.update(predictive_metrics)

        bic_score = float(fit.bic) + float(sig["penalty"])
        if criterion in {"predictive", "bic_predictive"} or folds is not None:
            pred_metric = float(
                predictive_metrics.get("predictive_deviance_per_row", float("inf"))
            )
        else:
            pred_metric = float("nan")
        if criterion == "bic":
            ranking_score = bic_score
        elif criterion == "predictive":
            ranking_score = (
                pred_metric + float(sig["penalty"])
                if math.isfinite(pred_metric)
                else float("inf")
            )
        else:  # bic_predictive / auto
            ranking_score = (
                (float(fit.bic) if math.isfinite(float(fit.bic)) else float("inf"))
                + (pred_metric if math.isfinite(pred_metric) else 0.0)
                + float(sig["penalty"])
            )
        fit_record["bic_score"] = bic_score
        fit_record["ranking_score"] = ranking_score
        fit_record["predictive_metric"] = pred_metric
        fit_record["fit"] = fit
        fit_record["_effective_spec"] = effective_spec
        record_rows.append(fit_record)

    successful = [
        record
        for record in record_rows
        if record.get("fit_status") == "ok"
        and record.get("fit") is not None
        and math.isfinite(float(record.get("ranking_score", float("inf"))))
    ]
    if not successful:
        raise RuntimeError(
            "No spatial-temporal candidate produced a finite ranked fit. "
            f"Rejected: {_json_safe(rejected)}"
        )

    # Ranking -----------------------------------------------------------------
    best_score = min(float(record["ranking_score"]) for record in successful)
    tolerance = float(min_improvement)
    eligible = [
        record
        for record in successful
        if float(record["ranking_score"]) <= best_score + tolerance + 1e-12
    ]
    eligible.sort(
        key=lambda record: (
            float(record["effective_df"]),
            int(record["n_parameters"]),
            float(record["ranking_score"]),
            str(record["spec_fingerprint"]),
            str(record["label"]),
        )
    )
    selected_record = eligible[0]
    selected_candidate = next(
        candidate
        for candidate, _effective, _design in valid_candidates
        if candidate.label == selected_record["label"]
    )
    selected_fit = selected_record["fit"]

    # Stable ranks for every successful record (lower score first; simpler
    # model breaks exact ties).  Failed records remain at the end.
    ordered_successful = sorted(
        successful,
        key=lambda record: (
            float(record["ranking_score"]),
            float(record["effective_df"]),
            int(record["n_parameters"]),
            str(record["spec_fingerprint"]),
            str(record["label"]),
        ),
    )
    rank_by_label = {
        record["label"]: index + 1 for index, record in enumerate(ordered_successful)
    }
    for record in record_rows:
        record["rank"] = rank_by_label.get(record["label"])
        record["selected"] = record["label"] == selected_record["label"]
    ordered_rows = sorted(
        record_rows,
        key=lambda record: (
            record["rank"] is None,
            record["rank"] if record["rank"] is not None else 10**9,
            str(record["label"]),
        ),
    )

    significance_settings = {
        "penalty": sig_penalty,
        "grouped_significance_penalty": sig_penalty,
        "alpha": sig_alpha,
        "groups": None
        if significance_groups is None
        else list(significance_groups),
        "mode": significance_penalty_mode,
        "constrained": bool(significance_constrained),
        "scope": "exploratory_model_selection_not_post_selection_inference",
    }
    if significance_constrained:
        # Optional requirement: selected candidate must have no insignificant
        # configured groups.  Applied only as an explicit policy.
        sig = selected_record.get("significance", {})
        if sig.get("insignificant_groups"):
            raise RuntimeError(
                "significance_constrained=True rejected the best ranking "
                "candidate because required groups were insignificant: "
                + ", ".join(sig["insignificant_groups"])
            )

    ranking_policy = {
        "criterion": criterion,
        "min_improvement": float(min_improvement),
        "penalty_strength": float(penalty_strength),
        "penalty_groups": list(penalty_groups),
        "significance_penalty": sig_penalty,
        "significance_alpha": sig_alpha,
        "significance_penalty_mode": significance_penalty_mode,
        "tie_break": [
            "effective_df",
            "n_parameters",
            "ranking_score",
            "spec_fingerprint",
            "label",
        ],
    }

    # Store held-out predictions under original row labels where possible.
    held_out_indexed = {
        label: pd.Series(
            series.to_numpy(dtype=float),
            index=original_index,
            name=series.name,
        )
        for label, series in held_out.items()
        if len(series) == len(original_index)
    }

    return SpatialTemporalSearchResult(
        outcome_col=str(outcome_col),
        family=canonical_family,
        selected_candidate=selected_candidate,
        selected_model=selected_fit,
        records=ordered_rows,
        rejected=rejected,
        unsupported=unsupported,
        criterion=criterion,
        significance_settings=MappingProxyType(significance_settings),
        candidate_fits=MappingProxyType(fits),
        held_out_predictions=MappingProxyType(held_out_indexed),
        folds=tuple(
            {
                "fold_id": fold["fold_id"],
                "train_positions": [
                    int(value) for value in fold["train_positions"]
                ],
                "test_positions": [
                    int(value) for value in fold["test_positions"]
                ],
            }
            for fold in folds_normalised
        ),
        ranking_policy=MappingProxyType(ranking_policy),
    )


def fit_segment_temporal_search(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: Optional[SpatialTemporalSpec] = None,
    **kwargs: Any,
) -> SpatialTemporalSearchResult:
    """Alias for :func:`fit_spatial_temporal_search`."""

    return fit_spatial_temporal_search(frame, outcome_col, spec, **kwargs)


def search_spatial_temporal_models(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: Optional[SpatialTemporalSpec] = None,
    **kwargs: Any,
) -> SpatialTemporalSearchResult:
    """Alias for :func:`fit_spatial_temporal_search`."""

    return fit_spatial_temporal_search(frame, outcome_col, spec, **kwargs)
