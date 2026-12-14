"""Nested model selection and leakage-safe count predictions.

The workflow fits every preprocessing step on the outer training rows and
never reads the held-out response while it selects or fits a model:

1. Fit the transforms on the outer training rows only.
2. Cross-fit the generated features on the outer training rows with inner
   folds, so no training row sees a feature built from its own outcome.
3. Score each candidate on the inner test rows only.
4. Fit the best candidate on all outer training rows.
5. Predict the outer test rows from a table without the response column.

Only Poisson and NB2 count families are supported here; zero-inflated and
hurdle families are not part of this workflow (issue #28 capability audit).

Transforms follow the scikit-learn protocol: ``fit(frame)`` and
``transform(frame)``.  A generated feature follows ``fit(frame, y)`` and
``transform(frame)``.  A generator sees outcomes of training rows only.

Each fitted fold records the full fit metadata set (family, dispersion
parameterisation, offset, likelihood constants, convergence, model mask,
seed and package version).  The result exposes per-observation PMF
diagnostics for the held-out rows, and each fold keeps the per-observation
inner-test log PMF of every candidate.
"""

from __future__ import annotations

import copy
import hashlib
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

try:
    from ._version import __version__
    from .validation import Fold, ValidationFolds, make_folds
except ImportError:  # pragma: no cover - flat module imports
    from _version import __version__
    from validation import Fold, ValidationFolds, make_folds

__all__ = [
    "CountModelCandidate",
    "FitConvergence",
    "LikelihoodConstants",
    "NestedFoldFit",
    "NestedValidationResult",
    "nested_select_fit_predict",
]

COUNT_FAMILIES = ("poisson", "nb")


class _FitFailure(RuntimeError):
    """A candidate could not be fit on one inner fold."""


@dataclass(frozen=True)
class CountModelCandidate:
    """One count model to compare in the inner folds.

    ``family`` is ``"poisson"`` or ``"nb"`` (NB2, with variance
    ``mu + alpha * mu**2``).  ``features`` names columns after the transforms
    and generated features are applied.  An empty tuple fits an
    intercept-only model.
    """

    name: str
    features: tuple[str, ...]
    family: str = "poisson"

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValueError("A candidate needs a non-empty name.")
        features = tuple(str(feature) for feature in self.features)
        if len(set(features)) != len(features):
            raise ValueError(
                f"Candidate {name!r} lists a feature more than once."
            )
        family = str(self.family).strip().lower()
        if family not in COUNT_FAMILIES:
            raise ValueError(
                f"Candidate {name!r} has family {self.family!r}; "
                f"use one of {list(COUNT_FAMILIES)}."
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "family", family)


@dataclass(frozen=True)
class LikelihoodConstants:
    """Data-only constants in the fitted log likelihood.

    ``included`` records that ``loglik`` and ``llf`` use the exact log PMF
    and keep every constant.  ``log_factorial_sum`` is
    ``sum(gammaln(y + 1))`` over the training rows.  Both the Poisson and
    NB2 log PMFs subtract this data-only term.  For NB2, the gamma terms
    that depend on ``alpha`` are part of the model likelihood, not
    constants.
    """

    included: bool
    log_factorial_sum: float

    def without_constants(self, loglik: float) -> float:
        """Return ``loglik`` with the data-only constant removed."""
        value = float(loglik)
        if not self.included:
            return value
        return value + self.log_factorial_sum


@dataclass(frozen=True)
class FitConvergence:
    """Optimizer convergence metadata for one fitted candidate."""

    converged: bool
    iterations: int | None = None
    function_evaluations: int | None = None
    warnflag: int | None = None


@dataclass(frozen=True)
class NestedFoldFit:
    """The fitted model and audit trail for one outer fold.

    Fit metadata is available as attributes and in :attr:`metadata`: family,
    dispersion parameterisation, offset, likelihood constants, convergence,
    model mask, seed and package version.

    ``model_mask`` is a boolean Series over ``"const"`` and every feature
    named by any supplied candidate, in first-seen order.  ``True`` marks a
    term in the fitted model.

    ``inner_logpmf`` has one row per outer-train row and one column per
    candidate.  Each value is the inner-test log PMF for the candidate fit
    that held that row out; failed candidate fits leave NaN.
    """

    fold_id: Hashable
    candidate: CountModelCandidate
    coefficients: pd.Series
    alpha: float | None
    convergence: FitConvergence
    loglik: float
    llf: float
    nobs: int
    offset_column: str | None
    likelihood_constants: LikelihoodConstants
    model_mask: pd.Series
    train_index: pd.Index
    inner_folds: tuple[Fold, ...]
    inner_logpmf: pd.DataFrame
    cross_fitted_features: pd.DataFrame
    transforms: Mapping[str, Any] = field(repr=False)
    generated: Mapping[str, Any] = field(repr=False)
    seed: int | None = None
    package_version: str = __version__

    @property
    def family(self) -> str:
        return self.candidate.family

    @property
    def converged(self) -> bool:
        return self.convergence.converged

    @property
    def dispersion(self) -> float | None:
        return self.alpha

    @property
    def dispersion_parameterisation(self) -> str | None:
        if self.candidate.family == "poisson":
            return None
        return "NB2: Var = mu + alpha * mu**2"

    @property
    def metadata(self) -> dict[str, Any]:
        """The full fit metadata set for this fold."""
        return {
            "family": self.family,
            "dispersion_parameterisation": self.dispersion_parameterisation,
            "offset": self.offset_column,
            "likelihood_constants": self.likelihood_constants,
            "convergence": self.convergence,
            "model_mask": self.model_mask,
            "seed": self.seed,
            "package_version": self.package_version,
        }


@dataclass(frozen=True)
class NestedValidationResult:
    """Predictions and diagnostics from one nested validation run.

    ``diagnostics`` is indexed like ``predictions``.  Its columns are
    ``fold_id``, ``candidate``, ``family``, ``observed``,
    ``predicted_mean``, ``predicted_variance``, ``log_pmf``,
    ``zero_probability``, ``deviance_residual`` and ``pearson_residual``.
    """

    folds: ValidationFolds
    fits: tuple[NestedFoldFit, ...]
    predictions: pd.Series
    logpmf: pd.Series
    diagnostics: pd.DataFrame
    selection_scores: pd.DataFrame
    seed: int | None = None

    @property
    def selected(self) -> pd.Series:
        """The selected candidate name for each outer fold."""
        return pd.Series(
            {fit.fold_id: fit.candidate.name for fit in self.fits},
            name="candidate",
            dtype=object,
        )

    @property
    def selection_counts(self) -> pd.Series:
        """How often each candidate won across the outer folds."""
        return self.selected.value_counts()


def nested_select_fit_predict(
    data: pd.DataFrame,
    response: str,
    *,
    candidates: Sequence[CountModelCandidate],
    folds: ValidationFolds | None = None,
    groups: Sequence | None = None,
    n_splits: int = 5,
    inner_splits: int = 5,
    random_state: int | None = None,
    transforms: Mapping[str, Any] | None = None,
    generated: Mapping[str, Any] | None = None,
    offset: str | None = None,
) -> NestedValidationResult:
    """Select, fit and predict count models without outcome leakage.

    ``data`` holds the rows, the integer ``response`` column and every
    feature.  ``candidates`` give the feature sets and count families to
    compare.  ``folds`` gives the outer splits; if omitted, grouped folds are
    built from ``groups``, or random folds from ``n_splits`` and
    ``random_state``.

    Each outer fold repeats this sequence:

    * transforms are fit on the outer training rows only;
    * generated features are cross-fitted with ``inner_splits`` inner folds;
    * every candidate is scored by mean inner-test log PMF;
    * the winner is fit on the outer training rows;
    * outer test rows are predicted from a frame without ``response``.

    ``offset`` names a column that is added directly to the linear predictor.
    It must already be on the log scale, for example ``log(exposure)``, as in
    :func:`metacountregressor.build_bayesian_model`.

    The test response is read only after the test predictions are made, to
    score the held-out log PMF.

    Each fit records the full fit metadata set, including the likelihood
    constants, convergence details and a model mask over the supplied
    candidate features.  ``result.diagnostics`` gives per-observation
    held-out PMF diagnostics, and ``fit.inner_logpmf`` gives per-observation
    inner-test log PMFs for every candidate.
    """
    _check_inputs(data, response, offset, candidates)
    group_values = _aligned_values(groups, data.index, "groups")

    if folds is None:
        folds = make_folds(
            data,
            groups=group_values,
            n_splits=n_splits,
            random_state=random_state,
        )
    else:
        if not isinstance(folds, ValidationFolds):
            raise TypeError("folds must be a ValidationFolds instance.")
        if not folds.index.equals(data.index):
            raise ValueError(
                "folds.index does not match the data index; rebuild the folds "
                "from this table."
            )
        _check_fold_groups(folds, group_values)

    if not isinstance(inner_splits, (int, np.integer)) or inner_splits < 2:
        raise ValueError("inner_splits must be an integer of at least 2.")

    feature_columns = [
        column
        for column in data.columns
        if column != response and column != offset
    ]
    feature_frame = data.loc[:, feature_columns]
    response_values = data[response].to_numpy(dtype=float)
    offset_values = (
        np.zeros(len(data), dtype=float)
        if offset is None
        else data[offset].to_numpy(dtype=float)
    )
    feature_pool: list[str] = []
    for candidate in candidates:
        for feature in candidate.features:
            if feature not in feature_pool:
                feature_pool.append(feature)

    fits: list[NestedFoldFit] = []
    prediction_parts: list[pd.Series] = []
    logpmf_parts: list[pd.Series] = []
    diagnostic_parts: list[pd.DataFrame] = []
    score_rows: dict[Hashable, dict[str, float]] = {}

    for fold in folds:
        train_positions = np.asarray(fold.train_positions, dtype=int)
        test_positions = np.asarray(fold.test_positions, dtype=int)
        train_features = feature_frame.iloc[train_positions]
        test_features = feature_frame.iloc[test_positions]
        y_train = response_values[train_positions]
        offset_train = offset_values[train_positions]
        offset_test = offset_values[test_positions]

        train_frame, fitted_transforms = _fit_transforms(
            transforms, train_features, response
        )
        test_frame = _apply_transforms(fitted_transforms, test_features)
        _reject_reserved_columns(test_frame, response, phase="transform")

        train_groups = (
            None
            if group_values is None
            else np.asarray(group_values)[train_positions]
        )
        inner_folds = _make_inner_folds(
            train_features.index,
            train_groups,
            inner_splits,
            random_state,
            fold.fold_id,
        )
        train_frame, fitted_generated, generated_columns = (
            _cross_fit_generated(
                generated,
                train_frame,
                y_train,
                inner_folds,
            )
        )
        test_frame = _apply_generated(
            fitted_generated, generated_columns, test_frame
        )
        _reject_reserved_columns(train_frame, response, phase="generated")
        _reject_reserved_columns(test_frame, response, phase="generated")

        scores, failures, inner_logpmf = _score_candidates(
            candidates,
            train_frame,
            y_train,
            offset_train,
            inner_folds,
        )
        score_rows[fold.fold_id] = scores
        selected = _select_candidate(
            candidates, scores, fold.fold_id, failures
        )

        final_fit = _fit_candidate(
            selected, train_frame, y_train, offset_train
        )
        mu_test = _predict_mean(
            final_fit, selected, test_frame, offset_test
        )

        prediction_parts.append(
            pd.Series(
                mu_test,
                index=test_features.index,
                name="predicted_mean",
            )
        )

        # Only now, after the predictions, read the held-out response.
        y_test = response_values[test_positions]
        log_values = _logpmf(
            selected.family, y_test, mu_test, final_fit.alpha
        )
        logpmf_parts.append(
            pd.Series(
                log_values,
                index=test_features.index,
                name="log_pmf",
            )
        )
        diagnostic_parts.append(
            _diagnostics_frame(
                fold.fold_id,
                selected,
                y_test,
                mu_test,
                final_fit.alpha,
                log_values,
                test_features.index,
            )
        )

        generated_column_names = [
            column
            for columns in generated_columns.values()
            for column in columns
        ]
        fits.append(
            NestedFoldFit(
                fold_id=fold.fold_id,
                candidate=selected,
                coefficients=final_fit.coefficients,
                alpha=final_fit.alpha,
                convergence=final_fit.convergence,
                loglik=final_fit.loglik,
                llf=final_fit.llf,
                nobs=final_fit.nobs,
                offset_column=offset,
                likelihood_constants=final_fit.likelihood_constants,
                model_mask=_model_mask(selected, feature_pool),
                train_index=train_features.index,
                inner_folds=inner_folds,
                inner_logpmf=inner_logpmf,
                cross_fitted_features=train_frame.loc[
                    :, generated_column_names
                ],
                transforms=dict(fitted_transforms),
                generated=dict(fitted_generated),
                seed=random_state,
            )
        )

    predictions = pd.concat(prediction_parts)
    logpmf = pd.concat(logpmf_parts)
    diagnostics = pd.concat(diagnostic_parts)
    if len(folds) > 1:
        predictions = predictions.reindex(folds.index)
        logpmf = logpmf.reindex(folds.index)
        diagnostics = diagnostics.reindex(folds.index)

    return NestedValidationResult(
        folds=folds,
        fits=tuple(fits),
        predictions=predictions.astype(float),
        logpmf=logpmf.astype(float),
        diagnostics=diagnostics,
        selection_scores=pd.DataFrame(score_rows).T,
        seed=random_state,
    )


def _check_inputs(
    data: pd.DataFrame,
    response: str,
    offset: str | None,
    candidates: Sequence[CountModelCandidate],
) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if not data.index.is_unique:
        raise ValueError(
            "The row index must be unique; predictions keep the row labels."
        )
    if not data.columns.is_unique:
        raise ValueError("data must not repeat a column name.")
    if response not in data.columns:
        raise ValueError(f"response {response!r} is not a column of data.")
    values = data[response].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("response must contain only finite values.")
    if (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("response must contain non-negative integers.")
    if offset is not None:
        if offset not in data.columns:
            raise ValueError(f"offset {offset!r} is not a column of data.")
        offset_values = data[offset].to_numpy(dtype=float)
        if not np.isfinite(offset_values).all():
            raise ValueError("offset must contain only finite values.")
    if not candidates:
        raise ValueError("Give at least one candidate model.")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("Candidate names must be unique.")
    for candidate in candidates:
        if not isinstance(candidate, CountModelCandidate):
            raise TypeError(
                "Every candidate must be a CountModelCandidate instance."
            )
        for feature in candidate.features:
            if feature == response:
                raise ValueError(
                    f"Candidate {candidate.name!r} uses the response as a "
                    "feature; that leaks the outcome."
                )
            if offset is not None and feature == offset:
                raise ValueError(
                    f"Candidate {candidate.name!r} uses the offset as a "
                    "feature; pass it with offset= instead."
                )


def _aligned_values(
    values: Sequence | None, index: pd.Index, name: str
) -> np.ndarray | None:
    if values is None:
        return None
    if isinstance(values, pd.Series) and not values.index.equals(index):
        raise ValueError(
            f"{name} is a pandas Series whose index does not match the data."
        )
    if len(values) != len(index):
        raise ValueError(
            f"{name} must have one value per row: got {len(values)}, "
            f"need {len(index)}."
        )
    array = np.asarray(values)
    if pd.isna(array).any():
        raise ValueError(f"{name} must not contain missing values.")
    return array


def _check_fold_groups(
    folds: ValidationFolds, group_values: np.ndarray | None
) -> None:
    if group_values is None:
        return
    for fold in folds:
        train_groups = set(group_values[fold.train_positions])
        test_groups = set(group_values[fold.test_positions])
        shared = train_groups & test_groups
        if shared:
            raise ValueError(
                f"Fold {fold.fold_id!r} shares groups between train and "
                f"test: {list(shared)[:5]}"
            )


def _derive_seed(seed: int | None, fold_id: Hashable) -> int | None:
    if seed is None:
        return None
    digest = hashlib.sha256(f"{seed}|{fold_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _make_inner_folds(
    train_index: pd.Index,
    train_groups: np.ndarray | None,
    inner_splits: int,
    seed: int | None,
    fold_id: Hashable,
) -> tuple[Fold, ...]:
    local_seed = _derive_seed(seed, fold_id)
    if train_groups is None:
        splits = min(inner_splits, len(train_index))
        if splits < 2:
            raise ValueError(
                "An outer training set needs at least two rows for inner "
                "validation."
            )
        inner = make_folds(
            train_index, n_splits=splits, random_state=local_seed
        )
    else:
        splits = min(inner_splits, len(pd.unique(train_groups)))
        if splits < 2:
            raise ValueError(
                "An outer training set needs at least two groups for inner "
                "validation."
            )
        inner = make_folds(
            train_index,
            groups=train_groups,
            n_splits=splits,
            random_state=local_seed,
        )
    return inner.folds


def _check_transformer(
    name: str, transformer: Any, kind: str
) -> None:
    if not hasattr(transformer, "fit") or not hasattr(
        transformer, "transform"
    ):
        raise TypeError(
            f"{kind} {name!r} must have fit() and transform() methods."
        )


def _fit_transforms(
    specs: Mapping[str, Any] | None,
    frame: pd.DataFrame,
    response: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fitted: dict[str, Any] = {}
    out = frame.copy()
    for name, spec in (specs or {}).items():
        _check_transformer(name, spec, "transform")
        local = copy.deepcopy(spec)
        local.fit(out)
        produced = local.transform(out)
        out = _merge_produced(out, name, produced, out.index)
        if response in out.columns:
            raise ValueError(
                f"Transform {name!r} produced the response column; that "
                "leaks the outcome."
            )
        fitted[str(name)] = local
    return out, fitted


def _apply_transforms(
    fitted: Mapping[str, Any], frame: pd.DataFrame
) -> pd.DataFrame:
    out = frame.copy()
    for name, transformer in fitted.items():
        produced = transformer.transform(out)
        out = _merge_produced(out, name, produced, out.index)
    return out


def _cross_fit_generated(
    specs: Mapping[str, Any] | None,
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    inner_folds: tuple[Fold, ...],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, list[str]]]:
    if not specs:
        return train_frame, {}, {}

    collected: dict[str, pd.DataFrame] = {}
    for inner_fold in inner_folds:
        inner_train = train_frame.iloc[inner_fold.train_positions]
        inner_test = train_frame.iloc[inner_fold.test_positions]
        y_inner = y_train[inner_fold.train_positions]
        for raw_name, spec in specs.items():
            name = str(raw_name)
            _check_transformer(name, spec, "generated feature")
            local = copy.deepcopy(spec)
            local.fit(inner_train, y_inner)
            produced = _as_frame(
                local.transform(inner_test), inner_test.index, name
            )
            if name not in collected:
                collected[name] = pd.DataFrame(
                    np.nan,
                    index=train_frame.index,
                    columns=produced.columns,
                    dtype=float,
                )
            elif list(collected[name].columns) != list(produced.columns):
                raise ValueError(
                    f"Generated feature {name!r} changed its columns between "
                    "inner folds."
                )
            collected[name].loc[inner_test.index, produced.columns] = (
                produced.to_numpy(dtype=float)
            )

    out_train = train_frame.copy()
    fitted: dict[str, Any] = {}
    expected_columns: dict[str, list[str]] = {}
    for raw_name, spec in specs.items():
        name = str(raw_name)
        values = collected[name]
        if values.isna().any().any():
            raise RuntimeError(
                f"Generated feature {name!r} did not cover every training "
                "row; the inner folds must test each row once."
            )
        out_train = _merge_produced(out_train, name, values, train_frame.index)
        local = copy.deepcopy(spec)
        local.fit(train_frame, y_train)
        fitted[name] = local
        expected_columns[name] = [str(column) for column in values.columns]
    return out_train, fitted, expected_columns


def _apply_generated(
    fitted: Mapping[str, Any],
    expected_columns: Mapping[str, list[str]],
    frame: pd.DataFrame,
) -> pd.DataFrame:
    out = frame.copy()
    for name, generator in fitted.items():
        produced = _as_frame(
            generator.transform(frame), frame.index, str(name)
        )
        if list(produced.columns) != expected_columns[str(name)]:
            raise ValueError(
                f"Generated feature {name!r} returned different columns on "
                "the held-out rows."
            )
        out = _merge_produced(out, name, produced, frame.index)
    return out


def _as_frame(produced: Any, index: pd.Index, name: str) -> pd.DataFrame:
    if isinstance(produced, pd.DataFrame):
        frame = produced.copy()
        if not frame.index.equals(index):
            raise ValueError(
                f"{name!r} returned a frame with a different index."
            )
        frame.columns = [str(column) for column in frame.columns]
    elif isinstance(produced, pd.Series):
        if not produced.index.equals(index):
            raise ValueError(
                f"{name!r} returned a Series with a different index."
            )
        column = str(name) if produced.name is None else str(produced.name)
        frame = produced.to_frame(column)
    else:
        values = np.asarray(produced, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] != len(index):
            raise ValueError(
                f"{name!r} must return one row per observation."
            )
        columns = (
            [name]
            if values.shape[1] == 1
            else [f"{name}_{i}" for i in range(values.shape[1])]
        )
        frame = pd.DataFrame(values, index=index, columns=columns)
    if frame.columns.has_duplicates:
        raise ValueError(f"{name!r} repeats a column name.")
    return frame


def _merge_produced(
    frame: pd.DataFrame,
    name: str,
    produced: Any,
    index: pd.Index,
) -> pd.DataFrame:
    block = _as_frame(produced, index, name)
    out = frame.drop(
        columns=[column for column in block.columns if column in frame.columns]
    )
    return pd.concat([out, block], axis=1)


def _reject_reserved_columns(
    frame: pd.DataFrame, response: str, *, phase: str
) -> None:
    if response in frame.columns:
        raise ValueError(
            f"The {phase} step produced the response column; that leaks the "
            "outcome."
        )


def _feature_matrix(
    frame: pd.DataFrame, features: Sequence[str]
) -> np.ndarray:
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise ValueError(
            "Candidate features are missing after the transforms and "
            f"generated features: {missing}"
        )
    if not features:
        return np.zeros((len(frame), 0), dtype=float)
    values = frame.loc[:, list(features)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "Candidate features contain non-finite values after the "
            "transforms and generated features."
        )
    return values


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _model_mask(
    candidate: CountModelCandidate, feature_pool: Sequence[str]
) -> pd.Series:
    selected = set(candidate.features)
    values = [True] + [feature in selected for feature in feature_pool]
    return pd.Series(
        values,
        index=pd.Index(["const", *feature_pool]),
        name="in_model",
        dtype=bool,
    )


def _fit_candidate(
    candidate: CountModelCandidate,
    frame: pd.DataFrame,
    y: np.ndarray,
    offset: np.ndarray,
) -> "_ModelFit":
    features = _feature_matrix(frame, candidate.features)
    design = sm.add_constant(features, has_constant="add")
    if candidate.family == "poisson":
        model = sm.Poisson(y, design, offset=offset)
    else:
        model = sm.NegativeBinomial(y, design, offset=offset)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(disp=False, maxiter=500)
    except Exception as exc:  # numerical failure of one candidate
        raise _FitFailure(
            f"Candidate {candidate.name!r} failed to fit: {exc}"
        ) from exc

    params = np.asarray(result.params, dtype=float)
    if not np.isfinite(params).all():
        raise _FitFailure(
            f"Candidate {candidate.name!r} returned non-finite parameters."
        )
    if candidate.family == "nb":
        beta = params[:-1]
        alpha = float(params[-1])
        if not np.isfinite(alpha) or alpha <= 0:
            raise _FitFailure(
                f"Candidate {candidate.name!r} returned an invalid "
                f"dispersion: {alpha}"
            )
    else:
        beta = params
        alpha = None
    mu = np.exp(np.clip(design @ beta + offset, -30.0, 30.0))
    loglik = float(np.sum(_logpmf(candidate.family, y, mu, alpha)))
    if not np.isfinite(loglik):
        raise _FitFailure(
            f"Candidate {candidate.name!r} returned a non-finite "
            "log-likelihood."
        )
    retvals = getattr(result, "mle_retvals", {}) or {}
    convergence = FitConvergence(
        converged=bool(retvals.get("converged", True)),
        iterations=_optional_int(retvals.get("iterations")),
        function_evaluations=_optional_int(retvals.get("fcalls")),
        warnflag=_optional_int(retvals.get("warnflag")),
    )
    log_factorial_sum = float(
        np.sum(gammaln(np.asarray(y, dtype=float) + 1.0))
    )
    names = ["const", *candidate.features]
    return _ModelFit(
        coefficients=pd.Series(beta, index=names, name="coefficient"),
        alpha=alpha,
        convergence=convergence,
        llf=float(result.llf),
        loglik=loglik,
        nobs=len(y),
        likelihood_constants=LikelihoodConstants(
            included=True,
            log_factorial_sum=log_factorial_sum,
        ),
    )


def _predict_mean(
    fit: "_ModelFit",
    candidate: CountModelCandidate,
    frame: pd.DataFrame,
    offset: np.ndarray,
) -> np.ndarray:
    features = _feature_matrix(frame, candidate.features)
    design = sm.add_constant(features, has_constant="add")
    beta = fit.coefficients.to_numpy(dtype=float)
    return np.exp(np.clip(design @ beta + offset, -30.0, 30.0))


def _logpmf(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    alpha: float | None,
) -> np.ndarray:
    y_values = np.asarray(y, dtype=float)
    means = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e100)
    if family == "poisson":
        return poisson.logpmf(y_values, means)
    dispersion = max(float(alpha), 1e-12)
    return nbinom.logpmf(
        y_values,
        1.0 / dispersion,
        1.0 / (1.0 + dispersion * means),
    )


def _predicted_variance(
    family: str, mu: np.ndarray, alpha: float | None
) -> np.ndarray:
    means = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e100)
    if family == "poisson":
        return means
    dispersion = max(float(alpha), 1e-12)
    return means + dispersion * means**2


def _deviance_residual(
    family: str, y: np.ndarray, mu: np.ndarray, alpha: float | None
) -> np.ndarray:
    y_values = np.asarray(y, dtype=float)
    means = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e100)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(y_values > 0, np.log(y_values / means), 0.0)
    if family == "poisson":
        deviance = 2.0 * (y_values * log_ratio - (y_values - means))
    else:
        dispersion = max(float(alpha), 1e-12)
        deviance = 2.0 * (
            y_values * log_ratio
            - (y_values + 1.0 / dispersion)
            * (
                np.log1p(dispersion * y_values)
                - np.log1p(dispersion * means)
            )
        )
    deviance = np.maximum(deviance, 0.0)
    return np.sign(y_values - means) * np.sqrt(deviance)


def _pearson_residual(
    family: str, y: np.ndarray, mu: np.ndarray, alpha: float | None
) -> np.ndarray:
    y_values = np.asarray(y, dtype=float)
    means = np.clip(np.asarray(mu, dtype=float), 1e-12, 1e100)
    variance = _predicted_variance(family, means, alpha)
    return (y_values - means) / np.sqrt(variance)


def _diagnostics_frame(
    fold_id: Hashable,
    candidate: CountModelCandidate,
    y: np.ndarray,
    mu: np.ndarray,
    alpha: float | None,
    logpmf: np.ndarray,
    index: pd.Index,
) -> pd.DataFrame:
    zero_logpmf = _logpmf(
        candidate.family, np.zeros(len(index), dtype=float), mu, alpha
    )
    return pd.DataFrame(
        {
            "fold_id": [fold_id] * len(index),
            "candidate": [candidate.name] * len(index),
            "family": [candidate.family] * len(index),
            "observed": np.asarray(y, dtype=float),
            "predicted_mean": np.asarray(mu, dtype=float),
            "predicted_variance": _predicted_variance(
                candidate.family, mu, alpha
            ),
            "log_pmf": np.asarray(logpmf, dtype=float),
            "zero_probability": np.exp(zero_logpmf),
            "deviance_residual": _deviance_residual(
                candidate.family, y, mu, alpha
            ),
            "pearson_residual": _pearson_residual(
                candidate.family, y, mu, alpha
            ),
        },
        index=index,
    )


def _score_candidates(
    candidates: Sequence[CountModelCandidate],
    frame: pd.DataFrame,
    y: np.ndarray,
    offset: np.ndarray,
    inner_folds: tuple[Fold, ...],
) -> tuple[dict[str, float], dict[str, str], pd.DataFrame]:
    scores: dict[str, list[float]] = {
        candidate.name: [] for candidate in candidates
    }
    causes: dict[str, str] = {}
    inner_logpmf = pd.DataFrame(
        np.nan,
        index=frame.index,
        columns=[candidate.name for candidate in candidates],
        dtype=float,
    )
    for inner_fold in inner_folds:
        train = np.asarray(inner_fold.train_positions, dtype=int)
        test = np.asarray(inner_fold.test_positions, dtype=int)
        for position, candidate in enumerate(candidates):
            try:
                fit = _fit_candidate(
                    candidate,
                    frame.iloc[train],
                    y[train],
                    offset[train],
                )
            except _FitFailure as exc:
                scores[candidate.name].append(-np.inf)
                causes.setdefault(candidate.name, str(exc))
                continue
            mu = _predict_mean(
                fit, candidate, frame.iloc[test], offset[test]
            )
            values = _logpmf(candidate.family, y[test], mu, fit.alpha)
            scores[candidate.name].append(float(np.mean(values)))
            inner_logpmf.iloc[test, position] = values
    return (
        {
            name: float(np.mean(values))
            for name, values in scores.items()
        },
        causes,
        inner_logpmf,
    )


def _select_candidate(
    candidates: Sequence[CountModelCandidate],
    scores: Mapping[str, float],
    fold_id: Hashable,
    causes: Mapping[str, str] | None = None,
) -> CountModelCandidate:
    finite = [
        candidate
        for candidate in candidates
        if np.isfinite(scores[candidate.name])
    ]
    if not finite:
        detail = ""
        if causes:
            detail = " " + "; ".join(list(causes.values())[:3])
        raise RuntimeError(
            f"Every candidate failed to fit in outer fold {fold_id!r}."
            f"{detail}"
        )
    ranked = sorted(
        finite,
        key=lambda candidate: (
            -scores[candidate.name],
            len(candidate.features),
            candidate.name,
        ),
    )
    return ranked[0]


@dataclass(frozen=True)
class _ModelFit:
    coefficients: pd.Series
    alpha: float | None
    convergence: FitConvergence
    llf: float
    loglik: float
    nobs: int
    likelihood_constants: LikelihoodConstants
