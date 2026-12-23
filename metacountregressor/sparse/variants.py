"""Variant execution plus all sparse and panel plan construction.

``VariantRunner`` owns the per-variant local RNG, the optional warm-start
chain, the single joblib dispatch, result collection, and the grid,
bootstrap, perturbation, leave-one-out and sparsity-path plans.  The panel
leave-one-out and panel sweep wrappers also live here; ``SparseSolver`` and
``RiskPredictor`` only adapt their public data/config to this owner.

``SparseVariantFactory`` and ``PanelVariantFactory`` remain as deprecated
shims that bind their arguments and forward to this owner; they hold no plan
logic of their own.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
from joblib import Parallel, delayed

from .panel import PanelGeometry, RiskPanel
from .sparse_bayes import SparseBayesianRegressor


class BootstrapEnsemble(list):
    """Fitted bootstrap models plus the feature and sample map for each draw."""

    def __init__(self, models, feature_indices, sample_indices):
        super().__init__(models)
        self.feature_indices = [
            np.array(indices, copy=True) for indices in feature_indices
        ]
        self.sample_indices = [
            np.array(indices, copy=True) for indices in sample_indices
        ]

    def copy(self):
        """Preserve the feature/sample maps when copying the ensemble."""
        return BootstrapEnsemble(
            list(self), self.feature_indices, self.sample_indices
        )


@dataclass(frozen=True)
class VariantOutput:
    """A variant's collected value and the state the next chained variant uses."""

    value: Any
    warm_start: Any = None


@dataclass(frozen=True)
class Variant:
    """One fit/report unit in a variant run."""

    name: str
    run: Callable[[Any, np.random.Generator], VariantOutput]
    chain: bool = False


def _invoke(variant: Variant, seed: int) -> Any:
    """Run one independent variant in a worker with its own local RNG."""
    output = variant.run(None, np.random.default_rng(seed))
    if not isinstance(output, VariantOutput):
        raise TypeError(f"variant {variant.name!r} must return VariantOutput")
    return output.value


class VariantRunner:
    """Run variants and own their construction and report policy.

    Independent variants may be parallelised.  Chained variants (a sparsity
    path) run in order and hand the previous ``VariantOutput.warm_start`` to
    the next variant.
    """

    def __init__(self, n_jobs: int = 1, seed: Optional[int] = 0):
        if n_jobs == 0:
            raise ValueError("n_jobs must be non-zero")
        self.n_jobs = n_jobs
        self._rng = np.random.default_rng(seed)
        self.results: List[Any] = []

    def run(self, variants: Iterable[Variant]) -> List[Any]:
        variants = list(variants)
        if not variants:
            self.results = []
            return []

        seeds = self._rng.integers(
            0, np.iinfo(np.uint32).max, size=len(variants), dtype=np.uint32
        )

        if any(variant.chain for variant in variants):
            if self.n_jobs != 1:
                raise ValueError("chained variants cannot be parallelised")
            results: List[Any] = []
            previous = None
            for variant, seed in zip(variants, seeds):
                output = variant.run(previous, np.random.default_rng(int(seed)))
                if not isinstance(output, VariantOutput):
                    raise TypeError(
                        f"variant {variant.name!r} must return VariantOutput"
                    )
                results.append(output.value)
                if variant.chain:
                    previous = output.warm_start
        elif self.n_jobs == 1:
            results = [
                _invoke(variant, int(seed))
                for variant, seed in zip(variants, seeds)
            ]
        else:
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(_invoke)(variant, int(seed))
                for variant, seed in zip(variants, seeds)
            )

        self.results = results
        return results

    @staticmethod
    def _single(name: str, fit: Callable[[np.random.Generator], VariantOutput]) -> Variant:
        """Build an independent variant from a fit callable."""
        def run(previous, rng):
            return fit(rng)

        return Variant(name=name, run=run)

    @staticmethod
    def _chained(name: str, fit: Callable[[Any], VariantOutput]) -> Variant:
        """Build a chained variant from a previous-state callable."""
        def run(previous, rng):
            return fit(previous)

        return Variant(name=name, run=run, chain=True)

    def solve_one(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        param_overrides: Optional[Dict] = None,
        warm_start_from: Optional[SparseBayesianRegressor] = None,
        seed: Optional[int] = None,
    ) -> SparseBayesianRegressor:
        """Fit one model with overrides and an optional warm start.

        ``seed`` is retained for callers of the old signature; fitting is
        deterministic and does not touch global RNG state.
        """
        config = dict(base_config)
        if param_overrides:
            config.update(param_overrides)

        model = SparseBayesianRegressor(n_features=n_features, **config)
        if warm_start_from is not None:
            model.warm_start_from(warm_start_from)
        model.fit(X, y, warm_start=warm_start_from is not None)
        return model

    def _grid_fit(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        overrides: Dict,
        base_warm_start: Optional[SparseBayesianRegressor],
    ) -> VariantOutput:
        model = self.solve_one(
            base_config,
            n_features,
            X,
            y,
            overrides,
            warm_start_from=base_warm_start,
        )
        report = model.get_sparsity_report()
        report.update({"params": overrides})
        return VariantOutput(report, model)

    def grid_variants(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List],
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Build one variant for each point in ``param_grid``."""
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combos = list(itertools.product(*values))

        plans = []
        for index, combo in enumerate(combos):
            overrides = dict(zip(keys, combo))
            plans.append(
                self._single(
                    f"grid-{index}",
                    lambda rng, overrides=overrides: self._grid_fit(
                        base_config,
                        n_features,
                        X,
                        y,
                        overrides,
                        base_warm_start,
                    ),
                )
            )
        return plans

    def sweep(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List],
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Dict]:
        """Run the hyperparameter grid and collect its reports."""
        return self.run(
            self.grid_variants(
                base_config,
                n_features,
                X,
                y,
                param_grid,
                base_warm_start,
            )
        )

    def bootstrap_variants(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        n_bootstrap: int = 50,
        sample_frac: float = 0.8,
        feature_frac: float = 1.0,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Build bootstrap variants with their feature/sample maps."""
        N, D = X.shape
        n_sample = int(N * sample_frac)
        n_feat = max(1, int(D * feature_frac))
        if base_warm_start is not None and base_warm_start.n_features != D:
            raise ValueError(
                "base_warm_start must cover the full input feature set"
            )

        def fit_bootstrap(rng):
            idx = rng.choice(N, n_sample, replace=True)
            if feature_frac < 1.0:
                feat_idx = rng.choice(D, n_feat, replace=False)
            else:
                feat_idx = np.arange(D)

            config = dict(base_config)
            config.pop("n_features", None)
            model = SparseBayesianRegressor(
                n_features=len(feat_idx), **config
            )
            if base_warm_start is not None:
                model.warm_start_from(
                    base_warm_start, feature_indices=feat_idx
                )
            model.fit(
                X[idx][:, feat_idx],
                y[idx],
                warm_start=base_warm_start is not None,
            )
            return VariantOutput(
                (
                    model,
                    np.array(feat_idx, copy=True),
                    np.array(idx, copy=True),
                )
            )

        return [
            self._single(f"bootstrap-{index}", fit_bootstrap)
            for index in range(n_bootstrap)
        ]

    def bootstrap(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        n_bootstrap: int = 50,
        sample_frac: float = 0.8,
        feature_frac: float = 1.0,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> BootstrapEnsemble:
        """Run bootstrap variants and collect models plus their maps."""
        variants = self.bootstrap_variants(
            base_config,
            n_features,
            X,
            y,
            n_bootstrap=n_bootstrap,
            sample_frac=sample_frac,
            feature_frac=feature_frac,
            base_warm_start=base_warm_start,
        )
        results = self.run(variants)
        return BootstrapEnsemble(
            [model for model, _, _ in results],
            [features for _, features, _ in results],
            [samples for _, _, samples in results],
        )

    def perturbation_variants(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        base_model: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Build noisy-design variants and retain each variant's actual seed."""

        def fit_perturbed(rng):
            X_pert = X + rng.normal(size=X.shape) * noise_scale * np.std(
                X, axis=0, keepdims=True
            )
            model = self.solve_one(
                base_config, n_features, X_pert, y, warm_start_from=base_model
            )
            seed_value = int(rng.bit_generator.seed_seq.entropy)
            return VariantOutput(
                {"model": model, "seed": seed_value}, model
            )

        return [
            self._single(f"perturb-{index}", fit_perturbed)
            for index in range(n_perturbations)
        ]

    def perturbation(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        base_model: Optional[SparseBayesianRegressor] = None,
    ) -> List[Dict]:
        """Run perturbation variants and attach feature stability."""
        variants = self.perturbation_variants(
            base_config,
            n_features,
            X,
            y,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
            base_model=base_model,
        )
        results = self.run(variants)

        active_matrix = np.zeros((n_perturbations, X.shape[1]), dtype=bool)
        for i, result in enumerate(results):
            active_matrix[i, result["model"].get_active_features()] = True
        stability = active_matrix.mean(axis=0)
        for result in results:
            result["feature_stability"] = stability
        return results

    def leave_one_out_variants(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
    ) -> List[Variant]:
        """Build exact leave-one-out sparse variants."""
        N = X.shape[0]

        def fit_loo(index):
            mask = np.ones(N, dtype=bool)
            mask[index] = False
            model = SparseBayesianRegressor(
                n_features=n_features, **base_config
            )
            model.fit(X[mask], y[mask])
            mean, std = model.predict(X[index:index + 1], return_std=True)
            return VariantOutput(
                (index, mean[0], std[0] if std is not None else 0.0),
                model,
            )

        return [
            self._single(
                f"loo-{index}",
                lambda rng, index=index: fit_loo(index),
            )
            for index in range(N)
        ]

    def leave_one_out(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Dict:
        """Run leave-one-out sparse variants and compute their metrics."""
        N = X.shape[0]
        results = self.run(
            self.leave_one_out_variants(base_config, n_features, X, y)
        )

        preds = np.zeros(N)
        pred_stds = np.zeros(N)
        for index, pred, std in results:
            preds[index] = pred
            pred_stds[index] = std

        mse = np.mean((y - preds) ** 2)
        mae = np.mean(np.abs(y - preds))
        coverage = (
            np.mean(np.abs(y - preds) < 1.96 * pred_stds)
            if np.any(pred_stds > 0)
            else np.nan
        )
        return {
            "predictions": preds,
            "pred_stds": pred_stds,
            "mse": mse,
            "mae": mae,
            "coverage_95": coverage,
            "r2": 1 - np.sum((y - preds) ** 2) / np.sum((y - np.mean(y)) ** 2),
        }

    def path_variants(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Variant]:
        """Build the chained sparsity path."""
        if alpha_grid is None:
            alpha_grid = np.logspace(-6, 2, 20)

        def fit_path(previous, a0):
            config = dict(base_config)
            config["a0"] = float(a0)
            config["b0"] = float(a0)

            model = SparseBayesianRegressor(
                n_features=n_features, **config
            )
            if previous is not None:
                model.warm_start_from(previous)
            model.fit(X, y, warm_start=previous is not None)

            report = model.get_sparsity_report()
            report["alpha_scale"] = float(a0)
            return VariantOutput(report, model)

        return [
            self._chained(
                f"path-{index}",
                lambda previous, a0=a0: fit_path(previous, a0),
            )
            for index, a0 in enumerate(alpha_grid)
        ]

    def path(
        self,
        base_config: Dict,
        n_features: int,
        X: np.ndarray,
        y: np.ndarray,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Run the chained sparsity path."""
        return self.run(
            self.path_variants(
                base_config, n_features, X, y, alpha_grid
            )
        )

    @staticmethod
    def _as_risk_panel(panel: Any) -> RiskPanel:
        """Accept either a validated panel or a raw 3-D array."""
        if isinstance(panel, RiskPanel):
            return panel
        values = np.asarray(panel)
        if values.ndim != 3:
            raise ValueError("panel must be a RiskPanel or a 3-D array")
        return PanelGeometry(values.shape[1], values.shape[2]).wrap(values)

    def panel_leave_one_out_variants(
        self,
        predictor_factory: Callable[..., Any],
        predictor_kwargs: Dict[str, Any],
        fixtures_df: Any,
        panel: Any,
    ) -> List[Variant]:
        """Build one panel fold variant per fixture."""
        panel = self._as_risk_panel(panel)
        n_fixtures = len(fixtures_df)

        def fit_fold(left_out_idx):
            mask = np.ones(n_fixtures, dtype=bool)
            mask[left_out_idx] = False

            fold_predictor = predictor_factory(**predictor_kwargs)
            fold_predictor.fit(
                fixtures_df[mask],
                panel.values[mask],
                warm_start=False,
            )

            test_fixture = fixtures_df.iloc[[left_out_idx]]
            pred, std = fold_predictor.predict(
                test_fixture, return_std=True
            )
            return VariantOutput((left_out_idx, pred[0], std[0]))

        return [
            self._single(
                f"panel-loo-{index}",
                lambda rng, index=index: fit_fold(index),
            )
            for index in range(n_fixtures)
        ]

    def panel_leave_one_out(
        self,
        predictor_factory: Callable[..., Any],
        predictor_kwargs: Dict[str, Any],
        fixtures_df: Any,
        panel: Any,
    ) -> Dict[str, Any]:
        """Run panel folds and assemble the complete LOO report."""
        panel = self._as_risk_panel(panel)
        n_fixtures = len(fixtures_df)
        results = self.run(
            self.panel_leave_one_out_variants(
                predictor_factory, predictor_kwargs, fixtures_df, panel
            )
        )

        shape = (n_fixtures,) + panel.shape[1:]
        predictions = np.zeros(shape)
        pred_stds = np.zeros(shape)
        for index, pred, std in results:
            predictions[index] = pred
            pred_stds[index] = std

        true_vals = panel.flatten()
        pred_vals = panel.geometry.flatten(predictions)
        std_vals = panel.geometry.flatten(pred_stds)

        mse = np.mean((true_vals - pred_vals) ** 2)
        mae = np.mean(np.abs(true_vals - pred_vals))
        ss_res = np.sum((true_vals - pred_vals) ** 2)
        ss_tot = np.sum((true_vals - np.mean(true_vals)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        in_interval = np.abs(true_vals - pred_vals) < 1.96 * std_vals
        coverage_95 = (
            np.mean(in_interval) if np.any(std_vals > 0) else np.nan
        )

        per_fixture = []
        for i in range(n_fixtures):
            true = true_vals[i]
            pred = pred_vals[i]
            std = std_vals[i]
            variance = np.var(true)
            per_fixture.append({
                "fixture_id": fixtures_df.iloc[i]["fixture_id"],
                "mse": float(np.mean((true - pred) ** 2)),
                "mae": float(np.mean(np.abs(true - pred))),
                "r2": (
                    float(
                        1
                        - np.sum((true - pred) ** 2)
                        / np.sum((true - np.mean(true)) ** 2)
                    )
                    if variance > 0
                    else np.nan
                ),
                "coverage_95": (
                    float(np.mean(np.abs(true - pred) < 1.96 * std))
                    if np.any(std > 0)
                    else np.nan
                ),
            })

        return {
            "predictions": predictions,
            "pred_stds": pred_stds,
            "mse": float(mse),
            "mae": float(mae),
            "r2": float(r2),
            "coverage_95": float(coverage_95),
            "per_fixture": per_fixture,
            "n_fixtures": n_fixtures,
        }

    def panel_hyperparameter_sweep(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        param_grid: Optional[Dict] = None,
    ) -> List[Dict]:
        """Run the panel's representative-panel hyperparameter grid."""
        if param_grid is None:
            param_grid = {
                "a0": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
                "b0": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
            }

        assert predictor.fitted_, "Call fit() first"
        panel = predictor.panel_geometry.wrap_for(
            risk_panel, len(fixtures_df)
        )
        X = predictor.feature_contract.transform(fixtures_df)
        y = panel.values[:, 0, 0]
        return self.sweep(
            {"max_iter": 200, "tol": 1e-5, "verbose": False},
            X.shape[1],
            X,
            y,
            param_grid=param_grid,
        )

    def panel_random_feature_sweep(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
    ) -> List[Dict]:
        """Fit the representative panel and run perturbation stability."""
        assert predictor.fitted_, "Call fit() first"
        panel = predictor.panel_geometry.wrap_for(
            risk_panel, len(fixtures_df)
        )
        X = predictor.feature_contract.transform(fixtures_df)
        y = panel.values[:, 0, 0]

        base_model = SparseBayesianRegressor(
            n_features=X.shape[1],
            a0=predictor.sparsity_prior,
            b0=predictor.sparsity_prior,
            max_iter=200,
            tol=1e-5,
        )
        base_model.fit(X, y)

        return self.perturbation(
            {"max_iter": 200, "tol": 1e-5, "verbose": False},
            X.shape[1],
            X,
            y,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
            base_model=base_model,
        )

    def panel_sparsity_path(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Run the representative panel's chained sparsity path."""
        assert predictor.fitted_, "Call fit() first"
        panel = predictor.panel_geometry.wrap_for(
            risk_panel, len(fixtures_df)
        )
        X = predictor.feature_contract.transform(fixtures_df)
        y = panel.values[:, 0, 0]

        if alpha_grid is None:
            alpha_grid = np.logspace(-6, 1, 20)
        return self.path(
            {"max_iter": 300, "tol": 1e-5},
            X.shape[1],
            X,
            y,
            alpha_grid=alpha_grid,
        )


class _VariantAdapter:
    """Shared plumbing for the deprecated variant-factory adapters.

    Subclasses bind their own arguments and forward every call.  This base
    owns the deprecation warning, the stored ``n_jobs``/``seed`` and the
    fresh-runner policy that keeps repeated calls reproducible.
    """

    def __init__(self, n_jobs: int = 1, seed: Optional[int] = 0):
        if n_jobs == 0:
            raise ValueError("n_jobs must be non-zero")
        warnings.warn(
            f"{type(self).__name__} is deprecated; call the VariantRunner "
            "plan builders directly.",
            DeprecationWarning,
            stacklevel=3,
        )
        self.n_jobs = n_jobs
        self.seed = seed

    def _runner(self, *, n_jobs: Optional[int] = None) -> VariantRunner:
        """Create the delegate runner from the stored settings."""
        return VariantRunner(
            n_jobs=self.n_jobs if n_jobs is None else n_jobs,
            seed=self.seed,
        )


class SparseVariantFactory(_VariantAdapter):
    """Deprecated adapter that binds a sparse config to ``VariantRunner``.

    The constructor contract is ``base_config, n_features, n_jobs=1, seed=0``.
    Every method forwards to the matching ``VariantRunner`` plan builder or run
    method with those first two arguments bound, and returns the runner's
    result unchanged.  No plan logic lives here.  A fresh runner is created per
    call, so repeating a call with the same ``seed`` reproduces the previous
    result.
    """

    def __init__(
        self,
        base_config: Dict,
        n_features: int,
        n_jobs: int = 1,
        seed: Optional[int] = 0,
    ):
        super().__init__(n_jobs=n_jobs, seed=seed)
        self.base_config = dict(base_config)
        self.n_features = n_features

    def _call(self, name: str, *args, **kwargs):
        """Forward to a runner method with the bound config in place."""
        method = getattr(self._runner(), name)
        return method(self.base_config, self.n_features, *args, **kwargs)

    def grid_variants(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List],
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Forward to ``VariantRunner.grid_variants``."""
        return self._call(
            "grid_variants",
            X,
            y,
            param_grid,
            base_warm_start=base_warm_start,
        )

    def sweep(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List],
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Dict]:
        """Forward to ``VariantRunner.sweep``."""
        return self._call(
            "sweep",
            X,
            y,
            param_grid,
            base_warm_start=base_warm_start,
        )

    def bootstrap_variants(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_bootstrap: int = 50,
        sample_frac: float = 0.8,
        feature_frac: float = 1.0,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Forward to ``VariantRunner.bootstrap_variants``."""
        return self._call(
            "bootstrap_variants",
            X,
            y,
            n_bootstrap=n_bootstrap,
            sample_frac=sample_frac,
            feature_frac=feature_frac,
            base_warm_start=base_warm_start,
        )

    def bootstrap(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_bootstrap: int = 50,
        sample_frac: float = 0.8,
        feature_frac: float = 1.0,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> BootstrapEnsemble:
        """Forward to ``VariantRunner.bootstrap``."""
        return self._call(
            "bootstrap",
            X,
            y,
            n_bootstrap=n_bootstrap,
            sample_frac=sample_frac,
            feature_frac=feature_frac,
            base_warm_start=base_warm_start,
        )

    def perturbation_variants(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        base_model: Optional[SparseBayesianRegressor] = None,
    ) -> List[Variant]:
        """Forward to ``VariantRunner.perturbation_variants``."""
        return self._call(
            "perturbation_variants",
            X,
            y,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
            base_model=base_model,
        )

    def perturbation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        base_model: Optional[SparseBayesianRegressor] = None,
    ) -> List[Dict]:
        """Forward to ``VariantRunner.perturbation``."""
        return self._call(
            "perturbation",
            X,
            y,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
            base_model=base_model,
        )

    def leave_one_out_variants(
        self, X: np.ndarray, y: np.ndarray
    ) -> List[Variant]:
        """Forward to ``VariantRunner.leave_one_out_variants``."""
        return self._call("leave_one_out_variants", X, y)

    def leave_one_out(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Forward to ``VariantRunner.leave_one_out``."""
        return self._call("leave_one_out", X, y)

    def path_variants(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Variant]:
        """Forward to ``VariantRunner.path_variants``."""
        return self._call("path_variants", X, y, alpha_grid=alpha_grid)

    def path(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Forward to the chained path, which always runs sequentially."""
        # A sparsity path is a warm-start chain, so it cannot be parallelised.
        runner = self._runner(n_jobs=1)
        return runner.path(
            self.base_config, self.n_features, X, y, alpha_grid=alpha_grid
        )


class PanelVariantFactory(_VariantAdapter):
    """Deprecated adapter that forwards panel plans to ``VariantRunner``.

    The constructor contract is ``(n_jobs=1, seed=0)``.  Panel data, fitted
    predictors and predictor factories are passed straight through, so the
    runner still owns every plan and every report shape.
    """

    def __init__(self, n_jobs: int = 1, seed: Optional[int] = 0):
        super().__init__(n_jobs=n_jobs, seed=seed)

    def _call(self, name: str, *args, **kwargs):
        """Forward to a panel runner method."""
        return getattr(self._runner(), name)(*args, **kwargs)

    def panel_leave_one_out_variants(
        self,
        predictor_factory: Callable[..., Any],
        predictor_kwargs: Dict[str, Any],
        fixtures_df: Any,
        panel: Any,
    ) -> List[Variant]:
        """Forward to ``VariantRunner.panel_leave_one_out_variants``."""
        return self._call(
            "panel_leave_one_out_variants",
            predictor_factory,
            predictor_kwargs,
            fixtures_df,
            panel,
        )

    def panel_leave_one_out(
        self,
        predictor_factory: Callable[..., Any],
        predictor_kwargs: Dict[str, Any],
        fixtures_df: Any,
        panel: Any,
    ) -> Dict[str, Any]:
        """Forward to ``VariantRunner.panel_leave_one_out``."""
        return self._call(
            "panel_leave_one_out",
            predictor_factory,
            predictor_kwargs,
            fixtures_df,
            panel,
        )

    def hyperparameter_sweep(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        param_grid: Optional[Dict] = None,
    ) -> List[Dict]:
        """Forward to ``VariantRunner.panel_hyperparameter_sweep``."""
        return self._call(
            "panel_hyperparameter_sweep",
            predictor,
            fixtures_df,
            risk_panel,
            param_grid=param_grid,
        )

    def random_feature_sweep(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
    ) -> List[Dict]:
        """Forward to ``VariantRunner.panel_random_feature_sweep``."""
        return self._call(
            "panel_random_feature_sweep",
            predictor,
            fixtures_df,
            risk_panel,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
        )

    def sparsity_path(
        self,
        predictor: Any,
        fixtures_df: Any,
        risk_panel: Any,
        alpha_grid: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Forward to the panel path, which always runs sequentially."""
        # A sparsity path is a warm-start chain, so it cannot be parallelised.
        runner = self._runner(n_jobs=1)
        return runner.panel_sparsity_path(
            predictor, fixtures_df, risk_panel, alpha_grid=alpha_grid
        )


def run_variants(
    variants: Iterable[Variant],
    *,
    n_jobs: int = 1,
    seed: Optional[int] = 0,
) -> List[Any]:
    """Convenience wrapper around ``VariantRunner``."""
    return VariantRunner(n_jobs=n_jobs, seed=seed).run(variants)
