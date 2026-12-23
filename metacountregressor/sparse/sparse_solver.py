"""
SparseSolver: Fast coordinate descent with warm-starts for random parameter sweeps.

Useful for:
- Hyperparameter sensitivity analysis (varying sparsity prior, noise prior)
- Random feature sampling (dropout-style)
- Bootstrap / posterior sampling with different seeds
- Quick refitting when design matrix changes slightly

``VariantRunner`` owns all variant construction and execution policy.  This
module keeps the public solver API and its result log as a thin adapter.
``SparseVariantFactory`` is also re-exported as a deprecated shim over the
runner.
"""

from typing import Dict, List, Optional

import numpy as np

from .sparse_bayes import SparseBayesianRegressor
from .variants import BootstrapEnsemble, SparseVariantFactory, VariantRunner

# BootstrapEnsemble and the deprecated SparseVariantFactory are re-exported
# here for callers that imported them from metacountregressor.sparse.sparse_solver
# before the policy moved beside VariantRunner.
__all__ = [
    "BootstrapEnsemble",
    "SparseSolver",
    "SparseVariantFactory",
    "quick_sparsity_path",
]


class SparseSolver:
    """
    Manages a fleet of SparseBayesianRegressor instances for rapid parameter sweeps.

    Each solver instance can be warm-started from a previous fit, enabling
    fast exploration of:
    - Different (a0, b0) sparsity hyperparameters
    - Different noise priors (c0, d0)
    - Subsampled data (bootstrap)
    - Different feature subsets
    """

    def __init__(self, base_config: Dict, n_features: int):
        self.base_config = dict(base_config)
        self.n_features = n_features
        self.results = []

    def solve_one(
        self,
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
        return VariantRunner().solve_one(
            self.base_config,
            self.n_features,
            X,
            y,
            param_overrides=param_overrides,
            warm_start_from=warm_start_from,
            seed=seed,
        )

    def sweep_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List],
        n_jobs: int = 1,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
    ) -> List[Dict]:
        """
        Grid search over hyperparameters with warm starts.

        param_grid: dict mapping param_name -> list of values
        e.g., {'a0': [1e-6, 1e-4, 1e-2], 'max_iter': [200, 500]}

        Returns list of result dicts with model, params, metrics.
        """
        results = VariantRunner(n_jobs=n_jobs).sweep(
            self.base_config,
            self.n_features,
            X,
            y,
            param_grid=param_grid,
            base_warm_start=base_warm_start,
        )
        self.results.extend(results)
        return results

    def bootstrap_ensemble(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_bootstrap: int = 50,
        sample_frac: float = 0.8,
        feature_frac: float = 1.0,
        n_jobs: int = 1,
        base_warm_start: Optional[SparseBayesianRegressor] = None,
        seed: Optional[int] = 0,
    ) -> BootstrapEnsemble:
        """
        Fit bootstrap ensemble with optional feature subsampling.

        The returned ``BootstrapEnsemble`` is a list of models with parallel
        ``feature_indices`` and ``sample_indices`` maps.  A provided
        ``base_warm_start`` is mapped through the selected feature columns, so
        feature-subsampled bootstrap models keep the accepted warm start
        instead of silently starting cold.
        """
        return VariantRunner(n_jobs=n_jobs, seed=seed).bootstrap(
            self.base_config,
            self.n_features,
            X,
            y,
            n_bootstrap=n_bootstrap,
            sample_frac=sample_frac,
            feature_frac=feature_frac,
            base_warm_start=base_warm_start,
        )

    def random_feature_perturbation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        n_jobs: int = 1,
        base_model: Optional[SparseBayesianRegressor] = None,
        seed: Optional[int] = 0,
    ) -> List[Dict]:
        """
        Perturb design matrix with noise and refit to assess stability.

        Returns list of {model, seed, feature_stability} dicts.
        """
        return VariantRunner(n_jobs=n_jobs, seed=seed).perturbation(
            self.base_config,
            self.n_features,
            X,
            y,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
            base_model=base_model,
        )

    def leave_one_out_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_jobs: int = 1,
    ) -> Dict:
        """
        Leave-one-out cross-validation (exact, not approximate).
        Returns predictions and metrics for each left-out point.
        """
        return VariantRunner(n_jobs=n_jobs).leave_one_out(
            self.base_config, self.n_features, X, y
        )


def quick_sparsity_path(
    X: np.ndarray,
    y: np.ndarray,
    alpha_grid: np.ndarray = None,
    base_config: Dict = None,
) -> List[Dict]:
    """
    Compute sparsity path: fit models with increasing sparsity penalty.

    The path is a chain of variants: each model warm-starts from the previous
    one through ``SparseBayesianRegressor.warm_start_from``.

    Returns list of sparsity reports with ``alpha_scale`` attached.
    """
    if alpha_grid is None:
        alpha_grid = np.logspace(-6, 2, 20)
    if base_config is None:
        base_config = {"max_iter": 300, "tol": 1e-5}

    D = X.shape[1]
    return VariantRunner().path(base_config, D, X, y, alpha_grid)
