"""
Sparse Bayesian risk surfaces for event deployment planning.

Provides:
- FeatureContract: Fixture-table to design-matrix covariate contract
- PanelGeometry / RiskPanel: Exact panel shape, flattening and base rates
- SparseBayesianRegressor: Automatic relevance determination (ARD) for feature selection
- RiskPredictor: Game-level risk surface prediction with attendance, time, fixture covariates
- SparseSolver: Coordinate descent with warm starts for rapid random-parameter sweeps
- VariantRunner: One local-RNG, one-dispatch runner for sweep and CV variants
- SparseVariantFactory / PanelVariantFactory: Deprecated shims over VariantRunner
"""
from .features import FeatureContract
from .panel import PanelGeometry, RiskPanel
from .risk_predictor import RiskPredictor, build_fixture_dataframe
from .sparse_bayes import SparseBayesianRegressor
from .sparse_solver import SparseSolver, quick_sparsity_path
from .variants import (
    BootstrapEnsemble,
    PanelVariantFactory,
    SparseVariantFactory,
    Variant,
    VariantOutput,
    VariantRunner,
    run_variants,
)

__all__ = [
    "BootstrapEnsemble",
    "FeatureContract",
    "PanelGeometry",
    "PanelVariantFactory",
    "RiskPanel",
    "SparseBayesianRegressor",
    "RiskPredictor",
    "SparseSolver",
    "SparseVariantFactory",
    "Variant",
    "VariantOutput",
    "VariantRunner",
    "quick_sparsity_path",
    "run_variants",
    "build_fixture_dataframe",
]
