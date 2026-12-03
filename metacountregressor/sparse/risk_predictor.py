"""
RiskPredictor: Predict per-post, per-bucket hard-braking risk for a future fixture
using attendance, time-of-day, fixture-type, and calendar covariates.

The covariate vocabulary lives in FeatureContract; this module fits one sparse
regressor per (post, bucket) panel and owns the panel-shaped predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from .features import FeatureContract
from .panel import PanelGeometry, RiskPanel
from .sparse_bayes import SparseBayesianRegressorBatch
# PanelVariantFactory is re-exported for legacy imports from this module.
from .variants import PanelVariantFactory, VariantRunner

__all__ = ["PanelVariantFactory", "RiskPredictor", "build_fixture_dataframe"]


class RiskPredictor:
    """
    Hierarchical risk model:
    
    For each post j and bucket h:
      r_{j,h}^{(g)} = f(x^{(g)}) + epsilon
    
    where x^{(g)} includes:
      - log(attendance)
      - time-of-day (sin/cos of kickoff hour)
      - calendar terms (cyclic day-of-week, month, day-of-year, weekend)
      - fixture type (NRL, Super Rugby, A-League) one-hot
      - interaction terms

    FeatureContract owns that vocabulary, including which columns carry no
    information and are dropped. PanelGeometry/RiskPanel own the exact
    (n_fixtures, n_posts, n_buckets) contract and the (n_posts, n_buckets)
    base rates. Uses SparseBayesianRegressor for automatic feature selection
    and uncertainty.

    Public fit/predict options are keyword-only. historical_means was removed
    from the API; base rates are derived from the fitted RiskPanel instead of
    being passed separately.
    """
    
    def __init__(
        self,
        posts_df: pd.DataFrame,
        n_buckets: int = 28,
        fixture_types: Optional[List[str]] = None,
        sparsity_prior: float = 1e-6,
        verbose: bool = False
    ):
        """
        Parameters
        ----------
        posts_df : DataFrame with columns ['node_id', 'lat', 'lon', 'rank']
        n_buckets : number of 15-min time buckets around kickoff
        fixture_types : list of fixture type strings for one-hot encoding
        sparsity_prior : a0,b0 for ARD prior (smaller = sparser)
        verbose : print fitting progress
        """
        self.posts_df = posts_df.reset_index(drop=True)
        self.node_ids = posts_df['node_id'].to_numpy()
        self.post_ranks = posts_df['rank'].to_numpy() if 'rank' in posts_df.columns else np.arange(len(posts_df))
        self.panel_geometry = PanelGeometry(
            n_posts=len(posts_df), n_buckets=n_buckets
        )
        self.fixture_types = fixture_types or ["NRL", "SuperRugby", "ALeague"]
        self.sparsity_prior = sparsity_prior
        self.verbose = verbose
        
        # Model: one sparse regressor per (post, bucket) panel
        # But we use shared design matrix with post/bucket specific coefficients
        self.models = None
        self.fitted_ = False
        self.feature_contract = FeatureContract(fixture_types=self.fixture_types)

    @property
    def feature_names(self):
        """Names of the fitted columns; a copy owned by FeatureContract."""
        names = self.feature_contract.feature_names
        return list(names) if names is not None else None

    @property
    def n_posts(self):
        return self.panel_geometry.n_posts

    @property
    def n_buckets(self):
        return self.panel_geometry.n_buckets

    @property
    def n_panels(self):
        return self.panel_geometry.n_panels

    @property
    def dropped_columns(self):
        """Zero-variance columns (and their interactions) removed by the fit."""
        return list(self.feature_contract.dropped_columns)
    
    def fit(
        self,
        fixtures_df: pd.DataFrame,
        risk_panel: Union[np.ndarray, RiskPanel],
        *,
        warm_start: bool = False
    ) -> "RiskPredictor":
        """
        Fit the risk predictor.
        
        Parameters
        ----------
        fixtures_df : DataFrame with columns [attendance, kickoff_hour, fixture_type]
                      plus kickoff_iso (or a YYYY-MM-DD in fixture_id) for the calendar terms
        risk_panel : array (n_fixtures, n_posts, n_buckets) or RiskPanel -
                     observed risk per fixture; exact shape is validated.
                     Flattened 2-D panels are rejected because they cannot
                     distinguish a 3x4 layout from a 4x3 one.
        warm_start : if models exist, continue from current state
        
        Returns
        -------
        self

        Notes
        -----
        historical_means was removed. Base rates live on the RiskPanel that
        wraps this panel; fit does not keep a second copy. Keep the object you
        pass (or wrap the values yourself) if you need those base rates later.
        """
        n_fixtures = len(fixtures_df)
        panel = self.panel_geometry.wrap_for(risk_panel, n_fixtures)

        previous_names = self.feature_names
        contract = FeatureContract(fixture_types=self.fixture_types)
        X = contract.fit_transform(fixtures_df)
        names = contract.feature_names

        if warm_start and self.models is not None and previous_names != names:
            raise ValueError(
                "warm_start=True but the fitted covariate columns changed; "
                "refit without warm_start"
            )
        n_features = contract.n_features
        
        Y = panel.flatten()
        
        # Fit one sparse model per panel (post-bucket)
        if self.models is None or not warm_start:
            models = SparseBayesianRegressorBatch(
                n_models=self.n_panels,
                n_features=n_features,
                a0=self.sparsity_prior,
                b0=self.sparsity_prior,
                verbose=self.verbose
            )
        else:
            models = self.models
        
        models.fit_batch(X, Y, warm_start=warm_start)
        # Commit only after the design matrix and the model batch both succeed.
        self.feature_contract = contract
        self.models = models
        self.fitted_ = True
        return self
    
    def predict(
        self,
        fixture_specs: pd.DataFrame,
        *,
        return_std: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Predict risk for new fixture(s).
        
        Parameters
        ----------
        fixture_specs : DataFrame with columns [attendance, kickoff_hour, fixture_type]
                       plus kickoff_iso (or a YYYY-MM-DD in fixture_id), one row per fixture
        return_std : if True, also return predictive std
        
        Returns
        -------
        risk_pred : (n_fixtures, n_posts, n_buckets) predicted risk
        risk_std  : (n_fixtures, n_posts, n_buckets) predictive std (if requested)

        Use ``predict_panel`` for validated ``RiskPanel`` output; this method
        keeps the array contract for existing callers.
        """
        assert self.fitted_, "Call fit() first"
        X = self.feature_contract.transform(fixture_specs)
        means, stds = self.models.predict_batch(X)
        risk_pred = self.panel_geometry.unflatten(means)
        if return_std:
            risk_std = self.panel_geometry.unflatten(stds)
            return risk_pred, risk_std
        return risk_pred, None

    def predict_panel(
        self,
        fixture_specs: pd.DataFrame,
        *,
        return_std: bool = False
    ) -> Tuple[RiskPanel, Optional[RiskPanel]]:
        """Predict and return validated ``RiskPanel`` objects.

        The values are identical to ``predict``; the panel carries its
        geometry and derived base rates outward.
        """
        risk_pred, risk_std = self.predict(fixture_specs, return_std=return_std)
        pred_panel = self.panel_geometry.wrap(risk_pred)
        if return_std:
            return pred_panel, self.panel_geometry.wrap(risk_std)
        return pred_panel, None
    
    def predict_posterior_samples(
        self,
        fixture_specs: pd.DataFrame,
        *,
        n_samples: int = 100
    ) -> np.ndarray:
        """
        Draw posterior predictive samples for uncertainty quantification.

        Returns: (n_fixtures, n_samples, n_posts, n_buckets).  A sample stack
        is 4-D, so it stays an array; use ``predict_panel`` for the validated
        object on point predictions.
        """
        assert self.fitted_, "Call fit() first"
        X = self.feature_contract.transform(fixture_specs)
        samples = []
        for m in self.models.models:
            w_samps = m.sample_posterior(n_samples, X)  # (n_fixtures, n_samples)
            samples.append(w_samps)
        # Stack: (n_panels, n_fixtures, n_samples) -> (n_fixtures, n_samples, n_panels)
        samples = np.stack(samples, axis=0).transpose(1, 2, 0)
        return self.panel_geometry.unflatten_samples(samples)
    
    def leave_one_out_cv(
        self,
        fixtures_df: pd.DataFrame,
        risk_panel: Union[np.ndarray, RiskPanel],
        *,
        n_jobs: int = 1
    ) -> Dict:
        """
        True leave-one-out cross-validation.
        
        For each fixture, train on all other fixtures and predict the left-out one.
        
        Returns dict with:
        - predictions: (n_fixtures, n_posts, n_buckets)
        - pred_stds: (n_fixtures, n_posts, n_buckets)
        - mse, mae, r2 per fixture and overall
        - coverage_95: proportion of true values within 95% predictive interval
        """
        n_fixtures = len(fixtures_df)
        panel = self.panel_geometry.wrap_for(risk_panel, n_fixtures)
        return VariantRunner(n_jobs=n_jobs).panel_leave_one_out(
            RiskPredictor,
            {
                "posts_df": self.posts_df,
                "n_buckets": self.n_buckets,
                "fixture_types": self.fixture_types,
                "sparsity_prior": self.sparsity_prior,
                "verbose": False,
            },
            fixtures_df,
            panel,
        )
    
    def hyperparameter_sweep(
        self,
        fixtures_df: pd.DataFrame,
        risk_panel: Union[np.ndarray, RiskPanel],
        *,
        param_grid: Optional[Dict] = None,
        n_jobs: int = 1
    ) -> List[Dict]:
        """
        Sweep hyperparameters on the representative panel.

        Returns list of results with metrics for each parameter combination.
        """
        return VariantRunner(n_jobs=n_jobs).panel_hyperparameter_sweep(
            self, fixtures_df, risk_panel, param_grid=param_grid
        )
    
    def random_feature_sweep(
        self,
        fixtures_df: pd.DataFrame,
        risk_panel: Union[np.ndarray, RiskPanel],
        *,
        n_perturbations: int = 20,
        noise_scale: float = 0.1,
        n_jobs: int = 1,
        seed: Optional[int] = 0
    ) -> List[Dict]:
        """
        Random feature perturbation sweep on the representative panel.
        Assesses feature selection stability.
        """
        return VariantRunner(n_jobs=n_jobs, seed=seed).panel_random_feature_sweep(
            self,
            fixtures_df,
            risk_panel,
            n_perturbations=n_perturbations,
            noise_scale=noise_scale,
        )
    
    def sparsity_path(
        self,
        fixtures_df: pd.DataFrame,
        risk_panel: Union[np.ndarray, RiskPanel],
        *,
        alpha_grid: Optional[np.ndarray] = None
    ) -> List[Dict]:
        """
        Compute sparsity path (feature selection vs regularization strength).
        """
        return VariantRunner().panel_sparsity_path(
            self, fixtures_df, risk_panel, alpha_grid=alpha_grid
        )
    
    def get_feature_importance(self, aggregate: str = "mean") -> pd.DataFrame:
        """
        Get feature importance across all panels.
        
        Returns DataFrame with columns: feature, n_active_panels, mean_|w|, mean_alpha
        """
        assert self.fitted_, "Call fit() first"
        n_models = self.n_panels
        feat_data = {name: {"active": 0, "w_abs": [], "alpha": []} for name in self.feature_names}
        
        for model in self.models.models:
            active = model.get_active_features()
            for idx in active:
                feat_data[self.feature_names[idx]]["active"] += 1
                feat_data[self.feature_names[idx]]["w_abs"].append(abs(model.m[idx]))
                feat_data[self.feature_names[idx]]["alpha"].append(model.E_alpha[idx])
        
        rows = []
        for name, d in feat_data.items():
            rows.append({
                "feature": name,
                "n_active_panels": d["active"],
                "prop_active": d["active"] / n_models,
                "mean_abs_weight": np.mean(d["w_abs"]) if d["w_abs"] else 0.0,
                "mean_alpha": np.mean(d["alpha"]) if d["alpha"] else np.inf,
            })
        
        df = pd.DataFrame(rows)
        if aggregate == "mean":
            df["importance"] = df["prop_active"] * df["mean_abs_weight"]
            df = df.sort_values("importance", ascending=False)
        return df
    
    def save(self, path: str):
        """Save model to disk."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'posts_df': self.posts_df,
                'n_buckets': self.n_buckets,
                'fixture_types': self.fixture_types,
                'sparsity_prior': self.sparsity_prior,
                'models': self.models,
                'feature_contract': self.feature_contract,
                'panel_geometry': self.panel_geometry,
                'fitted_': self.fitted_
            }, f)
    
    @classmethod
    def load(cls, path: str) -> "RiskPredictor":
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        obj = cls(
            posts_df=data['posts_df'],
            n_buckets=data['n_buckets'],
            fixture_types=data['fixture_types'],
            sparsity_prior=data['sparsity_prior']
        )
        if 'feature_contract' not in data:
            raise ValueError(
                "This pickle predates FeatureContract; refit and save again"
            )
        saved_geometry = data.get('panel_geometry')
        if saved_geometry is not None and saved_geometry != obj.panel_geometry:
            raise ValueError(
                "pickled panel geometry does not match posts_df/n_buckets"
            )
        obj.models = data['models']
        obj.feature_contract = data['feature_contract']
        if obj.models is not None and len(obj.models.models) != obj.n_panels:
            raise ValueError("pickled models do not match panel geometry")
        obj.fitted_ = data['fitted_']
        return obj


def build_fixture_dataframe(
    fixtures_list: List[Tuple[str, str]],
    attendances: List[int],
    fixture_type_map: Dict[str, str]
) -> pd.DataFrame:
    """
    Helper to build fixtures_df from the FIXTURES list format.
    
    Parameters
    ----------
    fixtures_list : [(label, ISO_datetime), ...]
    attendances : list of int attendance per fixture
    fixture_type_map : {label: type_string} mapping
    
    Returns
    -------
    DataFrame with fixture_id, attendance, kickoff_hour, kickoff_iso, fixture_type

    Every label must appear in fixture_type_map; a missing label raises
    ValueError rather than being silently mapped to a placeholder type.
    """
    columns = [
        "fixture_id",
        "attendance",
        "kickoff_hour",
        "kickoff_iso",
        "fixture_type",
    ]
    if len(fixtures_list) != len(attendances):
        raise ValueError(
            "fixtures_list and attendances must have the same length; "
            f"got {len(fixtures_list)} and {len(attendances)}"
        )

    rows = []
    for (label, kiso), att in zip(fixtures_list, attendances):
        if label not in fixture_type_map:
            raise ValueError(
                f"fixture_type_map has no type for fixture {label!r}"
            )
        dt = pd.Timestamp(kiso)
        rows.append({
            "fixture_id": label,
            "attendance": att,
            "kickoff_hour": dt.hour + dt.minute / 60.0,
            "kickoff_iso": dt.isoformat(),
            "fixture_type": fixture_type_map[label]
        })
    return pd.DataFrame(rows, columns=columns)