"""
Example usage of metacountregressor.sparse for Suncorp risk prediction.

This demonstrates:
1. Building fixture dataframe from historical data
2. Fitting the sparse risk predictor
3. Predicting for new fixtures with different attendance/time
4. Uncertainty quantification via posterior sampling
5. Feature importance analysis
"""

import numpy as np
import pandas as pd

from metacountregressor import RiskPredictor, SparseSolver, quick_sparsity_path
from metacountregressor.sparse.risk_predictor import build_fixture_dataframe


# ============================================================
# 1. Simulate historical fixture data (replace with real data)
# ============================================================

# Six historical fixtures (same as deployment script)
FIXTURES = [
    ("NRL Broncos-Panthers",  "2026-03-06T19:00"),
    ("NRL Broncos-Eels",      "2026-03-12T19:00"),
    ("SuperRugby Reds-Tahs",  "2026-03-14T18:35"),
    ("NRL Dolphins-Titans",   "2026-03-15T17:15"),
    ("ALeague Roar-Phoenix",  "2026-03-21T14:00"),
    ("NRL Broncos-Dolphins",  "2026-03-27T19:00"),
]
ATTENDANCES = [45566, 39015, 18087, 16073, 4826, 45882]
FIXTURE_TYPES = {
    "NRL Broncos-Panthers": "NRL",
    "NRL Broncos-Eels": "NRL",
    "SuperRugby Reds-Tahs": "SuperRugby",
    "NRL Dolphins-Titans": "NRL",
    "ALeague Roar-Phoenix": "ALeague",
    "NRL Broncos-Dolphins": "NRL",
}

# Build fixture dataframe
fixtures_df = build_fixture_dataframe(FIXTURES, ATTENDANCES, FIXTURE_TYPES)
print("Fixture dataframe:")
print(fixtures_df)

# Simulate posts (14 from post_selection_mip.csv)
np.random.seed(42)
n_posts = 14
n_buckets = 28
posts_df = pd.DataFrame({
    'node_id': range(1, n_posts + 1),
    'lat': -27.47 + np.random.randn(n_posts) * 0.01,
    'lon': 153.02 + np.random.randn(n_posts) * 0.01,
    'rank': range(1, n_posts + 1)
})

# Simulate historical risk panel: (n_fixtures, n_posts, n_buckets)
# Higher risk near stadium, higher attendance, evening games
risk_panel = np.zeros((len(FIXTURES), n_posts, n_buckets))
for f, row in fixtures_df.iterrows():
    att = row["attendance"]
    ftype = row["fixture_type"]
    base = att / 50000.0  # attendance effect
    if ftype == "NRL":
        base *= 1.2
    elif ftype == "ALeague":
        base *= 0.6
    # Time pattern: pre-game peak, during game, post-game
    for b in range(n_buckets):
        hour = -3 + b * 0.25
        if -2 <= hour <= 0:
            time_mult = 1.5  # arrival
        elif 0 <= hour <= 2:
            time_mult = 0.8  # during
        elif 2 <= hour <= 4:
            time_mult = 1.2  # departure
        else:
            time_mult = 0.3
        # Post-specific variation
        post_effect = 1.0 + 0.5 * np.sin(np.arange(n_posts) * 0.5)
        risk_panel[f, :, b] = base * time_mult * post_effect * (1 + 0.1 * np.random.randn(n_posts))

print(f"\nRisk panel shape: {risk_panel.shape}")

# ============================================================
# 2. Fit the RiskPredictor
# ============================================================

print("\n" + "="*60)
print("Fitting RiskPredictor...")
print("="*60)

predictor = RiskPredictor(
    posts_df=posts_df,
    n_buckets=n_buckets,
    fixture_types=["NRL", "SuperRugby", "ALeague"],
    sparsity_prior=1e-4,
    verbose=True
)

predictor.fit(
    fixtures_df,
    risk_panel,
    warm_start=False
)

# ============================================================
# 3. Feature importance
# ============================================================

print("\n" + "="*60)
print("Feature Importance:")
print("="*60)
importance_df = predictor.get_feature_importance()
print(importance_df.to_string(index=False))

# ============================================================
# 4. Predict for new fixtures (different attendance, time)
# ============================================================

print("\n" + "="*60)
print("Predicting for hypothetical future fixtures...")
print("="*60)

# New fixtures: vary attendance and kickoff time
new_fixtures = pd.DataFrame([
    {"attendance": 50000, "kickoff_hour": 19.0, "fixture_type": "NRL", "kickoff_iso": "2026-04-03T19:00"},      # Big NRL night game
    {"attendance": 30000, "kickoff_hour": 14.0, "fixture_type": "NRL", "kickoff_iso": "2026-04-11T14:00"},      # NRL afternoon
    {"attendance": 20000, "kickoff_hour": 19.0, "fixture_type": "SuperRugby", "kickoff_iso": "2026-04-18T19:00"}, # Super Rugby night
    {"attendance": 10000, "kickoff_hour": 14.0, "fixture_type": "ALeague", "kickoff_iso": "2026-04-25T14:00"},  # A-League afternoon
    {"attendance": 40000, "kickoff_hour": 20.0, "fixture_type": "NRL", "kickoff_iso": "2026-05-01T20:00"},      # Late NRL
])

risk_pred, risk_std = predictor.predict(new_fixtures, return_std=True)

print(f"\nPredictions shape: {risk_pred.shape}")  # (5, 14, 28)
print(f"Std shape: {risk_std.shape}")

# Summarize per fixture
for i, row in new_fixtures.iterrows():
    total_risk = risk_pred[i].sum()
    total_std = np.sqrt((risk_std[i]**2).sum())
    print(f"\nFixture {i+1}: {row['fixture_type']} at {row['kickoff_hour']:.1f}:00, crowd={row['attendance']:,}")
    print(f"  Total predicted risk: {total_risk:.1f} ± {total_std:.1f}")
    print(f"  Peak bucket risk: {risk_pred[i].max():.2f} at bucket {risk_pred[i].argmax()}")
    # Show top 3 posts
    post_totals = risk_pred[i].sum(axis=1)
    top_posts = np.argsort(-post_totals)[:3]
    print(f"  Top posts: {[(posts_df.iloc[p]['node_id'], post_totals[p]) for p in top_posts]}")

# ============================================================
# 5. Posterior samples for uncertainty
# ============================================================

print("\n" + "="*60)
print("Posterior predictive samples (uncertainty quantification)...")
print("="*60)

samples = predictor.predict_posterior_samples(new_fixtures[:2], n_samples=200)
print(f"Samples shape: {samples.shape}")  # (2, 200, 14, 28)

# Credible intervals for total risk per fixture
for i in range(2):
    total_samples = samples[i].sum(axis=(1,2))
    q05, q50, q95 = np.percentile(total_samples, [5, 50, 95])
    print(f"Fixture {i+1}: median={q50:.1f}, 90% CI=[{q05:.1f}, {q95:.1f}]")

# ============================================================
# 6. Sparsity path (how features drop out as prior tightens)
# ============================================================

print("\n" + "="*60)
print("Sparsity path (ARD prior sweep)...")
print("="*60)

# Build the fitted design matrix for one panel to show the path
X = predictor.feature_contract.transform(fixtures_df)
y = risk_panel[:, 0, 0]  # First post, first bucket

path_results = quick_sparsity_path(
    X, y,
    alpha_grid=np.logspace(-6, 1, 15),
    base_config={"max_iter": 200, "tol": 1e-5}
)

print("\nSparsity path:")
for r in path_results:
    print(f"  a0={r['alpha_scale']:.2e}: n_active={r['n_active']}, elbo={r['elbo_final']:.2f}")

# ============================================================
# 7. SparseSolver for random parameter sweeps
# ============================================================

print("\n" + "="*60)
print("Random parameter sweep with SparseSolver...")
print("="*60)

solver = SparseSolver(
    base_config={"max_iter": 200, "tol": 1e-5, "verbose": False},
    n_features=X.shape[1]
)

# Sweep sparsity prior
param_grid = {
    'a0': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
    'b0': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
}

sweep_results = solver.sweep_hyperparameters(
    X, y,
    param_grid=param_grid,
    n_jobs=1
)

print("\nHyperparameter sweep:")
for r in sweep_results:
    print(f"  a0={r['params']['a0']:.1e}, b0={r['params']['b0']:.1e}: "
          f"active={r['n_active']}, elbo={r['elbo_final']:.2f}")

print("\n" + "="*60)
print("Example complete!")
print("="*60)