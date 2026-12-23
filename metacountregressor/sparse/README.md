# metacountregressor.sparse

Sparse Bayesian risk surfaces for event deployment planning.

`metacountregressor.sparse` fits one sparse regressor per (post, bucket) panel
from attendance, kickoff-time, calendar and fixture-type covariates, and keeps
the exact panel shape through fitting, prediction, leave-one-out validation and
posterior sampling.

## Install

```bash
pip install -e .
```

Run that from the repository root; the subpackage ships with
`metacountregressor`.

## Quick start

```python
from metacountregressor import RiskPredictor

predictor = RiskPredictor(posts_df=posts, n_buckets=28)
predictor.fit(fixtures_df, risk_panel)
risk, std = predictor.predict_panel(fixture_specs, return_std=True)
```

Every name is also importable from the subpackage itself
(`from metacountregressor.sparse import RiskPredictor`).
`example_sparse_risk_prediction.py` at the repository root runs a complete
synthetic example end to end.

## What is in the package

- `FeatureContract` — fixture table to design-matrix contract.
- `PanelGeometry` / `RiskPanel` — exact `(fixtures, posts, buckets)` shape and
  base rates.
- `SparseBayesianRegressor` — ARD coordinate descent with warm starts.
- `RiskPredictor` — panel-shaped fit, predict and validation.
- `SparseSolver` — hyperparameter sweeps, bootstraps and leave-one-out.
- `VariantRunner` — the single owner of variant construction, local RNG policy
  and dispatch for every plan.

`SparseVariantFactory` and `PanelVariantFactory` remain as deprecated adapters
that forward to `VariantRunner`.

## Tests

```bash
python -m pytest -q tests/sparse
```
