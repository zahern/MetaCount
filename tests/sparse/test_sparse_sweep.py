"""Random feature sweep through the panel seam and SparseSolver."""

from __future__ import annotations

import numpy as np

from metacountregressor.sparse import RiskPredictor

from ._data import fixtures_df, posts


def test_random_feature_sweep_uses_the_panel_seam():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    predictor.fit(fixtures_df(), np.zeros((6, 2, 2)))

    results = predictor.random_feature_sweep(
        fixtures_df(), np.zeros((6, 2, 2)), n_perturbations=2
    )

    assert len(results) == 2
    assert all(result["model"].fitted_ for result in results)
    assert all("feature_stability" in result for result in results)
