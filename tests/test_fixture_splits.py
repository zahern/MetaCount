"""A06 / P0.2: grouped folds must keep every fixture on one side.

Checks the production fold builder and the temporal search fixture-disjoint
fold guard.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    TemporalSpec,
    fit_temporal_search,
    make_folds,
)


def _panel():
    rng = np.random.default_rng(33)
    rows = []
    for fixture_index in range(4):
        fixture = f"F{fixture_index}"
        for segment_index in range(2):
            for bin_index in range(3):
                rows.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": f"S{segment_index}",
                        "bin": bin_index,
                        "hour_of_day": float((12.0 + bin_index) % 24.0),
                        "weekday": fixture_index % 7,
                        "relative_hour": float(bin_index - 1),
                        "spatial_x": float(rng.normal()),
                        "exposure": float(rng.uniform(0.8, 2.0)),
                        "speeding": int(rng.poisson(1.5)),
                    }
                )
    return pd.DataFrame(rows)


def test_a06_grouped_folds_are_fixture_disjoint_and_cover_every_row():
    panel = _panel()
    fixtures = set(panel["fixture_id"])
    folds = make_folds(
        panel, groups=panel["fixture_id"], n_splits=4, random_state=0
    )
    assert len(folds) == 4
    tested_positions = []
    for fold in folds:
        train_fixtures = set(
            panel["fixture_id"].iloc[fold.train_positions]
        )
        test_fixtures = set(panel["fixture_id"].iloc[fold.test_positions])
        assert train_fixtures.isdisjoint(test_fixtures)
        assert train_fixtures | test_fixtures == fixtures
        assert set(fold.train_positions).isdisjoint(fold.test_positions)
        tested_positions.extend(fold.test_positions.tolist())
    assert sorted(tested_positions) == list(range(len(panel)))


def test_a06_crossing_fixture_is_rejected_by_folds_and_temporal_search():
    panel = _panel()
    crossing_fold_ids = (panel["bin"] >= 2).astype(int).to_numpy()
    with pytest.raises(ValueError, match="cross|group|fold"):
        make_folds(
            panel,
            fold_ids=crossing_fold_ids,
            groups=panel["fixture_id"],
        )

    crossing_folds = make_folds(panel, fold_ids=crossing_fold_ids)
    spec = TemporalSpec(general="none", calendar="none", event="none")
    with pytest.raises(ValueError, match="fixture-disjoint folds required"):
        fit_temporal_search(
            panel,
            "speeding",
            specs=[spec],
            exposure_col="exposure",
            base_terms=["spatial_x"],
            fixture_col="fixture_id",
            segment_col="segment_id",
            family="poisson",
            R=2,
            folds=crossing_folds,
            refit=False,
        )
