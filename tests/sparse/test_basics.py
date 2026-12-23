"""Base tests for the fixture builder and a small RiskPredictor panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.sparse import RiskPredictor
from metacountregressor.sparse.risk_predictor import build_fixture_dataframe

from ._data import (
    ATTENDANCES,
    COLUMNS,
    FIXTURES,
    FIXTURE_TYPES,
    fixtures_df,
    future_fixture,
    posts,
)


def test_build_fixture_dataframe():
    fixtures = fixtures_df()

    assert list(fixtures.columns) == COLUMNS
    assert fixtures["fixture_id"].tolist() == [label for label, _ in FIXTURES]
    assert fixtures["attendance"].tolist() == ATTENDANCES
    assert fixtures["kickoff_hour"].tolist() == pytest.approx(
        [19.0, 19.0, 18 + 35 / 60, 17 + 15 / 60, 14.0, 19.0]
    )
    assert fixtures["fixture_type"].tolist() == [
        FIXTURE_TYPES[label] for label, _ in FIXTURES
    ]
    first = pd.Timestamp(fixtures.loc[0, "kickoff_iso"])
    assert (first.year, first.month, first.day, first.hour) == (2026, 3, 6, 19)


def test_build_fixture_dataframe_requires_a_type_for_every_fixture():
    with pytest.raises(ValueError, match="Unlisted fixture"):
        build_fixture_dataframe(
            [("Unlisted fixture", "2026-03-01T12:00")], [1000], {}
        )


def test_build_fixture_dataframe_requires_matching_lengths():
    with pytest.raises(ValueError, match="same length"):
        build_fixture_dataframe(FIXTURES[:2], ATTENDANCES[:1], FIXTURE_TYPES)
    with pytest.raises(ValueError, match="same length"):
        build_fixture_dataframe(FIXTURES[:1], ATTENDANCES[:2], FIXTURE_TYPES)


def test_build_fixture_dataframe_rejects_an_invalid_iso_date():
    with pytest.raises(ValueError, match="not-a-date"):
        build_fixture_dataframe(
            [("Bad date", "not-a-date")], [1000], {"Bad date": "NRL"}
        )


def test_build_fixture_dataframe_empty_input_keeps_columns():
    empty = build_fixture_dataframe([], [], {})

    assert empty.shape == (0, len(COLUMNS))
    assert list(empty.columns) == COLUMNS


def test_small_panel_fit():
    panel = np.zeros((6, 2, 2))
    panel[:, 0, 0] = 0.1
    panel[:, 0, 1] = 0.2
    panel[:, 1, 0] = 0.3
    panel[:, 1, 1] = 0.4

    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    predictor.fit(fixtures_df(), panel)

    prediction, std = predictor.predict(future_fixture(), return_std=True)
    assert prediction.shape == (1, 2, 2)
    assert std.shape == (1, 2, 2)
    assert np.isfinite(prediction).all()
    assert np.isfinite(std).all()
    assert (std > 0).all()
    # Each post/bucket panel recovers its own constant target.
    assert np.allclose(
        prediction[0], np.array([[0.1, 0.2], [0.3, 0.4]]), atol=0.02
    )
