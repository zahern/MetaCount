"""A05 / P0.2: held-out data cannot change fitted preprocessing state.

Checks the production nested validation workflow with a fit-on-train
transformer and the temporal design baseline.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    CountModelCandidate,
    make_folds,
    nested_select_fit_predict,
)


class RecordingScaler:
    def fit(self, frame):
        self.mean_ = float(frame["x"].mean())
        self.fit_index_ = frame.index.copy()
        self.fit_columns_ = tuple(frame.columns)
        return self

    def transform(self, frame):
        return pd.Series(
            frame["x"] - self.mean_, index=frame.index, name="x_scaled"
        )


def _data():
    rng = np.random.default_rng(27)
    n_groups = 6
    rows_per_group = 20
    group = np.repeat(
        np.array([f"G{index}" for index in range(n_groups)], dtype=object),
        rows_per_group,
    )
    n = len(group)
    x = rng.normal(size=n)
    exposure = rng.uniform(0.5, 2.0, size=n)
    eta = 0.2 + 0.6 * x + np.log(exposure)
    return pd.DataFrame(
        {
            "y": rng.poisson(np.exp(eta)),
            "x": x,
            "exposure": exposure,
            "group": group,
        }
    )


def _nested_fit(data, folds):
    return nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("scaled", ("x_scaled",)),),
        folds=folds,
        transforms={"scale": RecordingScaler()},
        offset="exposure",
    )


def test_a05_held_out_rows_do_not_change_fitted_transform_or_coefficients():
    data = _data()
    held_out_groups = {"G4", "G5"}
    test_ids = data.index[data["group"].isin(held_out_groups)]
    train_ids = data.index.difference(test_ids)
    folds = make_folds(
        data,
        test_ids=test_ids,
        train_ids=train_ids,
        groups=data["group"],
    )

    original = _nested_fit(data, folds)
    original_fit = original.fits[0]
    assert set(test_ids).isdisjoint(original_fit.train_index)
    assert original_fit.transforms["scale"].fit_index_.equals(
        original_fit.train_index
    )
    assert "y" not in original_fit.transforms["scale"].fit_columns_
    assert "exposure" not in original_fit.transforms["scale"].fit_columns_

    mutated = data.copy()
    mutated.loc[test_ids, "x"] += 50.0
    mutated.loc[test_ids, "y"] = mutated.loc[test_ids, "y"] * 25 + 1000
    changed = _nested_fit(mutated, folds)
    changed_fit = changed.fits[0]

    # The fitted transform state and coefficients use training rows only.
    assert changed_fit.transforms["scale"].mean_ == pytest.approx(
        original_fit.transforms["scale"].mean_, rel=0, abs=1e-12
    )
    assert changed_fit.transforms["scale"].fit_columns_ == (
        original_fit.transforms["scale"].fit_columns_
    )
    pd.testing.assert_series_equal(
        changed_fit.coefficients,
        original_fit.coefficients,
        check_exact=False,
        rtol=0,
        atol=1e-12,
    )
    # Held-out feature and outcome changes affect only held-out predictions.
    assert not np.allclose(
        original.predictions.loc[test_ids].to_numpy(dtype=float),
        changed.predictions.loc[test_ids].to_numpy(dtype=float),
    )
    assert not np.allclose(
        original.logpmf.loc[test_ids].to_numpy(dtype=float),
        changed.logpmf.loc[test_ids].to_numpy(dtype=float),
    )

    # Changing held-out outcomes alone leaves predictions unchanged.
    outcome_only = data.copy()
    outcome_only.loc[test_ids, "y"] = (
        outcome_only.loc[test_ids, "y"] * 25 + 1000
    )
    outcome_changed = _nested_fit(outcome_only, folds)
    np.testing.assert_allclose(
        original.predictions.loc[test_ids].to_numpy(dtype=float),
        outcome_changed.predictions.loc[test_ids].to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
    )

