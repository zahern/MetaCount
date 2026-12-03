"""Six-row regression tests for the covariate contract and RiskPredictor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.sparse import FeatureContract, RiskPredictor

from ._data import fixtures_df, future_fixture, posts


def _contract() -> FeatureContract:
    return FeatureContract(fixture_types=["NRL", "SuperRugby", "ALeague"])


def test_six_row_contract_drops_zero_variance_columns():
    contract = _contract()
    X = contract.fit_transform(fixtures_df())

    assert X.shape == (6, len(contract.feature_names))
    assert "intercept" in contract.feature_names
    # All six fixtures are in March, so the month block is constant. The
    # interactions that depend on it go with it.
    assert {"month_sin", "month_cos"} <= set(contract.dropped_columns)
    assert {
        "log_att_x_month_sin",
        "log_att_x_month_cos",
    } <= set(contract.dropped_columns)

    for column, name in enumerate(contract.feature_names):
        if name == "intercept":
            continue
        assert np.ptp(X[:, column]) > 0, f"{name} should vary across fixtures"


def test_transform_reuses_the_fitted_column_set():
    contract = _contract()
    contract.fit(fixtures_df())
    names = list(contract.feature_names)

    future = pd.concat([future_fixture(), future_fixture().assign(kickoff_iso="2026-08-08T14:00")])
    X = contract.transform(future)

    assert contract.feature_names == names
    assert X.shape == (2, len(names))
    assert np.isfinite(X).all()
    assert "month_sin" not in contract.feature_names


def test_unknown_fixture_type_is_rejected():
    contract = FeatureContract(fixture_types=["NRL", "SuperRugby"])
    with pytest.raises(ValueError, match="ALeague"):
        contract.fit(fixtures_df())

    contract.fit(fixtures_df().query("fixture_type != 'ALeague'"))
    with pytest.raises(ValueError, match="AFL"):
        contract.transform(future_fixture().assign(fixture_type="AFL"))


def test_transform_before_fit_and_empty_frame_stay_explicit():
    contract = _contract()
    with pytest.raises(RuntimeError, match="fit"):
        contract.transform(future_fixture())

    contract.fit(fixtures_df())
    empty = contract.transform(fixtures_df().iloc[0:0])
    assert empty.shape == (0, len(contract.feature_names))


def test_missing_dates_raise_instead_of_fabricating():
    fixtures = fixtures_df().drop(columns=["kickoff_iso"])

    with pytest.raises(ValueError, match="date"):
        _contract().fit(fixtures)


def test_contract_learns_fixture_types_and_reports_missing_columns():
    contract = FeatureContract()
    contract.fit(fixtures_df())
    assert contract.fixture_types == ["ALeague", "NRL", "SuperRugby"]

    with pytest.raises(ValueError, match="fixture_type"):
        FeatureContract().fit(fixtures_df().drop(columns=["fixture_type"]))


def test_risk_predictor_fits_and_predicts_through_the_contract(tmp_path):
    predictor = RiskPredictor(posts_df=posts(), n_buckets=1)

    # The old third positional argument (historical_means) is gone; it fails
    # fast instead of landing in warm_start / return_std as an ambiguous array.
    with pytest.raises(TypeError):
        predictor.fit(fixtures_df(), np.ones((6, 1, 1)), np.zeros((1, 1)))
    with pytest.raises(TypeError):
        predictor.predict(future_fixture(), np.zeros((1, 1)))

    predictor.fit(fixtures_df(), np.ones((6, 1, 1)))
    assert predictor.feature_names == predictor.feature_contract.feature_names
    assert "month_sin" in predictor.dropped_columns
    assert predictor.dropped_columns == predictor.feature_contract.dropped_columns

    prediction, std = predictor.predict(future_fixture(), return_std=True)
    assert prediction.shape == (1, 1, 1)
    assert np.isfinite(prediction).all()
    assert np.isfinite(std).all()

    path = tmp_path / "predictor.pkl"
    predictor.save(str(path))
    loaded = RiskPredictor.load(str(path))
    reloaded, _ = loaded.predict(future_fixture(), return_std=True)
    assert np.allclose(reloaded, prediction)


def test_warm_start_rejects_a_changed_covariate_column_set():
    predictor = RiskPredictor(posts_df=posts(), n_buckets=1)
    predictor.fit(fixtures_df(), np.ones((6, 1, 1)))
    old_names = list(predictor.feature_names)

    # A July fixture varies the month block, so the fitted columns change.
    extended = pd.concat([fixtures_df(), future_fixture()], ignore_index=True)
    with pytest.raises(ValueError, match="warm_start"):
        predictor.fit(extended, np.ones((7, 1, 1)), warm_start=True)

    assert predictor.feature_names == old_names
    prediction, _ = predictor.predict(future_fixture(), return_std=True)
    assert np.isfinite(prediction).all()


def test_failed_fit_leaves_the_fitted_predictor_usable():
    predictor = RiskPredictor(posts_df=posts(), n_buckets=1)
    predictor.fit(fixtures_df(), np.ones((6, 1, 1)))
    old_contract = predictor.feature_contract
    old_names = predictor.feature_names
    old_models = predictor.models

    with pytest.raises(ValueError, match="risk_panel"):
        predictor.fit(fixtures_df(), np.ones((6, 1, 2)))

    assert predictor.feature_contract is old_contract
    assert predictor.feature_names == old_names
    assert predictor.models is old_models
    prediction, _ = predictor.predict(future_fixture(), return_std=True)
    assert np.isfinite(prediction).all()


def test_exposed_column_lists_are_copies():
    predictor = RiskPredictor(posts_df=posts(), n_buckets=1)
    predictor.fit(fixtures_df(), np.ones((6, 1, 1)))

    predictor.feature_names.append("not_a_feature")
    predictor.dropped_columns.append("not_dropped")
    assert "not_a_feature" not in predictor.feature_contract.feature_names
    assert "not_dropped" not in predictor.feature_contract.dropped_columns

    prediction, _ = predictor.predict(future_fixture(), return_std=True)
    assert np.isfinite(prediction).all()


def test_declared_type_with_no_fit_rows_is_still_transformable():
    contract = _contract().fit(
        fixtures_df().query("fixture_type != 'ALeague'")
    )
    assert "type_ALeague" in contract.dropped_columns

    row = fixtures_df().query("fixture_type == 'ALeague'")
    X = contract.transform(row)
    assert X.shape == (1, len(contract.feature_names))
    assert np.isfinite(X).all()
