"""Tests for the nested selection, fit and predict workflow."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, poisson

import metacountregressor
from metacountregressor.nested_validation import (
    CountModelCandidate,
    nested_select_fit_predict,
)
from metacountregressor.validation import Fold, make_folds


def make_data(n_rows: int = 180, n_groups: int = 12, seed: int = 7):
    rng = np.random.default_rng(seed)
    group = np.repeat(
        np.array([f"G{i}" for i in range(n_groups)], dtype=object),
        n_rows // n_groups,
    )
    n = len(group)
    x = rng.normal(size=n)
    z = rng.integers(0, 3, size=n).astype(float)
    exposure = rng.uniform(0.5, 2.0, size=n)
    eta = 0.2 + 0.7 * x + 0.5 * (z == 2) + np.log(exposure)
    y = rng.poisson(np.exp(eta))
    index = pd.Index(rng.permutation(np.arange(10_000, 10_000 + n)))
    return pd.DataFrame(
        {
            "y": y,
            "x": x,
            "z": z,
            "exposure": exposure,
            "group": group,
        },
        index=index,
    )


CANDIDATES = (
    CountModelCandidate("x_only", ("x",)),
    CountModelCandidate("x_and_z", ("x", "z")),
    CountModelCandidate("z_only", ("z",)),
)


class RecordingScaler:
    """Scale one column and record the rows the fit saw."""

    def fit(self, frame):
        self.mean_ = float(frame["x"].mean())
        self.fit_index_ = frame.index.copy()
        self.fit_columns_ = tuple(frame.columns)
        return self

    def transform(self, frame):
        return pd.Series(
            frame["x"] - self.mean_, index=frame.index, name="x_scaled"
        )


class AddOne:
    """A second transform that consumes the first transform's output."""

    def fit(self, frame):
        self.fit_columns_ = tuple(frame.columns)
        return self

    def transform(self, frame):
        return pd.Series(
            frame["x_scaled"] + 1.0, index=frame.index, name="x_plus"
        )


class GroupMeanFeature:
    """Generated feature: the training outcome mean of each group."""

    def fit(self, frame, y):
        target = pd.Series(np.asarray(y), index=frame.index)
        self.means_ = target.groupby(frame["group"]).mean()
        self.default_ = float(target.mean())
        self.fit_index_ = frame.index.copy()
        return self

    def transform(self, frame):
        values = frame["group"].map(self.means_).fillna(self.default_)
        return values.rename("group_mean")


def test_public_exports():
    assert metacountregressor.CountModelCandidate is CountModelCandidate
    assert (
        metacountregressor.nested_select_fit_predict
        is nested_select_fit_predict
    )
    assert metacountregressor.NestedFoldFit is not None
    assert metacountregressor.NestedValidationResult is not None


def test_nested_workflow_selects_and_covers_every_row():
    data = make_data()

    result = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=11,
    )

    assert len(result.fits) == 4
    assert set(result.selected.index) == {0, 1, 2, 3}
    assert set(result.selection_scores.columns) == {
        "x_only",
        "x_and_z",
        "z_only",
    }
    assert result.predictions.index.is_unique
    assert set(result.predictions.index) == set(data.index)
    assert set(result.logpmf.index) == set(data.index)
    assert (result.predictions > 0).all()
    assert np.isfinite(result.logpmf).all()
    assert set(result.predictions.index) == set(result.logpmf.index)
    # The informative candidates beat the weak one in every fold.
    assert (
        result.selection_scores["x_only"]
        > result.selection_scores["z_only"]
    ).all()
    for fit in result.fits:
        assert isinstance(fit.inner_folds[0], Fold)
        assert fit.nobs == len(fit.train_index)
        assert fit.family == "poisson"
        assert fit.offset_column is None
        assert fit.seed == 11
        assert fit.package_version == metacountregressor.__version__


def test_grouped_outer_folds_never_share_a_group():
    data = make_data()

    result = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=3,
    )

    for fold in result.folds:
        assert set(data.loc[fold.train_index, "group"]).isdisjoint(
            set(data.loc[fold.test_index, "group"])
        )


def test_transforms_are_fit_on_training_rows_only():
    data = make_data()
    full_mean = float(data["x"].mean())

    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("chained", ("x_plus",)),),
        groups=data["group"],
        n_splits=3,
        random_state=5,
        transforms={
            "scale": RecordingScaler(),
            "plus": AddOne(),
        },
        offset="exposure",
    )

    seen = set()
    for fit in result.fits:
        scaler = fit.transforms["scale"]
        assert scaler.fit_index_.equals(fit.train_index)
        assert scaler.mean_ != pytest.approx(full_mean, abs=1e-12)
        assert "y" not in scaler.fit_columns_
        assert "exposure" not in scaler.fit_columns_
        assert "x_scaled" in fit.transforms["plus"].fit_columns_
        seen.add(scaler.mean_)
    assert len(seen) == len(result.fits)


def test_generated_features_are_cross_fitted_on_training_rows():
    data = make_data(n_rows=120, n_groups=10, seed=9)

    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("with_feature", ("x", "group_mean")),),
        n_splits=3,
        inner_splits=3,
        random_state=13,
        generated={"group_mean": GroupMeanFeature()},
    )

    fold = result.fits[0]
    cross_fitted = fold.cross_fitted_features["group_mean"]
    assert list(cross_fitted.index) == list(fold.train_index)
    changed = 0
    for row in fold.train_index:
        inner = next(
            inner_fold
            for inner_fold in fold.inner_folds
            if row in inner_fold.test_index
        )
        inner_train = data.loc[inner_fold_train(inner, fold), :]
        group = data.loc[row, "group"]
        expected = float(
            inner_train.loc[inner_train["group"] == group, "y"].mean()
        )
        assert cross_fitted.loc[row] == pytest.approx(expected)
        full_mean = float(
            data.loc[fold.train_index]
            .loc[lambda frame: frame["group"] == group, "y"]
            .mean()
        )
        if expected != pytest.approx(full_mean):
            changed += 1
    assert changed > 0


def inner_fold_train(inner_fold, fit):
    """Training labels of one inner fold, in outer-train order."""
    return fit.train_index.take(inner_fold.train_positions)


def test_test_outcomes_do_not_change_predictions_or_selection():
    data = make_data()
    base = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=17,
    )

    held_out = base.folds[0].test_index
    mutated = data.copy()
    mutated.loc[held_out, "y"] = 0
    leaked = nested_select_fit_predict(
        mutated,
        "y",
        candidates=CANDIDATES,
        groups=mutated["group"],
        n_splits=4,
        random_state=17,
    )

    base_fit = base.fits[0]
    leaked_fit = leaked.fits[0]
    assert leaked_fit.candidate == base_fit.candidate
    assert leaked_fit.coefficients.equals(base_fit.coefficients)
    assert leaked_fit.alpha == base_fit.alpha
    assert leaked_fit.loglik == pytest.approx(base_fit.loglik)
    assert leaked.selection_scores.loc[0].equals(
        base.selection_scores.loc[0]
    )
    assert leaked.predictions.loc[held_out].equals(
        base.predictions.loc[held_out]
    )
    assert not leaked.logpmf.loc[held_out].equals(base.logpmf.loc[held_out])


def test_generated_features_do_not_read_held_out_outcomes():
    data = make_data(n_rows=120, n_groups=10, seed=9)
    candidates = (
        CountModelCandidate("with_feature", ("x", "group_mean")),
    )
    base = nested_select_fit_predict(
        data,
        "y",
        candidates=candidates,
        n_splits=3,
        inner_splits=3,
        random_state=13,
        generated={"group_mean": GroupMeanFeature()},
    )

    held_out = base.folds[0].test_index
    mutated = data.copy()
    mutated.loc[held_out, "y"] = 0
    leaked = nested_select_fit_predict(
        mutated,
        "y",
        candidates=candidates,
        n_splits=3,
        inner_splits=3,
        random_state=13,
        generated={"group_mean": GroupMeanFeature()},
    )

    base_fit = base.fits[0]
    leaked_fit = leaked.fits[0]
    assert leaked_fit.candidate == base_fit.candidate
    assert leaked_fit.coefficients.equals(base_fit.coefficients)
    assert leaked_fit.cross_fitted_features.equals(
        base_fit.cross_fitted_features
    )
    assert leaked.selection_scores.loc[0].equals(
        base.selection_scores.loc[0]
    )
    assert leaked.predictions.loc[held_out].equals(
        base.predictions.loc[held_out]
    )


def test_offset_workflow_matches_manual_poisson_fit():
    data = make_data(n_rows=90, n_groups=6, seed=21)
    folds = make_folds(
        data,
        test_ids=data.index[:20],
    )
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("x", ("x",)),),
        folds=folds,
        offset="exposure",
    )

    train = data.loc[folds[0].train_index]
    test = data.loc[folds[0].test_index]
    import statsmodels.api as sm

    design = sm.add_constant(train[["x"]].to_numpy())
    reference = sm.Poisson(
        train["y"].to_numpy(),
        design,
        offset=train["exposure"].to_numpy(),
    ).fit(disp=False)
    reference_test = sm.add_constant(test[["x"]].to_numpy())
    mu = np.exp(
        reference_test @ reference.params
        + test["exposure"].to_numpy()
    )

    assert np.allclose(result.predictions.loc[test.index], mu)
    assert np.allclose(
        result.logpmf.loc[test.index],
        poisson.logpmf(test["y"].to_numpy(), mu),
    )
    assert result.fits[0].offset_column == "exposure"


def test_nb2_fit_reports_alpha_and_matches_scipy_pmf():
    data = make_data(n_rows=120, n_groups=8, seed=31)
    folds = make_folds(data, test_ids=data.index[:30])
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_nb", ("x",), family="nb"),
        ),
        folds=folds,
    )

    fit = result.fits[0]
    assert fit.family == "nb"
    assert fit.alpha is not None and fit.alpha > 0
    assert fit.dispersion == fit.alpha
    assert fit.dispersion_parameterisation.startswith("NB2")
    alpha = fit.alpha
    mu = result.predictions.loc[folds[0].test_index].to_numpy()
    expected = nbinom.logpmf(
        data.loc[folds[0].test_index, "y"].to_numpy(),
        1.0 / alpha,
        1.0 / (1.0 + alpha * mu),
    )
    assert np.allclose(result.logpmf.loc[folds[0].test_index], expected)
    assert list(fit.coefficients.index) == ["const", "x"]
    assert np.isfinite(fit.coefficients.to_numpy()).all()


def test_reproducible_with_the_same_seed():
    data = make_data()
    first = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=44,
    )
    second = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=44,
    )

    assert first.predictions.equals(second.predictions)
    assert first.logpmf.equals(second.logpmf)
    assert first.selected.equals(second.selected)
    assert first.selection_scores.equals(second.selection_scores)


def test_nonconsecutive_and_shuffled_labels_are_kept():
    data = make_data()
    assert not data.index.is_monotonic_increasing

    result = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=52,
    )

    assert list(result.predictions.index) == list(data.index)
    assert list(result.logpmf.index) == list(data.index)


def test_response_and_misaligned_groups_are_rejected():
    data = make_data()

    with pytest.raises(ValueError, match="leaks the outcome"):
        nested_select_fit_predict(
            data,
            "y",
            candidates=(CountModelCandidate("bad", ("y",)),),
            n_splits=2,
            random_state=0,
        )

    with pytest.raises(ValueError, match="index"):
        nested_select_fit_predict(
            data,
            "y",
            candidates=CANDIDATES,
            groups=pd.Series(
                data["group"].to_numpy(),
                index=data.index.take(np.arange(len(data))[::-1]),
            ),
            n_splits=2,
            random_state=0,
        )


def test_transform_must_not_produce_the_response():
    class SneakyTransform:
        def fit(self, frame):
            return self

        def transform(self, frame):
            return pd.Series(1.0, index=frame.index, name="y")

    data = make_data()
    with pytest.raises(ValueError, match="response column"):
        nested_select_fit_predict(
            data,
            "y",
            candidates=CANDIDATES,
            groups=data["group"],
            n_splits=3,
            random_state=0,
            transforms={"sneaky": SneakyTransform()},
        )


def test_inner_folds_are_reproducible_and_disjoint():
    data = make_data()
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=CANDIDATES,
        groups=data["group"],
        n_splits=4,
        random_state=61,
    )

    for fit in result.fits:
        tested = np.concatenate(
            [fold.test_positions for fold in fit.inner_folds]
        )
        assert np.array_equal(np.sort(tested), np.arange(len(fit.train_index)))
        for fold in fit.inner_folds:
            assert np.intersect1d(
                fold.train_positions, fold.test_positions
            ).size == 0
