"""Tests for the nested selection, fit and predict workflow."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

import metacountregressor
from metacountregressor.nested_validation import (
    CountModelCandidate,
    FitConvergence,
    LikelihoodConstants,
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
    assert metacountregressor.FitConvergence is FitConvergence
    assert metacountregressor.LikelihoodConstants is LikelihoodConstants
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
    assert leaked_fit.inner_logpmf.equals(base_fit.inner_logpmf)
    assert leaked_fit.model_mask.equals(base_fit.model_mask)
    assert leaked_fit.likelihood_constants == base_fit.likelihood_constants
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
    assert list(result.diagnostics.index) == list(data.index)
    assert np.allclose(
        result.diagnostics["log_pmf"].to_numpy(),
        result.logpmf.to_numpy(),
    )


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

METADATA_KEYS = {
    "family",
    "dispersion_parameterisation",
    "offset",
    "likelihood_constants",
    "convergence",
    "model_mask",
    "seed",
    "package_version",
}


def test_fit_metadata_set_is_complete_for_poisson():
    data = make_data(n_rows=120, n_groups=8, seed=41)
    folds = make_folds(data, test_ids=data.index[:30])
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("x", ("x",)),),
        folds=folds,
        offset="exposure",
        random_state=7,
    )

    fit = result.fits[0]
    assert set(fit.metadata) == METADATA_KEYS
    assert fit.family == "poisson"
    assert fit.metadata["family"] == fit.family
    assert fit.dispersion is None
    assert fit.dispersion_parameterisation is None
    assert fit.metadata["dispersion_parameterisation"] is None
    assert fit.offset_column == "exposure"
    assert fit.metadata["offset"] == "exposure"
    assert isinstance(fit.convergence, FitConvergence)
    assert fit.metadata["convergence"] == fit.convergence
    assert fit.converged is True
    assert fit.convergence.converged is True
    assert fit.convergence.warnflag == 0
    assert fit.convergence.iterations is not None
    assert fit.convergence.iterations >= 1
    assert isinstance(fit.likelihood_constants, LikelihoodConstants)
    assert fit.metadata["likelihood_constants"] == fit.likelihood_constants
    assert fit.model_mask.dtype == bool
    assert fit.model_mask.index.tolist() == ["const", "x"]
    assert fit.model_mask.all()
    assert fit.metadata["model_mask"].equals(fit.model_mask)
    assert fit.metadata["seed"] == fit.seed == 7
    assert fit.package_version == metacountregressor.__version__
    assert fit.metadata["package_version"] == fit.package_version


def test_nb_fit_metadata_uses_nb2_parameterisation():
    data = make_data(n_rows=120, n_groups=8, seed=31)
    folds = make_folds(data, test_ids=data.index[:30])
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_nb", ("x",), family="nb"),
        ),
        folds=folds,
        random_state=9,
    )

    fit = result.fits[0]
    assert set(fit.metadata) == METADATA_KEYS
    assert fit.family == "nb"
    assert fit.alpha is not None and fit.alpha > 0
    assert fit.dispersion == fit.alpha
    assert fit.dispersion_parameterisation.startswith("NB2")
    assert fit.metadata["dispersion_parameterisation"] == (
        fit.dispersion_parameterisation
    )
    assert fit.converged is True
    assert fit.convergence.warnflag == 0
    assert fit.convergence.function_evaluations is not None
    assert fit.convergence.function_evaluations >= 1
    assert fit.seed == 9
    assert fit.metadata["seed"] == 9
    assert fit.model_mask.index.tolist() == ["const", "x"]
    assert fit.model_mask.all()


def test_likelihood_constants_match_full_and_reduced_loglik():
    data = make_data(n_rows=120, n_groups=8, seed=43)
    folds = make_folds(data, test_ids=data.index[:30])
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("x", ("x",)),),
        folds=folds,
        offset="exposure",
    )

    fit = result.fits[0]
    train = data.loc[folds[0].train_index]
    train_y = train["y"].to_numpy(dtype=float)
    log_factorial = float(np.sum(gammaln(train_y + 1.0)))
    constants = fit.likelihood_constants
    assert constants.log_factorial_sum == pytest.approx(log_factorial)

    mu_train = np.exp(
        fit.coefficients["const"]
        + fit.coefficients["x"] * train["x"].to_numpy(dtype=float)
        + train["exposure"].to_numpy(dtype=float)
    )
    full = float(np.sum(poisson.logpmf(train_y, mu_train)))
    reduced = float(np.sum(train_y * np.log(mu_train) - mu_train))
    assert fit.loglik == pytest.approx(full)
    assert constants.without_constants(fit.loglik) == pytest.approx(reduced)

    fit_nb = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_nb", ("x",), family="nb"),
        ),
        folds=folds,
        offset="exposure",
    ).fits[0]
    constants_nb = fit_nb.likelihood_constants
    assert constants_nb.log_factorial_sum == pytest.approx(log_factorial)
    assert constants_nb.without_constants(fit_nb.loglik) == pytest.approx(
        fit_nb.loglik + log_factorial
    )

    import statsmodels.api as sm

    design = sm.add_constant(train[["x"]].to_numpy())
    reference = sm.NegativeBinomial(
        train_y, design, offset=train["exposure"].to_numpy()
    ).fit(disp=False, maxiter=500)
    alpha = float(reference.params[-1])
    mu_nb = np.exp(
        design @ reference.params[:-1]
        + train["exposure"].to_numpy()
    )
    full_nb = float(
        np.sum(
            nbinom.logpmf(
                train_y,
                1.0 / alpha,
                1.0 / (1.0 + alpha * mu_nb),
            )
        )
    )
    assert fit_nb.alpha == pytest.approx(alpha, rel=1e-5)
    assert fit_nb.llf == pytest.approx(reference.llf, rel=1e-6)
    assert fit_nb.loglik == pytest.approx(full_nb, rel=1e-6)
    assert constants_nb.without_constants(fit_nb.loglik) == pytest.approx(
        full_nb + log_factorial, rel=1e-6
    )


def test_model_mask_marks_selected_terms_over_candidate_pool():
    data = make_data()
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_only", ("x",)),
            CountModelCandidate("z_only", ("z",)),
        ),
        groups=data["group"],
        n_splits=4,
        random_state=11,
    )

    assert all(name == "x_only" for name in result.selected)
    for fit in result.fits:
        assert fit.model_mask.index.tolist() == ["const", "x", "z"]
        assert fit.model_mask.tolist() == [True, True, False]
        assert fit.model_mask[fit.model_mask].index.tolist() == list(
            fit.coefficients.index
        )


@pytest.mark.parametrize("family", ["poisson", "nb"])
def test_per_observation_diagnostics_match_scipy_reference(family):
    data = make_data(n_rows=120, n_groups=8, seed=31)
    data.loc[data.index[:6], "y"] = 0
    folds = make_folds(data, test_ids=data.index[:30])
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(CountModelCandidate("x", ("x",), family=family),),
        folds=folds,
        offset="exposure",
        random_state=5,
    )

    import statsmodels.api as sm

    train = data.loc[folds[0].train_index]
    test = data.loc[folds[0].test_index]
    design_train = sm.add_constant(train[["x"]].to_numpy())
    design_test = sm.add_constant(test[["x"]].to_numpy())
    y_test = test["y"].to_numpy(dtype=float)
    if family == "poisson":
        reference = sm.Poisson(
            train["y"].to_numpy(),
            design_train,
            offset=train["exposure"].to_numpy(),
        ).fit(disp=False, maxiter=500)
        mu = np.exp(
            design_test @ reference.params
            + test["exposure"].to_numpy()
        )
        alpha = None
        log_pmf = poisson.logpmf(y_test, mu)
        variance = mu
        zero_probability = np.exp(poisson.logpmf(0.0, mu))
        log_ratio = np.zeros_like(y_test)
        positive = y_test > 0
        log_ratio[positive] = np.log(y_test[positive] / mu[positive])
        deviance = 2.0 * (y_test * log_ratio - (y_test - mu))
    else:
        reference = sm.NegativeBinomial(
            train["y"].to_numpy(),
            design_train,
            offset=train["exposure"].to_numpy(),
        ).fit(disp=False, maxiter=500)
        beta = reference.params[:-1]
        alpha = float(reference.params[-1])
        mu = np.exp(
            design_test @ beta + test["exposure"].to_numpy()
        )
        log_pmf = nbinom.logpmf(
            y_test,
            1.0 / alpha,
            1.0 / (1.0 + alpha * mu),
        )
        variance = mu + alpha * mu**2
        zero_probability = np.exp(
            nbinom.logpmf(
                0.0,
                1.0 / alpha,
                1.0 / (1.0 + alpha * mu),
            )
        )
        log_ratio = np.zeros_like(y_test)
        positive = y_test > 0
        log_ratio[positive] = np.log(y_test[positive] / mu[positive])
        deviance = 2.0 * (
            y_test * log_ratio
            - (y_test + 1.0 / alpha)
            * np.log((1.0 + alpha * y_test) / (1.0 + alpha * mu))
        )
    deviance = np.maximum(deviance, 0.0)
    deviance_residual = np.sign(y_test - mu) * np.sqrt(deviance)
    pearson_residual = (y_test - mu) / np.sqrt(variance)

    diagnostics = result.diagnostics
    assert diagnostics.index.equals(result.predictions.index)
    assert list(diagnostics.index) == list(test.index)
    assert list(diagnostics.columns) == [
        "fold_id",
        "candidate",
        "family",
        "observed",
        "predicted_mean",
        "predicted_variance",
        "log_pmf",
        "zero_probability",
        "deviance_residual",
        "pearson_residual",
    ]
    assert (diagnostics["fold_id"] == 0).all()
    assert (diagnostics["candidate"] == "x").all()
    assert (diagnostics["family"] == family).all()
    assert np.allclose(diagnostics["observed"], y_test)
    assert (y_test == 0).any()
    assert np.allclose(diagnostics["predicted_mean"], mu)
    assert np.allclose(diagnostics["predicted_variance"], variance)
    assert np.allclose(diagnostics["log_pmf"], log_pmf)
    assert np.allclose(result.logpmf.loc[test.index], log_pmf)
    assert np.allclose(diagnostics["zero_probability"], zero_probability)
    assert np.allclose(diagnostics["deviance_residual"], deviance_residual)
    assert np.allclose(diagnostics["pearson_residual"], pearson_residual)
    assert np.isfinite(
        diagnostics.select_dtypes("number").to_numpy()
    ).all()


def test_inner_logpmf_diagnostics_match_inner_fits_and_scores():
    data = make_data(n_rows=120, n_groups=8, seed=37)
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_only", ("x",)),
            CountModelCandidate("x_and_z", ("x", "z")),
        ),
        groups=data["group"],
        n_splits=3,
        inner_splits=3,
        random_state=19,
    )

    import statsmodels.api as sm

    for fit in result.fits:
        inner = fit.inner_logpmf
        assert inner.index.equals(fit.train_index)
        assert list(inner.columns) == ["x_only", "x_and_z"]
        assert not inner.isna().any().any()
        assert np.isfinite(inner.to_numpy()).all()

        for name in ("x_only", "x_and_z"):
            fold_means = []
            for inner_fold in fit.inner_folds:
                labels = fit.train_index.take(inner_fold.test_positions)
                fold_means.append(float(inner.loc[labels, name].mean()))
            assert result.selection_scores.loc[fit.fold_id, name] == (
                pytest.approx(float(np.mean(fold_means)))
            )

        inner_fold = fit.inner_folds[0]
        train_frame = data.loc[
            fit.train_index.take(inner_fold.train_positions)
        ]
        test_frame = data.loc[
            fit.train_index.take(inner_fold.test_positions)
        ]
        design_train = sm.add_constant(train_frame[["x"]].to_numpy())
        design_test = sm.add_constant(test_frame[["x"]].to_numpy())
        reference = sm.Poisson(
            train_frame["y"].to_numpy(), design_train
        ).fit(disp=False, maxiter=500)
        mu = np.exp(design_test @ reference.params)
        expected = poisson.logpmf(test_frame["y"].to_numpy(), mu)
        assert np.allclose(
            inner.loc[test_frame.index, "x_only"], expected
        )


def test_inner_logpmf_marks_failed_candidate_as_nan(monkeypatch):
    from metacountregressor import nested_validation

    data = make_data(n_rows=120, n_groups=8, seed=37)
    real_fit = nested_validation._fit_candidate

    def fail_nb(candidate, frame, y, offset):
        if candidate.family == "nb":
            raise nested_validation._FitFailure("forced nb failure")
        return real_fit(candidate, frame, y, offset)

    monkeypatch.setattr(nested_validation, "_fit_candidate", fail_nb)
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("x_only", ("x",)),
            CountModelCandidate("x_nb", ("x",), family="nb"),
        ),
        groups=data["group"],
        n_splits=3,
        inner_splits=3,
        random_state=19,
    )

    assert all(name == "x_only" for name in result.selected)
    assert np.isneginf(result.selection_scores["x_nb"]).all()
    assert np.isfinite(result.selection_scores["x_only"]).all()
    for fit in result.fits:
        assert fit.candidate.name == "x_only"
        assert fit.inner_logpmf["x_nb"].isna().all()
        assert fit.inner_logpmf["x_only"].notna().all()


def test_multi_fold_diagnostics_with_generated_features():
    data = make_data(n_rows=120, n_groups=12, seed=9)
    result = nested_select_fit_predict(
        data,
        "y",
        candidates=(
            CountModelCandidate("with_feature", ("x", "group_mean")),
            CountModelCandidate("x_nb", ("x",), family="nb"),
        ),
        n_splits=3,
        inner_splits=3,
        random_state=13,
        generated={"group_mean": GroupMeanFeature()},
    )

    diagnostics = result.diagnostics
    assert diagnostics.index.equals(result.predictions.index)
    assert list(diagnostics.index) == list(data.index)
    assert np.allclose(
        diagnostics["observed"], data.loc[diagnostics.index, "y"]
    )
    assert np.allclose(diagnostics["predicted_mean"], result.predictions)
    assert np.allclose(diagnostics["log_pmf"], result.logpmf)
    assert diagnostics["zero_probability"].between(0.0, 1.0).all()
    assert np.isfinite(
        diagnostics.select_dtypes("number").to_numpy()
    ).all()

    for fit in result.fits:
        fold = next(
            item for item in result.folds if item.fold_id == fit.fold_id
        )
        rows = diagnostics.index[diagnostics["fold_id"] == fit.fold_id]
        assert rows.equals(fold.test_index)
        assert (diagnostics.loc[rows, "candidate"] == fit.candidate.name).all()
        assert (diagnostics.loc[rows, "family"] == fit.family).all()
        assert fit.model_mask.index.tolist() == [
            "const",
            "x",
            "group_mean",
        ]
        assert fit.model_mask[fit.model_mask].index.tolist() == list(
            fit.coefficients.index
        )
