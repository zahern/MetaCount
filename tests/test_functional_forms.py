"""FF01 tests for transform centring, domains and missing values."""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    apply_transform,
    expand_forms,
    expand_interactions,
    poisson_bic_screen,
)
from metacountregressor.functional_forms import _poisson_irls


def _interaction_frame(missing_column=None):
    frame = pd.DataFrame({
        "x": [1.0, 2.0, 3.0],
        "z": [2.0, 4.0, 6.0],
    })
    if missing_column is not None:
        frame.loc[2, missing_column] = np.nan
    return frame


def _standardised_identity(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    return np.where(
        finite,
        (values - np.nanmean(values)) / np.nanstd(values),
        0.0,
    )


def test_square_centres_after_transform():
    x = np.array([1.0, 2.0, 3.0])
    transformed = x ** 2
    expected = (transformed - transformed.mean()) / transformed.std()
    out = apply_transform(x, "square")
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(out.mean())) < 1e-12


def test_missing_values_use_transformed_center_not_raw_mean():
    x = np.array([1.0, np.nan, 3.0])
    out = apply_transform(x, "square")
    finite = x[np.isfinite(x)]
    expected = (finite ** 2 - np.mean(finite ** 2)) / np.std(finite ** 2)
    np.testing.assert_allclose(out[np.isfinite(x)], expected)
    assert out[1] == 0.0
    assert out[1] != float(np.mean(finite))


def test_infinite_values_do_not_break_centering():
    out = apply_transform([1.0, np.inf, 3.0], "square")
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [-1.0, 0.0, 1.0])


def test_infinite_values_can_stay_nan():
    out = apply_transform([1.0, np.inf, 3.0], "square", missing="nan")
    assert np.isnan(out[1])
    assert np.all(np.isfinite(out[[0, 2]]))


def test_missing_values_can_raise():
    with pytest.raises(ValueError, match="non-finite"):
        apply_transform([1.0, np.nan, 3.0], "square", missing="raise")


def test_missing_values_can_stay_nan():
    out = apply_transform([1.0, np.nan, 3.0], "square", missing="nan")
    assert np.isnan(out[1])


def test_explicit_center_and_scale_are_after_transform():
    out = apply_transform(
        [1.0, 2.0, 3.0], "square", center=0.0, scale=1.0
    )
    np.testing.assert_allclose(out, [1.0, 4.0, 9.0])


def test_explicit_scale_fills_missing_at_transformed_center():
    out = apply_transform(
        [1.0, np.nan, 3.0], "square", center=0.0, scale=1.0
    )
    np.testing.assert_allclose(out[[0, 2]], [1.0, 9.0])
    assert out[1] == 5.0


def test_unstandardised_expand_forms_fills_at_transformed_center():
    frame = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    expanded, columns = expand_forms(
        frame, ["x"], forms=("square",), standardise=False
    )
    assert columns == ["x__square"]
    np.testing.assert_allclose(expanded["x__square"].to_numpy(), [1.0, 5.0, 9.0])


@pytest.mark.parametrize(
    "form", ["log", "sqrt", "log1p", "inv", "arcsinh", "exp_clip"]
)
def test_zero_and_negative_inputs_are_finite(form):
    out = apply_transform(np.array([-2.0, 0.0, 2.0]), form)
    assert np.all(np.isfinite(out))


def test_expand_forms_column_uses_corrected_centering():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    expanded, columns = expand_forms(frame, ["x"], forms=("square",))
    assert columns == ["x__square"]
    assert abs(float(expanded["x__square"].mean())) < 1e-12


def test_poisson_bic_screen_uses_corrected_square_centering():
    rng = np.random.default_rng(11)
    x = rng.normal(size=80)
    x[3] = np.nan
    y = rng.poisson(2.0, size=80)
    frame = pd.DataFrame({"x": x})

    table = poisson_bic_screen(
        frame, "x", y, forms=("square",), include_hinge=False
    )
    assert "square" in table
    assert np.isfinite(table["square"]["bic"])

    finite = np.isfinite(x)
    xf = x[finite]
    transformed = (xf ** 2 - np.mean(xf ** 2)) / np.std(xf ** 2)
    design = np.column_stack([np.ones(finite.sum()), transformed])
    expected_beta, _, converged = _poisson_irls(design, y[finite])
    assert converged
    assert table["square"]["beta"] == pytest.approx(
        tuple(expected_beta), rel=1e-7, abs=1e-7
    )


def test_poisson_bic_screen_ranks_square_for_strong_quadratic_effect():
    rng = np.random.default_rng(2026)
    x = rng.uniform(-2.0, 2.0, size=400)
    y = rng.poisson(np.exp(0.5 + 1.2 * x ** 2))
    frame = pd.DataFrame({"x": x})

    table = poisson_bic_screen(
        frame,
        "x",
        y,
        forms=("log1p", "sqrt", "square", "arcsinh"),
        include_hinge=False,
    )

    assert next(iter(table)) == "square"
    assert table["square"]["beta"][1] > 0.0


@pytest.mark.parametrize("missing_column", ["x", "z"])
def test_expand_interactions_centres_identity_and_missing_product(
    missing_column,
):
    frame = _interaction_frame(missing_column)
    expanded, columns = expand_interactions(frame, ["x", "z"])
    assert columns == ["x__x__z"]

    expected = (
        _standardised_identity(frame["x"])
        * _standardised_identity(frame["z"])
    )
    np.testing.assert_allclose(expanded[columns[0]], expected)
    assert expanded[columns[0]].iloc[2] == 0.0


def test_expand_interactions_unstandardised_keeps_missing_product():
    frame = _interaction_frame("x")
    expanded, columns = expand_interactions(
        frame, ["x", "z"], standardise=False
    )
    assert np.isnan(expanded[columns[0]].iloc[2])


def test_poisson_bic_screen_drops_missing_y():
    rng = np.random.default_rng(12)
    x = rng.normal(size=80)
    y = rng.poisson(2.0, size=80).astype(float)
    y[7] = np.nan
    frame = pd.DataFrame({"x": x})

    with_missing = poisson_bic_screen(
        frame, "x", y, forms=("square",), include_hinge=False
    )
    keep = np.arange(len(y)) != 7
    without_missing = poisson_bic_screen(
        frame.loc[keep].reset_index(drop=True),
        "x",
        y[keep],
        forms=("square",),
        include_hinge=False,
    )

    assert with_missing["square"]["bic"] == pytest.approx(
        without_missing["square"]["bic"]
    )
    assert with_missing["square"]["beta"] == pytest.approx(
        without_missing["square"]["beta"]
    )
