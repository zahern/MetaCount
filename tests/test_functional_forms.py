"""FF01 tests for transform centring, domains and missing values."""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import apply_transform, expand_forms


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
