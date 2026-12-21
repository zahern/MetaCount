"""A02 / P0.1: binomial denominator validation rejects invalid counts.

The production validator ``validate_exposure_counts`` checks the pair of
counts that define a conditional binomial proportion: speeding traversals
(k) out of eligible traversals (n).
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExposureReport, validate_exposure_counts


def test_a02_valid_binomial_counts_report_counts_and_zeros():
    frame = pd.DataFrame(
        {
            "segment": ["S1", "S1", "S2"],
            "bin": [1, 2, 1],
            "eligible": [5.0, 4.0, 0.0],
            "speeding": [2.0, 0.0, 0.0],
        }
    )
    report = validate_exposure_counts(
        frame,
        eligible_col="eligible",
        speeding_col="speeding",
        key_cols=("segment", "bin"),
    )
    assert isinstance(report, ExposureReport)
    assert report.n_rows == 3
    assert report.eligible_total == pytest.approx(9.0)
    assert report.speeding_total == pytest.approx(2.0)
    assert report.speeding_rate == pytest.approx(2.0 / 9.0)
    assert report.observed_zeros["speeding"] == 2
    assert report.missing == {"eligible": 0, "speeding": 0}


@pytest.mark.parametrize(
    "frame, eligible_col, speeding_col, match",
    [
        (
            pd.DataFrame({"n": [5.0, 4.0], "k": [6.0, 1.0]}),
            "n",
            "k",
            "exceed eligible",
        ),
        (
            pd.DataFrame({"n": [-1.0, 4.0], "k": [0.0, 1.0]}),
            "n",
            "k",
            "negative counts",
        ),
        (
            pd.DataFrame({"n": [5.0, 4.0], "k": [1.5, 1.0]}),
            "n",
            "k",
            "non-integer counts",
        ),
        (
            pd.DataFrame({"n": [np.nan, 4.0], "k": [1.0, 1.0]}),
            "n",
            "k",
            "missing value",
        ),
        (
            pd.DataFrame({"n": [5.0, 4.0], "k": [1.0, 1.0]}),
            "k",
            "k",
            "must be distinct",
        ),
    ],
)
def test_a02_invalid_binomial_counts_are_rejected(
    frame, eligible_col, speeding_col, match
):
    with pytest.raises(ValueError, match=match):
        validate_exposure_counts(
            frame, eligible_col=eligible_col, speeding_col=speeding_col
        )

