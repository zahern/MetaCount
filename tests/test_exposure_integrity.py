"""A03 / P0.1: response and exposure cannot be the same observed quantity.

The tests use the production temporal fit path and ExperimentBuilder column
checks.  Invalid exposure definitions must fail before estimation.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    ExperimentBuilder,
    TemporalFeatureProvenance,
    TemporalLeakageError,
    TemporalSpec,
    build_temporal_design,
    fit_temporal_model,
)
from metacountregressor.temporal_fitting import (
    _validate_outcome_and_exposure,
)


SPEC = TemporalSpec(general="none", calendar="none", event="none")
FIT_KWARGS = {
    "fixture_col": "fixture_id",
    "segment_col": "segment_id",
    "family": "poisson",
    "R": 2,
}


def _panel():
    rng = np.random.default_rng(17)
    rows = []
    for fixture in ("F0", "F1"):
        for segment in ("S0", "S1"):
            for bin_index in range(3):
                exposure = float(rng.uniform(0.8, 2.0))
                speeding = int(rng.poisson(exposure * 1.5))
                rows.append(
                    {
                        "fixture_id": fixture,
                        "segment_id": segment,
                        "bin": bin_index,
                        "hour_of_day": float((12.0 + bin_index) % 24.0),
                        "weekday": 1,
                        "relative_hour": float(bin_index - 1),
                        "spatial_x": float(rng.normal()),
                        "exposure": exposure,
                        "speeding": speeding,
                    }
                )
    return pd.DataFrame(rows)


def test_a03_response_cannot_be_exposure_in_temporal_fit():
    panel = _panel()

    with pytest.raises(ValueError, match="exposure column.*outcome column"):
        fit_temporal_model(
            panel,
            "speeding",
            SPEC,
            exposure_col="speeding",
            base_terms=["spatial_x"],
            **FIT_KWARGS,
        )

    identical = panel.copy()
    identical["exposure"] = identical["speeding"]
    with pytest.raises(ValueError, match="numerically identical"):
        fit_temporal_model(
            identical,
            "speeding",
            SPEC,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            **FIT_KWARGS,
        )

    derived = panel.copy()
    derived["exposure"] = 2.5 * derived["speeding"] + 3.0
    with pytest.raises(ValueError, match="outcome-derived exposure"):
        fit_temporal_model(
            derived,
            "speeding",
            SPEC,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            **FIT_KWARGS,
        )


def test_a03_two_row_frame_is_not_treated_as_affine_exposure():
    frame = pd.DataFrame({"Y": [1.0, 3.0], "exposure": [0.5, 2.0]})
    y, exposure = _validate_outcome_and_exposure(
        frame, "Y", "exposure", fork="fit"
    )
    np.testing.assert_allclose(y, [1.0, 3.0])
    np.testing.assert_allclose(exposure, [0.5, 2.0])


def test_a03_response_or_exposure_cannot_be_a_base_term():
    panel = _panel()
    with pytest.raises(ValueError, match="outcome column.*base term"):
        fit_temporal_model(
            panel,
            "speeding",
            SPEC,
            exposure_col="exposure",
            base_terms=["spatial_x", "speeding"],
            **FIT_KWARGS,
        )
    with pytest.raises(ValueError, match="exposure column.*base term"):
        fit_temporal_model(
            panel,
            "speeding",
            SPEC,
            exposure_col="exposure",
            base_terms=["spatial_x", "exposure"],
            **FIT_KWARGS,
        )


def test_a03_builder_rejects_same_offset_and_response_column():
    frame = pd.DataFrame({"ID": [0, 1, 2], "Y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="self-prediction"):
        ExperimentBuilder(df=frame, id_col="ID", y_col="Y", offset_col="Y")


def test_a03_future_exposure_provenance_is_rejected():
    panel = _panel()
    issue_time = pd.Timestamp("2026-01-03 12:45:00")
    provenance = {
        "spatial_x": TemporalFeatureProvenance(
            feature_name="spatial_x",
            observation_time=issue_time - pd.Timedelta(hours=1),
            available_at=issue_time + pd.Timedelta(hours=1),
            forecast_issue_time=issue_time,
            source_type="observed",
        ),
        "exposure": TemporalFeatureProvenance(
            feature_name="exposure",
            observation_time=issue_time - pd.Timedelta(hours=1),
            available_at=issue_time,
            forecast_issue_time=issue_time,
            source_type="scheduled",
        ),
    }
    with pytest.raises(TemporalLeakageError, match="unavailable at forecast issue time"):
        build_temporal_design(
            panel,
            SPEC,
            forecast_issue_time=issue_time,
            feature_provenance=provenance,
            required_features=("spatial_x",),
        )
    with pytest.raises(TemporalLeakageError, match="unavailable at forecast issue time"):
        fit_temporal_model(
            panel,
            "speeding",
            SPEC,
            exposure_col="exposure",
            base_terms=["spatial_x"],
            forecast_issue_time=issue_time,
            feature_provenance=provenance,
            **FIT_KWARGS,
        )
