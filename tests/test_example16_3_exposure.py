"""The bundled Example 16-3 CSV carries a true log-exposure offset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _example_csv() -> Path:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "data" / "Ex-16-3.csv",
        root / "metacountregressor" / "data" / "Ex-16-3.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("bundled Ex-16-3.csv not found")


def test_bundled_expose_and_offset_are_aadt_times_segment_length():
    df = pd.read_csv(_example_csv())
    exposure = (df["AADT"].astype(float)
                * df["LENGTH"].astype(float) * 365.0 / 1e8)
    np.testing.assert_allclose(df["EXPOSE"].astype(float), exposure,
                               rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(df["OFFSET"].astype(float),
                               np.log(exposure), rtol=0.0, atol=1e-7)


def test_bundled_offset_matches_the_model_loader():
    from metacountregressor import load_example16_3_model_data

    loaded = load_example16_3_model_data()
    raw = pd.read_csv(_example_csv())
    assert len(loaded) == len(raw)
    np.testing.assert_allclose(
        loaded["AADT"].to_numpy(float), raw["AADT"].to_numpy(float))
    np.testing.assert_allclose(
        loaded["LENGTH"].to_numpy(float), raw["LENGTH"].to_numpy(float))
    np.testing.assert_allclose(
        loaded["OFFSET"].to_numpy(float), raw["OFFSET"].to_numpy(float),
        rtol=0.0, atol=1e-7)


def test_cmf_models_reject_the_expose_offset_that_already_contains_aadt():
    from metacountregressor import CMFExperimentBuilder, load_example16_3_model_data
    from metacountregressor.cmf_hierarchy import fit_fixed_cmf

    df = load_example16_3_model_data()
    cmf = CMFExperimentBuilder(
        df=df,
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["URB", "ACCESS", "GRADEBR", "CURVES"],
        local_vars=["CURVES", "WIDTH"],
    )
    with pytest.raises(ValueError, match="counted twice"):
        cmf.build_jax_count_evaluator(id_col="ID", offset_col="OFFSET")
    with pytest.raises(ValueError, match="counted twice"):
        cmf.fit_manual_cmf_model(
            id_col="ID",
            offset_col="OFFSET",
            manual_spec=cmf.make_manual_cmf_spec(baseline_fixed=["URB"]),
        )
    with pytest.raises(ValueError, match="counted twice"):
        fit_fixed_cmf(
            df,
            y_col="FREQ",
            aadt_col="AADT",
            candidate_col="CURVES",
            offset_col="OFFSET",
        )


def test_cmf_models_accept_a_log_length_offset():
    from metacountregressor import CMFExperimentBuilder, load_example16_3_model_data

    df = load_example16_3_model_data()
    df["LOG_LENGTH"] = np.log(df["LENGTH"].astype(float).clip(lower=1e-12))
    cmf = CMFExperimentBuilder(
        df=df,
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["URB", "ACCESS", "GRADEBR", "CURVES"],
        local_vars=["CURVES", "WIDTH"],
    )
    _builder, evaluator, meta = cmf.build_jax_count_evaluator(
        id_col="ID", offset_col="LOG_LENGTH", R=2
    )
    assert meta["log_aadt_col"] == "__cmf_log_aadt"
    assert "LOG_LENGTH" not in evaluator.vars
