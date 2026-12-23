"""Focused tests for MetaCount issue #75 diagnostic workflow.

All datasets are synthetic.  Tests exercise the actual production APIs used by
the PyPI capability probe, RP-NB2 synthetic recovery, and observed-HB proxy
integration.  Zero-inflated specifications are excluded by policy.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from metacountregressor.mcr75_diagnostics import (
    NO_ZERO_INFLATION_POLICY,
    assert_no_zero_inflation,
    capability_report,
    make_hb_proxy_dataset,
    make_rp_dataset,
    run_hb_proxy_integration,
    run_rp_recovery,
    write_capability_report,
)


def test_mcr75_zero_inflation_specs_are_rejected():
    ok = {
        "fixed_terms": ["x"],
        "rdm_terms": ["z:normal"],
        "zi_terms": [],
        "dispersion": 1,
    }
    report = assert_no_zero_inflation(ok)
    assert report["excluded"] is True
    assert "zero" in NO_ZERO_INFLATION_POLICY.lower()
    with pytest.raises(ValueError, match="zero-inflated"):
        assert_no_zero_inflation({**ok, "zi_terms": ["z"]})
    with pytest.raises(ValueError, match="zero-inflated"):
        assert_no_zero_inflation({**ok, "zero_inflated": True})


def test_mcr75_installed_capability_report_is_machine_readable(tmp_path):
    path = tmp_path / "mcr75_capability_report.json"
    report = write_capability_report(
        path, run_prediction_probe=False, query_pypi=False
    )
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["schema"] == "mcr75_capability_report_v1"
    assert loaded["checks"]["nb2_estimation_imports"] is True
    assert loaded["checks"]["build_model_from_manual_spec"] is True
    assert loaded["checks"]["search_algorithms_instantiable"] is True
    assert loaded["checks"]["random_parameter_apis"] is True
    assert loaded["checks"]["zero_inflated_models_disabled"] is True
    assert loaded["zero_inflated_models_disabled"] is True
    assert "package_version" in loaded and "module_file" in loaded
    assert "wheel_sha256" in loaded and "imported_from_source_tree" in loaded
    # Full probe including a real NB2 fit + prediction.
    full = capability_report(run_prediction_probe=True, query_pypi=False)
    assert full["capability_status"] == "pass"
    assert full["checks"]["prediction_from_fitted_estimator"] is True
    assert full["details"]["prediction_from_fitted_estimator"]["detail"][
        "finite_predictions"
    ] is True


def test_mcr75_synthetic_hb_proxy_integration_production_api():
    frame = make_hb_proxy_dataset(seed=75, n=150, gamma=0.9)
    assert (frame["hb_coverage"] == True).any()  # noqa: E712
    assert (frame["hb_coverage"] == False).any()  # noqa: E712
    missing = frame.loc[~frame["hb_coverage"]]
    assert missing["hard_braking"].isna().all()
    assert missing["hb_exposure"].isna().all()
    assert missing["hb_proxy"].isna().all()
    # Observed zero HB with positive coverage is retained as a real zero.
    zero_covered = frame.loc[
        frame["hb_coverage"] & (frame["hard_braking"] == 0.0)
    ]
    assert len(zero_covered) >= 1
    assert np.isfinite(zero_covered["hb_exposure"]).all()
    assert (zero_covered["hb_exposure"] > 0).all()
    # Crash exposure and HB exposure are separate denominators.
    assert not np.allclose(frame["crash_exposure"], frame["hb_exposure"], equal_nan=True)
    proxy = np.log1p(frame["hard_braking"] / frame["hb_exposure"])
    np.testing.assert_allclose(
        frame.loc[frame["hb_coverage"], "hb_proxy"],
        proxy.loc[frame["hb_coverage"]],
        rtol=1e-12,
        atol=1e-12,
    )
    table = run_hb_proxy_integration(
        seed=75, n=120, gamma=0.9, R=5, quick=True
    )
    assert set(table["case"]) >= {
        "M1_geometry_only",
        "M2_hb_fixed",
        "M2_hb_random_independent",
        "M2_hb_correlated_geometry",
    }
    ok = table[table["status"] == "ok"]
    assert len(ok) >= 2
    for _, row in ok.iterrows():
        assert math.isfinite(float(row["heldout_loglik"]))
        assert math.isfinite(float(row["heldout_mae"]))
        assert 0.0 <= float(row["heldout_top_decile_capture"]) <= 1.0
        assert bool(row["separate_exposures"]) is True
        assert int(row["missing_hb_rows_flagged"]) > 0
        assert int(row["zero_hb_with_positive_coverage_retained"]) >= 1
    fixed = table[table["case"] == "M2_hb_fixed"].iloc[0]
    assert fixed["status"] == "ok"
    assert fixed["gamma_estimate"] is not None
    assert np.isfinite(float(fixed["gamma_estimate"]))


def test_mcr75_synthetic_rp_recovery_table_schema_and_execution():
    frame = make_rp_dataset(seed=75, n=60)
    assert len(frame) == 60
    assert frame["y"].ge(0).all()
    table = run_rp_recovery(
        seeds=(75,),
        R_values=(5,),
        n=50,
        quick=True,
    )
    assert set(table["case"]) == {
        "RP-01_fixed_nb2",
        "RP-02_independent_rp",
        "RP-03_correlated_rp",
    }
    assert set(table["R"]) == {5}
    assert table["synthetic"].all()
    for column in (
        "case",
        "seed",
        "R",
        "status",
        "loglik",
        "bic",
        "n_params",
        "dispersion_alpha",
        "n_finite_se",
        "covariance_valid",
        "random_parameter_identified",
        "distributions",
    ):
        assert column in table.columns
    ok = table[table["status"] == "ok"]
    assert len(ok) >= 2
    for _, row in ok.iterrows():
        assert math.isfinite(float(row["loglik"]))
        assert float(row["dispersion_alpha"]) > 0.0
        assert int(row["n_finite_se"]) > 0
    # Fixed NB2, independent and correlated JSON distributions are explicit.
    distributions = ok[ok["case"] == "RP-02_independent_rp"]
    if len(distributions):
        terms = distributions.iloc[0]["distributions"]
        assert "z:normal" in terms["rdm_terms"]
