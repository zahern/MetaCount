"""PR A EMA10: deterministic, complete multi-start provenance receipts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor._version import __version__


def _make_fixture(n=32, seed=43):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x1": rng.normal(size=n),
            "z1": rng.normal(size=n),
        }
    )
    latent = rng.integers(0, 2, size=n)
    eta = np.where(
        latent == 0,
        -0.3 + 0.5 * df["x1"].to_numpy(),
        0.45 - 0.25 * df["x1"].to_numpy(),
    )
    mu = np.exp(eta)
    df["y"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    manual_spec = {
        "fixed_terms": ["x1"],
        "membership_terms": ["z1"],
        "dispersion": 1,
        "latent_classes": 2,
    }
    data, spec = lc.build_model_from_manual_spec(
        df, manual_spec, id_col="id", y_col="y", R=1
    )
    return df, data, spec


def _strip_timing(value):
    if isinstance(value, dict):
        return {
            k: _strip_timing(v)
            for k, v in value.items()
            if k not in {"elapsed_seconds", "runtime_seconds"}
        }
    if isinstance(value, list):
        return [_strip_timing(v) for v in value]
    return value


def _assert_no_heldout_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            assert "heldout" not in lowered
            assert "held_out" not in lowered
            assert "holdout" not in lowered
            _assert_no_heldout_keys(item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_heldout_keys(item)


def test_ema10_receipts_are_complete_json_and_reproducible():
    _, data, spec = _make_fixture()
    k = int(lc.build_param_index(spec)["total_params"])
    init = np.zeros(k, dtype=float)
    starts = lc.generate_em_starts(
        init,
        seeds=(41, 42),
        strategy="cluster_initialisation",
        scale=0.05,
    )

    first = lc.fit_em_multistart(
        data, spec, starts, max_iter=1, tol=1e-4, min_effective_share=0.05
    )
    second = lc.fit_em_multistart(
        data, spec, starts, max_iter=1, tol=1e-4, min_effective_share=0.05
    )
    receipts = first["attempts"]
    assert len(receipts) == 2
    required = {
        "seed",
        "strategy",
        "initial_parameters_sha256",
        "termination_reason",
        "iterations",
        "training_loglik",
        "effective_class_sizes",
        "selected",
        "package_version",
        "model_spec",
        "spec_fingerprint",
    }
    for receipt in receipts:
        assert required <= set(receipt)
        assert receipt["package_version"] == __version__
        assert receipt["model_spec"]["latent_classes"] == 2
        assert receipt["model_spec"]["model"] == "nb"
        assert receipt["termination_reason"] in {
            "CONVERGED",
            "MAX_ITER",
            "NUMERICAL_FAILURE",
            "EXCEPTION",
            "NOT_MEASURED",
        }
        assert receipt["gradient_status"] == "NOT_MEASURED"
        assert receipt["iterations"] == 1
        assert np.isfinite(receipt["training_loglik"])
        assert len(receipt["effective_class_sizes"]) == 2
        assert sum(receipt["effective_class_sizes"]) == pytest.approx(
            32.0, rel=1e-8, abs=1e-8
        )
        assert receipt["selection_data"] == "training_only"
        assert receipt["posterior_valid"] is True
        assert isinstance(receipt["selected"], bool)

    assert sum(1 for r in receipts if r["selected"]) == 1
    diagnostics = first["diagnostics"]
    serialized = json.dumps(diagnostics, allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["schema"] == "em_multistart_diagnostics_v1"
    assert parsed["package_version"] == __version__
    assert parsed["selected_start_id"] == first["selected_start_id"]
    assert len(parsed["receipts"]) == 2
    assert parsed["selected_start_id"] in {
        receipt["start_id"] for receipt in parsed["attempts"]
    }
    assert parsed["selection_objective"] == "unpenalized_training_loglik"
    assert parsed["selection_data"] == "training_only"
    assert parsed["model_spec"]["latent_classes"] == 2
    assert parsed["spec_fingerprint"] == receipts[0]["spec_fingerprint"]
    _assert_no_heldout_keys(parsed)

    assert first["selected_start_id"] == second["selected_start_id"]
    assert first["diagnostics"]["selected_training_loglik"] == pytest.approx(
        second["diagnostics"]["selected_training_loglik"], rel=1e-12, abs=1e-12
    )
    np.testing.assert_allclose(
        first["params"], second["params"], rtol=1e-12, atol=1e-12
    )
    assert _strip_timing(first["diagnostics"]) == _strip_timing(
        second["diagnostics"]
    )
