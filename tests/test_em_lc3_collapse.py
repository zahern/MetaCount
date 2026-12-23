"""LC3 collapse, weak-separation and LC2 compatibility tests (R07, R08, R13)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from metacountregressor import lc3_recovery as lr
from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor.em_class_diagnostics import (
    class_responsibility_diagnostics,
)


def _diagnostics_stub(spec, attempts):
    return {
        "schema": "em_multistart_diagnostics_v1",
        "spec_fingerprint": lr._model_spec_hash(spec),
        "attempts": attempts,
        "receipts": attempts,
    }


def test_lc3_r07_overlapping_classes_weak_separation_is_reported():
    df, data, spec, truth = lr.build_lc3_problem(
        "overlapping", seed=0, n=160
    )
    separation = lr.diagnose_class_separation(df, truth)
    assert separation["weak_separation"] is True
    assert separation["mean_max_posterior"] < lr.LC3_TOLERANCES[
        "weak_separation_mean_max_posterior"
    ]
    assert separation["bayes_hard_classification_accuracy"] < lr.LC3_TOLERANCES[
        "weak_separation_accuracy"
    ]
    receipt = {
        "start_id": "start_00",
        "seed": 0,
        "strategy": "unit_test",
        "initial_parameters_sha256": "init",
        "final_parameters_sha256": "final",
        "training_loglik": -123.0,
        "termination_reason": "CONVERGED",
        "iterations": 5,
        "effective_class_count": 3,
        "effective_class_sizes": [50.0, 55.0, 55.0],
        "effective_class_shares": [0.3125, 0.34375, 0.34375],
        "minimum_class_share": 0.3125,
        "collapse_warning": False,
        "numerical_failure": False,
        "elapsed_seconds": 0.01,
        "admissible": True,
        "rejection_reason": None,
    }
    summary = lr.summarise_lc3_attempts(
        {
            "diagnostics": _diagnostics_stub(spec, [receipt]),
            "attempts": [receipt],
            "attempt_params": {},
        },
        scenario="overlapping",
        dataset_seed=0,
        truth=truth,
        data=data,
        spec=spec,
        df=df,
    )
    comp = summary["comparison_rows"][-1]
    assert comp["best_valid_training_loglik"] == -123.0
    assert comp["separation_weak"] is True
    assert comp["best_valid_effective_class_count"] == 3
    # A numerically valid fit is not automatically a statistically identified
    # three-class recovery under weak separation.
    assert comp["statistically_identified"] is False
    assert comp["claim_three_class_recovery"] is False
    assert len(summary["attempt_rows"]) == 1
    assert summary["attempt_rows"][0]["admissible"] is True
    assert summary["attempt_rows"][0]["numerical_failure"] is False


def test_lc3_r08_collapse_diagnostics_are_observational_and_auditable(monkeypatch):
    df, data, spec, truth = lr.build_lc3_problem(
        "two_class_fit_three", seed=0, n=60
    )
    k = int(lc.build_param_index(spec)["total_params"])
    tau = np.tile(np.array([0.60, 0.39, 0.01]), (len(df), 1))
    direct = class_responsibility_diagnostics(tau, min_effective_share=0.05)
    assert direct["has_collapse"] is True
    assert direct["collapsed_classes"] == [2]

    monkeypatch.setattr(
        lc,
        "fit_em",
        lambda init, data_arg, spec_arg, **kwargs: (
            np.asarray(init, dtype=float).copy(),
            [(0, 1.0, 1, -10.0, 0.5, (0.6, 0.39, 0.01)),
             (1, 1.0, 1, -9.9, 1e-8, (0.6, 0.39, 0.01))],
        ),
    )
    monkeypatch.setattr(lc, "mixed_model_loglik", lambda p, d, s: 10.0)
    monkeypatch.setattr(
        lc,
        "compute_lc_posteriors",
        lambda p, d, s: (
            tau.copy(),
            np.log(tau),
            np.full_like(tau, -1.0),
        ),
    )
    starts = lc.generate_em_starts(
        np.zeros(k), seeds=(1,), strategy="collapse_test", scale=0.05
    )
    result = lc.fit_em_multistart(
        data,
        spec,
        starts,
        max_iter=4,
        tol=1e-4,
        min_effective_share=0.05,
    )
    receipt = result["attempts"][0]
    assert receipt["effective_class_count"] == 2
    assert receipt["minimum_class_share"] == pytest.approx(0.01)
    assert receipt["collapse_warning"] is True
    assert receipt["has_class_collapse"] is True
    assert receipt["collapsed_classes"] == [2]
    # Collapse is diagnostic-only: it does not alter responsibilities,
    # parameters or admissibility.
    assert receipt["admissible"] is True
    assert receipt["selected"] is True
    assert np.allclose(tau, np.tile([0.60, 0.39, 0.01], (len(df), 1)))
    assert json.dumps(result["diagnostics"], allow_nan=False)

    summary = lr.run_lc3_multistart(
        data,
        spec,
        df=df,
        truth=truth,
        scenario="two_class_fit_three",
        dataset_seed=0,
        n_starts=1,
        max_iter=4,
    )
    comp = summary["comparison_rows"][-1]
    assert comp["truth_n_classes_generating"] == 2
    assert comp["best_valid_effective_class_count"] == 2
    assert comp["best_valid_collapse_warning"] is True
    assert comp["statistically_identified"] is False
    assert comp["claim_three_class_recovery"] is False
    assert len(summary["attempt_rows"]) == 1


def test_lc3_r13_lc2_parameter_layout_and_likelihood_remain_valid():
    df, _truth = lr.make_lc3_dataset("membership", seed=9, n=60)
    manual_spec = {
        "fixed_terms": ["x"],
        "membership_terms": ["z"],
        "dispersion": 1,
        "latent_classes": 2,
    }
    data, spec = lc.build_model_from_manual_spec(
        df,
        manual_spec,
        id_col="id",
        y_col="y",
        offset_col="log_exposure",
        R=1,
        standardize=False,
    )
    pindex = lc.build_param_index(spec)
    assert spec.latent_classes == 2
    assert pindex["class_gamma_sizes"] == (2,)
    assert pindex["class_gamma_offsets"] == (pindex["class_gamma"][0],)
    assert int(pindex["gamma_size"]) == 2
    params = np.zeros(int(pindex["total_params"]), dtype=float)
    params[pindex["class_gamma"][0]] = 0.25
    ll = lc.mixed_model_loglik(lc.jnp.array(params), data, spec)
    assert np.isfinite(float(ll))
    posterior, log_pi, log_l = lc.compute_lc_posteriors(params, data, spec)
    assert posterior.shape == (len(df), 2)
    assert np.isfinite(posterior).all()
    assert np.isfinite(log_pi).all() and np.isfinite(log_l).all()
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-12)
