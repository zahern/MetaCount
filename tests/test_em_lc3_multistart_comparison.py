"""LC3 multistart selection, nested starts and failure receipts tests."""
from __future__ import annotations

import json

import numpy as np
import pytest

from metacountregressor import lc3_recovery as lr
from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor.em_class_diagnostics import initial_parameters_sha256


def _receipt(
    *,
    start_id,
    seed,
    ll,
    termination="CONVERGED",
    effective_count=3,
    collapse=False,
):
    return {
        "start_id": start_id,
        "seed": seed,
        "strategy": "nested_test",
        "initial_parameters_sha256": f"init-{seed}",
        "final_parameters_sha256": f"final-{seed}",
        "training_loglik": float(ll),
        "termination_reason": termination,
        "iterations": 3 if termination == "CONVERGED" else 10,
        "effective_class_count": effective_count,
        "effective_class_sizes": [30.0, 35.0, 35.0],
        "effective_class_shares": [0.3, 0.35, 0.35],
        "minimum_class_share": 0.3,
        "collapse_warning": bool(collapse),
        "numerical_failure": termination in {"NUMERICAL_FAILURE", "EXCEPTION"},
        "elapsed_seconds": 0.1,
        "admissible": termination in {"CONVERGED", "MAX_ITER"},
        "rejection_reason": None,
    }


def test_lc3_r10_nested_starts_and_monotone_best_likelihood():
    _df, _data, spec, truth = lr.build_lc3_problem(
        "well_separated_strong", seed=4, n=80
    )
    sets = {}
    for k in (1, 5, 10, 20):
        starts = lr.make_lc3_starts(
            spec, dataset_seed=4, n_starts=k, df=_df, scale=0.4
        )
        hashes = [
            initial_parameters_sha256(params) for _, params, _ in starts
        ]
        sets[k] = hashes
        assert len(set(hashes)) == k
        assert [s[0] for s in starts] == [4000 + i for i in range(k)]
    assert sets[1] == sets[5][:1]
    assert sets[5] == sets[10][:5]
    assert sets[10] == sets[20][:10]

    # Build a synthetic 20-start run where later starts improve monotonically
    # and verify the nested summary rows preserve that dominance.
    receipts = [
        _receipt(
            start_id=f"start_{i:02d}",
            seed=5000 + i,
            ll=-200.0 + i * 0.5,
        )
        for i in range(20)
    ]
    df, data, spec2, truth2 = lr.build_lc3_problem(
        "well_separated_strong", seed=5, n=80
    )
    result = {
        "diagnostics": {
            "schema": "em_multistart_diagnostics_v1",
            "spec_fingerprint": truth2["model_spec_hash"],
            "attempts": receipts,
            "receipts": receipts,
        },
        "attempts": receipts,
        "attempt_params": {},
    }
    summary = lr.summarise_lc3_attempts(
        result,
        scenario="well_separated_strong",
        dataset_seed=5,
        truth=truth2,
        data=data,
        spec=spec2,
        df=df,
    )
    rows = summary["comparison_rows"]
    assert [r["n_starts"] for r in rows] == [1, 5, 10, 20]
    valid_lls = [r["best_valid_training_loglik"] for r in rows]
    conv_lls = [r["best_converged_training_loglik"] for r in rows]
    assert valid_lls == sorted(valid_lls)
    assert conv_lls == sorted(conv_lls)
    assert valid_lls[-1] == pytest.approx(-200.0 + 19 * 0.5)
    assert len(summary["attempt_rows"]) == 20
    required_attempt_fields = {
        "dataset_seed",
        "model_spec_hash",
        "start_id",
        "initial_parameter_hash",
        "final_parameter_hash",
        "training_loglik",
        "termination_reason",
        "em_iterations",
        "effective_class_count",
        "minimum_class_share",
        "collapse_warning",
        "numerical_failure",
        "runtime_seconds",
        "selected_winner",
    }
    for row in summary["attempt_rows"]:
        assert required_attempt_fields <= set(row)
    assert summary["attempt_rows"][-1]["selected_winner"] == (
        "best_valid+best_converged"
    )


def test_lc3_r11_deterministic_tie_breaking(monkeypatch):
    df, data, spec, _truth = lr.build_lc3_problem(
        "well_separated_strong", seed=6, n=40
    )
    k = int(lc.build_param_index(spec)["total_params"])

    def fake_fit_em(init_params, data_arg, spec_arg, **kwargs):
        params = np.asarray(init_params, dtype=float).copy()
        trace = [
            (0, 1.0, 1, -495.0, 0.5, (0.33, 0.33, 0.34)),
            (1, 1.0, 1, -494.9, 1e-9, (0.33, 0.33, 0.34)),
        ]
        return params, trace

    def fake_ll(params, data_arg, spec_arg):
        return 495.0  # negative log-likelihood -> training ll = -495

    def fake_post(params, data_arg, spec_arg):
        tau = np.tile([0.33, 0.33, 0.34], (len(df), 1))
        return tau, np.log(tau), np.full_like(tau, -1.0)

    monkeypatch.setattr(lc, "fit_em", fake_fit_em)
    monkeypatch.setattr(lc, "mixed_model_loglik", fake_ll)
    monkeypatch.setattr(lc, "compute_lc_posteriors", fake_post)
    starts = []
    for i, seed in enumerate((11, 12, 13)):
        params = np.zeros(k, dtype=float)
        params[0] = float(i)
        starts.append((seed, params, "tie"))
    first = lc.fit_em_multistart(data, spec, starts, max_iter=5, tol=1e-4)
    reversed_run = lc.fit_em_multistart(
        data, spec, list(reversed(starts)), max_iter=5, tol=1e-4
    )
    assert first["selected_receipt"]["initial_parameters_sha256"] == (
        reversed_run["selected_receipt"]["initial_parameters_sha256"]
    )
    assert first["selected_receipt"]["seed"] == reversed_run["selected_receipt"]["seed"]
    assert first["diagnostics"]["selected_training_loglik"] == pytest.approx(
        -495.0
    )
    assert len(first["diagnostics"]["best_valid_start_id"]) > 0


def test_lc3_r12_failed_starts_keep_complete_auditable_receipts(monkeypatch):
    df, data, spec, truth = lr.build_lc3_problem(
        "well_separated_strong", seed=7, n=40
    )

    def raise_fit(*args, **kwargs):
        raise RuntimeError("injected multistart failure")

    monkeypatch.setattr(lc, "fit_em", raise_fit)
    monkeypatch.setattr(lc, "mixed_model_loglik", lambda p, d, s: 1.0)
    summary = lr.run_lc3_multistart(
        data,
        spec,
        df=df,
        truth=truth,
        scenario="well_separated_strong",
        dataset_seed=7,
        n_starts=2,
        max_iter=4,
    )
    rows = summary["attempt_rows"]
    assert len(rows) == 2
    for row in rows:
        assert row["termination_reason"] == "EXCEPTION"
        assert row["numerical_failure"] is True
        assert row["admissible"] is False
        assert row["rejection_reason"]
        assert row["initial_parameter_hash"]
        assert row["runtime_seconds"] >= 0.0
    comp = summary["comparison_rows"][-1]
    assert comp["best_valid_start_id"] is None
    assert comp["best_converged_start_id"] is None
    assert comp["failure_rate"] == 1.0
    assert comp["claim_three_class_recovery"] is False
    assert json.dumps(rows, allow_nan=False, default=str)


def test_lc3_r14_max_iter_and_converged_winners_are_distinct(monkeypatch):
    df, data, spec, _truth = lr.build_lc3_problem(
        "well_separated_strong", seed=8, n=30
    )
    k = int(lc.build_param_index(spec)["total_params"])
    ll_map = {1.0: -10.0, 2.0: -5.0}

    def fake_fit_em(init_params, data_arg, spec_arg, *, max_iter, **kwargs):
        params = np.asarray(init_params, dtype=float).copy()
        if float(params[0]) == 1.0:
            trace = [
                (0, 1.0, 1, -10.0, 0.5, (0.33, 0.33, 0.34)),
                (1, 1.0, 1, -9.9, 1e-9, (0.33, 0.33, 0.34)),
            ]
        else:
            trace = [
                (i, 1.0, 1, -5.0, 1e-9, (0.33, 0.33, 0.34))
                for i in range(int(max_iter))
            ]
        return params, trace

    def fake_ll(params, data_arg, spec_arg):
        return -ll_map[float(np.asarray(params)[0])]

    def fake_post(params, data_arg, spec_arg):
        tau = np.tile([0.33, 0.33, 0.34], (len(df), 1))
        return tau, np.log(tau), np.full_like(tau, -1.0)

    monkeypatch.setattr(lc, "fit_em", fake_fit_em)
    monkeypatch.setattr(lc, "mixed_model_loglik", fake_ll)
    monkeypatch.setattr(lc, "compute_lc_posteriors", fake_post)
    starts = []
    p1 = np.zeros(k)
    p1[0] = 1.0
    p2 = np.zeros(k)
    p2[0] = 2.0
    starts = [(101, p1, "converged"), (102, p2, "capped")]

    result = lc.fit_em_multistart(
        data, spec, starts, max_iter=4, tol=1e-4
    )
    diag = result["diagnostics"]
    assert diag["best_converged_start_id"] == "start_00"
    assert diag["best_converged_training_loglik"] == pytest.approx(-10.0)
    assert diag["best_valid_start_id"] == "start_01"
    assert diag["best_valid_termination_reason"] == "MAX_ITER"
    assert diag["max_iter_outranks_converged"] is True
    assert diag["selection_policy"] == "best_valid"
    assert result["selected_start_id"] == "start_01"
    assert result["attempts"][1]["termination_reason"] == "MAX_ITER"
    assert result["attempts"][1]["converged"] is False

    converged_only = lc.fit_em_multistart(
        data,
        spec,
        starts,
        max_iter=4,
        tol=1e-4,
        selection_policy="converged_only",
    )
    assert converged_only["selected_start_id"] == "start_00"
    assert converged_only["diagnostics"]["best_valid_start_id"] == "start_01"
    assert converged_only["diagnostics"]["best_converged_start_id"] == "start_00"
    assert converged_only["diagnostics"]["selection_policy"] == "converged_only"
    assert json.dumps(result["diagnostics"], allow_nan=False)
