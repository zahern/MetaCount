"""PR A EMA01-03, EMA07-08: multi-start EM contract tests.

Fixtures use the real latent-class NB2 builder and EM engine.  Controlled
failure/objective fixtures monkeypatch the production runner and likelihood so
that exact failure paths and training-objective ordering can be exercised
without falsifying the compatibility tests (EMA01-03).
"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor.em_class_diagnostics import (
    initial_parameters_sha256,
)


def _make_lc2_fixture(n=32, seed=42):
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
        -0.2 + 0.4 * df["x1"].to_numpy(),
        0.4 - 0.3 * df["x1"].to_numpy(),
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


@pytest.fixture(scope="module")
def lc2_data_spec():
    df, data, spec = _make_lc2_fixture()
    total_params = int(lc.build_param_index(spec)["total_params"])
    return {
        "df": df,
        "data": data,
        "spec": spec,
        "total_params": total_params,
        "init": np.zeros(total_params, dtype=float),
    }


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


def _valid_posterior(data, spec):
    n = int(np.asarray(data["y"]).shape[0])
    c = int(spec.latent_classes)
    tau = np.full((n, c), 1.0 / c, dtype=float)
    log_pi = np.full((n, c), -np.log(c), dtype=float)
    log_l = np.full((n, c), -1.0, dtype=float)
    return tau, log_pi, log_l


def test_ema01_legacy_fit_em_signature_and_outputs(lc2_data_spec):
    assert list(inspect.signature(lc.fit_em).parameters)[:3] == [
        "init_params",
        "data",
        "spec",
    ]
    data = lc2_data_spec["data"]
    spec = lc2_data_spec["spec"]
    init = lc2_data_spec["init"]

    plain = lc.fit_em(
        init.copy(),
        data,
        spec,
        max_iter=1,
        tol=1e-4,
        verbose=False,
    )
    traced_params, trace = lc.fit_em(
        init.copy(),
        data,
        spec,
        max_iter=1,
        tol=1e-4,
        verbose=False,
        return_trace=True,
    )
    assert isinstance(plain, np.ndarray)
    assert plain.shape == (lc2_data_spec["total_params"],)
    assert isinstance(traced_params, np.ndarray)
    assert isinstance(trace, list) and len(trace) == 1
    np.testing.assert_allclose(plain, traced_params, rtol=1e-12, atol=1e-12)

    ll_plain = -float(lc.mixed_model_loglik(lc.jnp.array(plain), data, spec))
    ll_trace = -float(
        lc.mixed_model_loglik(lc.jnp.array(traced_params), data, spec)
    )
    assert np.isfinite(ll_plain)
    assert ll_plain == pytest.approx(ll_trace, rel=1e-12, abs=1e-12)
    post_plain, log_pi_plain, log_l_plain = lc.compute_lc_posteriors(
        plain, data, spec
    )
    post_trace, log_pi_trace, log_l_trace = lc.compute_lc_posteriors(
        traced_params, data, spec
    )
    for left, right in (
        (post_plain, post_trace),
        (log_pi_plain, log_pi_trace),
        (log_l_plain, log_l_trace),
    ):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)


def test_ema02_independent_reproducible_starts(lc2_data_spec):
    data = lc2_data_spec["data"]
    spec = lc2_data_spec["spec"]
    init = lc2_data_spec["init"]
    starts = lc.generate_em_starts(
        init, seeds=(11, 12, 13), strategy="cluster_initialisation", scale=0.05
    )
    assert len(starts) == 3
    hashes = [initial_parameters_sha256(params) for _, params, _ in starts]
    assert len(set(hashes)) == 3
    assert all(np.isfinite(params).all() for _, params, _ in starts)
    frozen_hashes = [initial_parameters_sha256(p) for _, p, _ in starts]

    first = lc.fit_em_multistart(
        data, spec, starts, max_iter=1, tol=1e-4, min_effective_share=0.05
    )
    second = lc.fit_em_multistart(
        data, spec, starts, max_iter=1, tol=1e-4, min_effective_share=0.05
    )
    assert len(first["attempts"]) == 3
    assert len(second["attempts"]) == 3
    assert [a["seed"] for a in first["attempts"]] == [11, 12, 13]
    assert all(
        a["strategy"] == "cluster_initialisation"
        for a in first["attempts"]
    )
    assert [a["initial_parameters_sha256"] for a in first["attempts"]] == hashes
    assert [a["initial_parameters_sha256"] for a in second["attempts"]] == hashes
    assert hashes == frozen_hashes
    # Each start executes an independent EM call and reaches the cap; none is
    # silently duplicated or merged.
    for receipt in first["attempts"]:
        assert receipt["iterations"] == 1
        assert receipt["termination_reason"] == "MAX_ITER"
        assert receipt["max_iter_hit"] is True
        assert receipt["gradient_status"] == "NOT_MEASURED"
        assert receipt["converged"] is False
    assert first["selected_start_id"] == second["selected_start_id"]
    np.testing.assert_allclose(first["params"], second["params"], rtol=1e-12, atol=1e-12)
    assert json.dumps(first["diagnostics"], allow_nan=False)
    assert _strip_timing(first["diagnostics"]) == _strip_timing(
        second["diagnostics"]
    )


def test_ema03_same_objective_and_budget_for_each_start(
    lc2_data_spec, monkeypatch
):
    data = lc2_data_spec["data"]
    spec = lc2_data_spec["spec"]
    init = lc2_data_spec["init"]
    starts = lc.generate_em_starts(
        init, seeds=(21, 22, 23), strategy="explicit", scale=0.05
    )

    calls = []
    objective_calls = []

    def fake_fit_em(
        init_params, data_arg, spec_arg, *, max_iter, tol, verbose, return_trace
    ):
        calls.append(
            {
                "init": np.asarray(init_params, dtype=float).copy(),
                "data": data_arg,
                "spec": spec_arg,
                "max_iter": max_iter,
                "tol": tol,
                "verbose": verbose,
                "return_trace": return_trace,
            }
        )
        out = np.asarray(init_params, dtype=float).copy()
        out[0] += 100.0  # Ensure fit_em_multistart passes a defensive copy.
        trace = [
            (0, 1.0, 1, -10.0, 0.5, (0.5, 0.5)),
            (1, 1.0, 1, -9.8, 1e-8, (0.5, 0.5)),
        ]
        return out, trace

    def fake_loglik(params, data_arg, spec_arg):
        objective_calls.append((data_arg, spec_arg))
        return 10.0

    monkeypatch.setattr(lc, "fit_em", fake_fit_em)
    monkeypatch.setattr(lc, "mixed_model_loglik", fake_loglik)
    result = lc.fit_em_multistart(
        data, spec, starts, max_iter=7, tol=3e-5, min_effective_share=0.05
    )
    assert len(calls) == 3
    assert len(result["attempts"]) == 3
    assert all(c["data"] is data for c in calls)
    assert all(c["spec"] is spec for c in calls)
    assert {c["max_iter"] for c in calls} == {7}
    assert {c["tol"] for c in calls} == {3e-5}
    assert {c["verbose"] for c in calls} == {False}
    assert {c["return_trace"] for c in calls} == {True}
    assert len({initial_parameters_sha256(c["init"]) for c in calls}) == 3
    # Objective evaluation uses the same training data/spec for every start.
    assert len(objective_calls) == 6  # initial + final for each of 3 starts
    assert all(obj_data is data for obj_data, _ in objective_calls)
    assert all(obj_spec is spec for _, obj_spec in objective_calls)
    # Original caller-owned start vectors were not mutated; the runner's
    # in-place modification happened on an internal defensive copy.
    for (_, params, _), call in zip(starts, calls):
        np.testing.assert_allclose(params, call["init"], rtol=0.0, atol=0.0)


def test_ema07_failed_starts_retained_and_excluded(
    lc2_data_spec, monkeypatch
):
    data = lc2_data_spec["data"]
    spec = lc2_data_spec["spec"]
    init = lc2_data_spec["init"]
    k = lc2_data_spec["total_params"]
    markers = (1.0, 2.0, 3.0, 4.0)
    starts = []
    for i, marker in enumerate(markers):
        params = init.copy()
        params[0] = marker
        starts.append((101 + i, params, f"strategy_{i}"))

    def fake_fit_em(
        init_params, data_arg, spec_arg, *, max_iter, tol, verbose, return_trace
    ):
        marker = float(np.asarray(init_params)[0])
        if marker == 2.0:
            out = np.asarray(init_params, dtype=float).copy()
            out[0] = np.nan
            return out, [(0, 1.0, 1, -10.0, 1e-8, (0.5, 0.5))]
        if marker == 3.0:
            raise RuntimeError("injected optimizer failure")
        if marker == 4.0:
            trace = [
                (i, 1.0, 1, -20.0, 1e-8, (0.5, 0.5))
                for i in range(int(max_iter))
            ]
            return np.asarray(init_params, dtype=float).copy(), trace
        return np.asarray(init_params, dtype=float).copy(), [
            (0, 1.0, 1, -10.0, 0.5, (0.5, 0.5)),
            (1, 1.0, 1, -9.8, 1e-8, (0.5, 0.5)),
        ]

    marker_to_ll = {1.0: -10.0, 4.0: -20.0}

    def fake_loglik(params, data_arg, spec_arg):
        marker = float(np.asarray(params)[0])
        return -marker_to_ll.get(marker, -999.0)

    monkeypatch.setattr(lc, "fit_em", fake_fit_em)
    monkeypatch.setattr(lc, "mixed_model_loglik", fake_loglik)
    monkeypatch.setattr(
        lc,
        "compute_lc_posteriors",
        lambda params, data_arg, spec_arg: _valid_posterior(data_arg, spec_arg),
    )
    result = lc.fit_em_multistart(
        data, spec, starts, max_iter=5, tol=1e-6, min_effective_share=0.05
    )
    attempts = result["attempts"]
    assert len(attempts) == 4
    assert [a["termination_reason"] for a in attempts] == [
        "CONVERGED",
        "NUMERICAL_FAILURE",
        "EXCEPTION",
        "MAX_ITER",
    ]
    assert [a["admissible"] for a in attempts] == [True, False, False, True]
    assert all(a["rejection_reason"] for a in attempts[1:])
    assert attempts[1]["rejection_reason"]
    assert attempts[2]["rejection_reason"]
    assert attempts[3]["converged"] is False
    assert attempts[3]["max_iter_hit"] is True
    assert attempts[0]["selected"] is True
    assert result["selected_start_id"] == attempts[0]["start_id"]
    assert result["selected_receipt"]["seed"] == 101
    assert json.dumps(result["diagnostics"], allow_nan=False)

    # All-failed experiment raises a typed failure with complete diagnostics.
    failing_starts = [
        (301, starts[2][1].copy(), "raises"),
        (302, starts[2][1].copy(), "raises_again"),
    ]
    with pytest.raises(lc.EMAllStartsFailedError) as excinfo:
        lc.fit_em_multistart(
            data, spec, failing_starts, max_iter=5, tol=1e-6
        )
    diagnostics = excinfo.value.diagnostics
    assert len(diagnostics["attempts"]) == 2
    assert all(
        a["termination_reason"] == "EXCEPTION"
        for a in diagnostics["attempts"]
    )
    assert all(a["rejection_reason"] for a in diagnostics["attempts"])
    assert diagnostics["selected_start_id"] is None
    assert json.dumps(diagnostics, allow_nan=False)


def test_ema08_best_admissible_training_objective_selected(
    lc2_data_spec, monkeypatch
):
    data = lc2_data_spec["data"]
    spec = lc2_data_spec["spec"]
    init = lc2_data_spec["init"]
    objective_by_marker = {1.0: -510.0, 2.0: -495.0, 3.0: -505.0, 5.0: -495.0}

    def build_start(marker, seed):
        params = init.copy()
        params[0] = marker
        return seed, params, f"start_{seed}"

    starts = [
        build_start(1.0, 201),
        build_start(2.0, 202),
        build_start(3.0, 203),
    ]

    def fake_fit_em(
        init_params, data_arg, spec_arg, *, max_iter, tol, verbose, return_trace
    ):
        params = np.asarray(init_params, dtype=float).copy()
        ll = objective_by_marker[float(params[0])]
        return params, [(0, 1.0, 1, ll, 1.0, (0.5, 0.5)), (1, 1.0, 1, ll, 1e-9, (0.5, 0.5))]

    def fake_loglik(params, data_arg, spec_arg):
        ll = objective_by_marker[float(np.asarray(params)[0])]
        return -ll  # mixed_model_loglik returns the negative log-likelihood.

    monkeypatch.setattr(lc, "fit_em", fake_fit_em)
    monkeypatch.setattr(lc, "mixed_model_loglik", fake_loglik)
    monkeypatch.setattr(
        lc,
        "compute_lc_posteriors",
        lambda params, data_arg, spec_arg: _valid_posterior(data_arg, spec_arg),
    )
    result = lc.fit_em_multistart(data, spec, starts, max_iter=10, tol=1e-6)
    assert result["selected_receipt"]["seed"] == 202
    assert result["diagnostics"]["selected_training_loglik"] == pytest.approx(
        -495.0
    )
    assert result["diagnostics"]["selection_data"] == "training_only"
    assert result["diagnostics"]["selection_objective"] == (
        "unpenalized_training_loglik"
    )
    assert sum(1 for a in result["attempts"] if a["selected"]) == 1

    # Candidate ordering does not change selection.
    permuted = [starts[2], starts[0], starts[1]]
    result_permuted = lc.fit_em_multistart(
        data, spec, permuted, max_iter=10, tol=1e-6
    )
    assert result_permuted["selected_receipt"]["seed"] == 202
    np.testing.assert_allclose(
        result_permuted["params"], result["params"], rtol=1e-12, atol=1e-12
    )

    # Ties are resolved deterministically and independently of input order.
    tied = [
        build_start(2.0, 301),
        build_start(5.0, 302),
        build_start(1.0, 303),
    ]
    tied_a = lc.fit_em_multistart(data, spec, tied, max_iter=10, tol=1e-6)
    tied_b = lc.fit_em_multistart(
        data, spec, [tied[2], tied[0], tied[1]], max_iter=10, tol=1e-6
    )
    assert tied_a["selected_receipt"]["seed"] == tied_b["selected_receipt"]["seed"]
    assert tied_a["diagnostics"]["selected_training_loglik"] == pytest.approx(
        -495.0
    )

    with pytest.raises(ValueError, match="training_loglik"):
        lc.fit_em_multistart(
            data, spec, starts, max_iter=10, tol=1e-6, selection="predictive"
        )
