"""EMA04-EMA06 and EMA09: class responsibility and EM termination diagnostics."""
from __future__ import annotations

import numpy as np
import pytest

from metacountregressor.em_class_diagnostics import (
    class_responsibility_diagnostics,
    classify_em_termination,
)
from metacountregressor import main_hpc_lc_patch as lc


@pytest.fixture
def balanced_lc2_responsibilities():
    return np.array([[.8, .2], [.7, .3], [.4, .6], [.1, .9]], dtype=float)


@pytest.fixture
def near_empty_lc2_responsibilities():
    return np.tile(np.array([.995, .005]), (200, 1))


@pytest.fixture
def lc3_responsibilities():
    return np.array([[.7, .2, .1], [.1, .8, .1], [.3, .2, .5],
                     [.2, .1, .7], [.4, .5, .1]], dtype=float)


def test_ema04_responsibilities_and_effective_counts(balanced_lc2_responsibilities):
    tau = balanced_lc2_responsibilities
    result = class_responsibility_diagnostics(tau)
    assert result["n"] == 4 and result["n_classes"] == 2
    np.testing.assert_allclose(result["effective_counts"], [2., 2.], atol=1e-12)
    np.testing.assert_allclose(result["effective_class_sizes"], [2., 2.], atol=1e-12)
    np.testing.assert_allclose(result["effective_shares"], [.5, .5], atol=1e-12)
    np.testing.assert_allclose(result["effective_class_shares"], [.5, .5], atol=1e-12)
    assert sum(result["effective_counts"]) == pytest.approx(len(tau))
    assert sum(result["hard_counts"]) == len(tau)
    for bad in (np.array([[.2, .2]]), np.array([[np.nan, 1.]]),
                np.array([[-.1, 1.1]]), np.array([.5, .5])):
        with pytest.raises(ValueError):
            class_responsibility_diagnostics(bad)


def test_ema05_collapse_threshold_does_not_modify_tau(near_empty_lc2_responsibilities):
    tau = near_empty_lc2_responsibilities
    original = tau.copy()
    high = class_responsibility_diagnostics(tau, min_effective_share=.05)
    low = class_responsibility_diagnostics(tau, min_effective_share=.001)
    assert high["has_collapse"] and high["collapsed_classes"] == [1]
    assert not low["has_collapse"] and low["collapsed_classes"] == []
    np.testing.assert_array_equal(tau, original)
    for threshold in (-.01, 1.01, np.nan):
        with pytest.raises(ValueError):
            class_responsibility_diagnostics(tau, min_effective_share=threshold)


def test_ema06_max_iter_and_missing_gradient_are_not_convergence():
    assert callable(lc.fit_em)
    params = np.array([0.2, -0.1], dtype=float)
    converged_trace = [
        (0, 1.0, 1, -10.0, 0.8, (0.5, 0.5)),
        (1, 1.0, 1, -9.95, 0.05, (0.5, 0.5)),
        (2, 1.0, 1, -9.94, 1e-7, (0.5, 0.5)),
    ]
    converged = classify_em_termination(
        converged_trace,
        max_iter=10,
        tol=1e-6,
        params=params,
        training_loglik=-9.94,
    )
    assert converged["termination_reason"] == "CONVERGED"
    assert converged["converged"] is True
    assert converged["iterations"] == 3
    assert converged["max_iter_hit"] is False
    assert converged["convergence_criterion_met"] is True
    assert converged["gradient_status"] == "NOT_MEASURED"
    assert converged["stationary"] is None
    assert converged["objective_monotonic"] is True

    # Reaching the iteration cap is MAX_ITER even if the last delta happens
    # to be below tolerance or a parameter vector was returned.
    capped_trace = [
        (i, 1.0, 1, -10.0 + 0.1 * i, 1e-9, (0.5, 0.5))
        for i in range(4)
    ]
    capped = classify_em_termination(
        capped_trace,
        max_iter=4,
        tol=1e-6,
        params=params,
        training_loglik=-9.7,
    )
    assert capped["termination_reason"] == "MAX_ITER"
    assert capped["converged"] is False
    assert capped["max_iter_hit"] is True
    assert capped["convergence_criterion_met"] is False

    numerical = classify_em_termination(
        capped_trace,
        max_iter=4,
        tol=1e-6,
        params=np.array([np.nan, 0.0]),
        training_loglik=-9.7,
    )
    assert numerical["termination_reason"] == "NUMERICAL_FAILURE"
    assert numerical["converged"] is False
    assert numerical["params_finite"] is False

    nonfinite_trace = classify_em_termination(
        [(0, 1.0, 1, np.nan, 0.1, (0.5, 0.5))],
        max_iter=4,
        tol=1e-6,
        params=params,
        training_loglik=-9.7,
    )
    assert nonfinite_trace["termination_reason"] == "NUMERICAL_FAILURE"

    # A parameter vector alone, without usable trace evidence, does not
    # establish convergence.
    alone = classify_em_termination(
        None,
        max_iter=10,
        tol=1e-6,
        params=params,
        training_loglik=-10.0,
    )
    assert alone["termination_reason"] == "NOT_MEASURED"
    assert alone["converged"] is False
    assert alone["gradient_status"] == "NOT_MEASURED"

    measured = classify_em_termination(
        converged_trace,
        max_iter=10,
        tol=1e-6,
        params=params,
        training_loglik=-9.94,
        gradient=np.array([0.0, 1e-5]),
    )
    assert measured["gradient_status"] == "MEASURED"
    assert measured["gradient_max_abs"] == pytest.approx(1e-5)
    assert measured["stationary"] is True


def test_ema09_class_permutation_invariance(lc3_responsibilities):
    tau = lc3_responsibilities
    perm = np.array([2, 0, 1])
    base = class_responsibility_diagnostics(tau, min_effective_share=.15)
    swapped = class_responsibility_diagnostics(tau[:, perm], min_effective_share=.15)
    np.testing.assert_allclose(np.asarray(swapped["effective_counts"]),
                               np.asarray(base["effective_counts"])[perm])
    np.testing.assert_allclose(np.asarray(swapped["effective_shares"]),
                               np.asarray(base["effective_shares"])[perm])
    np.testing.assert_array_equal(np.asarray(swapped["hard_counts"]),
                                  np.asarray(base["hard_counts"])[perm])
    assert swapped["has_collapse"] == base["has_collapse"]
    assert sorted(perm[i] for i in swapped["collapsed_classes"]) == sorted(base["collapsed_classes"])
