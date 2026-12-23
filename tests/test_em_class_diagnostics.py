"""Executable EMA04, EMA05, EMA09 against package diagnostics.

EMA06 remains a RED skeleton until termination metadata is exposed.
"""
import numpy as np
import pytest
from metacountregressor.em_class_diagnostics import class_responsibility_diagnostics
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
    np.testing.assert_allclose(result["effective_shares"], [.5, .5], atol=1e-12)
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
    pytest.fail("EMA06: requires explicit fit_em termination metadata; not yet implemented")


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
