"""LC3 membership / gamma-indexing acceptance tests (LC3-R02, R03, R09)."""
from __future__ import annotations

import numpy as np
import pytest

from metacountregressor import lc3_recovery as lr
from metacountregressor import main_hpc_lc_patch as lc


def test_lc3_r02_gamma_blocks_are_contiguous_nonempty_and_nonoverlapping():
    df, data, spec, truth = lr.build_lc3_problem(
        "membership_strong", seed=31, n=120
    )
    pindex = lc.build_param_index(spec)
    offsets = list(pindex["class_gamma_offsets"])
    sizes = list(pindex["class_gamma_sizes"])
    assert spec.K_membership == 1
    assert sizes == [2, 2]
    assert offsets == [offsets[0], offsets[0] + sizes[0]]
    intervals = [(off, off + size) for off, size in zip(offsets, sizes)]
    assert intervals[0][1] == intervals[1][0]
    assert intervals[0][1] <= int(pindex["total_params"])
    assert all(end > start for start, end in intervals)

    true_params = lr.truth_full_parameter_vector(spec, truth)
    matrix, extras = lr.class_parameter_matrix(
        true_params, spec, return_extras=True
    )
    assert matrix.shape == (3, 3)
    gamma_list = extras["gamma_list"]
    assert [len(g) for g in gamma_list] == [2, 2]
    assert all(np.all(np.isfinite(g)) for g in gamma_list)
    np.testing.assert_allclose(gamma_list[0], [0.5, 0.8], atol=1e-12)
    np.testing.assert_allclose(gamma_list[1], [-0.5, -0.8], atol=1e-12)

    # Exercise the corrected relative gamma-slice objective directly for both
    # non-reference classes.  The old absolute-offset bug produced an empty
    # slice for the non-optimised class whenever C >= 3.
    n = 12
    Z_mats = tuple(np.ones((n, 2), dtype=float) for _ in range(2))
    gamma_slices = []
    cursor = 0
    for size in sizes:
        gamma_slices.append((cursor, cursor + size))
        cursor += size
    jax = lc.jnp
    Z_jnp = tuple(jax.array(Z) for Z in Z_mats)
    weights = jax.ones((n, 3)) / 3.0
    gamma_all = jax.array(np.concatenate([gamma_list[0], gamma_list[1]]))
    gamma_c = jax.array(gamma_list[0])
    for class_index in range(2):
        objective = lc._make_gamma_objective(
            class_index, Z_jnp, gamma_slices
        )
        value = objective(
            gamma_c if class_index == 0 else jax.array(gamma_list[1]),
            weights,
            gamma_all,
            jax.array(0.0),
        )
        assert np.isfinite(float(value))
        assert np.ndim(value) == 0


def test_lc3_r03_posterior_probabilities_are_valid_and_normalised():
    df, data, spec, truth = lr.build_lc3_problem(
        "membership_strong", seed=32, n=140
    )
    params = lr.truth_full_parameter_vector(spec, truth)
    posterior, log_pi, log_l = lc.compute_lc_posteriors(params, data, spec)
    assert posterior.shape == (len(df), 3)
    assert log_pi.shape == (len(df), 3)
    assert log_l.shape == (len(df), 3)
    assert np.isfinite(posterior).all()
    assert np.isfinite(log_pi).all()
    assert np.isfinite(log_l).all()
    assert (posterior >= 0.0).all() and (posterior <= 1.0).all()
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        np.exp(log_pi).sum(axis=1), 1.0, atol=1e-12
    )


def test_lc3_r09_membership_gamma_recovery_after_label_alignment():
    df, data, spec, truth = lr.build_lc3_problem(
        "membership_strong",
        seed=606,
        n=400,
        parte_shrinkage_in_loop=False,
    )
    summary = lr.run_lc3_multistart(
        data,
        spec,
        df=df,
        truth=truth,
        scenario="membership_strong",
        dataset_seed=606,
        n_starts=1,
        max_iter=30,
        tol=1e-4,
    )
    attempt = summary["result"]["attempts"][0]
    assert attempt["posterior_valid"] is True
    assert attempt["effective_class_count"] == 3
    recovery = summary["attempt_recovery"][attempt["start_id"]]
    assert recovery["alignment_available"] is True
    assert recovery["rmse"] <= lr.LC3_TOLERANCES["parameter_rmse"]
    assert (
        recovery["max_abs_error"]
        <= lr.LC3_TOLERANCES["parameter_max_abs_error"]
    )
    membership = recovery["membership"]
    assert membership["membership_alignment_available"] is True
    assert membership["gamma_block_sizes"] == [2, 2]
    assert membership["expected_gamma_block_size"] == 2
    assert membership["skipped_reference_class"] is True
    assert membership["membership_probabilities_sum_to_one"] is True
    assert (
        membership["membership_gamma_rmse"]
        <= lr.LC3_TOLERANCES["membership_gamma_rmse"]
    )
    gamma = np.asarray(membership["estimated_gamma_aligned"], dtype=float)
    true_gamma = np.asarray(truth["membership_gamma"], dtype=float)[1:]
    assert gamma.shape == true_gamma.shape == (2, 2)
    # Directional recovery: class 2 vs reference is positive in z, class 3 is
    # negative in z, matching the generating sign pattern.
    assert gamma[0, 1] > 0.25 and gamma[1, 1] < -0.25
    assert np.sign(gamma[:, 1]).tolist() == np.sign(true_gamma[:, 1]).tolist()
    assert membership["membership_probability_rmse"] <= 0.20
    posterior, _log_pi, _log_l = lc.compute_lc_posteriors(
        summary["result"]["params"], data, spec
    )
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-12)
    assert np.isfinite(summary["result"]["params"]).all()
