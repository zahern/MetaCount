"""LC3 synthetic recovery acceptance tests (LC3-R01, R04, R05, R06)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from metacountregressor import lc3_recovery as lr
from metacountregressor import main_hpc_lc_patch as lc


def test_lc3_r01_seeded_data_is_reproducible_and_deterministic():
    df_a, truth_a = lr.make_lc3_dataset("well_separated", seed=17, n=120)
    df_b, truth_b = lr.make_lc3_dataset("well_separated", seed=17, n=120)
    df_c, _ = lr.make_lc3_dataset("well_separated", seed=18, n=120)
    assert df_a.equals(df_b)
    assert truth_a == truth_b
    assert not df_a["y"].equals(df_c["y"])
    assert set(df_a.columns) >= {
        "id",
        "x",
        "z",
        "log_exposure",
        "exposure",
        "y",
        "true_class",
    }
    assert truth_a["scenario_id"] == "LC3-E01"
    assert truth_a["n"] == 120 and truth_a["seed"] == 17
    assert truth_a["synthetic"] is True
    assert len(truth_a["intercepts"]) == 3
    assert sum(truth_a["observed_class_counts"]) == 120
    assert np.isfinite(df_a["y"]).all() and (df_a["y"] >= 0).all()

    # Scenario aliases resolve to explicit metadata.
    assert lr.resolve_lc3_scenario("LC3-E04")[0] == "membership"
    assert lr.resolve_lc3_scenario("E03")[0] == "two_class_fit_three"
    with pytest.raises(ValueError, match="unknown LC3 scenario"):
        lr.resolve_lc3_scenario("not-a-scenario")


def test_lc3_r04_nb2_loglik_is_finite_and_matches_oracle():
    df, data, spec, truth = lr.build_lc3_problem(
        "well_separated_strong", seed=21, n=90
    )
    true_params = lr.truth_full_parameter_vector(spec, truth)
    prod_ll = -float(
        lc.mixed_model_loglik(lc.jnp.array(true_params), data, spec)
    )
    assert math.isfinite(prod_ll)

    probs = np.asarray(truth["class_probs"], dtype=float)
    b0 = np.asarray(truth["intercepts"], dtype=float)
    b1 = np.asarray(truth["slopes"], dtype=float)
    alpha = np.asarray(truth["alphas"], dtype=float)
    y = df["y"].to_numpy(dtype=float)
    x = df["x"].to_numpy(dtype=float)
    log_exp = df["log_exposure"].to_numpy(dtype=float)
    log_terms = np.column_stack(
        [
            lr._nb2_logpmf_numpy(y, log_exp + b0[c] + b1[c] * x, alpha[c])
            + np.log(probs[c])
            for c in range(3)
        ]
    )
    m = log_terms.max(axis=1, keepdims=True)
    oracle_ll = float(np.sum(m[:, 0] + np.log(np.exp(log_terms - m).sum(axis=1))))
    assert math.isfinite(oracle_ll)
    assert prod_ll == pytest.approx(oracle_ll, rel=1e-10, abs=1e-8)


def test_lc3_r05_class_label_alignment_recovers_permutation():
    df, data, spec, truth = lr.build_lc3_problem(
        "well_separated", seed=22, n=60
    )
    original = lr.truth_full_parameter_vector(spec, truth)
    pindex = lc.build_param_index(spec)
    offsets = list(pindex["class_offsets"])
    true_matrix = lr.truth_parameter_matrix(truth)
    # Estimated class order swaps old classes as [2, 0, 1].
    order = [2, 0, 1]
    permuted = np.zeros_like(original)
    for est_class, old_class in enumerate(order):
        off = int(offsets[est_class])
        permuted[off : off + 3] = true_matrix[old_class]
    probs = np.asarray(truth["class_probs"], dtype=float)[order]
    gamma_start = int(pindex["class_gamma"][0])
    permuted[gamma_start] = math.log(probs[1] / probs[0])
    permuted[gamma_start + 1] = math.log(probs[2] / probs[0])

    aligned = lr.align_class_parameters(permuted, spec, truth)
    assert aligned["alignment_available"] is True
    # Old class 0 lives at estimated index 1, old 1 at 2, old 2 at 0.
    assert aligned["permutation_true_to_estimated"] == [1, 2, 0]
    assert aligned["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert aligned["max_abs_error"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        aligned["estimated_parameters_aligned"], true_matrix, atol=1e-12
    )


def test_lc3_r06_well_separated_multistart_recovery():
    df, data, spec, truth = lr.build_lc3_problem(
        "well_separated_strong",
        seed=606,
        n=400,
        parte_shrinkage_in_loop=False,
    )
    summary = lr.run_lc3_multistart(
        data,
        spec,
        df=df,
        truth=truth,
        scenario="well_separated_strong",
        dataset_seed=606,
        n_starts=2,
        max_iter=30,
        tol=1e-4,
    )
    attempts = summary["result"]["attempts"]
    assert len(attempts) == 2
    assert all(a["initial_parameters_sha256"] for a in attempts)
    assert all(a["final_parameters_sha256"] for a in attempts)
    assert all(a["elapsed_seconds"] > 0 for a in attempts)
    assert all(row["runtime_seconds"] > 0 for row in summary["attempt_rows"])
    assert all(
        a["termination_reason"]
        in {"CONVERGED", "MAX_ITER", "NUMERICAL_FAILURE", "EXCEPTION", "NOT_MEASURED"}
        for a in attempts
    )
    valid = [a for a in attempts if a["admissible"]]
    assert valid

    comparison = summary["comparison_rows"]
    assert [row["n_starts"] for row in comparison] == [1, 2]
    assert comparison[-1]["best_valid_training_loglik"] >= (
        comparison[0]["best_valid_training_loglik"] - 1e-9
    )
    final = comparison[-1]
    assert final["truth_n_classes_generating"] == 3
    assert final["best_valid_effective_class_count"] == 3
    assert final["best_valid_collapse_warning"] is False
    assert final["separation_weak"] is False
    assert final["statistically_identified"] is True
    assert final["best_valid_recovered_within_tolerance"] is True
    assert final["claim_three_class_recovery"] is True
    assert final["best_valid_parameter_rmse"] <= lr.LC3_TOLERANCES["parameter_rmse"]
    assert final["best_valid_parameter_max_abs_error"] <= lr.LC3_TOLERANCES[
        "parameter_max_abs_error"
    ]
    best_recovery = summary["attempt_recovery"][final["best_valid_start_id"]]
    assert best_recovery["alignment_available"] is True
    assert len(best_recovery["estimated_parameters_aligned"]) == 3
    assert np.isfinite(best_recovery["estimated_parameters_aligned"]).all()
    assert (
        final["best_valid_minimum_class_share"]
        >= lr.LC3_TOLERANCES["min_class_share"]
    )
