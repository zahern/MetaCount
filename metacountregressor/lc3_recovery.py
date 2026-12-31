"""Controlled synthetic three-class NB2 recovery experiments.

All datasets in this module are explicitly synthetic.  The module provides
deterministic data generators, label-permutation alignment, class-separation
and collapse diagnostics, and nested multi-start comparisons built on the
production latent-class NB2 APIs in :mod:`main_hpc_lc_patch`.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln

from . import main_hpc_lc_patch as lc
from .em_class_diagnostics import class_responsibility_diagnostics

__all__ = [
    "LC3_SCENARIOS",
    "LC3_TOLERANCES",
    "resolve_lc3_scenario",
    "make_lc3_dataset",
    "build_lc3_problem",
    "class_parameter_matrix",
    "truth_parameter_matrix",
    "diagnose_class_separation",
    "align_class_parameters",
    "align_membership_parameters",
    "make_lc3_initial_parameters",
    "make_lc3_starts",
    "summarise_lc3_attempts",
    "run_lc3_multistart",
    "run_lc3_campaign",
]

LC3_SCENARIOS = {
    "well_separated": {
        "scenario_id": "LC3-E01",
        "intercepts": [-0.8, 0.2, 1.0],
        "slopes": [-0.5, 0.3, 0.9],
        "alphas": [0.3, 0.5, 0.7],
        "class_probs": [0.30, 0.40, 0.30],
        "n_classes_generating": 3,
        "membership": False,
        "membership_gamma": None,
    },
    # Additional well-separated recovery fixture with nonzero count rates in
    # every class; used to demonstrate parameter recovery separately from
    # the proposed E01 boundary-sensitive parameterisation.
    "well_separated_strong": {
        "scenario_id": "LC3-E01-strong",
        "intercepts": [0.5, 2.0, 3.5],
        "slopes": [-0.5, 0.0, 0.5],
        "alphas": [0.2, 0.3, 0.4],
        "class_probs": [0.33, 0.33, 0.34],
        "n_classes_generating": 3,
        "membership": False,
        "membership_gamma": None,
    },
    "overlapping": {
        "scenario_id": "LC3-E02",
        "intercepts": [0.0, 0.1, 0.2],
        "slopes": [0.2, 0.25, 0.3],
        "alphas": [0.3, 0.5, 0.7],
        "class_probs": [0.30, 0.40, 0.30],
        "n_classes_generating": 3,
        "membership": False,
        "membership_gamma": None,
    },
    "two_class_fit_three": {
        "scenario_id": "LC3-E03",
        "intercepts": [-0.8, 0.2],
        "slopes": [-0.5, 0.3],
        "alphas": [0.3, 0.5],
        "class_probs": [0.45, 0.55],
        "n_classes_generating": 2,
        "membership": False,
        "membership_gamma": None,
    },
    # Stronger-separated membership fixture for recovered-gamma checks; the
    # proposed E04 fixture is also available under ``"membership"``.
    "membership_strong": {
        "scenario_id": "LC3-E04-strong",
        "intercepts": [0.5, 2.0, 3.5],
        "slopes": [-0.5, 0.0, 0.5],
        "alphas": [0.2, 0.3, 0.4],
        "class_probs": [0.33, 0.33, 0.34],
        "n_classes_generating": 3,
        "membership": True,
        "membership_gamma": [[0.0, 0.0], [0.5, 0.8], [-0.5, -0.8]],
    },
    "membership": {
        "scenario_id": "LC3-E04",
        "intercepts": [-0.8, 0.2, 1.0],
        "slopes": [-0.5, 0.3, 0.9],
        "alphas": [0.3, 0.5, 0.7],
        "class_probs": [0.30, 0.40, 0.30],
        "n_classes_generating": 3,
        "membership": True,
        # Reference class (class 0) has zero logits; rows 1..C-1 are
        # [intercept, z-slope] relative to that reference.
        "membership_gamma": [[0.0, 0.0], [0.5, 0.8], [-0.5, -0.8]],
    },
}

LC3_TOLERANCES = {
    "parameter_rmse": 0.75,
    "parameter_max_abs_error": 1.50,
    "membership_gamma_rmse": 0.75,
    "min_effective_class_count": 3,
    "min_class_share": 0.05,
    "weak_separation_mean_max_posterior": 0.75,
    "weak_separation_accuracy": 0.70,
}


def resolve_lc3_scenario(scenario: str) -> tuple[str, dict[str, Any]]:
    """Resolve a scenario name or aliases such as ``LC3-E01``."""
    key = str(scenario)
    aliases = {
        "E01": "well_separated",
        "LC3-E01": "well_separated",
        "LC3-E01_well_separated": "well_separated",
        "E02": "overlapping",
        "LC3-E02": "overlapping",
        "E01-strong": "well_separated_strong",
        "LC3-E01-strong": "well_separated_strong",
        "strong_recovery": "well_separated_strong",
        "E03": "two_class_fit_three",
        "LC3-E03": "two_class_fit_three",
        "E04": "membership",
        "LC3-E04": "membership",
        "E04-strong": "membership_strong",
        "LC3-E04-strong": "membership_strong",
    }
    key = aliases.get(key, key)
    if key not in LC3_SCENARIOS:
        raise ValueError(
            f"unknown LC3 scenario {scenario!r}; choose from "
            f"{sorted(LC3_SCENARIOS)}"
        )
    return key, dict(LC3_SCENARIOS[key])


def _nb2_logpmf_numpy(y: np.ndarray, eta: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    eta = np.asarray(eta, dtype=float)
    alpha = np.maximum(np.asarray(alpha, dtype=float), 1e-12)
    r = 1.0 / alpha
    log_r = -np.log(alpha)
    log_denom = np.logaddexp(log_r, eta)
    return (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        + r * (log_r - log_denom)
        + y * (eta - log_denom)
    )


def make_lc3_dataset(
    scenario: str = "well_separated",
    *,
    seed: int = 0,
    n: int = 3000,
    exposure_sd: float = 0.4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a seeded synthetic LC3 NB2 dataset and its truth metadata."""
    scenario_key, cfg = resolve_lc3_scenario(scenario)
    n_i = int(n)
    if n_i < 2:
        raise ValueError("n must be at least 2")
    rng = np.random.default_rng(int(seed))
    x = rng.normal(size=n_i)
    z = rng.normal(size=n_i)
    log_exposure = rng.normal(0.0, float(exposure_sd), size=n_i)
    exposure = np.exp(log_exposure)

    intercepts = np.asarray(cfg["intercepts"], dtype=float)
    slopes = np.asarray(cfg["slopes"], dtype=float)
    alphas = np.asarray(cfg["alphas"], dtype=float)
    n_true = int(cfg["n_classes_generating"])
    class_probs = np.asarray(cfg["class_probs"], dtype=float)
    class_probs = class_probs / class_probs.sum()

    if cfg["membership"]:
        gamma_full = np.asarray(cfg["membership_gamma"], dtype=float)
        logits = gamma_full[:, 0][None, :] + z[:, None] * gamma_full[:, 1][None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        probs_matrix = np.exp(logits)
        probs_matrix /= probs_matrix.sum(axis=1, keepdims=True)
        u = rng.random(n_i)
        cdf = np.cumsum(probs_matrix, axis=1)
        latent = (u[:, None] > cdf).sum(axis=1)
        latent = np.minimum(latent, n_true - 1)
        mean_class_probs = probs_matrix.mean(axis=0)
    else:
        gamma_full = None
        latent = rng.choice(n_true, size=n_i, p=class_probs)
        probs_matrix = None
        mean_class_probs = class_probs.copy()

    outcome_class = latent

    mu = exposure * np.exp(
        intercepts[outcome_class] + slopes[outcome_class] * x
    )
    r = 1.0 / alphas[outcome_class]
    probability = r / (r + mu)
    y = rng.negative_binomial(r, probability).astype(float)

    df = pd.DataFrame(
        {
            "id": np.arange(n_i, dtype=int),
            "x": x,
            "z": z,
            "log_exposure": log_exposure,
            "exposure": exposure,
            "y": y,
            "true_class": outcome_class.astype(int),
        }
    )
    truth = {
        "scenario": scenario_key,
        "scenario_id": cfg["scenario_id"],
        "seed": int(seed),
        "n": n_i,
        "exposure_sd": float(exposure_sd),
        "synthetic": True,
        "n_classes_generating": n_true,
        "n_classes_fitted_default": 3,
        "intercepts": intercepts.tolist(),
        "slopes": slopes.tolist(),
        "alphas": alphas.tolist(),
        "log_alphas": np.log(alphas).tolist(),
        "class_probs": class_probs.tolist(),
        "mean_class_probs": mean_class_probs.tolist(),
        "membership": bool(cfg["membership"]),
        "membership_gamma": (
            gamma_full.tolist() if gamma_full is not None else None
        ),
        "observed_class_counts": np.bincount(
            outcome_class, minlength=n_true
        ).astype(int).tolist(),
    }
    return df, truth


def build_lc3_problem(
    scenario: str = "well_separated",
    *,
    seed: int = 0,
    n: int = 3000,
    membership: Optional[bool] = None,
    standardize: bool = False,
    parte_shrinkage_in_loop: bool = False,
    exposure_sd: float = 0.4,
):
    """Build dataframe, production JAX data/spec, and truth metadata."""
    scenario_key, cfg = resolve_lc3_scenario(scenario)
    df, truth = make_lc3_dataset(
        scenario_key, seed=seed, n=n, exposure_sd=exposure_sd
    )
    use_membership = bool(cfg["membership"]) if membership is None else bool(membership)
    manual_spec: dict[str, Any] = {
        "fixed_terms": ["x"],
        "dispersion": 1,
        "latent_classes": 3,
    }
    if use_membership:
        manual_spec["membership_terms"] = ["z"]
    data, spec = lc.build_model_from_manual_spec(
        df,
        manual_spec,
        id_col="id",
        y_col="y",
        offset_col="log_exposure",
        R=1,
        standardize=standardize,
    )
    spec = dataclasses.replace(
        spec,
        parte_shrinkage_in_loop=bool(parte_shrinkage_in_loop),
    )
    truth["model_latent_classes"] = int(spec.latent_classes)
    truth["membership_model"] = bool(use_membership)
    truth["standardize"] = bool(standardize)
    truth["parte_shrinkage_in_loop"] = bool(parte_shrinkage_in_loop)
    truth["model_spec_hash"] = _model_spec_hash(spec)
    return df, data, spec, truth


def _model_spec_hash(spec) -> str:
    from .em_class_diagnostics import model_spec_sha256

    return model_spec_sha256(spec)


def _dispersion_index(spec) -> Optional[int]:
    base_spec = dataclasses.replace(spec, latent_classes=1)
    base_index = lc.build_base_index(base_spec, model=getattr(spec, "model", None))
    disp = base_index.get("dispersion")
    if isinstance(disp, (tuple, list)):
        return int(disp[0])
    if isinstance(disp, (int, np.integer)):
        return int(disp)
    return None


def class_parameter_matrix(
    params: np.ndarray,
    spec,
    *,
    return_extras: bool = False,
):
    """Extract per-class ``[intercept, slope, log_alpha]`` rows."""
    theta_list, gamma_list, pindex = lc.unpack_lc_params(
        np.asarray(params, dtype=float), spec
    )
    disp_idx = _dispersion_index(spec)
    rows = []
    for theta in theta_list:
        intercept = float(theta[0]) if len(theta) > 0 else float("nan")
        slope = float(theta[1]) if len(theta) > 1 else float("nan")
        log_alpha = (
            float(theta[disp_idx])
            if disp_idx is not None and disp_idx < len(theta)
            else float("nan")
        )
        rows.append([intercept, slope, log_alpha])
    matrix = np.asarray(rows, dtype=float)
    if return_extras:
        return matrix, {
            "theta_list": theta_list,
            "gamma_list": gamma_list,
            "param_index": pindex,
        }
    return matrix


def truth_parameter_matrix(truth: Mapping[str, Any]) -> np.ndarray:
    return np.column_stack(
        [
            np.asarray(truth["intercepts"], dtype=float),
            np.asarray(truth["slopes"], dtype=float),
            np.asarray(truth["log_alphas"], dtype=float),
        ]
    )


def truth_full_parameter_vector(spec, truth: Mapping[str, Any]) -> np.ndarray:
    """Fill a production parameter vector with the generating truth.

    Only valid when the fitted and generating number of classes agree.
    """
    n_true = int(truth["n_classes_generating"])
    if int(spec.latent_classes) != n_true:
        raise ValueError(
            "truth parameter vector requires matching fitted and generating "
            f"class counts (fit={spec.latent_classes}, truth={n_true})"
        )
    pindex = lc.build_param_index(spec)
    vector = np.zeros(int(pindex["total_params"]), dtype=float)
    true_matrix = truth_parameter_matrix(truth)
    class_offsets = list(pindex["class_offsets"])
    class_sizes = list(pindex["class_K_base"])
    for c in range(n_true):
        off = int(class_offsets[c])
        size = int(class_sizes[c])
        if size < 3:
            raise ValueError(
                f"class {c} has {size} parameters; expected NB2 layout >= 3"
            )
        vector[off : off + 3] = true_matrix[c]
    gamma_rows = list(truth.get("membership_gamma") or [])
    gamma_list = []
    if n_true > 1:
        if gamma_rows:
            for c in range(1, n_true):
                gamma_list.append(np.asarray(gamma_rows[c], dtype=float))
        else:
            probs = np.asarray(truth["class_probs"], dtype=float)
            for c in range(1, n_true):
                gamma_list.append(
                    np.asarray([math.log(probs[c] / probs[0])], dtype=float)
                )
    flat_gamma = (
        np.concatenate(gamma_list) if gamma_list else np.zeros(0, dtype=float)
    )
    gamma_start = int(pindex["class_gamma"][0]) if "class_gamma" in pindex else 0
    if flat_gamma.size:
        if flat_gamma.size != int(pindex["gamma_size"]):
            raise ValueError(
                "truth gamma size does not match model parameter layout: "
                f"{flat_gamma.size} != {pindex['gamma_size']}"
            )
        vector[gamma_start : gamma_start + flat_gamma.size] = flat_gamma
    return vector


def diagnose_class_separation(
    df: pd.DataFrame,
    truth: Mapping[str, Any],
    *,
    mean_max_threshold: float = LC3_TOLERANCES[
        "weak_separation_mean_max_posterior"
    ],
    accuracy_threshold: float = LC3_TOLERANCES["weak_separation_accuracy"],
) -> dict[str, Any]:
    """Compute oracle posterior separation diagnostics from true parameters."""
    n_true = int(truth["n_classes_generating"])
    y = df["y"].to_numpy(dtype=float)
    x = df["x"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    log_exp = df["log_exposure"].to_numpy(dtype=float)
    b0 = np.asarray(truth["intercepts"], dtype=float)
    b1 = np.asarray(truth["slopes"], dtype=float)
    alpha = np.asarray(truth["alphas"], dtype=float)

    log_terms = np.empty((len(df), n_true), dtype=float)
    if truth.get("membership") and truth.get("membership_gamma") is not None:
        gamma = np.asarray(truth["membership_gamma"], dtype=float)
        logits = gamma[:, 0][None, :] + z[:, None] * gamma[:, 1][None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        log_prior_matrix = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    else:
        probs = np.asarray(truth["class_probs"], dtype=float)
        log_prior_matrix = np.broadcast_to(
            np.log(probs)[None, :], (len(df), n_true)
        )
    for c in range(n_true):
        eta = log_exp + b0[c] + b1[c] * x
        log_terms[:, c] = (
            _nb2_logpmf_numpy(y, eta, alpha[c]) + log_prior_matrix[:, c]
        )
    log_terms -= log_terms.max(axis=1, keepdims=True)
    posterior = np.exp(log_terms)
    posterior /= posterior.sum(axis=1, keepdims=True)
    max_prob = posterior.max(axis=1)
    entropy = -np.sum(
        posterior * np.log(np.maximum(posterior, 1e-300)), axis=1
    )
    normalized_entropy = entropy / math.log(n_true)
    hard = posterior.argmax(axis=1)
    true_class = df["true_class"].to_numpy(dtype=int)
    accuracy = float(np.mean(hard == true_class))
    mean_max = float(np.mean(max_prob))
    weak = bool(
        mean_max < float(mean_max_threshold)
        or accuracy < float(accuracy_threshold)
    )
    return {
        "n_classes_generating": n_true,
        "mean_max_posterior": mean_max,
        "mean_normalized_entropy": float(np.mean(normalized_entropy)),
        "bayes_hard_classification_accuracy": accuracy,
        "true_posterior_mean_shares": posterior.mean(axis=0).tolist(),
        "weak_separation": weak,
        "mean_max_posterior_threshold": float(mean_max_threshold),
        "accuracy_threshold": float(accuracy_threshold),
    }


def _parameter_recovery_metrics(
    estimated: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    diff = estimated - target
    per_column_rmse = np.sqrt(np.mean(diff**2, axis=0))
    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs_error": float(np.max(np.abs(diff))),
        "per_column_rmse": {
            "intercept": float(per_column_rmse[0]),
            "slope": float(per_column_rmse[1]),
            "log_alpha": float(per_column_rmse[2]),
        },
        "per_column_max_abs_error": {
            "intercept": float(np.max(np.abs(diff[:, 0]))),
            "slope": float(np.max(np.abs(diff[:, 1]))),
            "log_alpha": float(np.max(np.abs(diff[:, 2]))),
        },
    }


def align_class_parameters(
    params: np.ndarray,
    spec,
    truth: Mapping[str, Any],
    *,
    posterior: Optional[np.ndarray] = None,
    min_effective_share: float = LC3_TOLERANCES["min_class_share"],
) -> dict[str, Any]:
    """Permutation-align estimated classes to generating classes.

    The prespecified loss is equal-weight MSE across all classes and the
    ``[intercept, slope, log_alpha]`` columns.  Ties are resolved by the first
    lexicographic permutation.
    """
    n_true = int(truth["n_classes_generating"])
    if int(spec.latent_classes) != n_true:
        return {
            "alignment_available": False,
            "reason": (
                "generating and fitted class counts differ "
                f"({n_true} vs {spec.latent_classes})"
            ),
            "loss_definition": (
                "equal-weight MSE over [intercept, slope, log_alpha]"
            ),
        }
    estimated = class_parameter_matrix(params, spec)
    target = truth_parameter_matrix(truth)
    best = None
    for perm in itertools.permutations(range(n_true)):
        aligned = estimated[list(perm)]
        loss = float(np.mean((aligned - target) ** 2))
        candidate = (loss, tuple(perm), aligned)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    loss, perm, aligned = best
    metrics = _parameter_recovery_metrics(aligned, target)
    result: dict[str, Any] = {
        "alignment_available": True,
        "loss_definition": (
            "equal-weight MSE over [intercept, slope, log_alpha] "
            "minimised over all class permutations"
        ),
        "permutation_true_to_estimated": [int(i) for i in perm],
        "alignment_loss": loss,
        "estimated_parameters_aligned": aligned.tolist(),
        "estimated_alphas_aligned": np.exp(aligned[:, 2]).tolist(),
        "true_parameters": target.tolist(),
        "true_alphas": np.asarray(truth["alphas"], dtype=float).tolist(),
        **metrics,
    }
    if posterior is not None:
        tau = np.asarray(posterior, dtype=float)
        shares = tau.mean(axis=0)[list(perm)]
        target_shares = np.asarray(truth["mean_class_probs"], dtype=float)
        result["class_share_rmse"] = float(
            np.sqrt(np.mean((shares - target_shares) ** 2))
        )
        result["estimated_class_shares_aligned"] = shares.tolist()
        result["true_class_shares"] = target_shares.tolist()
    return result


def align_membership_parameters(
    params: np.ndarray,
    spec,
    truth: Mapping[str, Any],
    permutation: Sequence[int],
    *,
    z: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Align estimated membership gamma coefficients to truth labels."""
    true_gamma = truth.get("membership_gamma")
    if not truth.get("membership") or true_gamma is None:
        return {"membership_alignment_available": False}
    _matrix, extras = class_parameter_matrix(params, spec, return_extras=True)
    gamma_list = extras["gamma_list"]
    if not gamma_list:
        return {
            "membership_alignment_available": False,
            "reason": "model has no membership gamma blocks",
        }
    n_classes = int(spec.latent_classes)
    gamma_width = int(len(gamma_list[0]))
    full_est = np.zeros((n_classes, gamma_width), dtype=float)
    for c in range(1, n_classes):
        full_est[c] = np.asarray(gamma_list[c - 1], dtype=float).reshape(-1)
    perm = [int(i) for i in permutation]
    aligned_full = full_est[perm] - full_est[perm[0]][None, :]
    true_gamma_arr = np.asarray(true_gamma, dtype=float)
    aligned_rows = aligned_full[1:]
    true_rows = true_gamma_arr[1:]
    if aligned_rows.shape != true_rows.shape:
        return {
            "membership_alignment_available": False,
            "reason": (
                f"membership gamma shape mismatch: {aligned_rows.shape} vs "
                f"{true_rows.shape}"
            ),
        }
    diff = aligned_rows - true_rows
    result: dict[str, Any] = {
        "membership_alignment_available": True,
        "gamma_block_sizes": [int(len(g)) for g in gamma_list],
        "expected_gamma_block_size": int(spec.K_membership + 1),
        "estimated_gamma_aligned": aligned_rows.tolist(),
        "estimated_full_gamma_aligned": aligned_full.tolist(),
        "true_gamma": true_gamma_arr.tolist(),
        "membership_gamma_rmse": float(np.sqrt(np.mean(diff**2))),
        "membership_gamma_max_abs_error": float(np.max(np.abs(diff))),
        "q_intercept_rmse": float(np.sqrt(np.mean(diff[:, 0] ** 2))),
        "q_slope_rmse": float(np.sqrt(np.mean(diff[:, 1] ** 2))),
        "q_intercept_errors": diff[:, 0].tolist(),
        "q_slope_errors": diff[:, 1].tolist(),
    }
    if z is not None:
        z_arr = np.asarray(z, dtype=float)
        logits_true = true_gamma_arr[:, 0][None, :] + z_arr[:, None] * true_gamma_arr[:, 1][None, :]
        logits_true -= logits_true.max(axis=1, keepdims=True)
        p_true = np.exp(logits_true)
        p_true /= p_true.sum(axis=1, keepdims=True)
        logits_est = aligned_full[:, 0][None, :] + z_arr[:, None] * aligned_full[:, 1][None, :]
        logits_est -= logits_est.max(axis=1, keepdims=True)
        p_est = np.exp(logits_est)
        p_est /= p_est.sum(axis=1, keepdims=True)
        result["membership_probability_rmse"] = float(
            np.sqrt(np.mean((p_est - p_true) ** 2))
        )
        result["membership_probabilities_sum_to_one"] = bool(
            np.allclose(p_est.sum(axis=1), 1.0, atol=1e-10)
        )
        result["skipped_reference_class"] = bool(
            np.allclose(aligned_full[0], 0.0, atol=1e-12)
        )
    return result


def make_lc3_initial_parameters(
    spec,
    *,
    df: Optional[pd.DataFrame] = None,
    intercept_spread: float = 0.5,
) -> np.ndarray:
    """Build a deterministic data-driven starting vector for LC3 NB2.

    When a dataframe is supplied, class intercepts start at empirical
    quantiles of ``log((y + 0.5) / exposure)``; this is deterministic and uses
    only the training data.  Otherwise evenly spaced intercepts are used.
    Slopes and log-dispersion start at zero, with zero membership logits.
    """
    pindex = lc.build_param_index(spec)
    vector = np.zeros(int(pindex["total_params"]), dtype=float)
    n_classes = int(spec.latent_classes)
    offsets = list(pindex["class_offsets"])
    sizes = list(pindex["class_K_base"])
    intercepts = None
    rate_init = None
    if df is not None and {"y", "exposure"}.issubset(df.columns):
        y = np.asarray(df["y"], dtype=float)
        exposure = np.maximum(np.asarray(df["exposure"], dtype=float), 1e-12)
        rate = np.log((y + 0.5) / exposure)
        if rate.size and np.isfinite(rate).all() and n_classes > 1:
            # Deterministic quantile-bin regression start: split observations
            # by empirical log-rate order, then initialise each class with a
            # simple intercept/slope fit and a moment-based log dispersion.
            order = np.argsort(rate, kind="mergesort")
            groups = np.array_split(order, n_classes)
            intercepts = np.empty(n_classes, dtype=float)
            slopes_init = np.zeros(n_classes, dtype=float)
            log_alpha_init = np.zeros(n_classes, dtype=float)
            x_all = (
                np.asarray(df["x"], dtype=float)
                if "x" in df.columns
                else np.zeros(rate.shape, dtype=float)
            )
            for c, idx in enumerate(groups):
                if idx.size >= 3 and np.ptp(x_all[idx]) > 1e-12:
                    design = np.column_stack(
                        [np.ones(idx.size, dtype=float), x_all[idx]]
                    )
                    coef, *_ = np.linalg.lstsq(
                        design, rate[idx], rcond=None
                    )
                    intercepts[c] = float(coef[0])
                    slopes_init[c] = float(coef[1])
                elif idx.size:
                    intercepts[c] = float(np.mean(rate[idx]))
                else:
                    intercepts[c] = float(np.mean(rate))
                if idx.size:
                    y_c = y[idx]
                    mean_y = max(float(np.mean(y_c)), 1e-3)
                    var_y = float(np.var(y_c, ddof=1)) if idx.size > 1 else 0.0
                    alpha_hat = (var_y - mean_y) / max(mean_y**2, 1e-6)
                    alpha_hat = float(np.clip(alpha_hat, 0.10, 2.0))
                    log_alpha_init[c] = float(np.log(alpha_hat))
            rate_init = (slopes_init, log_alpha_init)
    if intercepts is None:
        if n_classes > 1:
            intercepts = np.linspace(
                -float(intercept_spread),
                float(intercept_spread),
                n_classes,
            )
        else:
            intercepts = np.zeros(1)
    for c in range(n_classes):
        off = int(offsets[c])
        vector[off] = float(intercepts[c])
        if rate_init is not None and int(sizes[c]) >= 3:
            vector[off + 1] = float(rate_init[0][c])
            vector[off + 2] = float(rate_init[1][c])
        elif int(sizes[c]) >= 3:
            vector[off + 2] = 0.0  # log_alpha = log(1)
    if int(getattr(spec, "K_membership", 0)) > 0:
        gamma_start = int(pindex["class_gamma"][0])
        gamma_size = int(pindex["gamma_size"])
        vector[gamma_start : gamma_start + gamma_size] = 0.0
    return vector


def make_lc3_starts(
    spec,
    *,
    dataset_seed: int,
    n_starts: int,
    df: Optional[pd.DataFrame] = None,
    scale: float = 0.35,
    strategy: str = "lc3_perturbed_initialisation",
    intercept_spread: float = 0.5,
) -> list[tuple[int, np.ndarray, str]]:
    """Return nested deterministic starts: the first K are shared across K.

    The first start is the deterministic data-driven base initialisation; the
    remaining starts are independently perturbed around it using seeds derived
    from ``dataset_seed``.  Thus configurations with 1, 5, 10 or 20 starts are
    strictly nested.
    """
    n_i = int(n_starts)
    if n_i < 1:
        raise ValueError("n_starts must be positive")
    base = make_lc3_initial_parameters(
        spec, df=df, intercept_spread=intercept_spread
    )
    scale_f = float(scale)
    if not np.isfinite(scale_f) or scale_f < 0:
        raise ValueError("scale must be a finite nonnegative number")
    starts = [(int(dataset_seed) * 1000, base.copy(), str(strategy))]
    for i in range(1, n_i):
        seed_i = int(dataset_seed) * 1000 + i
        rng = np.random.default_rng(seed_i)
        proposal = base + rng.normal(0.0, scale_f, size=base.shape)
        starts.append((seed_i, proposal, str(strategy)))
    return starts


def _winner_key(receipt: Mapping[str, Any]):
    return (
        -float(receipt["training_loglik"]),
        str(receipt.get("initial_parameters_sha256") or ""),
        str(receipt.get("strategy") or ""),
        str(receipt.get("seed")),
        str(receipt.get("start_id")),
    )


def _valid_attempts(receipts: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        r
        for r in receipts
        if r.get("admissible") is True
        and r.get("training_loglik") is not None
        and math.isfinite(float(r["training_loglik"]))
    ]


def _select_winners(receipts: Sequence[Mapping[str, Any]]):
    valid = _valid_attempts(receipts)
    best_valid = sorted(valid, key=_winner_key)[0] if valid else None
    converged = [
        r for r in valid if r.get("termination_reason") == "CONVERGED"
    ]
    best_converged = (
        sorted(converged, key=_winner_key)[0] if converged else None
    )
    return best_valid, best_converged


def summarise_lc3_attempts(
    result: Mapping[str, Any],
    *,
    scenario: str,
    dataset_seed: int,
    truth: Mapping[str, Any],
    data,
    spec,
    df: Optional[pd.DataFrame] = None,
    min_effective_share: float = LC3_TOLERANCES["min_class_share"],
    recovery_tolerances: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """Convert a multistart result into reproducible attempt and comparison rows."""
    tolerances = dict(LC3_TOLERANCES)
    if recovery_tolerances:
        tolerances.update(recovery_tolerances)
    diagnostics = result.get("diagnostics", {})
    receipts = list(result.get("attempts") or diagnostics.get("attempts") or [])
    attempt_params = result.get("attempt_params") or {}
    scenario_key, cfg = resolve_lc3_scenario(scenario)
    separation = diagnose_class_separation(df, truth) if df is not None else None

    attempt_rows: list[dict[str, Any]] = []
    attempt_recovery: dict[str, Any] = {}
    for rank, receipt in enumerate(receipts):
        start_id = str(receipt.get("start_id"))
        params = attempt_params.get(start_id)
        posterior = None
        recovery = {"alignment_available": False, "reason": "parameters unavailable"}
        if params is not None:
            try:
                posterior, _log_pi, _log_l = lc.compute_lc_posteriors(
                    np.asarray(params, dtype=float), data, spec
                )
            except Exception:
                posterior = None
            try:
                recovery = align_class_parameters(
                    np.asarray(params, dtype=float),
                    spec,
                    truth,
                    posterior=posterior,
                    min_effective_share=min_effective_share,
                )
                if truth.get("membership"):
                    perm = recovery.get("permutation_true_to_estimated")
                    if perm is not None:
                        membership = align_membership_parameters(
                            np.asarray(params, dtype=float),
                            spec,
                            truth,
                            perm,
                            z=df["z"].to_numpy(dtype=float) if df is not None else None,
                        )
                        recovery["membership"] = membership
            except Exception as exc:
                recovery = {
                    "alignment_available": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
        attempt_recovery[start_id] = recovery
        row = {
            "scenario": scenario_key,
            "scenario_id": cfg["scenario_id"],
            "dataset_seed": int(dataset_seed),
            "model_spec_hash": diagnostics.get("spec_fingerprint"),
            "start_id": start_id,
            "start_rank": int(rank + 1),
            "seed": receipt.get("seed"),
            "strategy": receipt.get("strategy"),
            "initial_parameter_hash": receipt.get("initial_parameters_sha256"),
            "final_parameter_hash": receipt.get("final_parameters_sha256"),
            "training_loglik": receipt.get("training_loglik"),
            "termination_reason": receipt.get("termination_reason"),
            "em_iterations": receipt.get("iterations"),
            "effective_class_count": receipt.get("effective_class_count"),
            "effective_class_sizes": receipt.get("effective_class_sizes"),
            "effective_class_shares": receipt.get("effective_class_shares"),
            "minimum_class_share": receipt.get("minimum_class_share"),
            "collapse_warning": receipt.get("collapse_warning"),
            "numerical_failure": receipt.get("numerical_failure"),
            "runtime_seconds": receipt.get("elapsed_seconds"),
            "selected_winner": None,
            "admissible": receipt.get("admissible"),
            "rejection_reason": receipt.get("rejection_reason"),
            "parameter_rmse": recovery.get("rmse"),
            "parameter_max_abs_error": recovery.get("max_abs_error"),
            "alignment_permutation": recovery.get(
                "permutation_true_to_estimated"
            ),
            "membership_gamma_rmse": (
                (recovery.get("membership") or {}).get(
                    "membership_gamma_rmse"
                )
                if isinstance(recovery.get("membership"), dict)
                else None
            ),
            "membership_probability_rmse": (
                (recovery.get("membership") or {}).get(
                    "membership_probability_rmse"
                )
                if isinstance(recovery.get("membership"), dict)
                else None
            ),
        }
        attempt_rows.append(row)

    comparison_rows: list[dict[str, Any]] = []
    n_total = len(receipts)
    nested_sizes = sorted({s for s in (1, 5, 10, 20) if s <= n_total})
    if n_total and (not nested_sizes or nested_sizes[-1] != n_total):
        nested_sizes.append(n_total)
    for k in nested_sizes:
        subset = receipts[:k]
        best_valid, best_converged = _select_winners(subset)
        runtime = sum(
            float(r.get("elapsed_seconds") or 0.0) for r in subset
        )
        valid_count = len(_valid_attempts(subset))
        converged_count = sum(
            1 for r in _valid_attempts(subset) if r.get("termination_reason") == "CONVERGED"
        )
        collapse_count = sum(
            1 for r in subset if r.get("collapse_warning") is True
        )
        best_valid_id = best_valid.get("start_id") if best_valid else None
        best_converged_id = best_converged.get("start_id") if best_converged else None
        max_iter_outranks = bool(
            best_valid is not None
            and best_converged is not None
            and best_valid is not best_converged
            and float(best_valid["training_loglik"])
            > float(best_converged["training_loglik"])
        )
        best_valid_recovery = (
            attempt_recovery.get(best_valid_id, {}) if best_valid_id else {}
        )
        best_converged_recovery = (
            attempt_recovery.get(best_converged_id, {}) if best_converged_id else {}
        )
        best_membership = (
            best_valid_recovery.get("membership")
            if isinstance(best_valid_recovery.get("membership"), dict)
            else {}
        )
        comparison_rows.append(
            {
                "scenario": scenario_key,
                "scenario_id": cfg["scenario_id"],
                "dataset_seed": int(dataset_seed),
                "model_spec_hash": diagnostics.get("spec_fingerprint"),
                "n_starts": int(k),
                "starts_available": int(n_total),
                "best_valid_start_id": best_valid_id,
                "best_valid_training_loglik": (
                    best_valid.get("training_loglik") if best_valid else None
                ),
                "best_valid_termination_reason": (
                    best_valid.get("termination_reason") if best_valid else None
                ),
                "best_valid_effective_class_count": (
                    best_valid.get("effective_class_count") if best_valid else None
                ),
                "best_valid_minimum_class_share": (
                    best_valid.get("minimum_class_share") if best_valid else None
                ),
                "best_valid_collapse_warning": (
                    best_valid.get("collapse_warning") if best_valid else None
                ),
                "best_converged_start_id": best_converged_id,
                "best_converged_training_loglik": (
                    best_converged.get("training_loglik") if best_converged else None
                ),
                "best_converged_termination_reason": (
                    best_converged.get("termination_reason")
                    if best_converged
                    else None
                ),
                "max_iter_outranks_converged": max_iter_outranks,
                "valid_attempt_rate": float(valid_count / max(1, k)),
                "convergence_rate": float(converged_count / max(1, k)),
                "failure_rate": float(
                    sum(1 for r in subset if r.get("numerical_failure") is True)
                    / max(1, k)
                ),
                "class_collapse_rate": float(collapse_count / max(1, k)),
                "runtime_seconds": float(runtime),
                "selected_policy": "best_valid",
                "selected_winner": best_valid_id,
                "best_valid_parameter_rmse": best_valid_recovery.get("rmse"),
                "best_valid_parameter_max_abs_error": best_valid_recovery.get(
                    "max_abs_error"
                ),
                "best_valid_alignment_available": best_valid_recovery.get(
                    "alignment_available"
                ),
                "best_converged_parameter_rmse": best_converged_recovery.get(
                    "rmse"
                ),
                "best_converged_parameter_max_abs_error": (
                    best_converged_recovery.get("max_abs_error")
                ),
                "best_valid_alignment_permutation": (
                    best_valid_recovery.get("permutation_true_to_estimated")
                ),
                "best_valid_estimated_parameters_aligned": (
                    best_valid_recovery.get("estimated_parameters_aligned")
                ),
                "best_valid_estimated_alphas_aligned": (
                    best_valid_recovery.get("estimated_alphas_aligned")
                ),
                "best_valid_class_share_rmse": (
                    best_valid_recovery.get("class_share_rmse")
                ),
                "best_valid_membership_gamma_rmse": (
                    best_membership.get("membership_gamma_rmse")
                ),
                "best_valid_membership_probability_rmse": (
                    best_membership.get("membership_probability_rmse")
                ),
                "best_valid_gamma_aligned": (
                    best_membership.get("estimated_gamma_aligned")
                ),
                "best_valid_recovered_within_tolerance": bool(
                    best_valid_recovery.get("alignment_available") is True
                    and float(best_valid_recovery.get("rmse", np.inf))
                    <= float(tolerances["parameter_rmse"])
                    and float(best_valid_recovery.get("max_abs_error", np.inf))
                    <= float(tolerances["parameter_max_abs_error"])
                ),
                "separation_weak": bool(separation["weak_separation"])
                if separation is not None
                else None,
                "statistically_identified": bool(
                    separation is not None
                    and not separation["weak_separation"]
                    and best_valid is not None
                    and int(best_valid.get("effective_class_count") or 0)
                    >= int(tolerances["min_effective_class_count"])
                    and float(best_valid.get("minimum_class_share") or 0.0)
                    >= float(tolerances["min_class_share"])
                ),
                "claim_three_class_recovery": False,  # updated below
                "truth_n_classes_generating": int(truth["n_classes_generating"]),
            }
        )
    if comparison_rows:
        last = comparison_rows[-1]
        full_valid_id = last["best_valid_start_id"]
        full_converged_id = last["best_converged_start_id"]
        for row in attempt_rows:
            if row["start_id"] == full_valid_id:
                row["selected_winner"] = (
                    "best_valid+best_converged"
                    if full_valid_id == full_converged_id
                    else "best_valid"
                )
            elif row["start_id"] == full_converged_id:
                row["selected_winner"] = "best_converged"
        last["claim_three_class_recovery"] = bool(
            last["best_valid_recovered_within_tolerance"]
            and last["statistically_identified"]
            and last["truth_n_classes_generating"] == 3
        )
    return {
        "scenario": scenario_key,
        "scenario_id": cfg["scenario_id"],
        "dataset_seed": int(dataset_seed),
        "diagnostics": diagnostics,
        "separation": separation,
        "attempt_rows": attempt_rows,
        "comparison_rows": comparison_rows,
        "attempt_recovery": attempt_recovery,
    }


def run_lc3_multistart(
    data,
    spec,
    *,
    df: pd.DataFrame,
    truth: Mapping[str, Any],
    scenario: str,
    dataset_seed: int,
    n_starts: int = 20,
    max_iter: int = 100,
    tol: float = 1e-4,
    min_effective_share: float = LC3_TOLERANCES["min_class_share"],
    start_scale: float = 0.35,
    selection_policy: str = "best_valid",
    recovery_tolerances: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """Run one controlled LC3 multistart experiment and summarise it."""
    starts = make_lc3_starts(
        spec,
        dataset_seed=int(dataset_seed),
        n_starts=int(n_starts),
        df=df,
        scale=float(start_scale),
    )
    try:
        result = lc.fit_em_multistart(
            data,
            spec,
            starts,
            max_iter=int(max_iter),
            tol=float(tol),
            min_effective_share=float(min_effective_share),
            selection_policy=selection_policy,
        )
    except lc.EMAllStartsFailedError as exc:
        # Keep an auditable failure record even when every start failed.
        diagnostics = dict(exc.diagnostics)
        result = {
            "params": None,
            "selected_params": None,
            "selected_start_id": None,
            "diagnostics": diagnostics,
            "attempts": diagnostics.get("attempts", []),
            "receipts": diagnostics.get("attempts", []),
            "attempt_params": {},
        }
    summary = summarise_lc3_attempts(
        result,
        scenario=scenario,
        dataset_seed=int(dataset_seed),
        truth=truth,
        data=data,
        spec=spec,
        df=df,
        min_effective_share=float(min_effective_share),
        recovery_tolerances=recovery_tolerances,
    )
    summary["result"] = result
    summary["starts"] = starts
    return summary


def run_lc3_campaign(
    scenarios: Sequence[str] = (
        "well_separated",
        "overlapping",
        "two_class_fit_three",
        "membership",
    ),
    *,
    dataset_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n: int = 3000,
    n_starts: int = 20,
    max_iter: int = 100,
    tol: float = 1e-4,
    output_dir: Optional[str] = None,
    parte_shrinkage_in_loop: bool = False,
    start_scale: float = 0.35,
) -> dict[str, Any]:
    """Run the controlled LC3 experiments over scenarios and datasets."""
    from pathlib import Path

    out = Path(output_dir) if output_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    all_attempts: list[dict[str, Any]] = []
    all_comparisons: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_key, _ = resolve_lc3_scenario(scenario)
        for seed in dataset_seeds:
            df, data, spec, truth = build_lc3_problem(
                scenario_key,
                seed=int(seed),
                n=int(n),
                parte_shrinkage_in_loop=bool(parte_shrinkage_in_loop),
            )
            summary = run_lc3_multistart(
                data,
                spec,
                df=df,
                truth=truth,
                scenario=scenario_key,
                dataset_seed=int(seed),
                n_starts=int(n_starts),
                max_iter=int(max_iter),
                tol=float(tol),
                start_scale=float(start_scale),
            )
            all_attempts.extend(summary["attempt_rows"])
            all_comparisons.extend(summary["comparison_rows"])
            summaries.append(
                {
                    "scenario": scenario_key,
                    "scenario_id": summary["scenario_id"],
                    "dataset_seed": int(seed),
                    "separation": summary["separation"],
                    "comparison": summary["comparison_rows"],
                    "model_spec_hash": truth.get("model_spec_hash"),
                }
            )
    result = {
        "schema": "lc3_recovery_campaign_v1",
        "synthetic": True,
        "settings": {
            "scenarios": list(scenarios),
            "dataset_seeds": [int(s) for s in dataset_seeds],
            "n": int(n),
            "n_starts": int(n_starts),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "parte_shrinkage_in_loop": bool(parte_shrinkage_in_loop),
        },
        "attempts": all_attempts,
        "comparison": all_comparisons,
        "summaries": summaries,
    }
    if out is not None:
        pd.DataFrame(all_attempts).to_csv(out / "lc3_attempts.csv", index=False)
        pd.DataFrame(all_comparisons).to_csv(
            out / "lc3_multistart_comparison.csv", index=False
        )
        (out / "lc3_recovery_summary.json").write_text(
            json.dumps(_json_safe(result), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return result


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return str(value)
