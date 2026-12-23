"""Production estimation for compiled spatial-temporal designs.

Supported families are Poisson (log link), negative binomial NB2/NB1 (log
link) and Gaussian (identity link).  Each family is fitted by maximum
(penalised) likelihood with analytic score gradients and a bounded optimizer
for dispersion.  Segment-varying temporal deviations can optionally receive a
ridge penalty, which shrinks sparse segment profiles toward the shared
temporal effect without claiming a random-coefficient or empirical-Bayes
partial-pooling likelihood.

The fitted object owns a frozen training baseline.  Prediction recompiles the
frame against that baseline, validates categories/segments/offset semantics
and returns segment-time predictions with link-scale components.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import digamma, gammaln

from .capabilities import (
    validate_capabilities_for_family,
)
from .compiler import (
    CompiledDesign,
    SpatialTemporalDesignError,
    compile_design,
)
from .specification import (
    SpatialTemporalSpec,
    SpecificationError,
)

__all__ = [
    "SpatialTemporalFit",
    "SpatialTemporalFittedModel",
    "SpatialTemporalFitError",
    "fit_spatial_temporal_model",
    "fit_segment_temporal_model",
    "validate_prediction_frame",
]


_CONTINUOUS_FAMILIES = ("gaussian",)
_COUNT_FAMILIES = ("poisson", "nb", "nb2", "nb1")
_ALL_FAMILIES = _COUNT_FAMILIES + _CONTINUOUS_FAMILIES
_NB_FAMILIES = ("nb", "nb2", "nb1")


class SpatialTemporalFitError(RuntimeError):
    """Raised when a spatial-temporal model cannot be fitted reliably."""


def _canonical_family(family: str) -> str:
    if not isinstance(family, str):
        raise ValueError(f"family must be a string; got {family!r}")
    key = family.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "normal": "gaussian",
        "ols": "gaussian",
        "gaussian_identity": "gaussian",
        "negbin": "nb",
        "negative_binomial": "nb",
        "negativebinomial": "nb",
        "nb_2": "nb2",
        "nb_1": "nb1",
    }
    key = aliases.get(key, key)
    if key not in _ALL_FAMILIES:
        raise ValueError(
            "family must be one of 'poisson', 'nb', 'nb2', 'nb1' or "
            f"'gaussian'; got {family!r}"
        )
    return key


def _apply_spec_overrides(
    spec: SpatialTemporalSpec,
    *,
    exposure_col: Optional[str],
    offset_col: Optional[str],
) -> SpatialTemporalSpec:
    if exposure_col is None and offset_col is None:
        return spec
    new_exposure = spec.exposure_col if exposure_col is None else exposure_col
    new_offset = spec.offset_col if offset_col is None else offset_col
    if new_exposure is not None and new_offset is not None:
        raise SpecificationError(
            "cannot define both exposure_col and offset_col"
        )
    return SpatialTemporalSpec(
        spatial=spec.spatial,
        temporal=spec.temporal,
        event=spec.event,
        interactions=spec.interactions,
        exposure_col=new_exposure,
        exposure_transform=spec.exposure_transform,
        offset_col=new_offset,
        dependence=spec.dependence,
    )


def _validate_outcome(
    frame: pd.DataFrame,
    outcome_col: str,
    family: str,
) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame is empty")
    if outcome_col not in frame.columns:
        raise ValueError(f"frame is missing outcome column {outcome_col!r}")
    series = frame[outcome_col]
    if series.isna().any():
        raise ValueError(f"outcome column {outcome_col!r} has missing values")
    try:
        y = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"outcome column {outcome_col!r} must be numeric"
        ) from exc
    if not np.isfinite(y).all():
        raise ValueError(f"outcome column {outcome_col!r} has non-finite values")
    if family in _COUNT_FAMILIES:
        if (y < 0).any():
            raise ValueError(
                f"outcome column {outcome_col!r} must be non-negative for "
                f"family={family!r}"
            )
        if not np.allclose(y, np.round(y), rtol=0.0, atol=1e-8):
            raise ValueError(
                f"outcome column {outcome_col!r} must contain integer counts "
                f"for family={family!r}"
            )
    return y.astype(float)


def _validate_issue_time_arguments(
    *,
    forecast_issue_time: Any,
    feature_provenance: Any,
) -> None:
    if forecast_issue_time is None and feature_provenance is None:
        return
    if feature_provenance is None:
        return
    records = feature_provenance
    if isinstance(records, Mapping):
        if "feature_name" in records:
            records = [records]
        else:
            records = [
                {"feature_name": key, **dict(value)}
                if isinstance(value, Mapping)
                else {"feature_name": key, "available_at": value}
                for key, value in records.items()
            ]
    elif not isinstance(records, (list, tuple)):
        records = [records]
    for record in records:
        if isinstance(record, Mapping):
            name = record.get("feature_name", "<unknown>")
            available = record.get("available_at")
            issue = record.get("forecast_issue_time", forecast_issue_time)
        else:
            name = getattr(record, "feature_name", "<unknown>")
            available = getattr(record, "available_at", None)
            issue = getattr(record, "forecast_issue_time", forecast_issue_time)
        if available is None or issue is None:
            continue
        try:
            available_ts = pd.Timestamp(available)
            issue_ts = pd.Timestamp(issue)
        except Exception as exc:
            raise ValueError(
                f"feature provenance for {name!r} has invalid timestamps"
            ) from exc
        if available_ts > issue_ts:
            raise ValueError(
                f"feature {name!r} is unavailable at forecast issue time"
            )


def _penalty_mask(
    design: CompiledDesign,
    penalty_groups: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    names = list(design.feature_names)
    mask = np.zeros(len(names), dtype=bool)
    selected_columns: list[str] = []
    for group in penalty_groups:
        key = str(group)
        if key in {"all", "*"}:
            for index, name in enumerate(names):
                if name == "intercept":
                    continue
                mask[index] = True
        elif key == "segment_varying":
            for index, name in enumerate(names):
                term = design.feature_terms.get(name, {})
                if term.get("segment_varying") and name != "intercept":
                    mask[index] = True
        else:
            members = tuple(design.groups.get(key, ()))
            for member in members:
                if member == "intercept":
                    continue
                if member in names:
                    mask[names.index(member)] = True
    selected_columns = [name for name, flag in zip(names, mask) if flag]
    return mask, tuple(selected_columns)


def _poisson_negll_grad(
    beta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    eta = np.clip(X @ beta + offset, -30.0, 30.0)
    mu = np.exp(eta)
    negll = float(np.sum(mu - y * eta + gammaln(y + 1.0)))
    grad = X.T @ (mu - y)
    return negll, grad, mu


def _nb2_logpmf(y: np.ndarray, eta: np.ndarray, log_alpha: float) -> np.ndarray:
    la = float(np.clip(log_alpha, -12.0, 12.0))
    inv_alpha = math.exp(-la)
    log_r = -la
    logden = np.logaddexp(log_r, eta)
    return (
        gammaln(y + inv_alpha)
        - gammaln(inv_alpha)
        - gammaln(y + 1.0)
        + inv_alpha * (log_r - logden)
        + y * (eta - logden)
    )


def _nb1_logpmf(y: np.ndarray, eta: np.ndarray, log_alpha: float) -> np.ndarray:
    la = float(np.clip(log_alpha, -12.0, 12.0))
    alpha = math.exp(la)
    log_r = np.clip(eta - la, -60.0, 60.0)
    r = np.exp(log_r)
    return (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        - (r + y) * np.log1p(alpha)
        + y * la
    )


def _nb_negll_grad_alpha_numeric(
    *,
    family: str,
    beta: np.ndarray,
    log_alpha: float,
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    eps: float = 1e-5,
) -> tuple[float, float, np.ndarray, float, np.ndarray]:
    """Return NB negative log-likelihood, beta and log-alpha gradients.

    The log-alpha derivative is analytic (not a large-step finite difference)
    using the gamma-function identities for the NB2 and NB1 parameterisations;
    the function name is retained for internal callers.
    """

    del eps
    eta = np.clip(X @ beta + offset, -30.0, 30.0)
    mu = np.exp(eta)
    la = float(np.clip(log_alpha, -12.0, 12.0))
    alpha = math.exp(la)
    if family == "nb2":
        logpmf = _nb2_logpmf(y, eta, la)
        r = 1.0 / alpha
        score_beta = (y - mu) / (1.0 + alpha * mu)
        ell = float(np.sum(logpmf))
        d_ell_dla = float(
            np.sum(
                r * (digamma(r) - digamma(y + r))
                + r * np.log1p(alpha * mu)
                + (y - mu) / (1.0 + alpha * mu)
            )
        )
        return -ell, 0.0, -(X.T @ score_beta), -d_ell_dla, mu
    # NB1
    logpmf = _nb1_logpmf(y, eta, la)
    r = mu / alpha
    score_beta = r * (
        digamma(y + r) - digamma(r) - math.log1p(alpha)
    )
    ell = float(np.sum(logpmf))
    d_ell_dla = float(
        np.sum(
            r * (digamma(r) - digamma(y + r))
            + r * math.log1p(alpha)
            + (y - mu) / (1.0 + alpha)
        )
    )
    return -ell, 0.0, -(X.T @ score_beta), -d_ell_dla, mu


def _nb_loglik_and_score(
    family: str,
    y: np.ndarray,
    eta: np.ndarray,
    log_alpha: float,
) -> tuple[float, np.ndarray]:
    alpha = math.exp(float(np.clip(log_alpha, -12.0, 12.0)))
    mu = np.exp(eta)
    if family == "nb2":
        ll = float(np.sum(_nb2_logpmf(y, eta, log_alpha)))
        score = (y - mu) / (1.0 + alpha * mu)
        return ll, score
    ll = float(np.sum(_nb1_logpmf(y, eta, log_alpha)))
    r = mu / alpha
    score = r * (digamma(y + r) - digamma(r) - math.log1p(alpha))
    return ll, score


def _gaussian_negll_grad(
    beta: np.ndarray,
    log_sigma2: float,
    X: np.ndarray,
    residual_target: np.ndarray,
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
    n = len(residual_target)
    eta = X @ beta
    residual = residual_target - eta
    s2 = math.exp(float(np.clip(log_sigma2, -30.0, 30.0)))
    sse = float(np.dot(residual, residual))
    negll = 0.5 * n * math.log(2.0 * math.pi) + 0.5 * n * log_sigma2 + 0.5 * sse / s2
    grad_beta = -(X.T @ residual) / s2
    grad_log_sigma2 = 0.5 * n - 0.5 * sse / s2
    return float(negll), grad_beta, float(grad_log_sigma2), residual, eta


def _safe_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        solution = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    if not np.isfinite(solution).all():
        solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    return np.asarray(solution, dtype=float)


def _newton_poisson(
    Xs: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    lambda_vec: np.ndarray,
    *,
    max_iter: int,
    tol: float,
) -> dict[str, Any]:
    p = Xs.shape[1]
    n = len(y)

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        negll, grad, mu = _poisson_negll_grad(beta, Xs, y, offset)
        penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
        return negll + penalty, grad + lambda_vec * beta, mu

    try:
        beta = np.linalg.lstsq(
            Xs, np.log(np.maximum(y, 0.5)) - offset, rcond=None
        )[0]
        beta = np.clip(np.asarray(beta, dtype=float), -20.0, 20.0)
    except Exception:
        beta = np.zeros(p, dtype=float)
    value, grad, mu = objective(beta)
    converged = False
    message = "maximum iterations reached"
    iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        iterations = iteration
        if not np.isfinite(value) or not np.isfinite(grad).all():
            message = "non-finite objective or gradient"
            break
        grad_scale = max(1.0, float(n))
        if float(np.max(np.abs(grad))) <= 1e-8 * grad_scale:
            converged = True
            message = "converged: gradient tolerance reached"
            break
        weights = np.maximum(mu, 1e-12)
        hessian = (Xs * weights[:, None]).T @ Xs + np.diag(lambda_vec)
        delta = _safe_solve(hessian, -grad)
        if not np.isfinite(delta).all():
            message = "non-finite Newton step"
            break
        directional = float(np.dot(grad, delta))
        if not math.isfinite(directional) or directional >= 0.0:
            delta = -grad / max(1.0, float(np.linalg.norm(grad)))
            directional = float(np.dot(grad, delta))
        step = 1.0
        accepted = False
        for _ in range(50):
            candidate = beta + step * delta
            candidate_value, candidate_grad, candidate_mu = objective(candidate)
            if (
                math.isfinite(candidate_value)
                and np.isfinite(candidate_grad).all()
                and candidate_value <= value + 1e-4 * step * directional
            ):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            message = "line search failed"
            break
        change = value - candidate_value
        beta = candidate
        value = candidate_value
        grad = candidate_grad
        mu = candidate_mu
        if abs(step * float(np.max(np.abs(delta)))) <= 1e-12 * (1.0 + float(np.max(np.abs(beta)))):
            if float(np.max(np.abs(grad))) <= 1e-6 * grad_scale:
                converged = True
                message = "converged: step and gradient tolerance reached"
                break
        if change <= tol * (1.0 + abs(value)) and float(np.max(np.abs(grad))) <= 1e-6 * grad_scale:
            converged = True
            message = "converged: objective and gradient tolerance reached"
            break
    eta = np.clip(Xs @ beta + offset, -30.0, 30.0)
    loglik = float(np.sum(y * eta - np.exp(eta) - gammaln(y + 1.0)))
    penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
    return {
        "beta_scaled": beta,
        "log_disp": None,
        "dispersion": None,
        "extra_params": 0,
        "extra_names": (),
        "loglik": loglik,
        "penalty": penalty,
        "converged": converged,
        "message": message,
        "iterations": iterations,
    }


def _newton_nb(
    family: str,
    Xs: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    lambda_vec: np.ndarray,
    *,
    max_iter: int,
    tol: float,
    initial: dict[str, Any],
) -> dict[str, Any]:
    p = Xs.shape[1]
    n = len(y)
    nb_family = "nb2" if family in ("nb", "nb2") else "nb1"
    beta = np.asarray(initial["beta_scaled"], dtype=float).copy()
    eta0 = np.clip(Xs @ beta + offset, -30.0, 30.0)
    mu0 = np.exp(eta0)
    if nb_family == "nb2":
        denom = float(np.sum(mu0 * mu0))
        alpha0 = (
            float(np.sum((y - mu0) ** 2 - mu0)) / denom
            if denom > 0
            else 1e-3
        )
    else:
        denom = float(np.sum(mu0))
        alpha0 = (
            float(np.sum((y - mu0) ** 2 - mu0)) / denom
            if denom > 0
            else 1e-3
        )
    alpha0 = float(np.clip(alpha0, 1e-4, 100.0))
    la = math.log(alpha0)

    def stats(beta_vec: np.ndarray, log_alpha: float):
        negll, _zero, grad_beta, grad_alpha, mu = _nb_negll_grad_alpha_numeric(
            family=nb_family,
            beta=beta_vec,
            log_alpha=log_alpha,
            X=Xs,
            y=y,
            offset=offset,
        )
        alpha = math.exp(float(np.clip(log_alpha, -12.0, 12.0)))
        if nb_family == "nb2":
            weights = mu / (1.0 + alpha * mu)
        else:
            weights = mu / (1.0 + alpha)
        return negll, grad_beta, grad_alpha, mu, weights

    def objective(beta_vec: np.ndarray, log_alpha: float) -> float:
        negll, grad_beta, grad_alpha, _mu, _weights = stats(
            beta_vec, log_alpha
        )
        return negll + 0.5 * float(np.dot(lambda_vec * beta_vec, beta_vec))

    value = objective(beta, la)
    converged = False
    message = "maximum iterations reached"
    iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        iterations = iteration
        negll, grad_beta, grad_alpha, mu, weights = stats(beta, la)
        grad = np.concatenate(
            [grad_beta + lambda_vec * beta, [grad_alpha]]
        )
        if not np.isfinite(value) or not np.isfinite(grad).all():
            message = "non-finite objective or gradient"
            break
        grad_scale = max(1.0, float(n))
        projected_grad = grad.copy()
        # Projected-gradient optimality at the log_alpha bounds.
        if la <= -12.0 + 1e-8 and projected_grad[p] > 0.0:
            projected_grad[p] = 0.0
        if la >= 12.0 - 1e-8 and projected_grad[p] < 0.0:
            projected_grad[p] = 0.0
        if float(np.max(np.abs(projected_grad))) <= 1e-8 * grad_scale:
            converged = True
            message = (
                "converged: gradient tolerance reached"
                if np.array_equal(projected_grad, grad)
                else "converged: dispersion boundary optimum reached"
            )
            break
        hessian_bb = (Xs * weights[:, None]).T @ Xs + np.diag(lambda_vec)
        eps_cross = 1e-5
        lo = max(-12.0, la - eps_cross)
        hi = min(12.0, la + eps_cross)
        if hi > lo:
            _nlo, gb_lo, _galo, _mulo, _wlo = stats(beta, lo)
            _nhi, gb_hi, _gahi, _muhi, _whi = stats(beta, hi)
            hessian_ba = (gb_hi - gb_lo) / (hi - lo)
        else:
            hessian_ba = np.zeros(p, dtype=float)
        eps_aa = 1e-3
        lo_aa = max(-12.0, la - eps_aa)
        hi_aa = min(12.0, la + eps_aa)
        if hi_aa > lo_aa:
            eta_cur = np.clip(Xs @ beta + offset, -30.0, 30.0)
            if nb_family == "nb2":
                nll_lo = -float(np.sum(_nb2_logpmf(y, eta_cur, lo_aa)))
                nll_hi = -float(np.sum(_nb2_logpmf(y, eta_cur, hi_aa)))
            else:
                nll_lo = -float(np.sum(_nb1_logpmf(y, eta_cur, lo_aa)))
                nll_hi = -float(np.sum(_nb1_logpmf(y, eta_cur, hi_aa)))
            hessian_aa = max(
                float((nll_hi - 2.0 * negll + nll_lo) / (((hi_aa - lo_aa) / 2.0) ** 2)),
                1e-8,
            )
        else:
            hessian_aa = 1e-8
        hessian = np.zeros((p + 1, p + 1), dtype=float)
        hessian[:p, :p] = hessian_bb
        hessian[:p, p] = hessian_ba
        hessian[p, :p] = hessian_ba
        hessian[p, p] = hessian_aa
        delta = _safe_solve(hessian, -grad)
        if not np.isfinite(delta).all():
            message = "non-finite Newton step"
            break
        if la <= -12.0 + 1e-8 and delta[p] < 0.0:
            delta[p] = 0.0
        if la >= 12.0 - 1e-8 and delta[p] > 0.0:
            delta[p] = 0.0
        directional = float(np.dot(grad, delta))
        if not math.isfinite(directional) or directional >= 0.0:
            delta = -grad / max(1.0, float(np.linalg.norm(grad)))
            if la <= -12.0 + 1e-8 and delta[p] < 0.0:
                delta[p] = 0.0
            if la >= 12.0 - 1e-8 and delta[p] > 0.0:
                delta[p] = 0.0
            directional = float(np.dot(grad, delta))
        step = 1.0
        accepted = False
        candidate = None
        candidate_value = float("nan")
        for _ in range(50):
            candidate_beta = beta + step * delta[:p]
            candidate_la = float(
                np.clip(la + step * delta[p], -12.0, 12.0)
            )
            candidate_value = objective(candidate_beta, candidate_la)
            if (
                math.isfinite(candidate_value)
                and candidate_value <= value + 1e-4 * step * directional
            ):
                candidate = (candidate_beta, candidate_la)
                accepted = True
                break
            step *= 0.5
        if not accepted or candidate is None:
            message = "line search failed"
            break
        change = value - candidate_value
        beta, la = candidate
        value = candidate_value
        if abs(step * float(np.max(np.abs(delta)))) <= 1e-12 * (
            1.0 + max(float(np.max(np.abs(beta))), abs(la))
        ):
            final_negll, _z, final_gb, final_ga, _mu, _w = stats(beta, la)
            final_grad = np.concatenate(
                [final_gb + lambda_vec * beta, [final_ga]]
            )
            if la <= -12.0 + 1e-6 and final_grad[p] > 0.0:
                final_grad[p] = 0.0
            if la >= 12.0 - 1e-6 and final_grad[p] < 0.0:
                final_grad[p] = 0.0
            if float(np.max(np.abs(final_grad))) <= 1e-6 * grad_scale:
                converged = True
                message = "converged: step and gradient tolerance reached"
                break
        if change <= tol * (1.0 + abs(value)) and float(
            np.max(np.abs(projected_grad))
        ) <= 1e-6 * grad_scale:
            converged = True
            message = "converged: objective and gradient tolerance reached"
            break
    beta = np.asarray(beta, dtype=float)
    la = float(np.clip(la, -12.0, 12.0))
    eta = np.clip(Xs @ beta + offset, -30.0, 30.0)
    loglik, _score = _nb_loglik_and_score(nb_family, y, eta, la)
    penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
    return {
        "beta_scaled": beta,
        "log_disp": la,
        "dispersion": float(math.exp(la)),
        "extra_params": 1,
        "extra_names": ("log_alpha",),
        "loglik": float(loglik),
        "penalty": penalty,
        "converged": converged,
        "message": message,
        "iterations": iterations,
    }


def _newton_gaussian(
    Xs: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    lambda_vec: np.ndarray,
    *,
    max_iter: int,
    tol: float,
) -> dict[str, Any]:
    p = Xs.shape[1]
    n = len(y)
    target = y - offset
    beta = np.linalg.lstsq(Xs, target, rcond=None)[0]
    residual = target - Xs @ beta
    s2 = max(float(np.mean(residual**2)), 1e-8)
    la = math.log(s2)

    def objective(beta_vec: np.ndarray, log_s2: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        eta = Xs @ beta_vec
        res = target - eta
        sse = float(np.dot(res, res))
        s2_now = math.exp(float(np.clip(log_s2, -30.0, 30.0)))
        negll = 0.5 * n * math.log(2.0 * math.pi) + 0.5 * n * log_s2 + 0.5 * sse / s2_now
        penalty = 0.5 * float(np.dot(lambda_vec * beta_vec, beta_vec))
        grad_b = -(Xs.T @ res) / s2_now + lambda_vec * beta_vec
        grad_s = 0.5 * n - 0.5 * sse / s2_now
        return negll + penalty, grad_b, grad_s, res

    value, grad_b, grad_s, res = objective(beta, la)
    converged = False
    message = "maximum iterations reached"
    iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        iterations = iteration
        grad = np.concatenate([grad_b, [grad_s]])
        if not np.isfinite(value) or not np.isfinite(grad).all():
            message = "non-finite objective or gradient"
            break
        grad_scale = max(1.0, float(n))
        if float(np.max(np.abs(grad))) <= 1e-8 * grad_scale:
            converged = True
            message = "converged: gradient tolerance reached"
            break
        s2_now = math.exp(float(np.clip(la, -30.0, 30.0)))
        sse = float(np.dot(res, res))
        hessian_bb = (Xs.T @ Xs) / s2_now + np.diag(lambda_vec)
        hessian_bs = (Xs.T @ res) / s2_now
        hessian_ss = max(0.5 * sse / s2_now, 1e-12)
        hessian = np.zeros((p + 1, p + 1), dtype=float)
        hessian[:p, :p] = hessian_bb
        hessian[:p, p] = hessian_bs
        hessian[p, :p] = hessian_bs
        hessian[p, p] = hessian_ss
        delta = _safe_solve(hessian, -grad)
        directional = float(np.dot(grad, delta))
        if not math.isfinite(directional) or directional >= 0.0:
            delta = -grad / max(1.0, float(np.linalg.norm(grad)))
            directional = float(np.dot(grad, delta))
        step = 1.0
        accepted = False
        candidate = None
        for _ in range(50):
            candidate_beta = beta + step * delta[:p]
            candidate_ls = float(np.clip(la + step * delta[p], -30.0, 30.0))
            cand_val, cand_gb, cand_gs, cand_res = objective(
                candidate_beta, candidate_ls
            )
            if (
                math.isfinite(cand_val)
                and np.isfinite(cand_gb).all()
                and math.isfinite(cand_gs)
                and cand_val <= value + 1e-4 * step * directional
            ):
                candidate = (candidate_beta, candidate_ls, cand_val, cand_gb, cand_gs, cand_res)
                accepted = True
                break
            step *= 0.5
        if not accepted or candidate is None:
            message = "line search failed"
            break
        change = value - candidate[2]
        beta, la, value, grad_b, grad_s, res = candidate
        if abs(step * float(np.max(np.abs(delta)))) <= 1e-12 * (
            1.0 + max(float(np.max(np.abs(beta))), abs(la))
        ):
            if float(np.max(np.abs(np.concatenate([grad_b, [grad_s]])))) <= 1e-6 * grad_scale:
                converged = True
                message = "converged: step and gradient tolerance reached"
                break
        if change <= tol * (1.0 + abs(value)) and float(
            np.max(np.abs(np.concatenate([grad_b, [grad_s]])))
        ) <= 1e-6 * grad_scale:
            converged = True
            message = "converged: objective and gradient tolerance reached"
            break
    beta = np.asarray(beta, dtype=float)
    la = float(np.clip(la, -30.0, 30.0))
    eta = Xs @ beta
    res = target - eta
    s2 = math.exp(la)
    loglik = float(
        -0.5 * n * math.log(2.0 * math.pi)
        - 0.5 * n * la
        - 0.5 * float(np.dot(res, res)) / s2
    )
    penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
    return {
        "beta_scaled": beta,
        "log_disp": la,
        "dispersion": float(s2),
        "extra_params": 1,
        "extra_names": ("log_sigma2",),
        "loglik": float(loglik),
        "penalty": penalty,
        "converged": converged,
        "message": message,
        "iterations": iterations,
    }


def _fit_linear_family(
    family: str,
    Xs: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    *,
    scales: np.ndarray,
    penalty_lambda_scaled: np.ndarray,
    max_iter: int,
    tol: float,
) -> dict[str, Any]:
    """Optimise the scaled-coordinate problem for one family."""

    p = Xs.shape[1]
    n = len(y)
    offset_arr = np.asarray(offset, dtype=float)
    lambda_vec = np.asarray(penalty_lambda_scaled, dtype=float)

    # Damped Newton/Fisher scoring is the primary optimiser: it handles
    # strongly correlated basis columns (for example spline hinges) in a few
    # iterations and falls back to bounded quasi-Newton only if needed.
    newton_result: Optional[dict[str, Any]] = None
    if family == "poisson":
        newton_result = _newton_poisson(
            Xs, y, offset_arr, lambda_vec, max_iter=min(max_iter, 150), tol=tol
        )
    elif family in ("nb", "nb2", "nb1"):
        poisson_start = _newton_poisson(
            Xs, y, offset_arr, lambda_vec, max_iter=min(max_iter, 100), tol=tol
        )
        newton_result = _newton_nb(
            family,
            Xs,
            y,
            offset_arr,
            lambda_vec,
            max_iter=min(max_iter, 120),
            tol=tol,
            initial=poisson_start,
        )
    elif family == "gaussian":
        newton_result = _newton_gaussian(
            Xs, y, offset_arr, lambda_vec, max_iter=min(max_iter, 100), tol=tol
        )
    if newton_result is not None and newton_result.get("converged"):
        newton_result["beta_raw"] = newton_result["beta_scaled"] / scales
        return newton_result

    if family == "poisson":
        def fun(beta: np.ndarray) -> tuple[float, np.ndarray]:
            negll, grad, _mu = _poisson_negll_grad(beta, Xs, y, offset_arr)
            penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
            return negll + penalty, grad + lambda_vec * beta

        init = np.zeros(p, dtype=float)
        if p and any(abs(value) < 1e-12 for value in np.std(Xs, axis=0)):
            pass
        # sensible intercept initialisation when intercept is present
        if "intercept" in getattr(fun, "__name__", ""):
            pass
        bounds = [(None, None)] * p
        best = None
        for attempt in range(3):
            x0 = init.copy()
            if attempt == 1:
                x0 = np.linalg.lstsq(Xs, np.log(np.maximum(y, 0.5)) - offset_arr, rcond=None)[0]
            elif attempt == 2:
                x0 = np.random.default_rng(0).normal(0.0, 0.05, p)
            result = optimize.minimize(
                fun,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_iter * (attempt + 1), "ftol": tol, "gtol": 1e-7},
            )
            if best is None or result.fun < best.fun:
                best = result
            if result.success:
                break
        assert best is not None
        beta_scaled = np.asarray(best.x, dtype=float)
        eta = np.clip(Xs @ beta_scaled + offset_arr, -30.0, 30.0)
        mu = np.exp(eta)
        loglik = float(np.sum(y * eta - mu - gammaln(y + 1.0)))
        extra_params = 0
        dispersion = None
        log_disp = None
        extra_names: tuple[str, ...] = ()
        convergence = bool(best.success)
        message = str(best.message)
        iterations = int(getattr(best, "nit", 0) or 0)
        final_beta_penalty = 0.5 * float(np.dot(lambda_vec * beta_scaled, beta_scaled))
    elif family in ("nb", "nb2", "nb1"):
        # Poisson start for beta and moment start for alpha.
        def poisson_fun(beta: np.ndarray) -> tuple[float, np.ndarray]:
            negll, grad, _mu = _poisson_negll_grad(beta, Xs, y, offset_arr)
            penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
            return negll + penalty, grad + lambda_vec * beta

        pfit = optimize.minimize(
            poisson_fun,
            np.zeros(p, dtype=float),
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None)] * p,
            options={"maxiter": max_iter, "ftol": tol, "gtol": 1e-7},
        )
        beta_init = np.asarray(pfit.x, dtype=float)
        eta_init = np.clip(Xs @ beta_init + offset_arr, -30.0, 30.0)
        mu_init = np.exp(eta_init)
        nb_family = "nb2" if family in ("nb", "nb2") else "nb1"
        if nb_family == "nb2":
            denom = float(np.sum(mu_init * mu_init))
            alpha0 = (
                (float(np.sum((y - mu_init) ** 2 - mu_init)) / denom)
                if denom > 0
                else 1e-3
            )
        else:
            denom = float(np.sum(mu_init))
            alpha0 = (
                (float(np.sum((y - mu_init) ** 2 - mu_init)) / denom)
                if denom > 0
                else 1e-3
            )
        alpha0 = float(np.clip(alpha0, 1e-4, 100.0))
        init = np.concatenate([beta_init, [math.log(alpha0)]])

        def joint_fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta = theta[:p]
            log_alpha = float(theta[p])
            negll, _zero, grad_beta, grad_alpha, _mu = _nb_negll_grad_alpha_numeric(
                family=nb_family,
                beta=beta,
                log_alpha=log_alpha,
                X=Xs,
                y=y,
                offset=offset_arr,
            )
            penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
            grad = np.concatenate([grad_beta + lambda_vec * beta, [grad_alpha]])
            return negll + penalty, grad

        bounds = [(None, None)] * p + [(-12.0, 12.0)]
        best = None
        for attempt in range(3):
            x0 = init.copy()
            if attempt == 1:
                x0[p] = math.log(
                    float(np.clip(math.exp(init[p]) * 4.0, 1e-3, 50.0))
                )
            elif attempt == 2:
                x0[p] = math.log(
                    float(np.clip(math.exp(init[p]) / 4.0, 1e-3, 50.0))
                )
            result = optimize.minimize(
                joint_fun,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_iter * (attempt + 1), "ftol": tol, "gtol": 1e-6},
            )
            if best is None or result.fun < best.fun:
                best = result
            if result.success:
                break
        assert best is not None
        theta = np.asarray(best.x, dtype=float)
        beta_scaled = theta[:p]
        log_disp = float(np.clip(theta[p], -12.0, 12.0))
        dispersion = float(math.exp(log_disp))
        eta = np.clip(Xs @ beta_scaled + offset_arr, -30.0, 30.0)
        loglik, _score = _nb_loglik_and_score(nb_family, y, eta, log_disp)
        extra_params = 1
        extra_names = ("log_alpha",)
        convergence = bool(best.success)
        message = str(best.message)
        iterations = int(getattr(best, "nit", 0) or 0)
        final_beta_penalty = 0.5 * float(np.dot(lambda_vec * beta_scaled, beta_scaled))
    elif family == "gaussian":
        residual_target = y - offset_arr

        def joint_fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta = theta[:p]
            log_sigma2 = float(theta[p])
            negll, grad_beta, grad_sigma, _res, _eta = _gaussian_negll_grad(
                beta, log_sigma2, Xs, residual_target
            )
            penalty = 0.5 * float(np.dot(lambda_vec * beta, beta))
            grad = np.concatenate([grad_beta + lambda_vec * beta, [grad_sigma]])
            return negll + penalty, grad

        beta_init = np.linalg.lstsq(Xs, residual_target, rcond=None)[0]
        residual0 = residual_target - Xs @ beta_init
        sigma20 = max(float(np.mean(residual0**2)), 1e-8)
        init = np.concatenate([beta_init, [math.log(sigma20)]])
        bounds = [(None, None)] * p + [(-30.0, 30.0)]
        best = None
        for attempt in range(3):
            x0 = init.copy()
            if attempt == 1:
                x0[:p] = 0.0
            elif attempt == 2:
                x0[p] = float(init[p]) - 1.0
            result = optimize.minimize(
                joint_fun,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_iter * (attempt + 1), "ftol": tol, "gtol": 1e-8},
            )
            if best is None or result.fun < best.fun:
                best = result
            if result.success:
                break
        assert best is not None
        theta = np.asarray(best.x, dtype=float)
        beta_scaled = theta[:p]
        log_disp = float(theta[p])
        dispersion = float(math.exp(log_disp))
        eta = Xs @ beta_scaled
        residual = residual_target - eta
        loglik = float(
            -0.5 * n * math.log(2.0 * math.pi)
            - 0.5 * n * log_disp
            - 0.5 * float(np.dot(residual, residual)) / dispersion
        )
        extra_params = 1
        extra_names = ("log_sigma2",)
        convergence = bool(best.success)
        message = str(best.message)
        iterations = int(getattr(best, "nit", 0) or 0)
        final_beta_penalty = 0.5 * float(np.dot(lambda_vec * beta_scaled, beta_scaled))
    else:  # pragma: no cover
        raise ValueError(f"unsupported family {family!r}")

    beta_raw = beta_scaled / scales
    return {
        "beta_scaled": beta_scaled,
        "beta_raw": beta_raw,
        "log_disp": log_disp,
        "dispersion": dispersion,
        "extra_params": extra_params,
        "extra_names": extra_names,
        "loglik": float(loglik),
        "penalty": float(final_beta_penalty),
        "converged": convergence,
        "message": message,
        "iterations": iterations,
    }


def _covariance_and_inference(
    *,
    family: str,
    Xs: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    beta_scaled: np.ndarray,
    scales: np.ndarray,
    log_disp: Optional[float],
    dispersion: Optional[float],
    penalty_lambda_scaled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return raw-scale parameter covariance, effective df, etc."""

    p = Xs.shape[1]
    eta = Xs @ beta_scaled + (offset if family != "gaussian" else 0.0)
    if family == "gaussian":
        # offset is included in residual target for Gaussian; eta here should
        # be Xs beta only.
        eta = Xs @ beta_scaled
    n = len(y)
    lam_vec = np.asarray(penalty_lambda_scaled, dtype=float)
    if family == "poisson":
        mu = np.exp(np.clip(Xs @ beta_scaled + offset, -30.0, 30.0))
        weights = mu
        info_unpenalized = (Xs * weights[:, None]).T @ Xs
        hessian_b = (Xs * weights[:, None]).T @ Xs + np.diag(lam_vec)
        extra_hessian = 0.0
        extra_count = 0
    elif family in ("nb", "nb2"):
        alpha = float(dispersion if dispersion is not None else 1e-6)
        mu = np.exp(np.clip(Xs @ beta_scaled + offset, -30.0, 30.0))
        weights = mu / (1.0 + alpha * mu)
        info_unpenalized = (Xs * weights[:, None]).T @ Xs
        hessian_b = info_unpenalized + np.diag(lam_vec)
        extra_count = 1
        # scalar second derivative for log_alpha at fixed beta
        la = float(log_disp if log_disp is not None else math.log(alpha))
        eps = 1e-3
        eta_eta = np.clip(Xs @ beta_scaled + offset, -30.0, 30.0)
        def nll_alpha(value: float) -> float:
            if family in ("nb", "nb2"):
                return -float(np.sum(_nb2_logpmf(y, eta_eta, value)))
            return -float(np.sum(_nb1_logpmf(y, eta_eta, value)))
        h_aa = (nll_alpha(la + eps) - 2.0 * nll_alpha(la) + nll_alpha(la - eps)) / (eps * eps)
        extra_hessian = max(float(h_aa), 1e-8)
    elif family == "nb1":
        alpha = float(dispersion if dispersion is not None else 1e-6)
        mu = np.exp(np.clip(Xs @ beta_scaled + offset, -30.0, 30.0))
        weights = mu / (1.0 + alpha)
        info_unpenalized = (Xs * weights[:, None]).T @ Xs
        hessian_b = info_unpenalized + np.diag(lam_vec)
        extra_count = 1
        la = float(log_disp if log_disp is not None else math.log(alpha))
        eps = 1e-3
        eta_eta = np.clip(Xs @ beta_scaled + offset, -30.0, 30.0)
        def nll_alpha1(value: float) -> float:
            return -float(np.sum(_nb1_logpmf(y, eta_eta, value)))
        h_aa = (nll_alpha1(la + eps) - 2.0 * nll_alpha1(la) + nll_alpha1(la - eps)) / (eps * eps)
        extra_hessian = max(float(h_aa), 1e-8)
    elif family == "gaussian":
        s2 = float(dispersion if dispersion is not None else 1.0)
        residual = y - offset - Xs @ beta_scaled
        weights = np.full(n, 1.0 / s2)
        info_unpenalized = (Xs * weights[:, None]).T @ Xs
        hessian_b = info_unpenalized + np.diag(lam_vec)
        extra_count = 1
        sse = float(np.dot(residual, residual))
        extra_hessian = max(0.5 * sse / (s2 * s2), 1e-8)
    else:  # pragma: no cover
        raise ValueError(f"unsupported family {family!r}")

    # Pseudo-inverse for rank-deficient or heavily penalised blocks.
    cov_scaled_b = np.linalg.pinv(hessian_b, rcond=1e-10)
    cov_scaled_b = 0.5 * (cov_scaled_b + cov_scaled_b.T)
    inv_scales = 1.0 / np.maximum(scales, 1e-12)
    cov_b = cov_scaled_b * np.outer(inv_scales, inv_scales)
    cov_b = 0.5 * (cov_b + cov_b.T)

    # Effective degrees of freedom from the penalised information matrix.
    try:
        effective_beta = float(
            np.trace(np.linalg.pinv(hessian_b, rcond=1e-10) @ info_unpenalized)
        )
    except Exception:
        effective_beta = float(np.linalg.matrix_rank(Xs))
    effective_df = max(0.0, effective_beta) + float(extra_count)
    return cov_b, np.asarray(weights, dtype=float), effective_df, np.array([extra_hessian])


def _infer_standard_errors(
    *,
    cov_b: np.ndarray,
    extra_hessian: np.ndarray,
    family: str,
    p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    variances_b = np.diag(cov_b)
    std_b = np.sqrt(np.maximum(variances_b, 0.0))
    if extra_hessian.size and extra_hessian[0] > 0:
        extra_var = 1.0 / float(extra_hessian[0])
        std_extra = math.sqrt(max(extra_var, 0.0))
    else:
        extra_var = 0.0
        std_extra = 0.0
    if family in ("poisson",):
        return std_b, np.array([], dtype=float), np.array([], dtype=float)
    return std_b, np.array([std_extra]), np.array([extra_var])


def _wald_pvalues(estimates: np.ndarray, std_errors: np.ndarray) -> np.ndarray:
    estimates = np.asarray(estimates, dtype=float)
    std_errors = np.asarray(std_errors, dtype=float)
    pvals = np.full(estimates.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(estimates)
        & np.isfinite(std_errors)
        & (std_errors > 0)
    )
    if valid.any():
        z = np.abs(estimates[valid] / std_errors[valid])
        pvals[valid] = 2.0 * stats.norm.sf(z)
    return pvals


def _model_hash(
    *,
    spec: SpatialTemporalSpec,
    family: str,
    design: CompiledDesign,
    outcome_col: str,
    penalty_strength: float,
    penalty_groups: Sequence[str],
) -> str:
    payload = {
        "schema": "spatial_temporal_model_v1",
        "family": family,
        "spec_fingerprint": spec.fingerprint(),
        "design_fingerprint": design.design_fingerprint,
        "schema_fingerprint": design.schema_fingerprint,
        "outcome": outcome_col,
        "offset_kind": design.offset_kind,
        "penalty_strength": float(penalty_strength),
        "penalty_groups": list(penalty_groups),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass
class SpatialTemporalFit:
    """Fitted spatial-temporal model with frozen baseline and inference."""

    family: str
    canonical_family: str
    spec: SpatialTemporalSpec
    outcome_col: str
    design: CompiledDesign
    params: np.ndarray
    param_names: tuple[str, ...]
    covariance: np.ndarray
    std_errors: np.ndarray
    p_values: np.ndarray
    loglik: float
    aic: float
    bic: float
    bic_full_parameters: float
    n_obs: int
    n_parameters: int
    effective_df: float
    dispersion: Optional[float]
    log_dispersion: Optional[float]
    penalty: float
    penalty_strength: float
    regularization: str
    penalty_groups: tuple[str, ...]
    penalized_columns: tuple[str, ...]
    converged: bool
    optimizer_message: str
    iterations: int
    model_hash: str
    selected_form: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    fit_metadata: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def family_canonical(self) -> str:
        return self.canonical_family

    @property
    def baseline(self) -> Mapping[str, Any]:
        return self.design.baseline

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.design.feature_names

    @property
    def feature_terms(self) -> Mapping[str, Mapping[str, Any]]:
        return self.design.feature_terms

    @property
    def fit_summary(self) -> dict[str, Any]:
        return self.to_dict()

    @property
    def estimates(self) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(self.param_names, self.params)
        }

    @property
    def coefficient_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "term": list(self.param_names),
                "estimate": self.params,
                "std_error": self.std_errors,
                "p_value": self.p_values,
                "group": [
                    self.design.feature_terms.get(name, {}).get("group", "dispersion")
                    for name in self.param_names
                ],
                "segment_varying": [
                    bool(
                        self.design.feature_terms.get(name, {}).get(
                            "segment_varying", False
                        )
                    )
                    for name in self.param_names
                ],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "spatial_temporal_fit_v1",
            "family": self.family,
            "canonical_family": self.canonical_family,
            "spec": self.spec.canonical_payload(),
            "spec_fingerprint": self.spec.fingerprint(),
            "outcome": self.outcome_col,
            "model_hash": self.model_hash,
            "params": [float(value) for value in self.params],
            "param_names": list(self.param_names),
            "std_errors": [float(value) for value in self.std_errors],
            "p_values": [
                None if not math.isfinite(float(value)) else float(value)
                for value in self.p_values
            ],
            "loglik": float(self.loglik),
            "aic": float(self.aic),
            "bic": float(self.bic),
            "bic_full_parameters": float(self.bic_full_parameters),
            "n_obs": int(self.n_obs),
            "n_parameters": int(self.n_parameters),
            "effective_df": float(self.effective_df),
            "dispersion": None if self.dispersion is None else float(self.dispersion),
            "log_dispersion": None
            if self.log_dispersion is None
            else float(self.log_dispersion),
            "penalty": float(self.penalty),
            "penalty_strength": float(self.penalty_strength),
            "regularization": self.regularization,
            "penalty_groups": list(self.penalty_groups),
            "penalized_columns": list(self.penalized_columns),
            "converged": bool(self.converged),
            "optimizer_message": self.optimizer_message,
            "iterations": int(self.iterations),
            "selected_form": dict(self.selected_form),
            "design": {
                "feature_names": list(self.design.feature_names),
                "groups": {
                    group: list(members)
                    for group, members in self.design.groups.items()
                },
                "dropped": dict(self.design.dropped),
                "offset_kind": self.design.offset_kind,
                "offset_name": self.design.offset_name,
                "schema_fingerprint": self.design.schema_fingerprint,
                "matrix_fingerprint": self.design.matrix_fingerprint,
                "design_fingerprint": self.design.design_fingerprint,
                "references": dict(self.design.references),
            },
            "fit_metadata": dict(self.fit_metadata),
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _compiled_prediction_design(
        self,
        frame: pd.DataFrame,
        *,
        unseen_level: str,
        unseen_segment: str,
    ) -> CompiledDesign:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        design = compile_design(
            frame,
            self.spec,
            baseline=self.design.baseline,
            fit=False,
            unseen_level=unseen_level,
            unseen_segment=unseen_segment,
            check_rank=False,
        )
        if design.feature_names != self.design.feature_names:
            raise SpatialTemporalDesignError(
                "prediction design columns do not match the frozen training "
                "schema"
            )
        return design

    def _predict_from_design(self, design: CompiledDesign) -> np.ndarray:
        eta = design.matrix @ self.params[: len(self.design.feature_names)]
        if self.canonical_family == "gaussian":
            return eta + design.offset
        return np.exp(np.clip(eta + design.offset, -30.0, 30.0))

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        unseen_level: str = "error",
        unseen_segment: str = "error",
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> np.ndarray:
        """Predict expected responses with frozen baseline validation."""

        _validate_issue_time_arguments(
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
        )
        design = self._compiled_prediction_design(
            frame,
            unseen_level=unseen_level,
            unseen_segment=unseen_segment,
        )
        prediction = self._predict_from_design(design)
        if not np.isfinite(prediction).all():
            raise SpatialTemporalFitError(
                "spatial-temporal prediction produced non-finite values"
            )
        return prediction

    def predict_interval(
        self,
        frame: pd.DataFrame,
        *,
        level: float = 0.90,
        unseen_level: str = "error",
        unseen_segment: str = "error",
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not 0.0 < float(level) < 1.0:
            raise ValueError("level must be between 0 and 1")
        mean = self.predict(
            frame,
            unseen_level=unseen_level,
            unseen_segment=unseen_segment,
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
            target_time=target_time,
        )
        alpha = (1.0 - float(level)) / 2.0
        family = self.canonical_family
        if family == "poisson":
            lower = stats.poisson.ppf(alpha, np.maximum(mean, 0.0))
            upper = stats.poisson.ppf(1.0 - alpha, np.maximum(mean, 0.0))
        elif family in ("nb", "nb2") and self.dispersion is not None:
            size = 1.0 / max(float(self.dispersion), 1e-12)
            mu = np.maximum(mean, 1e-12)
            probability = size / (size + mu)
            lower = stats.nbinom.ppf(alpha, size, probability)
            upper = stats.nbinom.ppf(1.0 - alpha, size, probability)
        elif family == "nb1" and self.dispersion is not None:
            mu = np.maximum(mean, 1e-12)
            size = mu / max(float(self.dispersion), 1e-12)
            probability = 1.0 / (1.0 + float(self.dispersion))
            lower = stats.nbinom.ppf(alpha, size, probability)
            upper = stats.nbinom.ppf(1.0 - alpha, size, probability)
        else:
            sigma = math.sqrt(max(float(self.dispersion or 1.0), 1e-12))
            lower = stats.norm.ppf(alpha, loc=mean, scale=sigma)
            upper = stats.norm.ppf(1.0 - alpha, loc=mean, scale=sigma)
        return (
            np.asarray(np.nan_to_num(lower, nan=0.0), dtype=float),
            np.asarray(np.nan_to_num(upper, nan=0.0), dtype=float),
        )

    def predict_segment_time(
        self,
        frame: pd.DataFrame,
        *,
        unseen_level: str = "error",
        unseen_segment: str = "error",
        forecast_issue_time: Any = None,
        feature_provenance: Any = None,
        target_time: Any = None,
        include_components: bool = True,
        include_metadata: bool = True,
    ) -> pd.DataFrame:
        """Return segment-by-time predictions and link-scale components.

        ``mu``/``predicted_mean`` are on the response scale (count mean for
        Poisson/NB, conditional mean for Gaussian).  ``linear_predictor``
        excludes the typed offset; ``linear_predictor_total`` includes it.
        Component columns are additive on the link scale and sum to
        ``linear_predictor_total``.
        """

        _validate_issue_time_arguments(
            forecast_issue_time=forecast_issue_time,
            feature_provenance=feature_provenance,
        )
        design = self._compiled_prediction_design(
            frame,
            unseen_level=unseen_level,
            unseen_segment=unseen_segment,
        )
        out = frame.reset_index(drop=True).copy()
        beta = self.params[: len(self.design.feature_names)]
        X = design.matrix
        eta = X @ beta
        eta_total = eta + design.offset
        if self.canonical_family == "gaussian":
            mu = eta_total
        else:
            mu = np.exp(np.clip(eta_total, -30.0, 30.0))
        out["predicted_mean"] = mu
        out["mu"] = mu
        outcome_name = str(self.outcome_col)
        if outcome_name and outcome_name.isidentifier():
            out[f"mu_{outcome_name}"] = mu
        out["linear_predictor"] = eta
        out["linear_predictor_total"] = eta_total
        out["offset"] = design.offset
        out["offset_kind"] = self.design.offset_kind
        if include_components:
            group_contributions: dict[str, np.ndarray] = {}
            name_to_index = {
                name: index for index, name in enumerate(self.design.feature_names)
            }
            for group, members in self.design.groups.items():
                contribution = np.zeros(len(out), dtype=float)
                for member in members:
                    index = name_to_index.get(member)
                    if index is not None:
                        contribution = contribution + X[:, index] * beta[index]
                group_contributions[group] = contribution
                out[f"component[{group}]"] = contribution
            out["intercept_component"] = group_contributions.get(
                "intercept", np.zeros(len(out))
            )
            out["spatial_component"] = group_contributions.get(
                "spatial_fixed", np.zeros(len(out))
            )
            out["general_temporal_component"] = group_contributions.get(
                "temporal_shared", np.zeros(len(out))
            )
            out["event_component"] = group_contributions.get(
                "event_shared", np.zeros(len(out))
            )
            out["segment_fixed_component"] = group_contributions.get(
                "segment_fixed", np.zeros(len(out))
            )
            out["segment_temporal_component"] = group_contributions.get(
                "segment_temporal", np.zeros(len(out))
            ) + group_contributions.get("segment_event", np.zeros(len(out)))
            out["interaction_component"] = group_contributions.get(
                "spatial_temporal_interaction", np.zeros(len(out))
            )
        if include_metadata:
            out["model_hash"] = self.model_hash
            out["family"] = self.canonical_family
            out["spec_fingerprint"] = self.spec.fingerprint()
            label = self.selected_form.get("label")
            out["selected_form"] = label if label is not None else ""
        return out

    def group_inference(
        self, *, alpha: float = 0.05
    ) -> dict[str, dict[str, Any]]:
        """Exploratory grouped Wald tests for coefficient groups.

        Dispersion parameters are excluded.  Groups with no retained columns
        are omitted.  The p-value uses a chi-square Wald statistic with the
        group's pseudo-inverse covariance block.
        """

        feature_count = len(self.design.feature_names)
        beta = self.params[:feature_count]
        cov_b = self.covariance[:feature_count, :feature_count]
        reports: dict[str, dict[str, Any]] = {}
        for group, members in self.design.groups.items():
            indices = [
                self.design.feature_names.index(member)
                for member in members
                if member in self.design.feature_names
            ]
            if not indices:
                continue
            b = beta[indices]
            C = cov_b[np.ix_(indices, indices)]
            statistic = float(b @ np.linalg.pinv(C, rcond=1e-10) @ b)
            df = int(len(indices))
            pvalue = float(stats.chi2.sf(max(statistic, 0.0), df)) if df else float("nan")
            wp = self.p_values[indices]
            reports[str(group)] = {
                "statistic": statistic,
                "df": df,
                "p_value": pvalue,
                "significant": bool(pvalue < float(alpha)) if df else False,
                "min_term_p_value": (
                    float(np.nanmin(wp)) if np.isfinite(wp).any() else None
                ),
                "terms": list(members),
            }
        return reports


SpatialTemporalFittedModel = SpatialTemporalFit


def fit_spatial_temporal_model(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: SpatialTemporalSpec,
    *,
    family: str = "poisson",
    exposure_col: Optional[str] = None,
    offset_col: Optional[str] = None,
    include_unit_effects: Optional[bool] = True,
    include_intercept: Optional[bool] = None,
    regularization: str = "none",
    penalty_strength: float = 0.0,
    penalty_groups: Sequence[str] = ("segment_temporal", "segment_event"),
    ridge_penalty: Optional[float] = None,
    l2_penalty: Optional[float] = None,
    max_iter: int = 400,
    tol: float = 1e-10,
    candidate: Optional[Any] = None,
    strict_capabilities: bool = True,
) -> SpatialTemporalFit:
    """Fit one compiled spatial-temporal specification.

    Parameters
    ----------
    family
        ``"poisson"``, ``"nb"``/``"nb2"``, ``"nb1"`` or ``"gaussian"``.
    regularization
        ``"none"`` or ``"ridge"``.  A positive ``penalty_strength`` enables
        ridge penalisation even if ``"none"`` is passed.
    penalty_groups
        Compiled parameter groups penalised by ridge.  Defaults to the
        segment-varying deviation groups ``segment_temporal`` and
        ``segment_event``.  ``"segment_varying"`` and ``"all"`` are accepted.
    """

    if not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    canonical = _canonical_family(family)
    effective_spec = _apply_spec_overrides(
        spec, exposure_col=exposure_col, offset_col=offset_col
    )
    if strict_capabilities:
        validate_capabilities_for_family(effective_spec, canonical)

    reg = str(regularization).strip().lower()
    if reg not in {"none", "ridge"}:
        raise ValueError("regularization must be 'none' or 'ridge'")
    for alias_value in (ridge_penalty, l2_penalty):
        if alias_value is not None:
            penalty_strength = alias_value
            if reg == "none":
                reg = "ridge"
            break
    strength = float(penalty_strength)
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError("penalty_strength must be finite and non-negative")
    if reg == "none" and strength > 0.0:
        reg = "ridge"
    if reg == "none":
        strength = 0.0
    groups = tuple(str(group) for group in penalty_groups)
    if strength > 0.0 and not groups:
        raise ValueError(
            "penalty_groups must be non-empty when penalty_strength > 0"
        )

    effective_spec.validate(frame)
    y = _validate_outcome(frame, outcome_col, canonical)

    design = compile_design(
        frame,
        effective_spec,
        fit=True,
        include_intercept=include_intercept,
        include_unit_effects=include_unit_effects,
    )
    matrix = design.matrix
    if matrix.shape[1] == 0:
        raise SpatialTemporalFitError(
            "compiled design has no columns; cannot fit model"
        )
    penalty_mask, penalized_columns = _penalty_mask(design, groups)
    penalty_strength_vector = np.where(penalty_mask, strength, 0.0)

    # Scale columns for numerical conditioning without changing the fitted
    # model or raw-scale coefficients.
    column_std = np.std(matrix, axis=0)
    scales = np.where(column_std > 1e-12, column_std, 1.0)
    # Keep intercept scale at one for interpretability.
    if "intercept" in design.feature_names:
        intercept_index = design.feature_names.index("intercept")
        scales[intercept_index] = 1.0
    Xs = matrix / scales
    penalty_lambda_scaled = penalty_strength_vector / (scales * scales)

    fit_result = _fit_linear_family(
        canonical,
        Xs,
        y,
        design.offset,
        scales=scales,
        penalty_lambda_scaled=penalty_lambda_scaled,
        max_iter=int(max_iter),
        tol=float(tol),
    )
    beta_scaled = fit_result["beta_scaled"]
    beta_raw = fit_result["beta_raw"]
    cov_b, _weights, effective_df, extra_hessian = _covariance_and_inference(
        family=canonical,
        Xs=Xs,
        y=y,
        offset=design.offset,
        beta_scaled=beta_scaled,
        scales=scales,
        log_disp=fit_result["log_disp"],
        dispersion=fit_result["dispersion"],
        penalty_lambda_scaled=penalty_lambda_scaled,
    )
    std_b, std_extra, _extra_var = _infer_standard_errors(
        cov_b=cov_b,
        extra_hessian=extra_hessian,
        family=canonical,
        p=matrix.shape[1],
    )
    feature_names = tuple(design.feature_names)
    extra_names = tuple(fit_result["extra_names"])
    param_names = feature_names + extra_names
    if extra_names:
        params = np.concatenate([beta_raw, [float(fit_result["log_disp"])]])
        full_cov = np.zeros((len(param_names), len(param_names)), dtype=float)
        full_cov[: len(feature_names), : len(feature_names)] = cov_b
        extra_var = 1.0 / max(float(extra_hessian[0]), 1e-12)
        full_cov[len(feature_names), len(feature_names)] = extra_var
        std_errors = np.concatenate([std_b, std_extra])
        p_values = np.concatenate(
            [_wald_pvalues(beta_raw, std_b), np.array([np.nan])]
        )
    else:
        params = beta_raw.astype(float)
        full_cov = cov_b.astype(float)
        std_errors = std_b.astype(float)
        p_values = _wald_pvalues(beta_raw, std_b)

    loglik = float(fit_result["loglik"])
    penalty = float(fit_result["penalty"])
    objective = -loglik + penalty
    n_obs = int(len(y))
    n_parameters = int(len(params))
    bic = float(math.log(n_obs) * effective_df - 2.0 * loglik)
    bic_full = float(math.log(n_obs) * n_parameters - 2.0 * loglik)
    aic = float(2.0 * effective_df - 2.0 * loglik)
    model_hash = _model_hash(
        spec=effective_spec,
        family=canonical,
        design=design,
        outcome_col=outcome_col,
        penalty_strength=strength,
        penalty_groups=groups,
    )
    selected_form: dict[str, Any]
    if candidate is not None and hasattr(candidate, "selected_form"):
        selected_form = dict(candidate.selected_form)
    elif isinstance(candidate, Mapping):
        selected_form = dict(candidate)
    else:
        selected_form = {
            "label": "static"
            if not design.segment_varying_columns
            and not any(
                group in design.groups
                for group in ("temporal_shared", "event_shared", "segment_temporal")
            )
            else "segment_varying"
            if design.segment_varying_columns
            else "shared",
            "form": (
                "segment_varying"
                if design.segment_varying_columns
                else "shared"
            ),
            "segment_varying": bool(design.segment_varying_columns),
            "spec_fingerprint": effective_spec.fingerprint(),
            "temporal_forms": sorted(
                {
                    term.get("family")
                    for term in design.feature_terms.values()
                    if term.get("group")
                    in ("temporal_shared", "segment_temporal", "event_shared", "segment_event")
                }
            ),
        }
    fit_metadata = {
        "schema": "spatial_temporal_fit_metadata_v1",
        "objective": objective,
        "negative_loglik": -loglik,
        "penalty": penalty,
        "penalty_strength": strength,
        "penalty_groups": list(groups),
        "penalized_columns": list(penalized_columns),
        "effective_df": effective_df,
        "n_parameters": n_parameters,
        "regularization": reg,
        "converged": bool(fit_result["converged"]),
        "optimizer_message": fit_result["message"],
        "iterations": int(fit_result["iterations"]),
        "drop_rank_deficient": dict(design.dropped),
        "offset_kind": design.offset_kind,
        "offset_name": design.offset_name,
        "segment_varying": bool(design.segment_varying_columns),
        "segment_varying_columns": list(design.segment_varying_columns),
        "complexity": {
            "n_features": int(len(design.feature_names)),
            "n_parameters": int(n_parameters),
            "effective_df": float(effective_df),
            "n_penalized": int(len(penalized_columns)),
            "penalty": float(penalty),
        },
        "temporal_forms": sorted(
            {
                term.get("family")
                for term in design.feature_terms.values()
                if term.get("temporal_term") is not None
            }
        ),
        "unsupported_terms": list(
            design.metadata.get("unsupported_terms", [])
        ),
    }
    return SpatialTemporalFit(
        family=str(family),
        canonical_family=canonical,
        spec=effective_spec,
        outcome_col=str(outcome_col),
        design=design,
        params=params,
        param_names=param_names,
        covariance=full_cov,
        std_errors=std_errors,
        p_values=p_values,
        loglik=loglik,
        aic=aic,
        bic=bic,
        bic_full_parameters=bic_full,
        n_obs=n_obs,
        n_parameters=n_parameters,
        effective_df=effective_df,
        dispersion=fit_result["dispersion"],
        log_dispersion=fit_result["log_disp"],
        penalty=penalty,
        penalty_strength=strength,
        regularization=reg,
        penalty_groups=groups,
        penalized_columns=penalized_columns,
        converged=bool(fit_result["converged"]),
        optimizer_message=str(fit_result["message"]),
        iterations=int(fit_result["iterations"]),
        model_hash=model_hash,
        selected_form=MappingProxyType(selected_form),
        fit_metadata=MappingProxyType(fit_metadata),
    )


def fit_segment_temporal_model(
    frame: pd.DataFrame,
    outcome_col: str,
    spec: SpatialTemporalSpec,
    **kwargs: Any,
) -> SpatialTemporalFit:
    """Alias for :func:`fit_spatial_temporal_model`."""

    return fit_spatial_temporal_model(frame, outcome_col, spec, **kwargs)


def validate_prediction_frame(
    model: SpatialTemporalFit,
    frame: pd.DataFrame,
    *,
    unseen_level: str = "error",
    unseen_segment: str = "error",
    forecast_issue_time: Any = None,
    feature_provenance: Any = None,
) -> CompiledDesign:
    """Validate a prediction frame against the fitted training contract."""

    if not isinstance(model, SpatialTemporalFit):
        raise TypeError("model must be a SpatialTemporalFit")
    _validate_issue_time_arguments(
        forecast_issue_time=forecast_issue_time,
        feature_provenance=feature_provenance,
    )
    return model._compiled_prediction_design(
        frame,
        unseen_level=unseen_level,
        unseen_segment=unseen_segment,
    )
