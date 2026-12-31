"""Binomial and beta-binomial models for a share, such as speeding vehicles out of observed vehicles.

``logit(p) = X beta``; ``y`` of ``n`` trials.  The beta-binomial adds a precision ``s``: ``p`` varies between rows as Beta(``p s``, ``(1 - p) s``), so
the variance is ``n p (1 - p) (1 + (n - 1) / (1 + s))``.  Coefficients are fixed; rows without trials carry no information and are left out.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import betaln, digamma, expit, gammaln, xlog1py, xlogy

__all__ = ["SHARE_FAMILIES", "check_trials", "fit_share", "share_deviance", "share_interval", "share_log_pmf"]

SHARE_FAMILIES = ("binomial", "beta_binomial")


def check_trials(y, n, outcome: str = "outcome", trials: str = "trials") -> None:
    y, n = np.asarray(y, float), np.asarray(n, float)
    if not np.isfinite(n).all() or (n < 0).any() or not np.allclose(n, np.round(n)):
        raise ValueError(f"trials column {trials!r} must contain non-negative integers")
    if not np.isfinite(y).all() or (y < 0).any() or not np.allclose(y, np.round(y)):
        raise ValueError(f"outcome column {outcome!r} must contain non-negative integers")
    if (y > n).any():
        raise ValueError(f"outcome {outcome!r} exceeds the trials {trials!r} on {int((y > n).sum())} row(s)")


def share_log_pmf(y, n, p, precision=None) -> np.ndarray:
    y, n, p = np.asarray(y, float), np.asarray(n, float), np.asarray(p, float)
    choose = gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1)
    if precision is None:
        return choose + xlogy(y, p) + xlog1py(n - y, -p)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    a, b = p * precision, (1 - p) * precision
    return choose + betaln(y + a, n - y + b) - betaln(a, b)


def share_deviance(y, n, p) -> float:
    """Binomial deviance, for both families."""
    y, n = np.asarray(y, float), np.asarray(n, float)
    observed = np.divide(y, n, out=np.zeros_like(y), where=n > 0)
    return float(2 * np.sum(share_log_pmf(y, n, observed) - share_log_pmf(y, n, np.clip(p, 1e-12, 1 - 1e-12))))


def share_interval(n, p, level: float = .9, precision=None):
    n, p = np.round(np.asarray(n, float)), np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    tail = (1 - level) / 2
    law = stats.binom(n, p) if precision is None else stats.betabinom(n, p * precision, (1 - p) * precision)
    return tuple(np.where(n > 0, np.nan_to_num(law.ppf(q)), 0.) for q in (tail, 1 - tail))


def _negative(theta, X, y, n, over):
    k = X.shape[1]
    p = np.clip(expit(X @ theta[:k]), 1e-12, 1 - 1e-12)
    if not over:
        return -share_log_pmf(y, n, p).sum(), -(X.T @ (y - n * p))
    s = np.exp(theta[k])
    a, b = p * s, (1 - p) * s
    da, db = digamma(y + a) - digamma(a), digamma(n - y + b) - digamma(b)
    total = digamma(n + s) - digamma(s)
    return -share_log_pmf(y, n, p, s).sum(), -np.append(X.T @ ((da - db) * s * p * (1 - p)), s * np.sum(p * da + (1 - p) * db - total))


def fit_share(X, y, n, family: str = "binomial") -> dict:
    """Maximum likelihood.  ``X`` has the intercept in its first column.  Returns params (then log precision), their covariance, loglik and precision."""
    if family not in SHARE_FAMILIES:
        raise ValueError(f"family must be one of {SHARE_FAMILIES}")
    X, y, n = np.asarray(X, float), np.asarray(y, float), np.asarray(n, float)
    check_trials(y, n)
    X, y, n = X[n > 0], y[n > 0], n[n > 0]
    if not len(y):
        raise ValueError("no row has any trials")
    if not 0 < y.sum() < n.sum():
        raise ValueError("every trial has the same outcome; the share cannot be modelled")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("the design is rank deficient")
    over, k = family == "beta_binomial", X.shape[1]
    centre, scale = X.mean(0), X.std(0)
    centre[0], scale[0] = 0., 1.
    scale = np.where(scale > 0, scale, 1.)
    Z = (X - centre) / scale
    start = np.zeros(k + over)
    start[0] = np.log(y.sum() / (n.sum() - y.sum()))
    bounds = [(-30, 30)] * k
    fit = minimize(_negative, start[:k], args=(Z, y, n, False), jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=1000, ftol=1e-13, gtol=1e-7))
    if over:
        start[:k], start[k] = fit.x, np.log(20.)
        fit = minimize(_negative, start, args=(Z, y, n, True), jac=True, method="L-BFGS-B", bounds=bounds + [(-6, 14)], options=dict(maxiter=1000, ftol=1e-13, gtol=1e-7))
    if np.abs(fit.x[:k]).max() > 29:
        raise RuntimeError("without convergence: a term predicts the outcome perfectly")
    if not fit.success and np.abs(fit.jac).max() > 1e-3 * len(y):
        raise RuntimeError(f"share model stopped without convergence: {fit.message}")
    m, step = len(fit.x), 1e-5
    H = np.array([(_negative(fit.x + step * e, Z, y, n, over)[1] - _negative(fit.x - step * e, Z, y, n, over)[1]) / (2 * step) for e in np.eye(m)])
    A = np.eye(m)                                       # back to the variables' own units
    A[:k, :k] = np.diag(1 / scale)
    A[0, 1:k] = -centre[1:] / scale[1:]
    cov = A @ np.linalg.pinv((H + H.T) / 2) @ A.T
    at_limit = bool(over and fit.x[k] > 13.9)           # no extra variation: the binomial
    return dict(params=A @ fit.x, cov=cov, loglik=-float(fit.fun), precision=float(np.exp(fit.x[k])) if over else None, precision_at_limit=at_limit, n_obs=len(y))
