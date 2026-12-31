"""Count models in which the game effect differs between segments.

``log(mu) = offset + X beta + Z (gamma + d_s)``, ``d_s ~ N(0, diag(sd^2))`` for segment ``s``: ``X`` holds the terms that are common to all segments,
``Z`` the game terms.  Poisson, NB2 (``Var = mu + alpha mu^2``) or NB1 (``Var = mu (1 + alpha)``).

A segment has hundreds of rows, so its integral over ``d_s`` is sharply peaked.  Simulation with a common set of draws rarely hits that peak: the estimates
then move with the number of draws.  The integral is instead approximated by Laplace's method around its mode, which becomes more accurate the more rows a
segment has, and the approximate likelihood is maximised with exact gradients.

The modes also say where each segment lies.  A segment with little data, or one not seen before, stays near the mean of all segments.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, polygamma

__all__ = ["fit_segment_model", "segment_log_mean", "segment_posteriors"]


def _derivatives(y, eta, family, alpha):
    """Of each row: log-likelihood, slope in eta, curvature (minus the second derivative) and the slope of the curvature."""
    mu = np.exp(np.clip(eta, -30, 30))
    if family == "nb" and alpha > 1e-8:
        r, d = 1 / alpha, 1 + alpha * mu
        ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1) - (y + r) * np.log(d) + y * np.log(alpha * mu)
        h = mu * (1 + alpha * y) / d ** 2
        return ll, (y - mu) / d, h, h * (1 - alpha * mu) / d
    if family == "nb1" and alpha > 1e-8:
        m, log1 = mu / alpha, np.log1p(alpha)
        ll = gammaln(y + m) - gammaln(m) - gammaln(y + 1) - m * log1 + y * np.log(alpha / (1 + alpha))
        g = m * (digamma(y + m) - digamma(m) - log1)
        p1, p2 = polygamma(1, m) - polygamma(1, y + m), polygamma(2, m) - polygamma(2, y + m)
        h = m ** 2 * p1 - g
        return ll, g, h, 2 * m ** 2 * p1 + m ** 3 * p2 + h
    return y * eta - mu - gammaln(y + 1), y - mu, mu, mu


class _Segments:
    """Sums by segment."""

    def __init__(self, Z, segments):
        self.Z = np.asarray(Z, float)
        self.names, self.code = np.unique(np.asarray([str(s) for s in segments]), return_inverse=True)
        self.S, self.K = len(self.names), self.Z.shape[1]
        self.ZZ = self.Z[:, :, None] * self.Z[:, None, :]

    def total(self, v):
        flat = v.reshape(len(v), -1)
        return np.column_stack([np.bincount(self.code, c, self.S) for c in flat.T]).reshape(self.S, *v.shape[1:])

    def modes(self, y, eta, sd, family, alpha, start=None, max_iter=200):
        """Mode of every segment's deviation, the matrix H of minus second derivatives there, and the row derivatives."""
        prior, d = 1 / np.asarray(sd, float) ** 2, np.zeros((self.S, self.K)) if start is None else start.copy()

        def value(d):
            parts = _derivatives(y, eta + np.einsum("ij,ij->i", self.Z, d[self.code]), family, alpha)
            return self.total(parts[0]) - (d ** 2 * prior).sum(1) / 2, parts
        now, parts = value(d)
        for _ in range(max_iter):
            slope = self.total(parts[1][:, None] * self.Z) - d * prior
            H = self.total(np.maximum(parts[2], 0)[:, None, None] * self.ZZ) + np.diag(prior)
            step = np.linalg.solve(H, slope[:, :, None])[:, :, 0]
            if np.abs(step * slope).sum(1).max() < 1e-12:
                break
            size = np.ones(self.S)
            while True:                                 # halve the step of a segment until its value no longer falls
                new, trial = value(d + size[:, None] * step)
                worse = new < now - 1e-9 * (1 + np.abs(now))
                if not worse.any() or size.min() < 1e-8:
                    break
                size[worse] /= 2
            d, now, parts = d + size[:, None] * step, new, trial
        H = self.total(parts[2][:, None, None] * self.ZZ) + np.diag(prior)
        return d, H, now, parts


def _laplace(theta, y, offset, F, seg, family, memory):
    """Log marginal likelihood and its gradient.  theta: coefficients of F = [X, Z], log SDs, log alpha (NB only)."""
    p, K = F.shape[1], seg.K
    sd, over = np.exp(theta[p:p + K]), family != "poisson"

    def evaluate(log_alpha):
        d, H, value, parts = seg.modes(y, offset + F @ theta[:p], sd, family, np.exp(log_alpha) if over else 0., memory.get("d"))
        sign, logdet = np.linalg.slogdet(H)
        if (sign <= 0).any() or not np.isfinite(value).all():
            return -np.inf, d, H, parts
        return value.sum() - seg.S * theta[p:p + K].sum() - logdet.sum() / 2, d, H, parts
    ll, d, H, (_, g, h, dh) = evaluate(theta[-1])
    if not np.isfinite(ll):
        return -np.inf, np.zeros(len(theta))
    memory["d"] = d
    V, Z = np.linalg.inv(H), seg.Z
    q = np.einsum("ij,ijk,ik->i", Z, V[seg.code], Z)
    c = np.einsum("sjk,sk->sj", V, seg.total((q * dh)[:, None] * Z))
    v = q * dh - h * np.einsum("ij,ij->i", Z, c[seg.code])          # the mode moves with the parameters as well
    out = np.empty(len(theta))
    out[:p] = F.T @ (g - v / 2)
    out[p:p + K] = (d ** 2 / sd ** 2 - 1 + np.einsum("sjj->sj", V) / sd ** 2 - c * d / sd ** 2).sum(0)
    if over:
        out[-1] = (evaluate(theta[-1] + 1e-4)[0] - evaluate(theta[-1] - 1e-4)[0]) / 2e-4
    return ll, out


def fit_segment_model(y, offset, X, Z, segments, family="poisson") -> dict:
    """Maximise the approximate marginal likelihood.  ``X`` has the intercept in its first column.

    Returns ``params`` (coefficients of X, means of Z, log SDs, log alpha), their covariance, ``loglik`` and ``segment_effects``
    (``{segment: (mode, covariance)}``)."""
    if family not in ("poisson", "nb", "nb1"):
        raise ValueError("family must be 'poisson', 'nb' or 'nb1'")
    y, offset, X, seg = np.asarray(y, float), np.asarray(offset, float), np.asarray(X, float), _Segments(Z, segments)
    if seg.S < 2:
        raise ValueError("effects that differ between segments need at least two segments")
    centre, scale = X.mean(0), X.std(0)
    centre[0], scale[0] = 0., 1.
    scale = np.where(scale > 0, scale, 1.)
    F, p, K, over = np.column_stack([(X - centre) / scale, seg.Z]), X.shape[1] + seg.K, seg.K, family != "poisson"
    if np.linalg.matrix_rank(F) < p:
        raise ValueError("the design is rank deficient")
    memory, n = {}, len(y)

    def objective(theta):
        ll, slope = _laplace(theta, y, offset, F, seg, family, memory)
        return (-ll / n, -slope / n) if np.isfinite(ll) else (1e10, np.zeros(len(theta)))
    start = np.concatenate([np.zeros(p), np.full(K, np.log(.3)), [np.log(.1)] * over])
    start[0] = np.log(max(y.sum(), .5) / np.exp(offset).sum())
    # Below an SD of 0.001 segments do not differ; there the likelihood is flat.
    bounds = [(-30, 30)] * p + [(np.log(1e-3), np.log(20))] * K + [(-12, 6)] * over
    fit = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500, ftol=1e-12, gtol=1e-7))
    free = [i for i, (lo, hi) in enumerate(bounds) if lo + 1e-6 < fit.x[i] < hi - 1e-6]
    if fit.fun >= 1e9 or np.abs(np.asarray(fit.jac)[free]).max(initial=0) > 1e-3:
        raise RuntimeError(f"segment model stopped without convergence: {fit.message}")
    m, step = len(start), 1e-4
    H = np.array([(objective(fit.x + step * e)[1] - objective(fit.x - step * e)[1]) * n / (2 * step) for e in np.eye(m)[free]])[:, free]
    A, k, cov = np.eye(m), X.shape[1], np.zeros((m, m))
    cov[np.ix_(free, free)] = np.linalg.pinv((H + H.T) / 2)
    A[:k, :k] = np.diag(1 / scale)
    A[0, 1:k] = -centre[1:] / scale[1:]
    alpha = float(np.exp(fit.x[-1])) if over else 0.
    d, H, *_ = seg.modes(y, offset + F @ fit.x[:p], np.exp(fit.x[p:p + K]), family, alpha)
    return dict(params=A @ fit.x, cov=A @ cov @ A.T, loglik=-float(fit.fun) * n, segment_effects=dict(zip(seg.names, zip(d, np.linalg.inv(H)))))


def segment_posteriors(y, eta, Z, segments, sd, family="poisson", alpha=0.) -> dict:
    """Deviations from the mean coefficients: ``{segment: (mode, covariance)}``.  ``eta`` is the linear predictor at the means, with the offset."""
    seg = _Segments(Z, segments)
    d, H, *_ = seg.modes(np.asarray(y, float), np.asarray(eta, float), sd, family, alpha)
    return dict(zip(seg.names, zip(d, np.linalg.inv(H))))


def segment_log_mean(Z, segments, posteriors, sd) -> np.ndarray:
    """``log E[exp(Z d)]`` with ``d`` the deviation of each row's segment; the prior for segments without a posterior."""
    Z = np.asarray(Z, float)
    names, code = np.unique(np.asarray([str(s) for s in segments]), return_inverse=True)
    unseen = np.zeros(Z.shape[1]), np.diag(np.asarray(sd, float) ** 2)
    parts = [posteriors.get(s, unseen) for s in names]
    d, V = np.array([p[0] for p in parts]), np.array([p[1] for p in parts])
    return np.einsum("ij,ij->i", Z, d[code]) + np.einsum("ij,ijk,ik->i", Z, V[code], Z) / 2
