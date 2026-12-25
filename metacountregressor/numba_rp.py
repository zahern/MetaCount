"""Numba count engine: fixed + RP (independent/correlated/grouped) + ZI + GSE + LC.

Single-class parameter layout (flat vector, mirrors
``main_hpc.build_base_index`` order)::

    [beta_f (Kf),
     beta_zi (Kzi, iff zero-inflated),
     mean_cor (Kc), chol (Kc*(Kc+1)//2, tril row-major, exp on diagonal),
     mean_ind (Kr), sd_raw (Kr, softplus),
     mean_g (Kg), sd_raw_g (Kg, softplus),
     gamma (Kh*Ktot), gamma_var (Kv*Ktot),
     gamma_gse (Ktot, iff GSE scores supplied),
    log_alpha? (1 iff NB)]

``Ktot = Kc + Kr`` (correlated block first, as in JAX shift slicing).
Hetero shifts are means over a site's observed years. Variance shifts rescale
each coefficient of each site, for correlated coefficients the whole Cholesky
row, as in ``main_hpc.build_eta``. The correlated Cholesky factor is stored in
units of ``ln 2``: the covariance of the coefficients is ``ln(2)**2 * L L'``.

Deviations from JAX (deliberate, documented):
    * Random-effect scale transforms remain Numba-local, but NB dispersion
        uses the same ``exp(log_alpha)`` coordinate as the JAX engines.
  * Grouped coefficients carry no hetero mean/var shifts (JAX's grouped
    var-shift block is dimensionally incoherent; means are unshifted there).
  * ``gse_scores`` rows must follow ``df`` sorted by ``id_col``.

``params`` and ``param_names`` of a fit are these raw values.  ``estimates``
holds the same model on its natural scale (SDs, dispersion and Cholesky factor
as such, not their raw transforms); ``summary`` adds standard errors and the
mean and SD of each random coefficient, and ``predict`` gives expected counts.

Latent-class layout: ``[theta_1..theta_C, gamma_1..gamma_{C-1}]`` with
jagged per-class outcome blocks (reduced ``Kf_c`` when ``class_fixed``
subsets are given) and ``(1 + len(cols_c))`` membership params per
non-reference class (intercept + slopes), matching ``main_hpc_lc_patch``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc

try:
    from .panel_means import group_mean, panel_mean
except ImportError:
    from panel_means import group_mean, panel_mean
try:
    from .random_distributions import DIST_CODES, split_term
except ImportError:  # flat import fallback
    from random_distributions import DIST_CODES, split_term
try:
    from .search_errors import expected_failure
except ImportError:  # flat import fallback
    from search_errors import expected_failure

try:
    from numba import njit, prange
except (ImportError, OSError) as exc:  # pragma: no cover - optional/native guard
    expected_failure(exc, context="loading Numba for engine='numba-rp'", dependency="numba")
    raise

CODE_DISTS = {v: k for k, v in DIST_CODES.items()}
_SQRT2 = math.sqrt(2.0)
_LN2 = 0.6931471805599453  # unit of the correlated Cholesky factor


@njit(cache=True)
def _softplus(value):
    if value > 30.0:
        return value
    if value < -30.0:
        return math.exp(value)
    return math.log1p(math.exp(value))


@njit(cache=True)
def _nb2_alpha(log_alpha):
    """Stable exp(log-alpha) transform shared by the NB2 engines."""
    if log_alpha < -12.0:
        log_alpha = -12.0
    elif log_alpha > 12.0:
        log_alpha = 12.0
    return math.exp(log_alpha)


@njit(cache=True)
def _sigmoid(value):
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    e = math.exp(value)
    return e / (1.0 + e)


@njit(cache=True)
def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / _SQRT2))


@njit(cache=True)
def _triangular_inv_cdf(u):
    """Symmetric triangular distribution on [-1, 1], as in ``main_hpc``."""
    if u < 0.5:
        return -1.0 + math.sqrt(2.0 * u)
    return 1.0 - math.sqrt(2.0 * (1.0 - u))


@njit(cache=True)
def _norm_inv_cdf(p):
    """Standard normal quantile, Wichura's AS 241 (relative error ~1e-16)."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r
                         + 67265.770927008700853) * r + 45921.953931549871457) * r
                       + 13731.693765509461125) * r + 1971.5909503065514427) * r
                     + 133.14166789178437745) * r + 3.387132872796366608) / (
                   ((((((5226.495278852854561 * r + 28729.085735721942674) * r
                        + 39307.89580009271061) * r + 21213.794301586595867) * r
                      + 5394.1960214247511077) * r + 687.1870074920579083) * r
                    + 42.313330701600911252) * r + 1.0)
    r = p if q < 0.0 else 1.0 - p
    if r <= 0.0:
        return -math.inf if q < 0.0 else math.inf
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r -= 1.6
        value = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r
                      + 0.24178072517745061177) * r + 1.27045825245236838258) * r
                    + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                  + 4.6303378461565452959) * r + 1.42343711074968357734) / (
                 (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r
                       + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
                     + 0.68976733498510000455) * r + 1.6763848301838038494) * r
                   + 2.05319162663775882187) * r + 1.0))
    else:
        r -= 5.0
        value = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r
                      + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
                    + 0.29656057182850489123) * r + 1.7848265399172913358) * r
                  + 5.4637849111641143699) * r + 6.6579046435011037772) / (
                 (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r
                       + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
                     + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
                   + 0.59983220655588793769) * r + 1.0))
    return -value if q < 0.0 else value


@njit(cache=True)
def _tail_correction(t):
    return math.log(t) - math.log1p(-1.0 / t**2 + 3.0 / t**4 - 15.0 / t**6)


@njit(cache=True)
def _truncated_normal(mean, scale, z):
    """``random_distributions.truncated_normal`` for one draw."""
    ratio = mean / scale
    upper = 0.5 * math.erfc(z / _SQRT2)
    if ratio < -20.0:
        a = -ratio
        target = -math.log(upper) + _tail_correction(a)
        t = math.sqrt(a * a + 2.0 * (target - _tail_correction(a)))
        for _ in range(3):
            t = math.sqrt(a * a + 2.0 * (target - _tail_correction(t)))
        return scale * 2.0 * (target - _tail_correction(t)) / (t + a)
    above = 0.5 * math.erfc(-ratio / _SQRT2)
    lower = 0.5 * math.erfc(ratio / _SQRT2) + above * 0.5 * math.erfc(-z / _SQRT2)
    q = _norm_inv_cdf(lower) if lower < 0.5 else -_norm_inv_cdf(above * upper)
    return max(mean + scale * q, 0.0)


@njit(cache=True)
def _coefficient(code, linear, mean, scale, z):
    """One random coefficient; ``linear`` is the untransformed normal draw.

    ``z`` is standard normal and ``scale`` the marginal scale of the
    coefficient, also when it is correlated with others.
    """
    if code == 1:
        return math.exp(linear)
    if code == 4:  # neglognormal (strictly negative site effects)
        return -math.exp(linear)
    if code == 2:
        return mean + scale * _triangular_inv_cdf(_norm_cdf(z))
    if code == 3:
        return mean + scale * (2.0 * _norm_cdf(z) - 1.0)
    if code == 5:
        return _truncated_normal(mean, scale, z)
    return linear


@njit(cache=True)
def _logaddexp(left, right):
    if left >= right:
        return left + math.log1p(math.exp(right - left))
    return right + math.log1p(math.exp(left - right))


# Site draws used inside each group draw; the same cap as the JAX engine.
_NESTED_INNER_DRAWS = 64


@njit(cache=True, parallel=True)
def _rp_ll_ind_core(params, Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi,
                    y, mask, offset, draws_i, draws_c, draws_g, gid,
                    Xhg_m, dist_i, dist_c, dist_g, has_zi, is_nb, out):
    """Site log-likelihoods at each group draw (parallel over N).

    All float64 contiguous; ``gid`` int64 (N,); dist codes int64; ``out``
    (N, D) receives the log-likelihood of each site given each group draw,
    with the site's own random coefficients integrated out over S draws.
    D and S come from ``_draw_counts``; D = 1 without grouped coefficients.
    Sites in a group share the draw, so combine them with ``_total_loglik``,
    not by averaging over draws for each site. Shapes: Xf (N,P,Kf), Xi (N,P,Kr),
    Xc (N,P,Kc), Xg (N,P,Kg), Xh_m (N,Kh), Xhv_m (N,Kv), Gm (N,Ktot-or-0),
    Xhg_m (N,Kh-or-0) the helpers averaged over the site's group, for Xg,
    Xzi (N,P,Kzi), y/mask/offset (N,P), draws_* (N,K,R) / (G,Kg,R).
    """
    N = Xf.shape[0]
    P = Xf.shape[1]
    Kf = Xf.shape[2]
    Kr = Xi.shape[2]
    Kc = Xc.shape[2]
    Kg = Xg.shape[2]
    Kh = Xh_m.shape[1]
    Kv = Xhv_m.shape[1]
    Khg = Xhg_m.shape[1]
    Ks = Gm.shape[1]
    Kz = Xzi.shape[2]
    Ktot = Kc + Kr
    D = out.shape[1]
    if Ktot == 0:
        S = 1
    else:
        S = draws_i.shape[2] if Kr > 0 else draws_c.shape[2]
        if Kg > 0:
            S = min(S, _NESTED_INNER_DRAWS)

    idx = Kf
    zi_off = idx
    idx += Kz
    mean_cor_off = idx
    idx += Kc
    chol_off = idx
    idx += Kc * (Kc + 1) // 2
    mean_ind_off = idx
    idx += Kr
    sd_off = idx
    idx += Kr
    mean_g_off = idx
    idx += Kg
    sd_g_off = idx
    idx += Kg
    gamma_off = idx
    idx += Kh * Ktot
    gamma_var_off = idx
    idx += Kv * Ktot
    gamma_g_off = idx
    idx += Khg * Kg
    gse_off = idx
    idx += Ktot if Ks > 0 else 0
    log_alpha = 0.0
    if is_nb:
        log_alpha = params[idx]

    alpha = 0.0
    inv_alpha = 0.0
    log_inv_alpha = 0.0
    if is_nb:
        alpha = _nb2_alpha(log_alpha)
        inv_alpha = 1.0 / alpha
        log_inv_alpha = math.log(inv_alpha)

    # Marginal SD of each correlated coefficient before heterogeneity.
    sd_cor = np.empty(Kc, dtype=np.float64)
    for k in range(Kc):
        row = k * (k + 1) // 2
        s = math.exp(params[chol_off + row + k]) ** 2
        for j in range(k):
            s += params[chol_off + row + j] ** 2
        sd_cor[k] = math.sqrt(s)

    logS = math.log(float(S)) if S > 1 else 0.0
    for n in prange(N):
        fixed = np.empty(P, dtype=np.float64)
        zero = np.zeros(P, dtype=np.float64)
        site = np.empty((P, S), dtype=np.float64)
        # Variance heterogeneity rescales each coefficient of this site by
        # exp(omega' w_n); the correlations stay common to all sites.
        het = np.empty(Ktot, dtype=np.float64)
        for k in range(Ktot):
            s = 0.0
            for j in range(Kv):
                s += Xhv_m[n, j] * params[gamma_var_off + j * Ktot + k]
            het[k] = math.exp(min(max(s, -12.0), 6.0))
        for p in range(P):
            if mask[n, p] == 0.0:
                continue
            if has_zi:
                s = 0.0
                for k in range(Kz):
                    s += Xzi[n, p, k] * params[zi_off + k]
                zero[p] = _sigmoid(s)
            eta = offset[n, p]
            for k in range(Kf):
                eta += Xf[n, p, k] * params[k]
            fixed[p] = eta
            for q in range(S):
                eta = 0.0
                for k in range(Kc):
                    m = params[mean_cor_off + k]
                    for j in range(Kh):
                        m += Xh_m[n, j] * params[gamma_off + j * Ktot + k]
                    if Ks > 0:
                        m += Gm[n, k] * params[gse_off + k]
                    z = 0.0
                    for j in range(k + 1):
                        flat = k * (k + 1) // 2 + j
                        if j == k:
                            z += math.exp(params[chol_off + flat]) * draws_c[n, j, q]
                        else:
                            z += params[chol_off + flat] * draws_c[n, j, q]
                    s = _LN2 * het[k]
                    eta += Xc[n, p, k] * _coefficient(
                        dist_c[k], m + s * z, m, s * sd_cor[k], z / sd_cor[k])
                for k in range(Kr):
                    kk = Kc + k
                    m = params[mean_ind_off + k]
                    for j in range(Kh):
                        m += Xh_m[n, j] * params[gamma_off + j * Ktot + kk]
                    if Ks > 0:
                        m += Gm[n, kk] * params[gse_off + kk]
                    s = _softplus(params[sd_off + k]) * het[kk]
                    z = draws_i[n, k, q]
                    eta += Xi[n, p, k] * _coefficient(
                        dist_i[k], m + s * z, m, s, z)
                site[p, q] = eta
        mean_g = np.empty(Kg, dtype=np.float64)
        for k in range(Kg):
            m = params[mean_g_off + k]
            for j in range(Khg):
                m += Xhg_m[n, j] * params[gamma_g_off + j * Kg + k]
            mean_g[k] = m
        for r in range(D):
            shared = np.zeros(P, dtype=np.float64)
            if Kg > 0:
                g = gid[n]
                for p in range(P):
                    eta = 0.0
                    for k in range(Kg):
                        m = mean_g[k]
                        s = _softplus(params[sd_g_off + k])
                        z = draws_g[g, k, r]
                        eta += Xg[n, p, k] * _coefficient(
                            dist_g[k], m + s * z, m, s, z)
                    shared[p] = eta
            run_max = -1e300
            run_sum = 0.0
            for q in range(S):
                ll_sum = 0.0
                for p in range(P):
                    if mask[n, p] == 0.0:
                        continue
                    pi = zero[p]
                    eta = fixed[p] + shared[p] + site[p, q]
                    if eta > 25.0:
                        eta = 25.0
                    elif eta < -25.0:
                        eta = -25.0
                    ynp = y[n, p]
                    if is_nb:
                        log_denom = _logaddexp(log_inv_alpha, eta)
                        ll_c = (
                            math.lgamma(ynp + inv_alpha)
                            - math.lgamma(inv_alpha)
                            - math.lgamma(ynp + 1.0)
                            + inv_alpha * (log_inv_alpha - log_denom)
                            + ynp * (eta - log_denom)
                        )
                        if has_zi:
                            f0 = math.exp(inv_alpha * (log_inv_alpha - log_denom))
                        else:
                            f0 = 0.0
                    else:
                        mu = math.exp(eta)
                        ll_c = ynp * eta - mu - math.lgamma(ynp + 1.0)
                        if has_zi:
                            f0 = math.exp(-mu)
                        else:
                            f0 = 0.0
                    if has_zi:
                        if ynp == 0.0:
                            ll_sum += math.log(pi + (1.0 - pi) * f0 + 1e-12)
                        else:
                            ll_sum += math.log(1.0 - pi + 1e-12) + ll_c
                    else:
                        ll_sum += ll_c
                if ll_sum > run_max:
                    run_sum = run_sum * math.exp(run_max - ll_sum) + 1.0
                    run_max = ll_sum
                else:
                    run_sum += math.exp(ll_sum - run_max)
            out[n, r] = run_max + math.log(run_sum) - logS


def _draw_counts(Xi, Xc, Xg, draws_g):
    """(N, D) shape of the core's output; D is the number of group draws."""
    return Xg.shape[0], (draws_g.shape[2] if Xg.shape[2] > 0 else 1)


def _logsumexp(values, axis):
    top = values.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis) + np.log(np.exp(values - top).sum(axis=axis))


def _logmeanexp(values):
    return _logsumexp(values, 1) - math.log(values.shape[1])


def _group_sums(ll, gid, n_groups):
    out = np.zeros((n_groups, ll.shape[1]), dtype=np.float64)
    np.add.at(out, gid, ll)
    return out


def _total_loglik(ll, gid, n_groups, weights=None):
    """Log-likelihood of the data from the core's (N, D) output.

    ``weights`` gives the weighted sums of the EM steps instead: (N, D) weights
    apply to each group draw, (N,) weights to each site's own marginal.
    """
    if weights is not None:
        if weights.ndim == 1:
            return float(np.dot(weights, _logmeanexp(ll)))
        return float(np.sum(weights * ll))
    if ll.shape[1] == 1:
        return float(np.sum(ll))
    return float(np.sum(_logmeanexp(_group_sums(ll, gid, n_groups))))


def _core_sum(params, arr, is_nb, has_zi=False, weights=None, out=None):
    """NLL from the parallel core (sums, optionally weighted, ``out``)."""
    (Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask, offset,
     draws_i, draws_c, draws_g, gid, Xhg_m, dist_i, dist_c, dist_g) = arr
    params = np.ascontiguousarray(params, dtype=np.float64)
    if out is None:
        out = np.empty(_draw_counts(Xi, Xc, Xg, draws_g), dtype=np.float64)
    _rp_ll_ind_core(params, Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask,
                    offset, draws_i, draws_c, draws_g, gid, Xhg_m,
                    dist_i, dist_c, dist_g, bool(has_zi), bool(is_nb), out)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
    return -_total_loglik(out, gid, draws_g.shape[0], weights)


def _rp_full_nll(params, Xf, Xr_ind, Xr_cor, Xh_mean, Xhv_mean, y, mask,
                 offset, draws_ind, draws_cor, dist_ind, dist_cor, is_nb):
    """Extended likelihood entry point (independent + correlated + hetero).

    ``Xh_mean``/``Xhv_mean`` are (N,Kh)/(N,Kv) panel means. Delegates to the
    parallel core with empty grouped/ZI/GSE blocks.
    """
    N, P = Xf.shape[0], Xf.shape[1]
    arr = (np.ascontiguousarray(Xf), np.ascontiguousarray(Xr_ind),
           np.ascontiguousarray(Xr_cor),
           np.zeros((N, P, 0), dtype=np.float64),
           np.ascontiguousarray(Xh_mean), np.ascontiguousarray(Xhv_mean),
           np.zeros((N, 0), dtype=np.float64),
           np.zeros((N, P, 0), dtype=np.float64),
           np.ascontiguousarray(y), np.ascontiguousarray(mask),
           np.ascontiguousarray(offset), np.ascontiguousarray(draws_ind),
           np.ascontiguousarray(draws_cor),
           np.zeros((1, 0, draws_ind.shape[2] if Xr_ind.shape[2] > 0 else 1),
                    dtype=np.float64),
           np.zeros(N, dtype=np.int64), np.zeros((N, 0), dtype=np.float64),
           np.ascontiguousarray(dist_ind, dtype=np.int64),
           np.ascontiguousarray(dist_cor, dtype=np.int64),
           np.zeros((0,), dtype=np.int64))
    return _core_sum(params, arr, is_nb)


def _rp_nll(params, Xf, Xr, Xh, Xh_var, y, mask, offset,
            draws, dist_codes, is_nb):
    """Backward-compatible independent-only entry point (Phase-1 signature)."""
    N = Xf.shape[0]
    Kh = Xh.shape[2]
    Kv = Xh_var.shape[2]
    if Kh > 0:
        Xh_mean = np.ascontiguousarray(panel_mean(Xh, mask))
    else:
        Xh_mean = np.zeros((N, 0), dtype=np.float64)
    if Kv > 0:
        Xhv_mean = np.ascontiguousarray(panel_mean(Xh_var, mask))
    else:
        Xhv_mean = np.zeros((N, 0), dtype=np.float64)
    return _rp_full_nll(params, Xf, Xr,
                        np.zeros((N, Xf.shape[1], 0), dtype=np.float64),
                        Xh_mean, Xhv_mean, y, mask, offset, draws,
                        np.zeros((N, 0, draws.shape[2] if Xr.shape[2] > 0 else 1),
                                 dtype=np.float64),
                        np.ascontiguousarray(dist_codes, dtype=np.int64),
                        np.zeros((0,), dtype=np.int64), is_nb)


def _report():
    try:
        from . import parameter_report
    except ImportError:
        import parameter_report
    return parameter_report


# ---------------------------------------------------------------------------
# Python-side helpers (draws, panel, spec)
# ---------------------------------------------------------------------------

def _decode_distribution(code, allowed):
    allowed = list(allowed)
    if len(allowed) == 1:
        return allowed[0]
    return allowed[int(code) % len(allowed)]


def generate_normal_draws(N, Kr, R, seed=42, method="halton"):
    """Return (N, Kr, R) float64 standard-normal draws (matches JAX layout)."""
    if Kr <= 0:
        return np.zeros((N, 0, R), dtype=np.float64)
    total = int(N) * int(R)
    if str(method).lower() == "sobol":
        import math as _math

        sampler = qmc.Sobol(d=int(Kr), scramble=True, seed=int(seed))
        k = _math.ceil(_math.log2(max(total, 2)))
        try:
            u = sampler.random_base2(k)[:total]
        except (AttributeError, TypeError):
            u = sampler.random(total)
    else:
        sampler = qmc.Halton(d=int(Kr), scramble=False, seed=int(seed))
        sampler.fast_forward(50)
        u = sampler.random(total)
    u = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1 - 1e-12)
    z = norm.ppf(u).reshape(int(N), int(R), int(Kr)).swapaxes(1, 2)
    return np.ascontiguousarray(z, dtype=np.float64)


def _num_col(df, col, n):
    if col not in df.columns:
        return np.zeros(n, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(np.isfinite(v), v, 0.0)


def _log_softmax_rows(logits):
    m = logits.max(axis=1, keepdims=True)
    return logits - m - np.log(np.exp(logits - m).sum(axis=1, keepdims=True))


def numeric_hessian_se(objective, params, h=1e-5):
    """Ridge-regularised SEs from a central-difference Hessian (JAX-mirror).

    Returns ``(se, cov, hess)``; inversion follows
    ``main_hpc.compute_standard_errors`` (eigendecomposition, ridge
    ``clip(max|ev|*1e-6, 1e-12, 1e-4)``).
    """
    x = np.asarray(params, dtype=float).copy()
    P = x.size
    f0 = float(objective(x))
    if not np.isfinite(f0):
        raise ValueError("objective not finite at params")
    H = np.zeros((P, P), dtype=float)
    fp = np.empty(P)
    fm = np.empty(P)
    for i in range(P):
        d = np.zeros(P)
        d[i] = h
        fp[i] = float(objective(x + d))
        fm[i] = float(objective(x - d))
    H[np.diag_indices(P)] = (fp - 2.0 * f0 + fm) / (h * h)
    for i in range(P):
        for j in range(i + 1, P):
            di = np.zeros(P)
            dj = np.zeros(P)
            di[i] = h
            dj[j] = h
            fpp = float(objective(x + di + dj))
            fpm = float(objective(x + di - dj))
            fmp = float(objective(x - di + dj))
            fmm = float(objective(x - di - dj))
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h * h)
    H = np.where(np.isfinite(H), H, 0.0)
    H = 0.5 * (H + H.T)
    try:
        vals, vecs = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        return np.full(P, np.nan), np.full((P, P), np.nan), H
    max_ev = float(np.max(np.abs(vals)))
    if not np.isfinite(max_ev) or max_ev <= 0:
        return np.full(P, np.nan), np.full((P, P), np.nan), H
    ridge = float(np.clip(max_ev * 1e-6, 1e-12, 1e-4))
    cov = (vecs * (1.0 / (vals + ridge))) @ vecs.T
    var = np.diag(cov)
    var = np.where(var > 0, var, 1.0 / ridge)
    return np.sqrt(var), cov, H


class NumbaRandomCountEvaluator:
    """Numba search evaluator: fixed + RP (ind/cor/grouped) + ZI + GSE (single class)."""

    SUPPORTED_ROLES = (0, 1, 2, 3, 4, 5, 6, 9)

    def __init__(self, df, id_col, y_col, all_variables, allowed_roles,
                 allowed_distributions, mode="single", group_id_col=None,
                 offset_col=None, R=100, draw_method="halton",
                 max_latent_classes=1, seed=42, **_kwargs):
        if mode != "single":
            raise ValueError("numba-rp supports mode='single' only")
        if int(max_latent_classes) != 1:
            raise ValueError("numba-rp supports one latent class only")
        self.id_col = id_col
        self.y_col = y_col
        self.group_id_col = group_id_col
        self.vars = list(all_variables)
        self.mode = mode
        self.offset_col = offset_col
        self.R = int(R)
        self.draw_method = draw_method
        self.seed = int(seed)
        self.allowed_distributions = dict(allowed_distributions or {})
        self.allowed_roles = {}
        for var in self.vars:
            base = list(allowed_roles.get(var, [0, 1, 2]))
            filt = [r for r in base if r in self.SUPPORTED_ROLES]
            self.allowed_roles[var] = filt or [0]
        self.cache = {}
        self._array_cache = {}
        self._array_cache_max = 64
        self._fit_cache = {}
        self._fit_cache_max = 256
        self._last_fit = None
        self.df_train = df.reset_index(drop=True).copy()
        self._row_labels = df.index
        if group_id_col is not None and group_id_col not in self.df_train.columns:
            raise ValueError(f"group_id_col {group_id_col!r} not in dataframe")
        resp = pd.to_numeric(self.df_train[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if np.any(resp < 0):
            raise ValueError("Numba RP evaluator requires non-negative responses")
        self._mean_response = float(np.mean(resp)) if len(resp) else 1.0

    # -- spec --
    def build_spec(self, decision):
        decision = np.asarray(decision, dtype=int).reshape(-1)
        D = len(self.vars)
        if len(decision) < 2 * D + 1:
            return None
        roles = decision[:D]
        dists = decision[D:2 * D]
        use_nb = int(decision[2 * D]) % 2 == 1
        fixed, rdm_ind, rdm_cor, grouped = [], [], [], []
        hetero, hetero_var, zi = [], [], []
        for i, var in enumerate(self.vars):
            role = int(roles[i])
            if role not in self.allowed_roles.get(var, [0]):
                return None
            if role == 0:
                continue
            if role == 1:
                fixed.append(var)
            elif role == 2:
                dist = _decode_distribution(dists[i], self.allowed_distributions.get(var, ["normal"]))
                rdm_ind.append(f"{var}:{dist}")
            elif role == 3:
                dist = _decode_distribution(dists[i], self.allowed_distributions.get(var, ["normal"]))
                rdm_cor.append(f"{var}:{dist}")
            elif role == 4:
                dist = _decode_distribution(dists[i], self.allowed_distributions.get(var, ["normal"]))
                grouped.append(f"{var}:{dist}")
            elif role == 5:
                hetero.append(var)
            elif role == 6:
                zi.append(var)
            elif role == 9:
                hetero_var.append(var)
            else:
                return None
        if len(rdm_cor) == 1:  # mirror JAX demotion
            rdm_ind.extend(rdm_cor)
            rdm_cor = []
        return {
            "fixed_terms": fixed,
            "rdm_terms": rdm_ind,
            "rdm_cor_terms": rdm_cor,
            "grouped_terms": grouped,
            "hetro_in_means": hetero,
            "hetro_in_variances": hetero_var,
            "zi_terms": zi,
            "membership_terms": [],
            "dispersion": 1 if use_nb else 0,
            "latent_classes": 1,
            "group_id_col": self.group_id_col,
        }

    # -- layout (mirrors build_base_index; Ktot excludes grouped) --
    def _layout(self, spec, n_fixed=None):
        Kf = 1 + (len(spec["fixed_terms"]) if n_fixed is None else n_fixed)
        Kc = len(spec.get("rdm_cor_terms", []))
        Kr = len(spec.get("rdm_terms", []))
        Kg = len(spec.get("grouped_terms", []))
        Ktot = Kc + Kr
        Kh = len(spec.get("hetro_in_means", [])) if Ktot else 0
        Kv = len(spec.get("hetro_in_variances", [])) if Ktot else 0
        Khg = len(spec.get("hetro_in_means", [])) if Kg else 0
        Kz = len(spec.get("zi_terms", []))
        has_g = bool(spec.get("_has_gse", False)) and Ktot > 0
        Nchol = Kc * (Kc + 1) // 2
        offs = {}
        idx = 0
        offs["beta"] = (idx, idx + Kf)
        idx += Kf
        offs["zi"] = (idx, idx + Kz)
        idx += Kz
        offs["mean_cor"] = (idx, idx + Kc)
        idx += Kc
        offs["chol"] = (idx, idx + Nchol)
        idx += Nchol
        offs["mean_ind"] = (idx, idx + Kr)
        idx += Kr
        offs["sd"] = (idx, idx + Kr)
        idx += Kr
        offs["mean_g"] = (idx, idx + Kg)
        idx += Kg
        offs["sd_g"] = (idx, idx + Kg)
        idx += Kg
        offs["gamma"] = (idx, idx + Kh * Ktot)
        idx += Kh * Ktot
        offs["gamma_var"] = (idx, idx + Kv * Ktot)
        idx += Kv * Ktot
        offs["gamma_g"] = (idx, idx + Khg * Kg)
        idx += Khg * Kg
        offs["gse"] = (idx, idx + Ktot) if has_g else (idx, idx)
        idx += Ktot if has_g else 0
        offs["alpha"] = (idx, idx + 1) if spec.get("dispersion", 0) == 1 else (idx, idx)
        idx += int(spec.get("dispersion", 0) == 1)
        return {"Kf": Kf, "Kc": Kc, "Kr": Kr, "Kg": Kg, "Ktot": Ktot,
                "Kh": Kh, "Kv": Kv, "Khg": Khg, "Kz": Kz, "has_g": has_g,
                "Nchol": Nchol, "offs": offs, "total": idx}

    def _n_params(self, spec):
        return self._layout(spec)["total"]

    def _param_names(self, spec):
        lay = self._layout(spec)
        offs = lay["offs"]
        names = [None] * lay["total"]
        for j, c in enumerate(["__INTERCEPT__"] + list(spec["fixed_terms"])):
            names[offs["beta"][0] + j] = f"b_{c}"
        for j, c in enumerate(spec.get("zi_terms", [])):
            names[offs["zi"][0] + j] = f"zi_{c}"
        cor = [t.split(":")[0] for t in spec.get("rdm_cor_terms", [])]
        for j, c in enumerate(cor):
            names[offs["mean_cor"][0] + j] = f"mean_cor_{c}"
        for j in range(lay["Nchol"]):
            names[offs["chol"][0] + j] = f"chol_{j}"
        ind = [t.split(":")[0] for t in spec.get("rdm_terms", [])]
        for j, c in enumerate(ind):
            names[offs["mean_ind"][0] + j] = f"mean_{c}"
            names[offs["sd"][0] + j] = f"sd_raw_{c}"
        grp = [t.split(":")[0] for t in spec.get("grouped_terms", [])]
        for j, c in enumerate(grp):
            names[offs["mean_g"][0] + j] = f"mean_g_{c}"
            names[offs["sd_g"][0] + j] = f"sd_raw_g_{c}"
        rdm_all = cor + ind
        for j, h in enumerate(spec.get("hetro_in_means", [])[:lay["Kh"]]):
            for k, c in enumerate(rdm_all):
                names[offs["gamma"][0] + j * lay["Ktot"] + k] = f"gamma_{h}x{c}"
        for j, h in enumerate(spec.get("hetro_in_variances", [])[:lay["Kv"]]):
            for k, c in enumerate(rdm_all):
                names[offs["gamma_var"][0] + j * lay["Ktot"] + k] = f"gamma_var_{h}x{c}"
        for j, h in enumerate(spec.get("hetro_in_means", [])[:lay["Khg"]]):
            for k, c in enumerate(grp):
                names[offs["gamma_g"][0] + j * lay["Kg"] + k] = f"gamma_g_{h}x{c}"
        if lay["has_g"]:
            for k, c in enumerate(rdm_all):
                names[offs["gse"][0] + k] = f"gse_{c}"
        if spec.get("dispersion", 0) == 1:
            names[offs["alpha"][0]] = "log_alpha"
        return names

    # -- arrays --
    def _sorted_panel_ids(self):
        df = self.df_train.sort_values(self.id_col, kind="mergesort").reset_index(drop=True)
        ids = df[self.id_col].to_numpy()
        uniq, counts = np.unique(ids, return_counts=True)
        return df, ids, uniq, counts

    def _build_arrays(self, spec):
        gse = spec.get("gse_scores", None)
        gse_cols = tuple(spec.get("gse_cols", []) or [])
        gse_fp = None
        if gse is not None:
            g = np.asarray(gse, dtype=float)
            gse_fp = ("arr", g.shape, hash(g.tobytes()))
        elif gse_cols:
            gse_fp = ("cols", gse_cols)
        key = (tuple(spec["fixed_terms"]), tuple(spec["rdm_terms"]),
               tuple(spec.get("rdm_cor_terms", [])), tuple(spec.get("grouped_terms", [])),
               tuple(spec["hetro_in_means"]), tuple(spec["hetro_in_variances"]),
               tuple(spec.get("zi_terms", [])), int(spec["dispersion"]), gse_fp)
        if key in self._array_cache:
            return self._array_cache[key]
        df, ids, uniq, counts = self._sorted_panel_ids()
        N = len(uniq)
        P = int(counts.max()) if len(counts) else 0
        fixed = list(spec["fixed_terms"])
        rdm = [t.split(":")[0] for t in spec["rdm_terms"]]
        cor = [t.split(":")[0] for t in spec.get("rdm_cor_terms", [])]
        grp = [t.split(":")[0] for t in spec.get("grouped_terms", [])]
        hetero, hetero_var = spec["hetro_in_means"], spec["hetro_in_variances"]
        zi = list(spec.get("zi_terms", []))
        Kf, Kr, Kc, Kg = 1 + len(fixed), len(rdm), len(cor), len(grp)
        Kh, Kv, Kz = len(hetero), len(hetero_var), len(zi)
        Ktot = Kc + Kr
        Xf = np.zeros((N, P, Kf), dtype=np.float64)
        Xr_ind = np.zeros((N, P, Kr), dtype=np.float64)
        Xr_cor = np.zeros((N, P, Kc), dtype=np.float64)
        Xg = np.zeros((N, P, Kg), dtype=np.float64)
        Xh = np.zeros((N, P, Kh), dtype=np.float64)
        Xh_var = np.zeros((N, P, Kv), dtype=np.float64)
        Xzi = np.zeros((N, P, Kz), dtype=np.float64)
        y = np.zeros((N, P), dtype=np.float64)
        mask = np.zeros((N, P), dtype=np.float64)
        offset = np.zeros((N, P), dtype=np.float64)
        id_index = {v: i for i, v in enumerate(uniq)}
        col_cache = {}
        for c in list(fixed) + rdm + cor + grp + hetero + hetero_var + zi:
            col_cache[c] = _num_col(df, c, len(df))
        y_all = _num_col(df, self.y_col, len(df))
        o_all = _num_col(df, self.offset_col, len(df)) if self.offset_col else None
        positions: dict = {}
        for ridx, v in enumerate(ids):
            positions.setdefault(v, []).append(ridx)
        for v, rows in positions.items():
            n = id_index[v]
            for p, ridx in enumerate(rows):
                mask[n, p] = 1.0
                Xf[n, p, 0] = 1.0
                for j, c in enumerate(fixed):
                    Xf[n, p, 1 + j] = col_cache[c][ridx]
                for j, c in enumerate(rdm):
                    Xr_ind[n, p, j] = col_cache[c][ridx]
                for j, c in enumerate(cor):
                    Xr_cor[n, p, j] = col_cache[c][ridx]
                for j, c in enumerate(grp):
                    Xg[n, p, j] = col_cache[c][ridx]
                for j, c in enumerate(hetero):
                    Xh[n, p, j] = col_cache[c][ridx]
                for j, c in enumerate(hetero_var):
                    Xh_var[n, p, j] = col_cache[c][ridx]
                for j, c in enumerate(zi):
                    Xzi[n, p, j] = col_cache[c][ridx]
                y[n, p] = max(y_all[ridx], 0.0)
                if o_all is not None:
                    offset[n, p] = o_all[ridx]
        Xh_mean = np.ascontiguousarray(panel_mean(Xh, mask)) if Kh else np.zeros((N, 0))
        Xhv_mean = np.ascontiguousarray(panel_mean(Xh_var, mask)) if Kv and Ktot else np.zeros((N, 0))
        # GSE scores (N, Ktot), rows follow df sorted by id_col
        if gse is not None:
            Gm = np.ascontiguousarray(np.asarray(gse, dtype=float))
            if Gm.ndim != 2 or Gm.shape[0] != N or Gm.shape[1] != Ktot:
                raise ValueError(f"gse_scores must be (N={N}, Ktot={Ktot}); got {Gm.shape}")
            spec = dict(spec)
            spec["_has_gse"] = True
        elif gse_cols:
            if len(gse_cols) != Ktot:
                raise ValueError(f"gse_cols has {len(gse_cols)} cols but Ktot={Ktot}")
            Gp = np.zeros((N, P, Ktot), dtype=np.float64)
            for j, c in enumerate(gse_cols):
                col = _num_col(df, c, len(df))
                for v, rows in positions.items():
                    n = id_index[v]
                    for p, ridx in enumerate(rows):
                        Gp[n, p, j] = col[ridx]
            Gm = np.ascontiguousarray(panel_mean(Gp, mask))
            spec = dict(spec)
            spec["_has_gse"] = True
        else:
            Gm = np.zeros((N, 0), dtype=np.float64)
        # group codes (order of appearance in id-sorted df) + group draws
        if Kg > 0:
            if self.group_id_col is None:
                raise ValueError("Grouped terms require group_id_col")
            gvals = df[self.group_id_col].to_numpy()
            seen: dict = {}
            gid_all = np.zeros(len(df), dtype=np.int64)
            for ridx, gv in enumerate(gvals):
                if gv not in seen:
                    seen[gv] = len(seen)
                gid_all[ridx] = seen[gv]
            G = len(seen)
            gid = np.zeros(N, dtype=np.int64)
            for v, rows in positions.items():
                gid[id_index[v]] = int(gid_all[rows[0]])
            draws_g = generate_normal_draws(G, Kg, self.R, seed=self.seed + 2,
                                            method=self.draw_method)
        else:
            gid = np.zeros(N, dtype=np.int64)
            draws_g = np.zeros((1, 0, 1), dtype=np.float64)
        Xh_group = (group_mean(Xh, mask, gid, len(draws_g))[gid]
                    if Kh and Kg else np.zeros((N, 0)))
        draws_ind = generate_normal_draws(N, Kr, self.R, seed=self.seed, method=self.draw_method)
        draws_cor = generate_normal_draws(N, Kc, self.R, seed=self.seed + 1, method=self.draw_method)
        dist_ind, dist_cor, dist_g = (
            np.array([DIST_CODES[split_term(t)[1]] for t in spec.get(terms, [])],
                     dtype=np.int64)
            for terms in ("rdm_terms", "rdm_cor_terms", "grouped_terms"))
        out = (np.ascontiguousarray(Xf), np.ascontiguousarray(Xr_ind),
               np.ascontiguousarray(Xr_cor), np.ascontiguousarray(Xg),
               np.ascontiguousarray(Xh_mean), np.ascontiguousarray(Xhv_mean),
               np.ascontiguousarray(Gm), np.ascontiguousarray(Xzi),
               np.ascontiguousarray(y), np.ascontiguousarray(mask),
               np.ascontiguousarray(offset), np.ascontiguousarray(draws_ind),
               np.ascontiguousarray(draws_cor), np.ascontiguousarray(draws_g),
               np.ascontiguousarray(gid), np.ascontiguousarray(Xh_group),
               dist_ind, dist_cor, dist_g, spec)
        self._array_cache[key] = out
        if len(self._array_cache) > self._array_cache_max:
            self._array_cache.pop(next(iter(self._array_cache)))
        return out

    def _init(self, spec):
        lay = self._layout(spec)
        init = np.zeros(lay["total"], dtype=np.float64)
        init[0] = math.log(max(self._mean_response, 1e-6))
        offs = lay["offs"]
        if lay["Kr"]:
            init[offs["mean_ind"][0]:offs["mean_ind"][1]] = 0.0
            init[offs["sd"][0]:offs["sd"][1]] = -1.0
        if spec.get("dispersion", 0) == 1:
            init[offs["alpha"][0]] = 0.0
        return init

    def _objective_fn(self, arr, spec, weights=None):
        (Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask, offset,
         draws_i, draws_c, draws_g, gid, Xhg_m,
         dist_i, dist_c, dist_g, _spec) = arr
        is_nb = spec.get("dispersion", 0) == 1
        has_zi = len(spec.get("zi_terms", [])) > 0
        out = np.empty(_draw_counts(Xi, Xc, Xg, draws_g), dtype=np.float64)
        w = None if weights is None else np.asarray(weights, dtype=float)

        def objective(p):
            p = np.ascontiguousarray(p, dtype=np.float64)
            _rp_ll_ind_core(p, Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask,
                            offset, draws_i, draws_c, draws_g, gid, Xhg_m,
                            dist_i, dist_c, dist_g, has_zi, is_nb, out)
            return -_total_loglik(out, gid, draws_g.shape[0], w)

        return objective

    # -- fit / fitness --
    def fit_manual(self, spec, maxiter=None, ftol=1e-9, init=None,
                   weights=None, verbose=False):
        """Fit an explicit manual-spec dict (supports gse_scores/gse_cols)."""
        spec = dict(spec)
        arr = self._build_arrays(spec)
        spec = arr[-1]  # _has_gse flag may have been set during build
        is_nb = spec.get("dispersion", 0) == 1
        lay = self._layout(spec)
        if maxiter is None:
            maxiter = 800 if (lay["Kc"] > 0 or lay["Kg"] > 0) else 500
        x0 = self._init(spec) if init is None else np.asarray(init, dtype=float).copy()
        objective = self._objective_fn(arr, spec, weights=weights)
        try:
            result = minimize(objective, x0, method="L-BFGS-B",
                              options={"maxiter": int(maxiter), "ftol": float(ftol)})
            nll = float(result.fun) if np.isfinite(result.fun) else 1e12
            params = np.asarray(result.x, dtype=float)
            success = bool(result.success) or np.isfinite(nll)
            nit = int(getattr(result, "nit", 0) or 0)
            message = str(getattr(result, "message", ""))
        except Exception as exc:  # noqa: BLE001
            nll, params, success, nit, message = 1e12, x0.copy(), False, 0, f"exception: {exc}"
        n_obs = float(max(arr[9].sum(), 1.0))
        bic = 2.0 * nll + x0.size * math.log(n_obs)
        if not np.isfinite(bic):
            bic = 1e12
        natural, _ = self._natural(params, spec)
        res = {"spec": spec, "params": params,
               "param_names": self._param_names(spec),
               "estimates": dict(zip(self._natural_names(spec), natural.tolist())),
               "nll": float(nll), "bic": float(bic), "n_obs": n_obs,
               "n_params": int(x0.size), "success": bool(success),
               "nit": nit, "message": message, "is_nb": is_nb,
               "has_zi": len(spec.get("zi_terms", [])) > 0,
               "objective": objective, "arrays": arr}
        self._last_fit = res
        if verbose:
            print(f"  [numba-rp] nll={nll:.3f} bic={bic:.2f} k={x0.size} "
                  f"nit={nit} success={success} msg={message}")
        return res

    def fit(self, decision, maxiter=None, ftol=1e-9, verbose=False):
        """Fit one decision vector; return params/NLL/BIC/convergence dict."""
        decision = np.asarray(decision, dtype=int).reshape(-1)
        key = tuple(decision.tolist())
        lay_key = (key, int(maxiter) if maxiter is not None else None)
        if lay_key in self._fit_cache:
            return self._fit_cache[lay_key]
        spec = self.build_spec(decision)
        if spec is None:
            res = {"spec": None, "params": None, "param_names": [],
                   "nll": 1e12, "bic": 1e12, "n_obs": 0.0,
                   "n_params": 0, "success": False, "nit": 0,
                   "message": "invalid spec (unsupported role)"}
            self._fit_cache[lay_key] = res
            return res
        res = self.fit_manual(spec, maxiter=maxiter, ftol=ftol, verbose=verbose)
        self._fit_cache[lay_key] = res
        if len(self._fit_cache) > self._fit_cache_max:
            self._fit_cache.pop(next(iter(self._fit_cache)))
        return res

    def fitness(self, decision):
        decision = np.asarray(decision, dtype=int).reshape(-1)
        key = tuple(decision.tolist())
        if key in self.cache:
            return self.cache[key]
        res = self.fit(decision)
        self.cache[key] = float(res["bic"])
        return self.cache[key]

    def standard_errors(self, fit_res, h=1e-5):
        """Finite-difference SEs for a fit (mirrors JAX ridge-eigen inversion).

        ``se`` and ``cov`` belong to the raw ``params``; ``summary`` gives the
        standard errors of the natural-scale estimates.
        """
        raw = fit_res["flat"] if "flat" in fit_res else fit_res["params"]
        se, cov, H = numeric_hessian_se(fit_res["objective"], raw, h=h)
        out = dict(fit_res)
        out["se"] = se
        out["cov"] = cov
        out["hessian"] = H
        return out

    # -- reporting on the natural scale --
    @staticmethod
    def _report_spec(spec):
        """The attributes ``parameter_report`` reads from a model."""
        def split(key):
            pairs = [split_term(t) for t in spec.get(key, []) or []]
            return (tuple(p[0] for p in pairs), tuple(p[1] for p in pairs))

        cor, cor_dists = split("rdm_cor_terms")
        ind, ind_dists = split("rdm_terms")
        grouped, grouped_dists = split("grouped_terms")
        random = bool(cor or ind)
        helpers = (tuple(spec.get("hetro_in_means", []) or [])
                   if random or grouped else ())
        scales = tuple(spec.get("hetro_in_variances", []) or []) if random else ()
        return SimpleNamespace(
            fixed_names=("__INTERCEPT__", *spec["fixed_terms"]),
            zi_names=tuple(spec.get("zi_terms", []) or []),
            random_cor_names=cor, random_cor_dists=cor_dists,
            random_ind_names=ind, random_ind_dists=ind_dists,
            grouped_names=grouped, grouped_dists=grouped_dists,
            hetro_names=helpers, Kh=len(helpers),
            hetro_var_names=scales, Kv=len(scales),
            Kgse=len(cor + ind) if spec.get("_has_gse") and random else 0,
            gse_names=tuple(spec.get("gse_cols", []) or []),
            model="nb" if spec.get("dispersion", 0) == 1 else "poisson")

    def _natural_names(self, spec):
        """The main engine's parameter names, in this engine's order."""
        return _report().parameter_names(self._report_spec(spec))

    def _report_index(self, spec):
        """Where ``parameter_report`` finds each block of the vector."""
        offs = self._layout(spec)["offs"]
        keys = {"beta": "fixed", "zi": "zi_beta", "mean_cor": "cor_mean",
                "chol": "chol", "mean_ind": "ind_mean", "sd": "ind_sd",
                "mean_g": "group_mean", "sd_g": "group_sd", "gamma": "hetro",
                "gamma_var": "hetro_var", "gamma_g": "hetro_group",
                "gse": "gse_gamma"}
        index = {new: offs[old] for old, new in keys.items()
                 if offs[old][1] > offs[old][0]}
        if offs["alpha"][1] > offs["alpha"][0]:
            index["dispersion"] = offs["alpha"][0]
        return index

    def _natural(self, raw, spec, log_scales=False):
        """``(values, d values / d raw)`` with the scales transformed back.

        ``log_scales`` gives the main engine's parameters instead, in which
        SDs, the Cholesky diagonal and the dispersion are logged.
        """
        raw = np.asarray(raw, dtype=float)
        lay = self._layout(spec)
        value, slope = raw.copy(), np.ones_like(raw)
        for key in ("sd", "sd_g"):
            at = slice(*lay["offs"][key])
            value[at] = np.array([_softplus(v) for v in raw[at]])
            slope[at] = np.array([_sigmoid(v) for v in raw[at]])
            if log_scales:
                slope[at] = slope[at] / value[at]
                value[at] = np.log(value[at])
        start = lay["offs"]["chol"][0]
        rows, cols = np.tril_indices(lay["Kc"])
        for k, diagonal in enumerate(rows == cols):
            at = start + k
            if not diagonal:
                value[at], slope[at] = _LN2 * raw[at], _LN2
            elif log_scales:
                value[at] = raw[at] + math.log(_LN2)
            else:
                value[at] = slope[at] = _LN2 * math.exp(raw[at])
        if not log_scales:
            for at in range(*lay["offs"]["alpha"]):
                value[at] = slope[at] = _nb2_alpha(raw[at])
        return value, slope

    def _blocks(self, fit_res):
        """``(label, spec, slice of the raw vector)`` for each class."""
        if "flat" not in fit_res:
            return [(None, fit_res["spec"], slice(0, len(fit_res["params"])))]
        lay, out = fit_res["layout"], []
        for c, (start, width) in enumerate(zip(lay["offs"], lay["K_base"])):
            own = dict(fit_res["spec"],
                       fixed_terms=list(fit_res["lc"]["class_fixed"][c]))
            out.append((f"Class {c + 1}", own, slice(start, start + width)))
        return out

    def summary(self, fit_res):
        """Table of a fit in the units of the data, with standard errors.

        Same names and scales as the main engine's summary.  The mean and SD of
        the random coefficients themselves, which differ from the fitted
        location and scale unless they are normal, are in
        ``table.attrs["random_effects"]``.
        """
        report = _report()
        raw = np.asarray(fit_res["flat"] if "flat" in fit_res
                         else fit_res["params"], dtype=float)
        if fit_res.get("cov") is None:
            fit_res = self.standard_errors(fit_res)
        covariance = np.asarray(fit_res["cov"], dtype=float)
        if "flat" in fit_res:
            Xh, Xhv, Gm = fit_res["lc"]["shared"][3:6]
            years = fit_res["lc"]["shared"][8]
        else:
            Xh, Xhv, Gm = fit_res["arrays"][4:7]
            years = fit_res["arrays"][9]
        # Site means, weighted by the number of years behind each.
        helpers = {"Xh": Xh, "Xh_var": Xhv, "G": Gm, "mask": years.sum(axis=1)}
        rows, random = [], []

        def add(names, values, cov, label):
            se, z, p, status = report.inference(names, values, cov)
            rows.append(pd.DataFrame({
                "Parameter": [n if label is None else f"{n} [{label}]"
                              for n in names],
                "Estimate": values, "Std.Err": se, "z-value": z, "p-value": p,
                "Inference": status}))

        stop = 0
        for label, spec, at in self._blocks(fit_res):
            stop = at.stop
            values, slope = self._natural(raw[at], spec)
            own = covariance[at, at]
            add(self._natural_names(spec), values,
                own * np.outer(slope, slope), label)
            values, slope = self._natural(raw[at], spec, log_scales=True)
            table = report.random_effects_table(
                values, own * np.outer(slope, slope), helpers,
                self._report_spec(spec), self._report_index(spec))
            if len(table):
                if label is not None:
                    table["Parameter"] += f" [{label}]"
                random.append(table)
        if "flat" in fit_res:
            lc = fit_res["lc"]
            for c, columns in enumerate(lc["cm_idx"], start=2):
                at = slice(stop, stop + 1 + len(columns))
                stop = at.stop
                add([f"membership({n})"
                     for n in ["const", *(lc["mem"][j] for j in columns)]],
                    raw[at], covariance[at, at], f"Class {c}")
        out = pd.concat(rows, ignore_index=True)
        out.attrs["random_effects"] = (
            pd.concat(random, ignore_index=True) if random else None)
        out.attrs["fit_stats"] = {
            "loglik": -fit_res["nll"], "bic": fit_res["bic"],
            "num_parm": fit_res["n_params"]}
        return out

    def print_summary(self, fit_res):
        """Print ``summary`` and return it."""
        table = self.summary(fit_res)
        print("\n================ MODEL SUMMARY ================\n")
        print(table.to_string(index=False))
        if table.attrs["random_effects"] is not None:
            print("\n================ RANDOM COEFFICIENTS ================")
            print("Mean and SD of each coefficient at average helper values.\n")
            print(table.attrs["random_effects"].drop(columns="Inference")
                  .to_string(index=False))
        stats = table.attrs["fit_stats"]
        print(f"\nLog-Likelihood: {stats['loglik']:.4f}   BIC: {stats['bic']:.4f}\n")
        return table

    def to_main_engine(self, fit_res, df=None):
        """``(params, data, spec)`` of a fit for the functions of ``main_hpc``.

        On the estimation data the simulation draws are the ones of the fit,
        so the likelihoods agree.
        """
        try:
            from . import main_hpc_lc_patch as engine
        except ImportError:
            import main_hpc_lc_patch as engine
        import jax.numpy as jnp

        latent = "flat" in fit_res
        manual = {k: v for k, v in fit_res["spec"].items() if k != "_has_gse"}
        manual["group_id_col"] = self.group_id_col
        if latent:
            lc = fit_res["lc"]
            manual.update(
                latent_classes=lc["C"], membership_terms=list(lc["mem"]),
                class_fixed=[list(c) for c in lc["class_fixed"]],
                class_membership=[[lc["mem"][j] for j in own]
                                  for own in lc["cm_idx"]])
        frame = self.df_train if df is None else df.copy()
        if self.y_col not in frame.columns:
            frame[self.y_col] = 0.0
        data, spec = engine.build_model_from_manual_spec(
            df=frame, manual_spec=manual, id_col=self.id_col, y_col=self.y_col,
            offset_col=self.offset_col, standardize=False, R=self.R)
        if df is None:
            draws_i, draws_c, draws_g, gid = (
                fit_res["lc"]["shared"][10:14] if latent
                else fit_res["arrays"][11:15])
            data = dict(data, draws_ind=jnp.asarray(draws_i),
                        draws_cor=jnp.asarray(draws_c))
            if spec.Kg:
                codes = np.asarray(data["group_ids"])
                order = np.zeros(draws_g.shape[0], dtype=int)
                order[codes] = gid
                data["draws_g"] = jnp.asarray(draws_g[order])
        raw = np.asarray(fit_res["flat"] if latent else fit_res["params"], float)
        parts = []
        for _, own, at in self._blocks(fit_res):
            parts.append(self._natural(raw[at], own, log_scales=True)[0])
            stop = at.stop
        params = np.concatenate([*parts, raw[stop:]])
        return params, data, spec

    def predict(self, fit_res, df=None, level="population", **options):
        """Expected count of each row, integrated over the random coefficients.

        ``df`` defaults to the estimation data.  ``level`` and ``options`` are
        those of ``main_hpc.predict_model``; the levels that return one number
        per row give a Series aligned with ``df``, the others its dictionary.
        """
        try:
            from .main_hpc import predict_model
        except ImportError:
            from main_hpc import predict_model
        if options.get("quantiles") is None and level in (
                "population", "mean", "median"):
            frame = self.df_train if df is None else df
            # One row per panel period, in the order of the engine's arrays.
            order = np.argsort(frame[self.id_col].to_numpy(), kind="stable")
            ids = frame[self.id_col].to_numpy()[order]
            _, site, counts = np.unique(ids, return_inverse=True,
                                        return_counts=True)
            period = np.arange(len(ids)) - np.repeat(
                np.cumsum(counts) - counts, counts)
            params, data, spec = self.to_main_engine(fit_res, df)
            values = np.asarray(predict_model(
                params, data, spec, level=level, **options))
            out = np.empty(len(frame))
            out[order] = values[site, period]
            return pd.Series(out, name=level, index=(
                self._row_labels if df is None else df.index))
        params, data, spec = self.to_main_engine(fit_res, df)
        return predict_model(params, data, spec, level=level, **options)

    # -- latent classes --
    def _build_lc_arrays(self, lc_spec):
        """Shared panels + per-class fixed slices + membership means."""
        C = int(lc_spec.get("latent_classes", 2))
        if C < 2:
            raise ValueError("latent_classes must be >= 2 for LC fits")
        base = dict(lc_spec)
        base["latent_classes"] = 1
        arr = self._build_arrays(base)
        (Xf, Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask, offset,
         draws_i, draws_c, draws_g, gid, Xhg_m,
         dist_i, dist_c, dist_g, spec) = arr
        fixed_all = list(spec["fixed_terms"])
        class_fixed = lc_spec.get("class_fixed", None)
        if class_fixed is None:
            class_fixed = [list(fixed_all) for _ in range(C)]
        fidx = {c: j + 1 for j, c in enumerate(fixed_all)}  # +1 for intercept col 0
        Xf_c, Kf_c = [], []
        for c in range(C):
            cols = [0] + [fidx[v] for v in class_fixed[c]]
            Xf_c.append(np.ascontiguousarray(Xf[:, :, cols]))
            Kf_c.append(len(cols))
        mem = list(lc_spec.get("membership_terms", []))
        df, ids, uniq, counts = self._sorted_panel_ids()
        N = len(uniq)
        P = int(counts.max()) if len(counts) else 0
        id_index = {v: i for i, v in enumerate(uniq)}
        positions: dict = {}
        for ridx, v in enumerate(ids):
            positions.setdefault(v, []).append(ridx)
        Xmem = np.zeros((N, P, len(mem)), dtype=np.float64)
        for j, c in enumerate(mem):
            col = _num_col(df, c, len(df))
            for v, rows in positions.items():
                n = id_index[v]
                for p, ridx in enumerate(rows):
                    Xmem[n, p, j] = col[ridx]
        Xmem_m = np.ascontiguousarray(panel_mean(Xmem, mask)) if mem else np.zeros((N, 0))
        cm = lc_spec.get("class_membership", None)
        if cm is None:
            cm = [list(mem) for _ in range(C - 1)]
        midx = {c: j for j, c in enumerate(mem)}
        cm_idx = [tuple(midx[v] for v in lst) for lst in cm]
        return {"C": C, "Xf_c": Xf_c, "Kf_c": Kf_c, "class_fixed": class_fixed,
                "shared": (Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask, offset,
                           draws_i, draws_c, draws_g, gid, Xhg_m,
                           dist_i, dist_c, dist_g),
                "Xmem_m": Xmem_m, "cm_idx": cm_idx, "mem": mem, "spec": spec}

    def _lc_layout(self, lc, spec):
        C = lc["C"]
        K_base, offs = [], []
        idx = 0
        for c in range(C):
            sub = dict(spec)
            sub["fixed_terms"] = lc["class_fixed"][c]
            kb = self._layout(sub)["total"]
            K_base.append(kb)
            offs.append(idx)
            idx += kb
        g_offs, g_len = [], []
        for a in range(C - 1):
            g_offs.append(idx)
            L = 1 + len(lc["cm_idx"][a])
            g_len.append(L)
            idx += L
        return {"K_base": K_base, "offs": offs, "g_offs": g_offs,
                "g_len": g_len, "total": idx}

    def _lc_joint(self, lc, spec, flat):
        """``(log pi + log L, log pi)`` with shapes (N, C, D) and (N, C).

        D runs over the group draws, which all classes share.
        """
        C = lc["C"]
        lay = self._lc_layout(lc, spec)
        (Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi, y, mask, offset,
         draws_i, draws_c, draws_g, gid, Xhg_m,
         dist_i, dist_c, dist_g) = lc["shared"]
        is_nb = spec.get("dispersion", 0) == 1
        has_zi = len(spec.get("zi_terms", [])) > 0
        N, D = _draw_counts(Xi, Xc, Xg, draws_g)
        joint = np.empty((N, C, D), dtype=np.float64)
        buf = np.empty((N, D), dtype=np.float64)
        for c in range(C):
            th = np.ascontiguousarray(
                flat[lay["offs"][c]:lay["offs"][c] + lay["K_base"][c]],
                dtype=np.float64)
            _rp_ll_ind_core(th, lc["Xf_c"][c], Xi, Xc, Xg, Xh_m, Xhv_m, Gm, Xzi,
                            y, mask, offset, draws_i, draws_c, draws_g, gid,
                            Xhg_m, dist_i, dist_c, dist_g, has_zi, is_nb, buf)
            joint[:, c] = buf
        logits = np.zeros((N, C), dtype=np.float64)
        for a in range(C - 1):
            g = flat[lay["g_offs"][a]:lay["g_offs"][a] + lay["g_len"][a]]
            logits[:, a + 1] = g[0]
            for j, mcol in enumerate(lc["cm_idx"][a]):
                logits[:, a + 1] += lc["Xmem_m"][:, mcol] * g[1 + j]
        log_pi = _log_softmax_rows(logits)
        return joint + log_pi[:, :, None], log_pi

    def _lc_objective_fn(self, lc, spec, weights=None):
        draws_g, gid = lc["shared"][12:14]
        w = None if weights is None else np.asarray(weights, dtype=float)

        def objective(p):
            joint, _ = self._lc_joint(lc, spec, np.asarray(p, dtype=np.float64))
            return -_total_loglik(_logsumexp(joint, 1), gid,
                                  draws_g.shape[0], w)

        return objective

    def _lc_responsibilities(self, lc, spec, flat):
        """E-step: ``(weights (N, C, D), total log-likelihood, log pi)``.

        The weights are the joint posterior of a site's class and its group's
        draw, given every site in the group; they sum to one over C and D.
        """
        draws_g, gid = lc["shared"][12:14]
        joint, log_pi = self._lc_joint(lc, spec, flat)
        site = _logsumexp(joint, 1)                                  # (N, D)
        log_w = joint - site[:, None, :]
        if joint.shape[2] > 1:
            group = _group_sums(site, gid, draws_g.shape[0])
            log_w = log_w + _log_softmax_rows(group)[gid][:, None, :]
        return np.exp(log_w), _total_loglik(site, gid, draws_g.shape[0]), log_pi

    def fit_lc(self, lc_spec, maxiter=1000, ftol=1e-9, init=None, verbose=False):
        """Joint MLE for a C-class model with membership covariates."""
        lc = self._build_lc_arrays(lc_spec)
        spec = lc["spec"]
        lay = self._lc_layout(lc, spec)
        if init is None:
            single = self.fit_manual(dict(lc_spec, latent_classes=1,
                                          membership_terms=[],
                                          class_membership=None,
                                          class_fixed=None))
            rng = np.random.default_rng(self.seed)
            parts = []
            full_fixed = list(spec["fixed_terms"])
            for c in range(lc["C"]):
                kb = lay["K_base"][c]
                th = np.zeros(kb)
                # align: intercept + class fixed vars mapped from the full fit
                th[0] = single["params"][0]
                for j, v in enumerate(lc["class_fixed"][c]):
                    if v in full_fixed:
                        th[1 + j] = single["params"][1 + full_fixed.index(v)]
                th = th + rng.normal(0, 0.25, size=kb)
                parts.append(th)
            for a in range(lc["C"] - 1):
                parts.append(np.zeros(lay["g_len"][a]))
            init = np.concatenate(parts)
        objective = self._lc_objective_fn(lc, spec)
        try:
            result = minimize(objective, np.asarray(init, dtype=float),
                              method="L-BFGS-B",
                              options={"maxiter": int(maxiter), "ftol": float(ftol)})
            nll = float(result.fun) if np.isfinite(result.fun) else 1e12
            flat = np.asarray(result.x, dtype=float)
            success = bool(result.success) or np.isfinite(nll)
            message = str(getattr(result, "message", ""))
        except Exception as exc:  # noqa: BLE001
            nll, flat, success, message = 1e12, np.asarray(init, dtype=float), False, f"exception: {exc}"
        n_obs = float(max(lc["shared"][8].sum(), 1.0))
        bic = 2.0 * nll + flat.size * math.log(n_obs)
        resp, _, _ = self._lc_responsibilities(lc, spec, flat)
        res = {"flat": flat, "layout": lay, "lc": lc, "spec": spec,
               "nll": float(nll), "bic": float(bic) if np.isfinite(bic) else 1e12,
               "n_params": int(flat.size), "success": bool(success),
               "message": message, "responsibilities": resp.sum(axis=2),
               "objective": objective}
        self._last_fit = res
        if verbose:
            print(f"  [numba-rp-lc] C={lc['C']} nll={nll:.3f} bic={res['bic']:.2f} "
                  f"k={flat.size} success={success}")
        return res

    def fit_em(self, lc_spec, max_iter=50, tol=1e-6, verbose=True, polish=True):
        """EM for LC models: warm start, E-step responsibilities, weighted M-steps."""
        lc = self._build_lc_arrays(lc_spec)
        spec = lc["spec"]
        C = lc["C"]
        lay = self._lc_layout(lc, spec)
        single = self.fit_manual(dict(lc_spec, latent_classes=1,
                                      membership_terms=[],
                                      class_membership=None,
                                      class_fixed=None))
        rng = np.random.default_rng(self.seed)
        thetas = []
        base_n = single["params"].size
        for c in range(C):
            kb = lay["K_base"][c]
            th = np.zeros(kb)
            th[:min(kb, base_n)] = single["params"][:min(kb, base_n)]
            thetas.append(th + rng.normal(0, 0.5, size=kb))
        gammas = [np.zeros(L) for L in lay["g_len"]]
        flat = np.concatenate(thetas + gammas)
        prev = np.inf
        trace = []
        Xmem_m = lc["Xmem_m"]
        N = lc["shared"][7].shape[0]
        for it in range(int(max_iter)):
            resp, loglik, _ = self._lc_responsibilities(lc, spec, flat)
            nll = -loglik
            trace.append(nll)
            if verbose:
                print(f"  [em] it={it} nll={nll:.3f}")
            if abs(prev - nll) < tol:
                break
            prev = nll
            # M-step thetas (weighted per-class fits)
            for c in range(C):
                sub = dict(spec)
                sub["fixed_terms"] = lc["class_fixed"][c]
                r = self.fit_manual(sub, init=thetas[c],
                                    weights=resp[:, c])
                thetas[c] = r["params"]
            # M-step gamma (joint MNL cross-entropy)
            g0 = np.concatenate(gammas)
            class_resp = resp.sum(axis=2)

            def mnl(g):
                g = np.asarray(g, dtype=float)
                logits = np.zeros((N, C - 1), dtype=np.float64)
                off = 0
                for a in range(C - 1):
                    L = lay["g_len"][a]
                    ga = g[off:off + L]
                    off += L
                    logits[:, a] = ga[0]
                    for j, mcol in enumerate(lc["cm_idx"][a]):
                        logits[:, a] += Xmem_m[:, mcol] * ga[1 + j]
                full = np.concatenate([np.zeros((N, 1)), logits], axis=1)
                lp = _log_softmax_rows(full)
                return float(-np.sum(class_resp * lp))

            mr = minimize(mnl, g0, method="L-BFGS-B",
                          options={"maxiter": 500, "ftol": 1e-10})
            g0 = np.asarray(mr.x, dtype=float)
            off = 0
            for a in range(C - 1):
                L = lay["g_len"][a]
                gammas[a] = g0[off:off + L]
                off += L
            flat = np.concatenate(thetas + gammas)
        resp, loglik, _ = self._lc_responsibilities(lc, spec, flat)
        nll = -loglik
        if polish:
            polished = self.fit_lc(lc_spec, init=flat, verbose=verbose)
            if polished["nll"] < nll:
                polished["trace"] = trace
                return polished
        n_obs = float(max(lc["shared"][8].sum(), 1.0))
        bic = 2.0 * nll + flat.size * math.log(n_obs)
        return {"flat": flat, "layout": lay, "lc": lc, "spec": spec,
                "nll": float(nll), "bic": float(bic),
                "n_params": int(flat.size), "success": True,
                "message": "em", "responsibilities": resp.sum(axis=2),
                "trace": trace}
