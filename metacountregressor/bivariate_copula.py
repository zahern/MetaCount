"""
Bivariate Negative-Binomial Regression with Copula Dependence
==============================================================

Implements the model class used in:

    Ahmad, N., Gayah, V. V., & Donnell, E. T. (2023).
    "Copula-based bivariate count data regression models for simultaneous
    estimation of crash counts based on severity and number of vehicles."
    Accident Analysis and Prevention 181, 106928.

For our application we use the same machinery to jointly model
near-miss counts and crash counts on road segments:

    Y_{1,i} = number of near-miss events on segment i
    Y_{2,i} = number of crashes            on segment i

with a shared offset (e.g. segment length, traffic exposure) and an
optional vector of segment-level covariates X_i whose coefficients may
differ between the two responses.

Estimators exposed:

* :func:`fit_marshall_olkin_nb`   - shared-frailty bivariate NB
                                    (Marshall-Olkin, 1985). Forces
                                    positive correlation between the
                                    two latent gamma effects.

* :func:`fit_famoye_nb`           - Famoye (2010) bivariate NB -
                                    separate overdispersion
                                    phi_1, phi_2 and unrestricted
                                    correlation parameter rho in
                                    {-inf, +inf}.

* :func:`fit_copula_bivariate_nb` - bivariate NB whose two marginals are
                                    combined through a copula C(u, v; rho).
                                    Supports five families through
                                    ``COPULA_LOGS``; ``SUPPORTED_COPULAS``
                                    lists the tested names:

                                        - Frank
                                        - Normal (Gaussian)
                                        - Kimeldorf-Sampson
                                        - Joe
                                        - Gumbel

* :func:`compare_ifm_vs_joint_mle` - compare IFM and full joint MLE on
                                    identical samples and margins.

Estimation strategies
---------------------
``fit_copula_bivariate_nb`` supports three strategies through
``estimation``:

* ``"two-stage"`` (default) — fit two univariate NB margins, keep
  ``alpha_1, alpha_2`` fixed, then re-fit the linear-predictor
  coefficients and the dependence parameter together.
* ``"ifm"`` — fit both univariate NB margins and hold all marginal
  coefficients and alphas fixed while optimising the dependence
  parameter only.
* ``"joint"`` — maximise the full copula likelihood over both linear
  predictors, both overdispersion parameters, and dependence.  JAX
  cannot differentiate the NB CDF through ``alpha``, so the two
  log-alpha gradient entries use central finite differences.

The two-stage/IFM margin step is the standard "inference for
marginals" procedure (Joe, 1997, Ch. 10; see also Ahmad et al. 2023
§3.2 in their Stata implementation).  Combining with a single shared
``alpha_1 == alpha_2`` also reproduces the Marshall-Olkin model.

Numerical health
----------------
Each fit returns ``numerical_health`` with separate margin CDF and
rectangle cell-mass audits.  A valid fit has zero floored cell masses,
zero non-positive cell masses, and zero interior CDF underflows.
Unrepresentable extreme tails are flagged invalid and obey
``on_failure="warn"|"raise"|"ignore"``.  High-precision reference and
stress tests in ``tests/test_copula_stress.py`` document the tolerances
(see the README section "Bivariate copula numerical checks").
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import jax.scipy.special as jsp_special
    import jax.scipy.stats as jsp_stats
    try:
        from ._jax_config import configure_jax
    except ImportError:  # flat import (script run inside the package dir)
        from _jax_config import configure_jax
    configure_jax()
except ImportError:
    jax = None
    jax_present = False
else:
    jax_present = True

if jax_present:
    try:
        from .nb_parameterization import nb2_logpmf_from_mean
    except ImportError:
        from nb_parameterization import nb2_logpmf_from_mean

try:
    from scipy import stats as _scipy_stats
    from scipy.optimize import minimize as _scipy_minimize
except ImportError:
    _scipy_stats = None
    _scipy_minimize = None


# ---------------------------------------------------------------------------
# 1.  Copula primitives  (Sklar, 1959; Nelsen, 2006)
# ---------------------------------------------------------------------------

def frank_logpdf(u, v, rho):
    """Numerically stable log C_Frank with rho unrestricted.

    Uses ``expm1``/``log1p`` so small dependence and small tail
    probabilities do not cancel.
    """
    tiny = 1e-300
    near_one = 1.0 - 1.1102230246251565e-16
    u = jnp.clip(u, tiny, near_one)
    v = jnp.clip(v, tiny, near_one)
    near_zero = jnp.abs(rho) < 1e-300
    rho_safe = jnp.where(near_zero, jnp.ones_like(rho), rho)

    a = jnp.expm1(-rho_safe * u)
    b = jnp.expm1(-rho_safe * v)
    d = jnp.expm1(-rho_safe)
    ratio = a * b / d
    cdf = -jnp.log1p(ratio) / rho_safe
    log_cdf = jnp.log(jnp.maximum(cdf, tiny))
    log_limit = jnp.log(u) + jnp.log(v)
    return jnp.where(near_zero, log_limit, log_cdf)


_LAG_X, _LAG_W = np.polynomial.laguerre.laggauss(48)


def _bvn_negative_lower_tail(x, y, rho):
    """Bivariate normal lower tail for x<0, y<0, rho<0.

    Owen's formula loses relative precision when the result is tiny because
    it subtracts large terms.  The conditional integral

        C = integral_{-inf}^{x} phi(t) Phi((y - rho t)/sqrt(1-rho^2)) dt

    has a positive integrand.  Scaling s = lambda (x - t) at the boundary
    decay rate makes Gauss-Laguerre quadrature accurate for these rare-tail
    cells.
    """
    nodes = jnp.asarray(_LAG_X)
    weights = jnp.asarray(_LAG_W)
    denom = jnp.maximum(1.0 - rho * rho, 1e-18)
    root = jnp.sqrt(denom)
    lam = (rho * y - x) / denom
    lam_safe = jnp.where(lam > 1e-6, lam, 1.0)
    t = x[..., None] - nodes / lam_safe[..., None]
    log_phi = -0.5 * t * t - 0.5 * jnp.log(2.0 * jnp.pi)
    z = (y[..., None] - rho[..., None] * t) / root[..., None]
    log_ig = (
        nodes + log_phi + jsp_special.log_ndtr(z)
        - jnp.log(lam_safe[..., None])
    )
    m = jnp.max(log_ig, axis=-1)
    scaled = jnp.sum(
        weights * jnp.exp(log_ig - m[..., None]), axis=-1
    )
    return jnp.exp(m) * scaled


def normal_logpdf(u, v, rho):
    """Exact log C_Gaussian(u, v; rho) through Owen's T function.

    ``C(u, v; rho) = Phi_2(Phi^{-1}(u), Phi^{-1}(v); rho)``.  Owen's T
    gives a closed form for ordinary cells.  For the rare lower-left tail
    with negative dependence it cancels, so a fixed Gauss-Laguerre fallback
    evaluates the positive conditional integral instead.
    """
    tiny = 1e-300
    near_one = 1.0 - 1.1102230246251565e-16
    u = jnp.clip(u, tiny, near_one)
    v = jnp.clip(v, tiny, near_one)
    rho = jnp.clip(rho, -0.999999999999, 0.999999999999)

    x = jsp_special.ndtri(u)
    y = jsp_special.ndtri(v)
    # Owen's formula divides by x and y.  Add a tiny offset at exact
    # zero while keeping d(x_adj)/dx == 1 so autodiff remains smooth.
    shift = 1e-12
    x_adj = x + jnp.where(x == 0.0, shift, 0.0)
    y_adj = y + jnp.where(y == 0.0, shift, 0.0)
    root = jnp.sqrt(jnp.maximum(1.0 - rho * rho, 1e-18))

    a = (y_adj - rho * x_adj) / (x_adj * root)
    b = (x_adj - rho * y_adj) / (y_adj * root)
    delta = jnp.where(x_adj * y_adj < 0.0, 0.5, 0.0)
    cdf = (
        0.5 * (jsp_special.ndtr(x_adj) + jsp_special.ndtr(y_adj))
        - jsp_special.owens_t(x_adj, a)
        - jsp_special.owens_t(y_adj, b)
        - delta
    )
    independence = jsp_special.ndtr(x) * jsp_special.ndtr(y)
    cdf = jnp.where(jnp.abs(rho) < 1e-12, independence, cdf)

    use_tail = (x <= 0.0) & (y <= 0.0) & (rho < 0.0) & (cdf < 1e-8)
    # The quadrature fallback is only needed for rare negative-tail cells.
    # ``lax.cond`` skips it completely when no cell in the batch needs it.
    cdf = jax.lax.cond(
        jnp.any(use_tail),
        lambda _: jnp.where(
            use_tail, _bvn_negative_lower_tail(x, y, rho), cdf
        ),
        lambda _: cdf,
        operand=None,
    )
    cdf = jnp.clip(cdf, tiny, 1.0)
    return jnp.log(cdf)


def kimeldorf_sampson_logpdf(u, v, rho):
    """log C_KS(u, v; rho)  (Kimeldorf & Sampson, 1975).

    Ahmad et al. (2023) eq 13/16/19:
        C_KS(u, v; rho) = (u^{-rho} + v^{-rho} - 1)^{-1/rho},
    with rho >= -1, parameterised via rho = exp(rho_u) - 1.  Small rho
    uses the series log(uv) + rho log(u) log(v); large exponents use a
    log-sum-exp form so tail probabilities do not overflow.
    """
    tiny = 1e-300
    near_one = 1.0 - 1.1102230246251565e-16
    u = jnp.clip(u, tiny, near_one)
    v = jnp.clip(v, tiny, near_one)
    logu = jnp.log(u)
    logv = jnp.log(v)
    near_zero = jnp.abs(rho) < 1e-6
    rho_safe = jnp.where(near_zero, jnp.ones_like(rho), rho)

    a = -rho_safe * logu
    b = -rho_safe * logv
    max_ab = jnp.maximum(a, b)
    # Small/moderate exponents: log(1 + (u^-rho - 1) + (v^-rho - 1)).
    exp_safe_a = jnp.expm1(jnp.minimum(a, 30.0))
    exp_safe_b = jnp.expm1(jnp.minimum(b, 30.0))
    arg_small = 1.0 + exp_safe_a + exp_safe_b
    log_arg_small = jnp.log(jnp.maximum(arg_small, tiny))
    # Large positive exponents: minus one is below double precision.
    log_arg_large = jnp.logaddexp(a, b)
    log_arg = jnp.where(max_ab > 30.0, log_arg_large, log_arg_small)
    valid_arg = (arg_small > 0.0) | (max_ab > 30.0)

    log_cdf = -log_arg / rho_safe
    log_cdf = jnp.where(valid_arg, log_cdf, -745.0)
    log_series = logu + logv + rho * logu * logv
    return jnp.where(near_zero, log_series, log_cdf)


def joe_logcdf(u, v, theta):
    """log C_Joe(u, v; theta)  (Joe, 1997; Nelsen, 2006 eq 4.2.16).

        C_Joe(u,v;th) = 1 - [ ub^th + vb^th - ub^th * vb^th ]^{1/th},
        ub = 1-u,  vb = 1-v,  th >= 1.

    Archimedean copula with UPPER-tail dependence (lambda_U = 2 - 2^{1/th}),
    well suited to jointly-heavy count outcomes (e.g. crash severities).
    ``theta`` is passed already mapped to [1, inf) by the caller
    (th = 1 + exp(rho_u)); th = 1 collapses to independence C = u*v.
    Log-domain branches keep both very small and very large cell masses
    finite without clipping the copula support.
    """
    tiny = 1e-300
    near_one = 1.0 - 1.1102230246251565e-16
    u = jnp.clip(u, tiny, near_one)
    v = jnp.clip(v, tiny, near_one)
    th = jnp.maximum(theta, 1.0)

    lu = jnp.log1p(-u)
    lv = jnp.log1p(-v)
    lp1 = th * lu
    lp2 = th * lv
    # r = 1 - (1-u)^th.  This stays accurate when u is tiny or near 1.
    r1 = -jnp.expm1(lp1)
    r2 = -jnp.expm1(lp2)
    log_r1 = jnp.log(jnp.maximum(r1, tiny))
    log_r2 = jnp.log(jnp.maximum(r2, tiny))
    log_q = log_r1 + log_r2                 # log(r1 * r2)
    q = jnp.exp(jnp.minimum(log_q, 0.0))    # r1 * r2 in [0, 1]

    # A = 1 - q.  For q below 0.5 use log1p(-q); near q = 1 use the
    # equivalent log-sum-exp form for p1 + p2 - p1 p2.
    log_a_small = jnp.log1p(-jnp.clip(q, 0.0, 1.0 - 1e-8))
    m = jnp.logaddexp(lp1, lp2)
    ratio = jnp.exp(lp1 + lp2 - m)
    log_a_large = m + jnp.log1p(-jnp.clip(ratio, 0.0, 1.0 - 1e-8))
    log_a = jnp.where(log_q < jnp.log(0.5), log_a_small, log_a_large)

    x = jnp.minimum(log_a / th, 0.0)
    cdf = -jnp.expm1(x)
    log_cdf = jnp.log(jnp.maximum(cdf, tiny))
    # When q is tiny, C ~ q / theta and log(q) is much more accurate
    # than forming the difference 1 - (1 - q)^{1/theta}.
    log_cdf_tiny = log_q - jnp.log(th)
    return jnp.where(log_q < -18.0, log_cdf_tiny, log_cdf)


def gumbel_logcdf(u, v, theta):
    """log C_Gumbel(u, v; theta)  (Gumbel, 1960; Nelsen, 2006 eq 4.2.4).

        C_Gumbel(u,v;th) = exp( -[ (-ln u)^th + (-ln v)^th ]^{1/th} ),  th >= 1.

    Archimedean copula with UPPER-tail dependence (lambda_U = 2 - 2^{1/th}).
    The log-CDF is exactly ``-(a^th + b^th)^{1/th}`` (a = -ln u, b = -ln v),
    evaluated via a log-sum-exp so the inner power sum never overflows. th = 1
    collapses to the independence copula C = u*v (log C = ln u + ln v).
    ``theta`` is passed already mapped to [1, inf) by the caller.
    """
    tiny = 1e-300
    near_one = 1.0 - 1.1102230246251565e-16
    u = jnp.clip(u, tiny, near_one)
    v = jnp.clip(v, tiny, near_one)
    th = jnp.maximum(theta, 1.0)
    a = -jnp.log(u)
    b = -jnp.log(v)
    la = th * jnp.log(a)
    lb = th * jnp.log(b)
    m = jnp.maximum(la, lb)
    # log( a^th + b^th ) = m + log( exp(la-m) + exp(lb-m) )
    lse = m + jnp.log(jnp.exp(la - m) + jnp.exp(lb - m))
    val = jnp.exp(lse / th)                 # (a^th + b^th)^{1/th} >= 0
    return -val


COPULA_LOGS = {
    "frank": frank_logpdf,
    "normal": normal_logpdf,
    "kimeldorf": kimeldorf_sampson_logpdf,
    "kimeldorf_sampson": kimeldorf_sampson_logpdf,
    "joe": joe_logcdf,
    "gumbel": gumbel_logcdf,
}

#: Copula families covered by the numerical stress tests.
SUPPORTED_COPULAS = ("frank", "normal", "kimeldorf", "joe", "gumbel")


def _dependence_from_raw(copula: str, rho_u):
    """Map the unconstrained dependence parameter to the model scale."""
    copula = copula.lower()
    if copula == "frank":
        return rho_u
    if copula == "normal":
        return (jnp.exp(2.0 * rho_u) - 1.0) / (jnp.exp(2.0 * rho_u) + 1.0)
    if copula in ("kimeldorf", "kimeldorf_sampson"):
        return jnp.maximum(jnp.exp(rho_u) - 1.0, -0.999)
    if copula in ("joe", "gumbel"):
        # theta = 1 + exp(rho_u), so theta >= 1 (theta = 1 is independence).
        return 1.0 + jnp.exp(rho_u)
    raise ValueError(f"unknown copula {copula!r}")


def _rectangle_mass(F1, F1m, F2, F2m, rho, cop_fn):
    """Rectangle probability from four marginal CDF values."""
    return (
        jnp.exp(cop_fn(F1, F2, rho)) + jnp.exp(cop_fn(F1m, F2m, rho))
        - jnp.exp(cop_fn(F1m, F2, rho)) - jnp.exp(cop_fn(F1, F2m, rho))
    )


# ---------------------------------------------------------------------------
# 2.  Marginal NB log-PMF (eq 3 of the paper)
# ---------------------------------------------------------------------------

def nb_log_pmf(k, mu, alpha):
    """NB2 log-PMF for positive alpha on the model scale."""
    return nb2_logpmf_from_mean(k, mu, jnp.log(alpha))


def nb_log_cdf(k, mu, alpha):
    """Log of P(Y <= k) for NB2 parameterisation.

    The CDF is the regularized incomplete beta function
        I_x(a, b) = betainc(a, b, x)
    with
        a = r = 1 / alpha   (frozen)
        b = k + 1           (data, frozen)
        x = r / (r + mu)    (depends on the linear predictor)
    JAX's ``betainc`` differentiates only with respect to the third
    argument ``x``, so we attach ``stop_gradient`` to ``alpha`` and the
    integer count ``k``.  Only the linear predictor ``mu`` retains a
    gradient.

    Because we freeze ``alpha`` in the joint fit (set by
    ``fit_copula_bivariate_nb`` after a univariate NB stage-1 fit), this
    is exactly the right granularity for the two-stage estimator.

    For the ``y - 1`` boundary term, ``k`` can be ``-1`` (any zero-count
    observation), which would otherwise pass ``b = 0`` into ``betainc``.
    JAX's value and first derivative are fine at that boundary, but the
    second derivative (needed for ``jax.hessian``) is NaN. We clamp
    ``k`` to >= 0 before forming ``b_frozen`` (so ``betainc`` is always
    evaluated away from its singular boundary) and instead substitute
    the analytically correct ``log P(Y <= -1) = log(0) = -inf`` (in
    practice a large negative finite number) via an outer ``jnp.where``
    on the *already-clamped*, ``mu``-independent condition ``k < 0``.
    """
    a_frozen = jax.lax.stop_gradient(1.0 / alpha)
    k_clamped = jax.lax.stop_gradient(jnp.maximum(k, 0.0))
    b_frozen = jax.lax.stop_gradient(k_clamped + 1.0)
    x = a_frozen / (a_frozen + mu)
    # log of the regularised incomplete beta
    eps = 1e-300
    ibeta = jsp_special.betainc(a_frozen, b_frozen, jnp.clip(x, eps, 1.0 - eps))
    log_cdf = jnp.log(jnp.clip(ibeta, eps, 1.0))
    return jnp.where(k < 0.0, jnp.full_like(log_cdf, -700.0), log_cdf)


# ---------------------------------------------------------------------------
# 3.  Univariate NB log-LL  (used in stage 1)
# ---------------------------------------------------------------------------

def univariate_nb_loglik(y, x, offset, params):
    beta, la = params[:-1], params[-1]
    alpha = jnp.exp(la)
    eta = x @ beta + offset
    mu = jnp.exp(eta)
    return jnp.sum(nb_log_pmf(y, mu, alpha))


# ---------------------------------------------------------------------------
# 4.  Bivariate Copula Log-Likelihood with FIXED alphas
# ---------------------------------------------------------------------------

def bivariate_copula_loglik(
    y1, y2, x1, x2, off1, off2,
    params, copula="frank",
    alpha_1=None, alpha_2=None,
):
    """Joint log-likelihood for two NB marginals with copula
    dependence. Parameters ``alpha_1`` and ``alpha_2`` are *fixed* —
    fit them first by calling :func:`fit_univariate_nb` twice.

    Parameters
    ----------
    y1, y2 : (n,) arrays
    x1, x2 : (n, k1) / (n, k2)
    off1, off2 : (n,)
    params : (k1 + k2 + 1,) array
        ``[beta1 (k1), beta2 (k2), rho_u]``.
    copula : str  - one of ``"frank"``, ``"normal"``, ``"kimeldorf"``,
        ``"joe"`` or ``"gumbel"``.
    alpha_1, alpha_2 : scalar jax arrays  (FROZEN).
    """
    cop_fn = COPULA_LOGS[copula.lower()]
    k1 = x1.shape[1]
    k2 = x2.shape[1]
    b1 = params[:k1]
    b2 = params[k1: k1 + k2]
    rho_u = params[k1 + k2]

    rho = _dependence_from_raw(copula, rho_u)

    mu1 = jnp.exp(x1 @ b1 + off1)
    mu2 = jnp.exp(x2 @ b2 + off2)

    # CDFs at y and y - 1 (for the two-point 'cell' probability)
    eps = 1e-12
    F1   = jnp.clip(jnp.exp(nb_log_cdf(y1,   mu1, alpha_1)), eps, 1.0 - eps)
    F1m  = jnp.clip(jnp.exp(nb_log_cdf(y1-1, mu1, alpha_1)), eps, 1.0 - eps)
    F2   = jnp.clip(jnp.exp(nb_log_cdf(y2,   mu2, alpha_2)), eps, 1.0 - eps)
    F2m  = jnp.clip(jnp.exp(nb_log_cdf(y2-1, mu2, alpha_2)), eps, 1.0 - eps)

    # Cell probability = C(F1,F2) - C(F1m,F2) - C(F1,F2m) + C(F1m,F2m).
    # This is a difference of *probabilities*, not of their logs -- summing
    # the log-values directly (as a previous version did) computes
    # log(P_pp * P_mm / (P_mp * P_pm)) instead, which is a different (and
    # meaningless) quantity. We must exponentiate, difference, then re-log.
    cell_mass = jnp.clip(
        _rectangle_mass(F1, F1m, F2, F2m, rho, cop_fn), eps, None
    )
    log_copula_mass = jnp.log(cell_mass)

    logp1 = nb_log_pmf(y1, mu1, alpha_1)
    logp2 = nb_log_pmf(y2, mu2, alpha_2)
    logp_cell = (log_copula_mass + logp1 + logp2
                 - jnp.log(jnp.clip(F1 - F1m, eps, None))
                 - jnp.log(jnp.clip(F2 - F2m, eps, None)))
    return jnp.sum(logp_cell)


def copula_cell_health(
    y1, y2, x1, x2, off1, off2,
    params, copula="frank", alpha_1=None, alpha_2=None,
):
    """Audit the rectangle probabilities used by the copula likelihood.

    The values are recomputed at ``params`` and returned as a plain
    ``dict`` so callers can gate publication-quality output on the
    numerical health of a fit. All counts cover the ``n`` observations.

    Keys: ``n_cells``, ``cdf_underflow_cells``, ``cdf_overflow_cells``,
    ``floored_cell_mass``, ``nonpositive_cell_mass``, ``min_cell_mass``,
    ``valid``, ``independence_loglik``, ``loglik``, ``independence_gap``
    and ``independence_nested``. ``valid`` is False when any cell mass is
    floored or non-positive, or when an interior CDF underflowed.
    ``independence_nested`` is True only for a valid fit whose likelihood
    is not materially below the independence baseline.
    """
    if not jax_present:
        raise ImportError("JAX is required for copula_cell_health")
    y1 = jnp.asarray(y1, dtype=jnp.float64)
    y2 = jnp.asarray(y2, dtype=jnp.float64)
    x1 = jnp.asarray(x1, dtype=jnp.float64)
    x2 = jnp.asarray(x2, dtype=jnp.float64)
    off1 = jnp.asarray(off1, dtype=jnp.float64)
    off2 = jnp.asarray(off2, dtype=jnp.float64)
    params = jnp.asarray(params, dtype=jnp.float64)
    k1 = x1.shape[1]
    k2 = x2.shape[1]
    rho = _dependence_from_raw(copula, params[k1 + k2])
    cop_fn = COPULA_LOGS[copula.lower()]

    mu1 = jnp.exp(x1 @ params[:k1] + off1)
    mu2 = jnp.exp(x2 @ params[k1:k1 + k2] + off2)
    eps = 1e-12
    f1 = jnp.exp(nb_log_cdf(y1, mu1, alpha_1))
    f1m = jnp.exp(nb_log_cdf(y1 - 1.0, mu1, alpha_1))
    f2 = jnp.exp(nb_log_cdf(y2, mu2, alpha_2))
    f2m = jnp.exp(nb_log_cdf(y2 - 1.0, mu2, alpha_2))

    # P(Y <= -1) is exactly 0, so clipping that boundary is expected.
    # Count only interior CDFs that the epsilon floor moved.
    interior = (
        (f1 < eps)
        | ((y1 >= 1) & (f1m < eps))
        | (f2 < eps)
        | ((y2 >= 1) & (f2m < eps))
    )
    capped = (
        (f1 > 1.0 - eps)
        | (f1m > 1.0 - eps)
        | (f2 > 1.0 - eps)
        | (f2m > 1.0 - eps)
    )
    F1 = jnp.clip(f1, eps, 1.0 - eps)
    F1m = jnp.clip(f1m, eps, 1.0 - eps)
    F2 = jnp.clip(f2, eps, 1.0 - eps)
    F2m = jnp.clip(f2m, eps, 1.0 - eps)

    cell_mass = _rectangle_mass(F1, F1m, F2, F2m, rho, cop_fn)
    logp1 = nb_log_pmf(y1, mu1, alpha_1)
    logp2 = nb_log_pmf(y2, mu2, alpha_2)
    independence_loglik = float(jnp.sum(logp1 + logp2))
    copula_component = float(jnp.sum(
        jnp.log(jnp.clip(cell_mass, eps, None))
        - jnp.log(jnp.clip(F1 - F1m, eps, None))
        - jnp.log(jnp.clip(F2 - F2m, eps, None))
    ))
    loglik = independence_loglik + copula_component
    underflow = int(jnp.sum(interior))
    floored = int(jnp.sum(cell_mass < eps))
    nonpositive = int(jnp.sum(cell_mass <= 0.0))
    valid = underflow == 0 and floored == 0 and nonpositive == 0
    return {
        "n_cells": int(y1.shape[0]),
        "cdf_underflow_cells": underflow,
        "cdf_overflow_cells": int(jnp.sum(capped)),
        "floored_cell_mass": floored,
        "nonpositive_cell_mass": nonpositive,
        "min_cell_mass": float(jnp.min(cell_mass)),
        "valid": valid,
        "independence_loglik": independence_loglik,
        "loglik": loglik,
        "independence_gap": loglik - independence_loglik,
        "independence_nested": bool(
            valid
            and loglik >= independence_loglik
            - 1e-8 * max(1.0, abs(independence_loglik))
        ),
    }


# ---------------------------------------------------------------------------
# 5.  Famoye (2010) bivariate NB  (eq 7) -- internal optimisation is fine
# ---------------------------------------------------------------------------

def famoye_bivariate_nb_loglik(
    y1, y2, x1, x2, off1, off2, params,
    alpha_1=None, alpha_2=None,
):
    """Famoye bivariate NB with FIXED alphas."""
    k1 = x1.shape[1]
    k2 = x2.shape[1]
    b1 = params[:k1]
    b2 = params[k1: k1 + k2]
    rho = params[k1 + k2]
    phi1 = jnp.exp(alpha_1) if (isinstance(alpha_1, float) and alpha_1 < 0) else alpha_1
    phi2 = jnp.exp(alpha_2) if (isinstance(alpha_2, float) and alpha_2 < 0) else alpha_2
    # alpha_1 / alpha_2 are already the *unconstrained* fit values when
    # supplied as floats from stage 1; if they look like log(alpha) we
    # exponentiate.  In practice the wrapper always supplies positive
    # phi so we leave them as-is.
    if isinstance(alpha_1, (int, float)):
        phi1 = float(alpha_1) if alpha_1 > 0 else float(np.exp(alpha_1))
        phi2 = float(alpha_2) if alpha_2 > 0 else float(np.exp(alpha_2))
    phi1 = jnp.asarray(phi1)
    phi2 = jnp.asarray(phi2)

    mu1 = jnp.exp(x1 @ b1 + off1)
    mu2 = jnp.exp(x2 @ b2 + off2)
    g1 = mu1 / (phi1 - 1.0 + mu1)
    g2 = mu2 / (phi2 - 1.0 + mu2)
    c1 = jnp.power(jnp.maximum(1.0 - g1, 1e-12), phi1 - 1.0)
    c2 = jnp.power(jnp.maximum(1.0 - g2, 1e-12), phi2 - 1.0)
    logp1 = nb_log_pmf(y1, mu1, phi1)
    logp2 = nb_log_pmf(y2, mu2, phi2)
    # The correction bracket 1 + rho*(...)*( ...) can stray below 0 for
    # counts/rho combinations outside the range this baseline was tuned
    # for (unlike the copula-based models, Famoye's bracket has no
    # built-in normalisation keeping it in a valid range). log1p of a
    # sub -1 argument is NaN, so clip the bracket to stay positive --
    # this only affects regions where the Famoye approximation itself
    # is already breaking down, not the well-behaved interior.
    bracket = 1.0 + rho * (jnp.exp(y1) - c1) * (jnp.exp(y2) - c2)
    log_correction = jnp.log(jnp.clip(bracket, 1e-12, None))
    return jnp.sum(logp1 + logp2 + log_correction)


# ---------------------------------------------------------------------------
# 6.  Marshall-Olkin (1985) shared-frailty bivariate NB  (eq 6)
# ---------------------------------------------------------------------------

def marshall_olkin_nb_loglik(y1, y2, x1, x2, off1, off2, params, alpha=None):
    """Marshall-Olkin with shared-frailty alpha (assumed fixed)."""
    k1 = x1.shape[1]
    k2 = x2.shape[1]
    b1 = params[:k1]
    b2 = params[k1: k1 + k2]
    if isinstance(alpha, (int, float)):
        phi = float(alpha) if alpha > 0 else float(np.exp(alpha))
    else:
        phi = jnp.asarray(alpha)
    mu1 = jnp.exp(x1 @ b1 + off1)
    mu2 = jnp.exp(x2 @ b2 + off2)
    Y = y1 + y2
    lam = mu1 + mu2
    log_joint = (
        jsp_special.gammaln(Y + phi)
        - jsp_special.gammaln(y1 + 1.0)
        - jsp_special.gammaln(y2 + 1.0)
        - jsp_special.gammaln(phi)
        + y1 * jnp.log(mu1 / (lam + 1.0))
        + y2 * jnp.log(mu2 / (lam + 1.0))
        + phi * jnp.log(1.0 / (lam + 1.0))
    )
    return jnp.sum(log_joint)


# ---------------------------------------------------------------------------
# 7.  Stage 1 helpers  (univariate NB fits)
# ---------------------------------------------------------------------------

def fit_univariate_nb(
    y, x, offset,
    feature_names=None,
    method="scipy-lbfgsb",
    maxiter=500,
):
    """Fit a single NB regression. Returns a dict with the standard
    information criteria plus the fitted linear coefficients and
    overdispersion alpha."""
    if not jax_present:
        raise ImportError("JAX required for fit_univariate_nb")
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    n = len(y); k = x.shape[1]

    @jax.jit
    def ll(p):
        return univariate_nb_loglik(jnp.asarray(y), jnp.asarray(x),
                                    jnp.asarray(off), p)

    init = jnp.zeros(k + 1)
    if k > 0:
        init = init.at[0].set(np.log(max(np.mean(y) / max(np.mean(np.exp(off)), 1e-6), 0.01)))
    init = init.at[k].set(-1.0)

    if method == "scipy-lbfgsb":
        g = jax.jit(jax.grad(lambda p: -ll(p)))
        def obj(p):
            return float(-ll(jnp.asarray(p))), np.asarray(g(jnp.asarray(p)))
        res = _scipy_minimize(obj, np.asarray(init), jac=True,
                              method="L-BFGS-B", options={"maxiter": maxiter})
        params = jnp.asarray(res.x)
        success = bool(res.success)
    else:
        from jaxopt import BFGS
        solver = BFGS(fun=lambda p: -ll(p), maxiter=maxiter, tol=1e-6)
        res = solver.run(init)
        params = res.params
        success = bool(res.state.error < 1e-5)

    pp = np.asarray(params)
    b = pp[:k]; la = float(pp[k])
    alpha = float(np.exp(la))
    ll_val = float(ll(params))
    kp = len(pp)
    return {
        "n": n, "k": kp, "loglik": ll_val,
        "aic": 2 * kp - 2 * ll_val,
        "bic": kp * np.log(n) - 2 * ll_val,
        "coef": b, "alpha": alpha,
        "la": la, "converged": success,
        "feature_names": list(feature_names or [f"x{i}" for i in range(k)]),
    }


# ---------------------------------------------------------------------------
# 8.  Hessian-based standard errors
# ---------------------------------------------------------------------------

def _se_from_hessian(hess_np, n_params):
    """Ridge-regularised inverse Hessian standard errors."""
    H = np.where(np.isfinite(hess_np), hess_np, 0.0)

    try:
        eigvals, eigvecs = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        return np.full(n_params, np.nan)

    max_ev = float(np.max(np.abs(eigvals)))
    if max_ev <= 0 or not np.isfinite(max_ev):
        return np.full(n_params, np.nan)

    ridge = float(np.clip(max_ev * 1e-6, 1e-12, 1e-4))
    inv_eigvals = 1.0 / (eigvals + ridge)
    cov_np = (eigvecs * inv_eigvals) @ eigvecs.T

    diag_cov = np.diag(cov_np)
    diag_cov = np.where(diag_cov > 0, diag_cov, 1.0 / ridge)
    return np.sqrt(diag_cov)


def _hessian_se(neg_ll, params):
    """Ridge-regularised Hessian-inversion standard errors.

    Mirrors ``compute_standard_errors`` in ``main_hpc.py``: ``neg_ll``
    must be the *negative* log-likelihood (so its Hessian is the
    observed Fisher information). Every parameter gets a finite SE --
    flat likelihood directions get a large (rather than NaN) SE, which
    is more informative for diagnosing identification problems than a
    missing value would be.
    """
    params_np = np.asarray(params, dtype=float)
    hess_np = np.asarray(jax.hessian(neg_ll)(jnp.asarray(params_np)), dtype=float)
    return _se_from_hessian(hess_np, len(params_np))


def _finite_difference_se(func, params):
    """Central-difference Hessian SE for objectives that mix gradients.

    The bivariate normal CDF is differentiable in the linear predictor and
    dependence parameters, but JAX has no beta-function derivative for the
    overdispersion parameters.  Joint MLE replaces those two gradient
    entries with central differences, so its observed Hessian is computed
    numerically as well.
    """
    p = np.asarray(params, dtype=float).copy()
    d = len(p)
    f0 = float(func(p))
    h = 1e-4 * np.maximum(1.0, np.abs(p))
    H = np.zeros((d, d), dtype=float)
    for i in range(d):
        step = np.zeros(d)
        step[i] = h[i]
        fp = float(func(p + step))
        fm = float(func(p - step))
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] ** 2)
    for i in range(d):
        for j in range(i + 1, d):
            e_i = np.zeros(d); e_i[i] = h[i]
            e_j = np.zeros(d); e_j[j] = h[j]
            fpp = float(func(p + e_i + e_j))
            fpm = float(func(p + e_i - e_j))
            fmp = float(func(p - e_i + e_j))
            fmm = float(func(p - e_i - e_j))
            value = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = value
            H[j, i] = value
    return _se_from_hessian(H, d)


def _z_p(coef, se):
    coef = np.asarray(coef, dtype=float)
    se = np.asarray(se, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, coef / se, np.nan)
    p = 2.0 * (1.0 - _scipy_stats.norm.cdf(np.abs(z))) if _scipy_stats is not None else np.full_like(z, np.nan)
    return z, p


def _sig_stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# 9.  Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BivariateCopulaFit:
    copula: str
    coef_1: np.ndarray
    alpha_1: float
    coef_2: np.ndarray
    alpha_2: float
    rho: float
    rho_u: float
    loglik: float
    aic: float
    bic: float
    n: int
    k: int
    method: str
    converged: bool
    feature_names_1: list = field(default_factory=list)
    feature_names_2: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    se_1: np.ndarray = field(default_factory=lambda: np.array([]))
    se_2: np.ndarray = field(default_factory=lambda: np.array([]))
    se_rho: float = float("nan")
    numerical_health: dict = field(default_factory=dict)

    @property
    def z_1(self):
        return _z_p(self.coef_1, self.se_1)[0]

    @property
    def p_1(self):
        return _z_p(self.coef_1, self.se_1)[1]

    @property
    def z_2(self):
        return _z_p(self.coef_2, self.se_2)[0]

    @property
    def p_2(self):
        return _z_p(self.coef_2, self.se_2)[1]

    @property
    def z_rho(self):
        if not np.isfinite(self.se_rho) or self.se_rho <= 0:
            return float("nan")
        return self.rho / self.se_rho

    @property
    def p_rho(self):
        z = self.z_rho
        if not np.isfinite(z) or _scipy_stats is None:
            return float("nan")
        return float(2.0 * (1.0 - _scipy_stats.norm.cdf(abs(z))))

    def summary(self) -> str:
        has_se = self.se_1.size == len(self.coef_1) and self.se_1.size > 0
        out = [
            f"Bivariate NB fit ({self.copula})   "
            f"n = {self.n}   k = {self.k}",
            f"Log-likelihood: {self.loglik:.4f}   "
            f"AIC = {self.aic:.2f}   BIC = {self.bic:.2f}",
        ]
        if np.isfinite(self.se_rho):
            p_rho = self.p_rho
            out.append(
                f"rho = {self.rho:.4f} (raw = {self.rho_u:.4f})  "
                f"SE = {self.se_rho:.4f}  z = {self.z_rho:.3f}  "
                f"p = {p_rho:.4f} {_sig_stars(p_rho)}"
            )
        else:
            out.append(f"rho = {self.rho:.4f} (raw = {self.rho_u:.4f})")
        out.append("")
        out.append("Response 1:")
        z1, p1 = (self.z_1, self.p_1) if has_se else (None, None)
        for i, (nm, b) in enumerate(zip(self.feature_names_1, self.coef_1)):
            if has_se:
                out.append(f"  {nm:30s}  {b:+10.4f}  SE={self.se_1[i]:8.4f}  "
                           f"z={z1[i]:+7.3f}  p={p1[i]:6.4f} {_sig_stars(p1[i])}")
            else:
                out.append(f"  {nm:30s}  {b:+10.4f}")
        out.append(f"  {'alpha_1 (overdispersion)':30s}  {self.alpha_1:10.4f}")
        out.append("Response 2:")
        has_se2 = self.se_2.size == len(self.coef_2) and self.se_2.size > 0
        z2, p2 = (self.z_2, self.p_2) if has_se2 else (None, None)
        for i, (nm, b) in enumerate(zip(self.feature_names_2, self.coef_2)):
            if has_se2:
                out.append(f"  {nm:30s}  {b:+10.4f}  SE={self.se_2[i]:8.4f}  "
                           f"z={z2[i]:+7.3f}  p={p2[i]:6.4f} {_sig_stars(p2[i])}")
            else:
                out.append(f"  {nm:30s}  {b:+10.4f}")
        out.append(f"  {'alpha_2 (overdispersion)':30s}  {self.alpha_2:10.4f}")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# 9.  Joint copula NB fitter (two-stage)
# ---------------------------------------------------------------------------

def _copula_rho_bounds(copula):
    copula = copula.lower()
    if copula == "frank":
        return -8.0, 8.0
    if copula == "normal":
        return -3.0, 3.0
    if copula in ("joe", "gumbel"):
        return -8.0, 4.0
    if copula in ("kimeldorf", "kimeldorf_sampson"):
        return -8.0, 6.0
    raise ValueError(f"unknown copula {copula!r}")


def _copula_rho_start(copula, y1, y2):
    try:
        from scipy.stats import pearsonr
        r = float(pearsonr(np.asarray(y1), np.asarray(y2))[0])
    except Exception:
        r = 0.0
    copula = copula.lower()
    if copula == "frank":
        return max(0.5, r * 4.0)
    if copula == "normal":
        return float(0.5 * np.arctanh(max(min(r, 0.9), -0.9))) if abs(r) > 1e-6 else 0.1
    if copula in ("joe", "gumbel"):
        return float(np.log(max(0.2, 2.0 * max(r, 0.0))))
    return max(0.1, float(np.log(1.0 + max(r, 0.0))))


def _rho_se_from_raw(copula, rho, se_rho_u):
    copula = copula.lower()
    if copula == "frank":
        return se_rho_u
    if copula == "normal":
        return se_rho_u * (1.0 - rho ** 2)
    if copula in ("joe", "gumbel"):
        return se_rho_u * (rho - 1.0)
    return se_rho_u * (rho + 1.0)


def _fit_copula_ifm_or_joint(
    y1, y2, x1, x2, offset1, offset2,
    copula, feature_names_1, feature_names_2,
    method, n_iter, n_starts, on_failure, estimation,
):
    """Fit bivariate copula NB by IFM or full joint maximum likelihood."""
    copula_key = copula.lower()
    if copula_key == "kimeldorf_sampson":
        copula_key = "kimeldorf"
    if copula_key not in SUPPORTED_COPULAS:
        raise ValueError(f"unknown copula {copula!r}")
    if method != "scipy-lbfgsb":
        raise ValueError(
            f"estimation={estimation!r} requires method='scipy-lbfgsb'"
        )

    n = len(y1)
    k1 = x1.shape[1]
    k2 = x2.shape[1]
    fnames1 = list(feature_names_1 or [f"x1_{i}" for i in range(k1)])
    fnames2 = list(feature_names_2 or [f"x2_{i}" for i in range(k2)])

    # Stage 1 margins are required both for IFM and for joint starting values.
    univ1 = fit_univariate_nb(
        y1, x1, offset1, feature_names=feature_names_1,
        method="scipy-lbfgsb", maxiter=n_iter,
    )
    univ2 = fit_univariate_nb(
        y2, x2, offset2, feature_names=feature_names_2,
        method="scipy-lbfgsb", maxiter=n_iter,
    )
    margin_ok = bool(univ1["converged"]) and bool(univ2["converged"])
    b1_m = np.asarray(univ1["coef"], dtype=float)
    b2_m = np.asarray(univ2["coef"], dtype=float)
    a1_m = float(univ1["alpha"])
    a2_m = float(univ2["alpha"])
    rho_lb, rho_ub = _copula_rho_bounds(copula_key)
    rho_u0 = _copula_rho_start(copula_key, y1, y2)
    rng = np.random.default_rng(0)
    rho_starts = [float(rho_u0)]
    for _ in range(n_starts - 1):
        rho_starts.append(float(rng.uniform(rho_lb, rho_ub)))

    y1j = jnp.asarray(y1); y2j = jnp.asarray(y2)
    x1j = jnp.asarray(x1); x2j = jnp.asarray(x2)
    off1j = jnp.asarray(offset1); off2j = jnp.asarray(offset2)

    se_alpha_1 = float("nan")
    se_alpha_2 = float("nan")
    if estimation == "ifm":
        b1_j = jnp.asarray(b1_m); b2_j = jnp.asarray(b2_m)
        a1_j = jnp.asarray(a1_m); a2_j = jnp.asarray(a2_m)

        def nll_rho(r):
            p_lin = jnp.concatenate([b1_j, b2_j, jnp.reshape(r[0], (1,))])
            return -bivariate_copula_loglik(
                y1j, y2j, x1j, x2j, off1j, off2j, p_lin,
                copula=copula_key, alpha_1=a1_j, alpha_2=a2_j,
            )

        nll_rho_jit = jax.jit(nll_rho)
        grad_rho_jit = jax.jit(jax.grad(nll_rho))

        def obj_rho(r):
            rj = jnp.asarray(r)
            return float(nll_rho_jit(rj)), np.asarray(grad_rho_jit(rj))

        bounds = [(rho_lb, rho_ub)]
        best_res = None
        best_nll = np.inf
        start_logliks = []
        for rho_start in rho_starts:
            trial = _scipy_minimize(
                obj_rho, np.array([rho_start]), jac=True,
                method="L-BFGS-B", bounds=bounds,
                options={"maxiter": n_iter, "ftol": 1e-7},
            )
            trial_nll = float(trial.fun)
            start_logliks.append(-trial_nll)
            if trial_nll < best_nll:
                best_nll = trial_nll
                best_res = trial
        if best_res is None:
            raise RuntimeError(
                f"Copula fit ({copula_key}) failed: every optimizer run "
                "returned a non-finite objective"
            )
        rho_u = float(best_res.x[0])
        converged_opt = bool(best_res.success)
        message = str(getattr(best_res, "message", ""))
        iterations = int(getattr(best_res, "nit", -1))
        at_bound = bool(
            abs(rho_u - rho_lb) < 1e-3 or abs(rho_u - rho_ub) < 1e-3
        )
        b1_fit = b1_m
        b2_fit = b2_m
        alpha_1 = a1_m
        alpha_2 = a2_m
        pp_lin = np.concatenate([b1_fit, b2_fit, [rho_u]])
        ll_val = -float(nll_rho_jit(jnp.asarray([rho_u])))

        def univ_nll1(p):
            return -univariate_nb_loglik(y1j, x1j, off1j, p)

        def univ_nll2(p):
            return -univariate_nb_loglik(y2j, x2j, off2j, p)

        se1_all = _hessian_se(
            univ_nll1, np.concatenate([b1_fit, [np.log(alpha_1)]])
        )
        se2_all = _hessian_se(
            univ_nll2, np.concatenate([b2_fit, [np.log(alpha_2)]])
        )
        se_1 = se1_all[:k1]
        se_2 = se2_all[:k2]
        se_alpha_1 = float(se1_all[-1])
        se_alpha_2 = float(se2_all[-1])
        se_rho_u = float(_hessian_se(nll_rho, np.array([rho_u]))[0])
    else:
        alpha1_idx = k1 + k2
        alpha2_idx = k1 + k2 + 1
        rho_idx = k1 + k2 + 2

        def nll_full(theta):
            b1 = theta[:k1]
            b2 = theta[k1:k1 + k2]
            la1 = theta[alpha1_idx]
            la2 = theta[alpha2_idx]
            ru = theta[rho_idx]
            p_lin = jnp.concatenate([b1, b2, jnp.reshape(ru, (1,))])
            return -bivariate_copula_loglik(
                y1j, y2j, x1j, x2j, off1j, off2j, p_lin,
                copula=copula_key,
                alpha_1=jnp.exp(la1), alpha_2=jnp.exp(la2),
            )

        nll_full_jit = jax.jit(nll_full)
        grad_full_jit = jax.jit(jax.grad(nll_full))

        def obj_full(p):
            p_arr = np.asarray(p, dtype=float)
            pj = jnp.asarray(p_arr)
            val = float(nll_full_jit(pj))
            grad = np.array(grad_full_jit(pj), dtype=float, copy=True)
            # JAX cannot differentiate the NB CDF through its alpha argument.
            # Replace the two log-alpha gradient entries with central diffs.
            h = 1e-5
            for idx in (alpha1_idx, alpha2_idx):
                plus = p_arr.copy(); plus[idx] += h
                minus = p_arr.copy(); minus[idx] -= h
                grad[idx] = (
                    float(nll_full_jit(jnp.asarray(plus)))
                    - float(nll_full_jit(jnp.asarray(minus)))
                ) / (2.0 * h)
            return val, grad

        bounds = (
            [(None, None)] * (k1 + k2)
            + [(-15.0, 10.0), (-15.0, 10.0), (rho_lb, rho_ub)]
        )
        init_tail = np.array(
            [np.log(a1_m), np.log(a2_m), 0.0], dtype=float
        )
        best_res = None
        best_nll = np.inf
        start_logliks = []
        for rho_start in rho_starts:
            start = np.concatenate([b1_m, b2_m, init_tail.copy()])
            start[rho_idx] = rho_start
            trial = _scipy_minimize(
                obj_full, start, jac=True, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": n_iter, "ftol": 1e-7},
            )
            trial_nll = float(trial.fun)
            start_logliks.append(-trial_nll)
            if trial_nll < best_nll:
                best_nll = trial_nll
                best_res = trial
        if best_res is None:
            raise RuntimeError(
                f"Copula fit ({copula_key}) failed: every optimizer run "
                "returned a non-finite objective"
            )
        best = np.asarray(best_res.x, dtype=float)
        b1_fit = best[:k1]
        b2_fit = best[k1:k1 + k2]
        alpha_1 = float(np.exp(best[alpha1_idx]))
        alpha_2 = float(np.exp(best[alpha2_idx]))
        rho_u = float(best[rho_idx])
        pp_lin = np.concatenate([b1_fit, b2_fit, [rho_u]])
        ll_val = -float(nll_full_jit(jnp.asarray(best)))
        converged_opt = bool(best_res.success)
        message = str(getattr(best_res, "message", ""))
        iterations = int(getattr(best_res, "nit", -1))
        at_bound = bool(
            abs(rho_u - rho_lb) < 1e-3 or abs(rho_u - rho_ub) < 1e-3
        )
        se_full = _finite_difference_se(
            lambda p: float(nll_full_jit(jnp.asarray(p))), best
        )
        se_1 = se_full[:k1]
        se_2 = se_full[k1:k1 + k2]
        se_alpha_1 = float(se_full[alpha1_idx])
        se_alpha_2 = float(se_full[alpha2_idx])
        se_rho_u = float(se_full[rho_idx])

    converged = bool(converged_opt and margin_ok)
    rho = float(_dependence_from_raw(copula_key, rho_u))
    se_rho = float(_rho_se_from_raw(copula_key, rho, se_rho_u))
    health = copula_cell_health(
        y1, y2, x1, x2, offset1, offset2,
        pp_lin, copula=copula_key,
        alpha_1=float(alpha_1), alpha_2=float(alpha_2),
    )
    health.update({
        "optimizer": "scipy-lbfgsb",
        "optimizer_success": bool(converged_opt),
        "optimizer_message": message,
        "optimizer_iterations": iterations,
        "n_starts": int(len(rho_starts)),
        "start_logliks": list(start_logliks) or [ll_val],
        "rho_u_at_bound": at_bound,
        "rho_u_lower_bound": float(rho_lb),
        "rho_u_upper_bound": float(rho_ub),
        "estimator": estimation,
        "margin_converged_1": bool(univ1["converged"]),
        "margin_converged_2": bool(univ2["converged"]),
    })
    failure = None
    if not converged:
        if not margin_ok:
            failure = (
                f"Copula fit ({copula_key}) did not converge: "
                "one or both marginal NB fits did not converge"
            )
        else:
            failure = (
                f"Copula fit ({copula_key}) did not converge: "
                f"{message or 'no message'}"
            )
    elif not health["valid"]:
        failure = (
            f"Copula fit ({copula_key}) is numerically invalid: "
            f"{health['floored_cell_mass']} floored and "
            f"{health['nonpositive_cell_mass']} non-positive cell masses, "
            f"{health['cdf_underflow_cells']} CDF underflows"
        )
    if failure is not None:
        if on_failure == "raise":
            raise RuntimeError(failure)
        if on_failure == "warn":
            warnings.warn(failure, RuntimeWarning, stacklevel=2)

    kpar = k1 + k2 + 3
    return BivariateCopulaFit(
        copula=copula_key,
        coef_1=np.asarray(b1_fit),
        alpha_1=float(alpha_1),
        coef_2=np.asarray(b2_fit),
        alpha_2=float(alpha_2),
        rho=float(rho),
        rho_u=float(rho_u),
        loglik=float(ll_val),
        aic=2 * kpar - 2 * ll_val,
        bic=kpar * np.log(n) - 2 * ll_val,
        n=int(n),
        k=int(kpar),
        method="scipy-lbfgsb",
        converged=bool(converged),
        feature_names_1=fnames1,
        feature_names_2=fnames2,
        se_1=se_1,
        se_2=se_2,
        se_rho=float(se_rho),
        extra={
            "estimator": estimation,
            "se_log_alpha_1": float(se_alpha_1),
            "se_log_alpha_2": float(se_alpha_2),
        },
        numerical_health=health,
    )


def fit_copula_bivariate_nb(
    y1, y2, x1, x2, offset1, offset2,
    copula: str = "frank",
    feature_names_1=None, feature_names_2=None,
    alpha_1: Optional[float] = None,
    alpha_2: Optional[float] = None,
    method: str = "scipy-lbfgsb",
    n_iter: int = 500,
    n_starts: int = 1,
    on_failure: str = "warn",
    estimation: str = "two-stage",
):
    """Bivariate NB with a Sklar-type copula, fit in two stages.

    If ``alpha_1`` / ``alpha_2`` are not supplied, they are obtained
    by fitting two independent univariate NB regressions.

    ``n_starts`` > 1 adds deterministic multistart runs that vary the
    dependence parameter and keeps the best ``scipy-lbfgsb`` result.
    ``on_failure`` is ``"warn"`` (default), ``"raise"`` or ``"ignore"``.
    It applies when the optimizer does not converge or when the fitted
    cell masses are numerically invalid.

    ``estimation`` selects the estimator:

    * ``"two-stage"`` (default): fit margins for the starting alphas,
      then re-optimise both linear predictors and dependence.
    * ``"ifm"``: fit each NB margin first and hold all marginal
      coefficients and alphas fixed while optimising the copula parameter.
    * ``"joint"``: maximise the full copula likelihood over both linear
      predictors, both overdispersion parameters and dependence.
    """
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    if estimation not in ("two-stage", "ifm", "joint"):
        raise ValueError(
            "estimation must be 'two-stage', 'ifm' or 'joint'"
        )
    if estimation in ("ifm", "joint") and method != "scipy-lbfgsb":
        raise ValueError(
            f"estimation={estimation!r} requires method='scipy-lbfgsb'"
        )
    if method == "jax-bfgs" and n_starts > 1:
        raise ValueError("n_starts > 1 requires method='scipy-lbfgsb'")
    if on_failure not in ("warn", "raise", "ignore"):
        raise ValueError("on_failure must be 'warn', 'raise' or 'ignore'")
    if not jax_present:
        raise ImportError("JAX is required for fit_copula_bivariate_nb")

    y1 = np.asarray(y1, dtype=np.float64)
    y2 = np.asarray(y2, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    offset1 = np.asarray(offset1, dtype=np.float64)
    offset2 = np.asarray(offset2, dtype=np.float64)
    n = len(y1); k1 = x1.shape[1]; k2 = x2.shape[1]
    if estimation in ("ifm", "joint"):
        if alpha_1 is not None or alpha_2 is not None:
            raise ValueError(
                f"estimation={estimation!r} estimates the marginal alphas; "
                "do not pass alpha_1 or alpha_2"
            )
        return _fit_copula_ifm_or_joint(
            y1, y2, x1, x2, offset1, offset2,
            copula=copula,
            feature_names_1=feature_names_1,
            feature_names_2=feature_names_2,
            method=method,
            n_iter=n_iter,
            n_starts=n_starts,
            on_failure=on_failure,
            estimation=estimation,
        )

    if alpha_1 is None:
        univ1 = fit_univariate_nb(y1, x1, offset1,
                                    feature_names=feature_names_1)
        alpha_1 = univ1["alpha"]
    if alpha_2 is None:
        univ2 = fit_univariate_nb(y2, x2, offset2,
                                    feature_names=feature_names_2)
        alpha_2 = univ2["alpha"]

    a1_jax = jnp.asarray(float(alpha_1))
    a2_jax = jnp.asarray(float(alpha_2))

    @jax.jit
    def neg_ll(p):
        return -bivariate_copula_loglik(
            jnp.asarray(y1), jnp.asarray(y2),
            jnp.asarray(x1), jnp.asarray(x2),
            jnp.asarray(offset1), jnp.asarray(offset2),
            p, copula=copula,
            alpha_1=a1_jax, alpha_2=a2_jax,
        )

    init = jnp.zeros(k1 + k2 + 1)
    if k1 > 0:
        # warm-start using the univariate intercept coefficient
        init = init.at[0].set(np.log(max(y1.mean() / max(np.exp(offset1).mean(), 1e-6), 0.01)))
        if k1 > 1:
            init = init.at[1].set(0.1)
    if k2 > 0:
        init = init.at[k1].set(np.log(max(y2.mean() / max(np.exp(offset2).mean(), 1e-6), 0.01)))
        if k2 > 1:
            init = init.at[k1 + 1].set(0.1)
    # Warm-start rho_u from the empirical Pearson correlation of the two
    # responses using the shared family-specific mapping.
    rho_u0 = _copula_rho_start(copula, y1, y2)
    init = init.at[k1 + k2].set(rho_u0)

    used_method = method
    scipy_starts = 1
    scipy_start_logliks: list = []
    rho_lb = rho_ub = float("nan")
    if method == "jax-bfgs":
        try:
            from jaxopt import BFGS
            solver = BFGS(fun=neg_ll, maxiter=n_iter, tol=1e-6)
            res = solver.run(init)
            params = res.params
            converged = bool(res.state.error < 1e-5)
            message = ""
            iterations = int(getattr(res.state, "iter_num", -1))
            at_bound = False
        except Exception:
            used_method = "scipy-lbfgsb"

    if used_method == "scipy-lbfgsb":
        g = jax.jit(jax.grad(neg_ll))
        # Bound rho_u to a safe interval; for each copula this maps to the
        # allowed dependence range.  Other parameters are unbounded.
        rho_lb, rho_ub = _copula_rho_bounds(copula)
        bounds = [(None, None)] * (k1 + k2) + [(rho_lb, rho_ub)]
        def obj(p):
            return float(neg_ll(jnp.asarray(p))), np.asarray(g(jnp.asarray(p)))

        # Deterministic multistart: the warm start plus starts that vary
        # only the dependence parameter. Bad starts cannot lower the
        # result because the best run wins.
        starts = [np.asarray(init, dtype=float)]
        rng = np.random.default_rng(0)
        for _ in range(n_starts - 1):
            start = np.asarray(init, dtype=float).copy()
            start[k1 + k2] = rng.uniform(rho_lb, rho_ub)
            starts.append(start)

        best_res = None
        best_nll = np.inf
        start_logliks = []
        for start in starts:
            trial = _scipy_minimize(
                obj, start, jac=True, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": n_iter, "ftol": 1e-7},
            )
            trial_nll = float(trial.fun)
            start_logliks.append(-trial_nll)
            if trial_nll < best_nll:
                best_nll = trial_nll
                best_res = trial
        if best_res is None:
            raise RuntimeError(
                f"Copula fit ({copula}) failed: every optimizer run "
                "returned a non-finite objective"
            )
        res = best_res
        params = jnp.asarray(res.x)
        converged = bool(res.success)
        message = str(getattr(res, "message", ""))
        iterations = int(getattr(res, "nit", -1))
        rho_u_fit = float(res.x[k1 + k2])
        at_bound = bool(
            abs(rho_u_fit - rho_lb) < 1e-3 or abs(rho_u_fit - rho_ub) < 1e-3
        )
        scipy_starts = len(starts)
        scipy_start_logliks = start_logliks

    pp = np.asarray(params)
    b1 = pp[:k1]; b2 = pp[k1: k1 + k2]; rho_u = float(pp[k1 + k2])
    rho = float(_dependence_from_raw(copula, rho_u))
    ll_val = -float(neg_ll(jnp.asarray(pp)))
    kpar = len(pp)

    se_full = _hessian_se(neg_ll, pp)
    se_1 = se_full[:k1]
    se_2 = se_full[k1: k1 + k2]
    se_rho_u = float(se_full[k1 + k2])
    se_rho = float(_rho_se_from_raw(copula, rho, se_rho_u))

    health = copula_cell_health(
        y1, y2, x1, x2, offset1, offset2,
        pp, copula=copula, alpha_1=float(alpha_1), alpha_2=float(alpha_2),
    )
    health.update({
        "optimizer": str(used_method),
        "optimizer_success": bool(converged),
        "optimizer_message": message,
        "optimizer_iterations": iterations,
        "n_starts": int(scipy_starts),
        "start_logliks": list(scipy_start_logliks) or [ll_val],
        "rho_u_at_bound": at_bound,
        "rho_u_lower_bound": float(rho_lb),
        "rho_u_upper_bound": float(rho_ub),
    })
    failure = None
    if not converged:
        failure = (
            f"Copula fit ({copula}) did not converge: "
            f"{message or 'no message'}"
        )
    elif not health["valid"]:
        failure = (
            f"Copula fit ({copula}) is numerically invalid: "
            f"{health['floored_cell_mass']} floored and "
            f"{health['nonpositive_cell_mass']} non-positive cell masses, "
            f"{health['cdf_underflow_cells']} CDF underflows"
        )
    if failure is not None:
        if on_failure == "raise":
            raise RuntimeError(failure)
        if on_failure == "warn":
            warnings.warn(failure, RuntimeWarning, stacklevel=2)

    return BivariateCopulaFit(
        copula=copula,
        coef_1=b1, alpha_1=float(alpha_1),
        coef_2=b2, alpha_2=float(alpha_2),
        rho=float(rho), rho_u=rho_u,
        loglik=ll_val, aic=2 * kpar - 2 * ll_val,
        bic=kpar * np.log(n) - 2 * ll_val,
        n=int(n), k=int(kpar), method=str(used_method),
        converged=bool(converged),
        feature_names_1=list(feature_names_1 or [f"x1_{i}" for i in range(k1)]),
        feature_names_2=list(feature_names_2 or [f"x2_{i}" for i in range(k2)]),
        se_1=se_1, se_2=se_2, se_rho=float(se_rho),
        numerical_health=health,
    )


# ---------------------------------------------------------------------------
# 10.  Famoye (no copula) joint fit, two-stage
# ---------------------------------------------------------------------------

def fit_famoye_nb(
    y1, y2, x1, x2, offset1, offset2,
    feature_names_1=None, feature_names_2=None,
    alpha_1: Optional[float] = None,
    alpha_2: Optional[float] = None,
    method="scipy-lbfgsb", n_iter=500,
):
    if not jax_present:
        raise ImportError("JAX required for fit_famoye_nb")
    y1 = np.asarray(y1, dtype=np.float64); y2 = np.asarray(y2, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64); x2 = np.asarray(x2, dtype=np.float64)
    offset1 = np.asarray(offset1, dtype=np.float64); offset2 = np.asarray(offset2, dtype=np.float64)
    n = len(y1); k1 = x1.shape[1]; k2 = x2.shape[1]

    if alpha_1 is None:
        alpha_1 = fit_univariate_nb(y1, x1, offset1)["alpha"]
    if alpha_2 is None:
        alpha_2 = fit_univariate_nb(y2, x2, offset2)["alpha"]
    a1, a2 = float(alpha_1), float(alpha_2)

    @jax.jit
    def neg_ll(p):
        return -famoye_bivariate_nb_loglik(
            jnp.asarray(y1), jnp.asarray(y2),
            jnp.asarray(x1), jnp.asarray(x2),
            jnp.asarray(offset1), jnp.asarray(offset2), p,
            alpha_1=a1, alpha_2=a2,
        )

    init = jnp.zeros(k1 + k2 + 1)
    init = init.at[0].set(np.log(max(y1.mean() / max(np.exp(offset1).mean(), 1e-6), 0.01)))
    init = init.at[k1].set(np.log(max(y2.mean() / max(np.exp(offset2).mean(), 1e-6), 0.01)))
    init = init.at[k1 + k2].set(0.0)

    if method == "jax-bfgs":
        try:
            from jaxopt import BFGS
            solver = BFGS(fun=neg_ll, maxiter=n_iter, tol=1e-6)
            res = solver.run(init)
            params = res.params
            converged = bool(res.state.error < 1e-5)
        except Exception:
            method = "scipy-lbfgsb"

    if method == "scipy-lbfgsb":
        g = jax.jit(jax.grad(neg_ll))
        def obj(p):
            return float(neg_ll(jnp.asarray(p))), np.asarray(g(jnp.asarray(p)))
        # The FGM-style correction term used by Famoye's bivariate NB only
        # keeps the joint density non-negative everywhere for |rho| <= 1
        # (the classical FGM constraint). Without a bound the optimiser
        # can run away to +-inf once the bracket-clipping (added for JAX
        # stability) saturates, since nothing in the unclipped region then
        # penalises further increases in rho.
        bounds = [(None, None)] * (k1 + k2) + [(-1.0, 1.0)]
        res = _scipy_minimize(obj, np.asarray(init), jac=True,
                              method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": n_iter})
        params = jnp.asarray(res.x)
        converged = bool(res.success)

    pp = np.asarray(params); rho = float(pp[k1 + k2]); rho_u = rho
    b1 = pp[:k1]; b2 = pp[k1: k1 + k2]
    ll_val = -float(neg_ll(jnp.asarray(pp)))
    kpar = len(pp)

    se_full = _hessian_se(neg_ll, pp)
    se_1 = se_full[:k1]
    se_2 = se_full[k1: k1 + k2]
    se_rho = float(se_full[k1 + k2])

    return BivariateCopulaFit(
        copula="famoye (no copula)",
        coef_1=b1, alpha_1=a1, coef_2=b2, alpha_2=a2,
        rho=rho, rho_u=rho_u, loglik=ll_val,
        aic=2 * kpar - 2 * ll_val, bic=kpar * np.log(n) - 2 * ll_val,
        n=int(n), k=int(kpar), method=str(method),
        converged=bool(converged),
        feature_names_1=list(feature_names_1 or [f"x1_{i}" for i in range(k1)]),
        feature_names_2=list(feature_names_2 or [f"x2_{i}" for i in range(k2)]),
        se_1=se_1, se_2=se_2, se_rho=se_rho,
    )


# ---------------------------------------------------------------------------
# 11.  Marshall-Olkin shared-frailty joint fit, two-stage
# ---------------------------------------------------------------------------

def fit_marshall_olkin_nb(
    y1, y2, x1, x2, offset1, offset2,
    feature_names_1=None, feature_names_2=None,
    alpha=None,
    method="scipy-lbfgsb", n_iter=500,
):
    if not jax_present:
        raise ImportError("JAX required for fit_marshall_olkin_nb")
    y1 = np.asarray(y1, dtype=np.float64); y2 = np.asarray(y2, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64); x2 = np.asarray(x2, dtype=np.float64)
    offset1 = np.asarray(offset1, dtype=np.float64); offset2 = np.asarray(offset2, dtype=np.float64)
    n = len(y1); k1 = x1.shape[1]; k2 = x2.shape[1]

    if alpha is None:
        # Marshall-Olkin forces shared phi -> take average of two univariates
        a1 = fit_univariate_nb(y1, x1, offset1)["alpha"]
        a2 = fit_univariate_nb(y2, x2, offset2)["alpha"]
        alpha = float(0.5 * (a1 + a2))
    phi = float(alpha)

    @jax.jit
    def neg_ll(p):
        return -marshall_olkin_nb_loglik(
            jnp.asarray(y1), jnp.asarray(y2),
            jnp.asarray(x1), jnp.asarray(x2),
            jnp.asarray(offset1), jnp.asarray(offset2), p,
            alpha=phi,
        )

    init = jnp.zeros(k1 + k2)
    init = init.at[0].set(np.log(max(y1.mean() / max(np.exp(offset1).mean(), 1e-6), 0.01)))
    init = init.at[k1].set(np.log(max(y2.mean() / max(np.exp(offset2).mean(), 1e-6), 0.01)))

    if method == "jax-bfgs":
        try:
            from jaxopt import BFGS
            solver = BFGS(fun=neg_ll, maxiter=n_iter, tol=1e-6)
            res = solver.run(init)
            params = res.params
            converged = bool(res.state.error < 1e-5)
        except Exception:
            method = "scipy-lbfgsb"

    if method == "scipy-lbfgsb":
        g = jax.jit(jax.grad(neg_ll))
        def obj(p):
            return float(neg_ll(jnp.asarray(p))), np.asarray(g(jnp.asarray(p)))
        res = _scipy_minimize(obj, np.asarray(init), jac=True,
                              method="L-BFGS-B", options={"maxiter": n_iter})
        params = jnp.asarray(res.x)
        converged = bool(res.success)

    pp = np.asarray(params)
    b1 = pp[:k1]; b2 = pp[k1: k1 + k2]
    ll_val = -float(neg_ll(jnp.asarray(pp)))
    kpar = len(pp) + 0  # shared phi is fixed -> doesn't count

    se_full = _hessian_se(neg_ll, pp)
    se_1 = se_full[:k1]
    se_2 = se_full[k1: k1 + k2]

    return BivariateCopulaFit(
        copula="marshall-olkin (shared frailty)",
        coef_1=b1, alpha_1=phi, coef_2=b2, alpha_2=phi,
        rho=float("nan"), rho_u=float("nan"), loglik=ll_val,
        aic=2 * kpar - 2 * ll_val, bic=kpar * np.log(n) - 2 * ll_val,
        n=int(n), k=int(kpar), method=str(method),
        converged=bool(converged),
        feature_names_1=list(feature_names_1 or [f"x1_{i}" for i in range(k1)]),
        feature_names_2=list(feature_names_2 or [f"x2_{i}" for i in range(k2)]),
        se_1=se_1, se_2=se_2,
        extra={"phi_shared": True},
    )


# ---------------------------------------------------------------------------
# 12.  Comparison helper  (Table 5 / 7 style)
# ---------------------------------------------------------------------------

def compare_bivariate_copulas(
    y1, y2, x1, x2, offset1, offset2,
    feature_names_1=None, feature_names_2=None,
    copulas=("frank", "normal", "kimeldorf", "joe", "gumbel"),
    method="scipy-lbfgsb",
):
    """Fit Famoye + Marshall-Olkin + each requested copula and return a
    pandas DataFrame mirroring Tables 5 and 7 of Ahmad et al. (2023)."""
    import pandas as pd

    rows = []
    fits = {}

    base = fit_univariate_nb(y1, x1, offset1, feature_names=feature_names_1)
    base2 = fit_univariate_nb(y2, x2, offset2, feature_names=feature_names_2)
    n = base["n"]; ks = base["k"] + base2["k"]; ll = base["loglik"] + base2["loglik"]
    univar_summary = {
        "ll": ll, "k": ks, "n": n,
        "aic": 2 * ks - 2 * ll, "bic": ks * np.log(n) - 2 * ll,
    }
    fits["univar_sum"] = univar_summary
    rows.append({
        "model": "Sum of 2 univariate NB (baseline)",
        "n": n, "k": ks, "loglik": ll,
        "AIC": univar_summary["aic"], "BIC": univar_summary["bic"],
        "rho": float("nan"),
    })

    mo = fit_marshall_olkin_nb(y1, y2, x1, x2, offset1, offset2,
                                feature_names_1=feature_names_1,
                                feature_names_2=feature_names_2,
                                method=method)
    fits["marshall_olkin"] = mo
    rows.append({
        "model": mo.copula,
        "n": mo.n, "k": mo.k, "loglik": mo.loglik, "AIC": mo.aic,
        "BIC": mo.bic, "rho": mo.alpha_1,
    })

    fam = fit_famoye_nb(y1, y2, x1, x2, offset1, offset2,
                        feature_names_1=feature_names_1,
                        feature_names_2=feature_names_2,
                        alpha_1=base["alpha"], alpha_2=base2["alpha"],
                        method=method)
    fits["famoye"] = fam
    rows.append({
        "model": fam.copula,
        "n": fam.n, "k": fam.k, "loglik": fam.loglik, "AIC": fam.aic,
        "BIC": fam.bic, "rho": fam.rho,
    })

    for c in copulas:
        cf = fit_copula_bivariate_nb(y1, y2, x1, x2, offset1, offset2,
                                     copula=c,
                                     feature_names_1=feature_names_1,
                                     feature_names_2=feature_names_2,
                                     alpha_1=base["alpha"], alpha_2=base2["alpha"],
                                     method=method)
        fits[c] = cf
        lr_stat = 2.0 * (cf.loglik - univar_summary["ll"])
        from scipy.stats import chi2
        p_value = float(chi2.sf(max(lr_stat, 0.0), df=max(cf.k - univar_summary["k"], 1)))
        rows.append({
            "model": f"Bivariate NB ({c} copula)",
            "n": cf.n, "k": cf.k, "loglik": cf.loglik, "AIC": cf.aic,
            "BIC": cf.bic, "rho": cf.rho,
            "LR_independence": float(lr_stat),
            "p_independence": float(p_value),
        })
    return pd.DataFrame(rows), fits


def compare_ifm_vs_joint_mle(
    y1, y2, x1, x2, offset1, offset2,
    copula="frank",
    feature_names_1=None, feature_names_2=None,
    n_iter=500, n_starts=3, on_failure="warn",
    method="scipy-lbfgsb",
):
    """Compare IFM and full joint MLE on identical samples and margins.

    Both estimators use the same bivariate NB marginals. IFM fixes each
    margin's coefficients and alpha at the univariate fit and optimises
    only the copula parameter. Joint MLE re-optimises the linear
    predictors, both alphas and the copula parameter together.

    Returns ``(dataframe, fits)`` where ``fits`` has keys ``"ifm"`` and
    ``"joint"``.  ``loglik_gain_vs_ifm`` is zero for IFM and
    ``joint.loglik - ifm.loglik`` for joint MLE.
    """
    import pandas as pd

    rows = []
    fits = {}
    order = (("ifm", "IFM (margins fixed)"), ("joint", "Joint MLE"))
    for key, label in order:
        fit = fit_copula_bivariate_nb(
            y1, y2, x1, x2, offset1, offset2,
            copula=copula,
            feature_names_1=feature_names_1,
            feature_names_2=feature_names_2,
            method=method,
            n_iter=n_iter,
            n_starts=n_starts,
            on_failure=on_failure,
            estimation=key,
        )
        fits[key] = fit
        health = fit.numerical_health
        rows.append({
            "estimator": label,
            "copula": fit.copula,
            "n": fit.n,
            "k": fit.k,
            "loglik": fit.loglik,
            "AIC": fit.aic,
            "BIC": fit.bic,
            "rho": fit.rho,
            "alpha_1": fit.alpha_1,
            "alpha_2": fit.alpha_2,
            "converged": fit.converged,
            "valid": bool(health.get("valid", False)),
            "floored_cell_mass": int(health.get("floored_cell_mass", 0)),
            "n_starts": int(health.get("n_starts", 0)),
        })
    df = pd.DataFrame(rows)
    gain = float(fits["joint"].loglik - fits["ifm"].loglik)
    df["loglik_gain_vs_ifm"] = [0.0, gain]
    return df, fits


# ---------------------------------------------------------------------------
# 13.  Public API short-cut
# ---------------------------------------------------------------------------

class BivariateCopulaNB:
    """Convenience wrapper.

    >>> nb = BivariateCopulaNB(copula="frank")
    >>> fit = nb.fit(y1, y2, x1, x2, offset1, offset2,
    ...                feature_names_1=["AADT", ...])
    >>> print(fit.summary())
    """

    def __init__(self, copula: str = "frank", method: str = "scipy-lbfgsb"):
        if copula not in COPULA_LOGS and copula not in (
            "famoye", "marshall_olkin",
        ):
            raise ValueError(f"unknown copula {copula!r}")
        self.copula = copula
        self.method = method

    def fit(self, y1, y2, x1, x2, offset1, offset2,
            feature_names_1=None, feature_names_2=None,
            alpha_1=None, alpha_2=None, n_iter=500,
            n_starts=1, on_failure="warn", estimation="two-stage"):
        if self.copula == "famoye":
            return fit_famoye_nb(y1, y2, x1, x2, offset1, offset2,
                                 feature_names_1, feature_names_2,
                                 alpha_1, alpha_2, self.method, n_iter)
        if self.copula == "marshall_olkin":
            return fit_marshall_olkin_nb(y1, y2, x1, x2, offset1, offset2,
                                         feature_names_1, feature_names_2,
                                         alpha=None, method=self.method,
                                         n_iter=n_iter)
        return fit_copula_bivariate_nb(
            y1, y2, x1, x2, offset1, offset2,
            copula=self.copula,
            feature_names_1=feature_names_1,
            feature_names_2=feature_names_2,
            alpha_1=alpha_1, alpha_2=alpha_2,
            method=self.method, n_iter=n_iter,
            n_starts=n_starts, on_failure=on_failure,
            estimation=estimation,
        )


__all__ = [
    "frank_logpdf",
    "normal_logpdf",
    "kimeldorf_sampson_logpdf",
    "joe_logcdf",
    "gumbel_logcdf",
    "COPULA_LOGS",
    "SUPPORTED_COPULAS",
    "copula_cell_health",
    "nb_log_pmf",
    "univariate_nb_loglik",
    "bivariate_copula_loglik",
    "famoye_bivariate_nb_loglik",
    "marshall_olkin_nb_loglik",
    "fit_univariate_nb",
    "fit_copula_bivariate_nb",
    "fit_famoye_nb",
    "fit_marshall_olkin_nb",
    "compare_bivariate_copulas",
    "compare_ifm_vs_joint_mle",
    "BivariateCopulaNB",
    "BivariateCopulaFit",
]
