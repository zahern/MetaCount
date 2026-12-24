# ============================================================
# Hierarchical SPF  â€”  GA Variable + Random Parameter Selection
# JAX backend  |  Single AADT  |  Per-Variable Random Effects
# ============================================================
#
# Model structure:
#
#   log mu_i = [alpha0  +  sum_k (alpha_k + sigma_alpha_k * u_ik) * X_ki]
#            + [beta0   +  sum_k (beta_k  + sigma_beta_k  * v_ik) * X_ki]
#              * log(AADT_i)
#
#   Each variable independently may be:
#     - excluded entirely            (GA inclusion gene = 0)
#     - included as FIXED effect     (inclusion = 1, random gene = 0)
#     - included as RANDOM parameter (inclusion = 1, random gene = 1)
#
#   Zero random flags => pure fixed-effects, closed-form likelihood (fast).
#
# Why JAX?
#   1. JIT compilation via jax.jit  â€” likelihood evaluated ~10-50x faster
#   2. Exact analytic gradients via jax.value_and_grad  â€” no finite differences
#   3. Exact Hessian at solution via jax.hessian  â€” precise standard errors
#   4. GPU/TPU support at zero extra cost
#
# Optimizer:
#   scipy.optimize.minimize (L-BFGS-B) receives the JAX-computed gradient
#   directly via jac=True.
#
# Search gene layout  (total = 2*(k_base + k_loc) + 2):
#   [0 .. k_base-1]              inclusion flags  â€” baseline vars
#   [k_base .. k_base+k_loc-1]   inclusion flags  â€” local vars
#   [k_base+k_loc]               use_halton  (0=random, 1=Halton)
#   [k_base+k_loc+1]             model       (0=Poisson, 1=NB)
#   [k_base+k_loc+2 .. +k_base+1] random flags â€” baseline vars
#   [.. +k_loc]                  random flags â€” local vars
#
# CMF reporting (traditional road-safety format):
#   Component A  ->  CMF = exp(alpha_k)        direct multiplier on crash rate
#   Component B  ->  CMF = AADT_mean ^ beta_k  evaluated at sample mean AADT
# ============================================================

import numpy as np
import pandas as pd
from functools import partial
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import qmc
try:
    from .search_errors import InvalidSpecificationError, expected_failure
except ImportError:  # flat import fallback
    from search_errors import InvalidSpecificationError, expected_failure
try:
    from .Solvers_METAJAX import MultiStartSA
except ImportError:
    from Solvers_METAJAX import MultiStartSA

try:
    import jax
    import jax.numpy as jnp
    from jax.scipy.stats import norm as norm_jax
    from jax.scipy.special import gammaln, logsumexp
    from jaxopt import ScipyMinimize as JaxoptMinimize
except (ImportError, OSError) as _jax_exc:  # pragma: no cover - dependency guard
    expected_failure(_jax_exc, context="loading JAX", dependency="jax")
    raise

try:
    from .significance import inference_from_hessian, normal_wald_pvalue
except ImportError:  # flat import fallback
    from significance import inference_from_hessian, normal_wald_pvalue

# Enable 64-bit floats â€” essential for numerical optimisation
try:
    from ._jax_config import configure_jax
except ImportError:  # flat import (script run from inside the package dir)
    from _jax_config import configure_jax
configure_jax()
try:
    from .nb_parameterization import nb1_logpmf, nb2_logpmf
except ImportError:
    from nb_parameterization import nb1_logpmf, nb2_logpmf


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# HALTON / RANDOM DRAWS
# (generated in NumPy once, then converted to JAX arrays)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _ghq_draws(n, n_rand, points=7):
    """Gauss-Hermite quadrature nodes for the standard-normal random effects.

    This is the deterministic integration rule used by SAS PROC NLMIXED
    (adaptive Gauss-Hermite quadrature).  Here the rule is non-adaptive: the
    nodes are fixed, but the likelihood is evaluated exactly (up to quadrature
    error) rather than by Monte Carlo simulation, so there is no simulation
    noise and no dependence on a seed.

    Returns
    -------
    draws : jnp.ndarray, shape (R, n, n_rand)
        Node coordinates, broadcast across observations.
    log_weights : jnp.ndarray, shape (R,)
        Log quadrature weights (already normalised for N(0, 1)).
    """
    from itertools import product

    x, w = np.polynomial.hermite.hermgauss(int(points))
    # E[f(U)] = pi^{-1/2} * sum_i w_i f(sqrt(2) x_i) for U ~ N(0,1)
    log_w1 = np.log(w) - 0.5 * np.log(np.pi)
    nodes = np.sqrt(2.0) * x

    grid = np.array(list(product(nodes, repeat=n_rand)), dtype=np.float64)  # (R, q)
    logw = np.array([sum(log_w1[i] for i in idx)
                     for idx in product(range(len(nodes)), repeat=n_rand)],
                    dtype=np.float64)

    R = grid.shape[0]
    draws = jnp.broadcast_to(jnp.array(grid)[:, None, :], (R, n, n_rand))
    return draws, jnp.array(logw)


def _aghq_components(params, y, AADT, baseline_mat, locals_mat,
                     rand_baseline, rand_local, model, offset):
    """Unpack a hierarchical model into the pieces AGHQ needs.

    Returns
    -------
    eta0 : (N,)      linear predictor at u = 0
    a    : (N, q)    coefficient multiplying each random effect in eta
    theta: scalar    NB2 dispersion (exp of the raw parameter) or None
    """
    k_base = baseline_mat.shape[1]
    k_loc  = locals_mat.shape[1]
    N      = len(y)

    idx    = 0
    alpha0 = params[idx]; idx += 1
    alpha, sig_a = [], []
    for k in range(k_base):
        alpha.append(params[idx]); idx += 1
        if rand_baseline[k]:
            sig_a.append(params[idx]); idx += 1
        else:
            sig_a.append(0.0)

    beta0 = params[idx]; idx += 1
    beta, sig_b = [], []
    for k in range(k_loc):
        beta.append(params[idx]); idx += 1
        if rand_local[k]:
            sig_b.append(params[idx]); idx += 1
        else:
            sig_b.append(0.0)

    log_aadt = jnp.log(AADT)

    eta0 = alpha0 + (baseline_mat @ jnp.stack(alpha) if k_base > 0 else 0.0)
    B0   = beta0 + (locals_mat @ jnp.stack(beta) if k_loc > 0 else 0.0)
    eta0 = eta0 + B0 * log_aadt
    if offset is not None:
        eta0 = eta0 + offset

    cols = []
    for k in range(k_base):
        if rand_baseline[k]:
            cols.append(sig_a[k] * baseline_mat[:, k])
    for k in range(k_loc):
        if rand_local[k]:
            cols.append(sig_b[k] * locals_mat[:, k] * log_aadt)
    a = jnp.stack(cols, axis=1) if cols else jnp.zeros((N, 0))

    alpha = jnp.exp(params[idx]) if model in ('nb', 'nb1') else None
    return eta0, a, alpha

def _aghq_conditional_modes(params, y, AADT, baseline_mat, locals_mat,
                            rand_baseline, rand_local, model, offset,
                            n_newton=25, max_step=1.0):
    """Posterior (empirical-Bayes) mode of the random effects per observation.

    Damped Newton with a step-size cap; an undamped step diverges for some
    high-count observations when several random effects are present.

    Returns (u_hat, mu_hat) where u_hat is (N, q) and mu_hat is (N,).
    """
    eta0, a, alpha = _aghq_components(params, y, AADT, baseline_mat, locals_mat,
                                      rand_baseline, rand_local, model, offset)
    N, q = a.shape
    if q == 0:
        return jnp.zeros((N, 0)), jnp.exp(eta0)

    def _curv(mu):
        if model == 'nb':
            # -d2 log p / d eta^2 for NB2 with Var = mu + alpha*mu^2
            return mu * (1.0 + alpha * y) / (1.0 + alpha * mu) ** 2
        if model == 'nb1':
            # NB1 has Var = mu*(1+alpha), so the curvature is alpha-flat.
            return mu / (1.0 + alpha)
        return mu

    def body(_, u):
        eta = eta0 + jnp.sum(a * u, axis=1)
        mu  = jnp.exp(jnp.clip(eta, -30.0, 30.0))
        c   = _curv(mu)
        H = jnp.eye(q)[None, :, :] + c[:, None, None] * (a[:, :, None] * a[:, None, :])
        if model == 'nb':
            # For NB2, d log p(y | eta) / d eta is
            # (y - mu) / (1 + alpha * mu), not the Poisson score.
            score = (y - mu) / (1.0 + alpha * mu)
        elif model == 'nb1':
            score = (y - mu) / (1.0 + alpha)
        else:
            score = y - mu
        g = score[:, None] * a - u
        step = jnp.linalg.solve(H, g[:, :, None])[:, :, 0]
        nrm = jnp.sqrt(jnp.sum(step * step, axis=1))
        scale = jnp.minimum(1.0, max_step / (nrm + 1e-12))
        u = u + scale[:, None] * step
        return jnp.clip(u, -8.0, 8.0)

    u = jnp.zeros((N, q))
    u = jax.lax.fori_loop(0, int(n_newton), body, u)
    eta = eta0 + jnp.sum(a * u, axis=1)
    mu = jnp.exp(jnp.clip(eta, -30.0, 30.0))
    return u, mu


def _aghq_loglik(params, y, AADT, baseline_mat, locals_mat,
                 rand_baseline, rand_local, model, offset, points=7):
    """Adaptive Gauss-Hermite quadrature (SAS PROC NLMIXED default).

    The nodes are centred at each observation's conditional mode and scaled by
    the inverse curvature of its posterior, so the rule tracks the integrand
    instead of using a fixed grid.
    """
    eta0, a, alpha = _aghq_components(params, y, AADT, baseline_mat, locals_mat,
                                      rand_baseline, rand_local, model, offset)
    N, q = a.shape
    if q == 0:
        mu = jnp.exp(jnp.clip(eta0, -30.0, 30.0))
        ll = y * eta0 - mu - gammaln(y + 1.0)
        return -jnp.sum(ll)

    u_hat, mu_hat = _aghq_conditional_modes(
        params, y, AADT, baseline_mat, locals_mat, rand_baseline, rand_local,
        model, offset)

    # The nodes depend on the parameters only through the conditional mode and
    # curvature.  Differentiating through the inner Newton solve is numerically
    # unstable (NaN gradients), and its contribution to the score is negligible,
    # so the adaptive pieces are treated as fixed at each evaluation.
    u_hat = jax.lax.stop_gradient(u_hat)
    mu_hat = jax.lax.stop_gradient(mu_hat)

    # Posterior precision H = I + c a a'  (Gauss-Newton, exact for Poisson/NB2)
    if model == 'nb':
        c = mu_hat * (1.0 + alpha * y) / (1.0 + alpha * mu_hat) ** 2
    elif model == 'nb1':
        c = mu_hat / (1.0 + alpha)
    else:
        c = mu_hat
    H = jnp.eye(q)[None, :, :] + c[:, None, None] * (a[:, :, None] * a[:, None, :])

    # Stable: factor H = L L' and use S = L^{-T} (S S' = H^{-1}); this avoids
    # inverting H, which overflows for extreme trial values during optimisation.
    L = jnp.linalg.cholesky(H + 1e-10 * jnp.eye(q)[None, :, :])
    Linv = jnp.linalg.solve(L, jnp.broadcast_to(jnp.eye(q), (N, q, q)))
    S = jnp.swapaxes(Linv, 1, 2)
    S = jax.lax.stop_gradient(S)
    logdetH = 2.0 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)), axis=1)

    x, w = np.polynomial.hermite.hermgauss(int(points))
    log_w1 = np.log(w) - 0.5 * np.log(np.pi)
    z1 = np.sqrt(2.0) * x

    from itertools import product
    z = np.array(list(product(z1, repeat=q)), dtype=np.float64)          # (R, q)
    logw = np.array([sum(log_w1[i] for i in idx)
                     for idx in product(range(len(z1)), repeat=q)])       # (R,)
    z = jnp.array(z)
    logw = jnp.array(logw)
    R = z.shape[0]

    # u_k = u_hat + S z_k
    u = u_hat[None, :, :] + jnp.einsum('nij,rj->rni', S, z)              # (R, N, q)
    eta = eta0[None, :] + jnp.einsum('rni,ni->rn', u, a)                 # (R, N)
    eta = jnp.clip(eta, -30.0, 30.0)

    if model == 'nb':
        ll = nb2_logpmf(y[None, :], eta, jnp.log(alpha))
    elif model == 'nb1':
        ll = nb1_logpmf(y[None, :], eta, jnp.log(alpha))
    else:
        mu = jnp.exp(eta)
        ll = y[None, :] * eta - mu - gammaln(y + 1.0)[None, :]

    # importance correction: phi(u)/phi(z) and the Jacobian |S|
    quad = -0.5 * (jnp.sum(u * u, axis=2) - jnp.sum(z * z, axis=1)[:, None])
    loglik_i = logsumexp(ll + quad + logw[:, None], axis=0) - 0.5 * logdetH
    # Guard against non-finite values probed during optimisation.
    loglik_i = jnp.nan_to_num(loglik_i, nan=-1e6, posinf=-1e6, neginf=-1e6)
    return -jnp.sum(loglik_i)


def generate_draws(n, R, n_rand, use_halton=True, seed=42):
    """
    Returns JAX array of standard-normal draws shaped (R, n, n_rand).
    Returns None when n_rand == 0 (no simulation needed).
    """
    if n_rand == 0:
        return None

    np.random.seed(seed)

    if use_halton:
        sampler = qmc.Halton(d=n_rand, scramble=True, seed=seed)
        sampler.fast_forward(100)
        # Give each observation a CONTIGUOUS block of R sequence points.
        # Drawing R blocks of n and filling draws[r, i] instead would hand
        # observation i a strided subsequence (indices i, n+i, 2n+i, ...),
        # which is a poor low-discrepancy set and badly biases the simulated
        # likelihood for non-linear integrands (e.g. high-count observations).
        uniform_draws = sampler.random(R * n)
        clipped = np.clip(uniform_draws, 1e-12, 1 - 1e-12)
        draws_np = norm.ppf(clipped).reshape(n, R, n_rand).transpose(1, 0, 2)
    else:
        draws_np = norm.ppf(np.random.rand(R, n, n_rand))

    return jnp.array(draws_np)   # hand off to JAX


_DRAW_CACHE = {}
_DRAW_MASTER_DIM = 12


def get_cached_draws(n, R, n_rand, use_halton=True, seed=42,
                     dtype=None, max_cache=3):
    """Shared base draws, built once and sliced per model.

    Halton/ppf generation of (R, N, q) draws dominates the cost of building a
    model in a specification search.  A single master block with
    ``_DRAW_MASTER_DIM`` columns is generated per (N, R, seed, sampler) and
    each model takes ``[..., :n_rand]``.  Using the same draws for every
    candidate also removes simulation noise from BIC comparisons.  ``dtype``
    (e.g. ``jnp.float32``) halves memory for search-time fits; the final refit
    should keep the default float64.  Only ``max_cache`` masters are kept.
    """
    if n_rand == 0:
        return None
    dim = max(_DRAW_MASTER_DIM, n_rand)
    key = (n, R, seed, bool(use_halton), dim, str(dtype))
    if key not in _DRAW_CACHE:
        if len(_DRAW_CACHE) >= max_cache:
            _DRAW_CACHE.pop(next(iter(_DRAW_CACHE)))
        m = generate_draws(n, R, dim, use_halton, seed=seed)
        _DRAW_CACHE[key] = m.astype(dtype) if dtype is not None else m
    return _DRAW_CACHE[key][:, :, :n_rand]


_GROUP_DRAW_CACHE = {}


def get_group_draws(n_groups, R, n_rand, seed=42, dtype=None, max_cache=3):
    """Draws for a pooling factor: i.i.d. across groups, one per group.

    ``get_cached_draws`` fills the unit axis with a single stratified (Halton)
    sequence.  That is right for per-row integration, where only each row's
    marginal has to be standard normal, but wrong for a random effect: within
    one replication the group values of a Halton block are nearly evenly spaced,
    so their population sd is 0.10 rather than 1 and every group gets close to
    the same draw.  A between-group variance cannot be represented that way at
    any sigma -- the fitted likelihood rises monotonically in sigma while the
    pooled and unpooled fits stay indistinguishable -- so a planted group sd is
    never recovered.  Here the groups are i.i.d. standard normal, so their
    sample sd is ~1 by construction and sigma is the between-group sd the model
    claims.
    """
    if n_rand == 0:
        return None
    dim = max(_DRAW_MASTER_DIM, n_rand)
    key = (int(n_groups), R, seed, dim, str(dtype))
    if key not in _GROUP_DRAW_CACHE:
        if len(_GROUP_DRAW_CACHE) >= max_cache:
            _GROUP_DRAW_CACHE.pop(next(iter(_GROUP_DRAW_CACHE)))
        rng = np.random.default_rng(seed)
        m = rng.standard_normal((R, int(n_groups), dim))
        _GROUP_DRAW_CACHE[key] = m.astype(dtype) if dtype is not None else m
    return _GROUP_DRAW_CACHE[key][:, :, :n_rand]


def clear_draw_cache():
    _DRAW_CACHE.clear()
    _GROUP_DRAW_CACHE.clear()


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# PARAMETER VECTOR LAYOUT
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#
#   alpha0
#   [alpha_k, (sigma_alpha_k if rand)]  for each active baseline var
#   beta0
#   [beta_k,  (sigma_beta_k  if rand)]  for each active local var
#   (log_theta if NB)

def count_params(rand_baseline, rand_local, model):
    n  = 1 + len(rand_baseline) + sum(rand_baseline)   # alpha block
    n += 1 + len(rand_local)   + sum(rand_local)        # beta  block
    # Both negative-binomial families carry exactly one dispersion parameter;
    # only the variance function it indexes differs (NB2 quadratic, NB1 linear).
    if model in ('nb', 'nb1'):
        n += 1
    return n


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# JAX LOG-LIKELIHOODS  (JIT-compiled)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#
# rand_baseline / rand_local are Python tuples of bools â€” they control
# static code structure so they are declared as static_argnums.
# Data arrays (y, AADT, matrices, draws) are regular traced arguments.
#
# Two entry-points:
#   _fixed_ll  â€” pure fixed effects, no draws needed
#   _mixed_ll  â€” simulation-based, draws required


@partial(jax.jit, static_argnames=('rand_baseline', 'rand_local', 'model'))
def _fixed_ll(params, y, AADT, baseline_mat, locals_mat,
              rand_baseline, rand_local, model, offset=None):
    """
    Closed-form log-likelihood — called when all random flags are False.
    JIT-compiled: ~2-5x faster than NumPy on CPU for moderate N.

    offset: optional (N,) array of log(exposure) e.g. log(segment length).
    """
    k_base = baseline_mat.shape[1]
    k_loc  = locals_mat.shape[1]

    idx = 0
    alpha0 = params[idx]; idx += 1

    alphas = []
    for k in range(k_base):
        alphas.append(params[idx]); idx += 1
    alpha = jnp.stack(alphas) if k_base > 0 else jnp.zeros(0)

    beta0 = params[idx]; idx += 1

    betas = []
    for k in range(k_loc):
        betas.append(params[idx]); idx += 1
    beta = jnp.stack(betas) if k_loc > 0 else jnp.zeros(0)

    log_A  = alpha0 + (baseline_mat @ alpha if k_base > 0 else 0.0)
    log_A  = jnp.clip(log_A, -20.0, 20.0)
    B      = beta0  + (locals_mat  @ beta  if k_loc  > 0 else 0.0)
    log_mu = log_A + B * jnp.log(AADT)
    if offset is not None:
        log_mu = log_mu + offset
    log_mu = jnp.clip(log_mu, -30.0, 30.0)
    mu     = jnp.exp(log_mu)

    if model == 'poisson':
        ll = y * log_mu - mu - gammaln(y + 1.0)
    elif model == 'nb':
        ll = nb2_logpmf(y, log_mu, params[idx])
    elif model == 'nb1':
        ll = nb1_logpmf(y, log_mu, params[idx])
    else:
        raise ValueError(
            f"unknown count family '{model}'; expected poisson, nb or nb1")

    return -jnp.sum(ll)


@partial(jax.jit, static_argnames=('rand_baseline', 'rand_local', 'model'))
def _mixed_ll(params, y, AADT, baseline_mat, locals_mat,
              rand_baseline, rand_local, draws, model, offset=None,
              log_weights=None):
    """
    Mixed log-likelihood with per-variable random effects.

    Two integration rules are supported:
      * simulation (default): ``draws`` are Halton/normal draws and the
        likelihood is the average over draws (maximum simulated likelihood);
      * Gauss-Hermite quadrature: ``draws`` are the quadrature nodes and
        ``log_weights`` carries the log weights.  This is the deterministic
        rule used by SAS PROC NLMIXED.

    draws : (R, N, n_rand)
    offset: optional (N,) array of log(exposure)
    log_weights : optional (R,) quadrature log-weights
    """
    R      = draws.shape[0]
    N      = len(y)
    k_base = baseline_mat.shape[1]
    k_loc  = locals_mat.shape[1]

    idx       = 0
    alpha0    = params[idx]; idx += 1

    alpha       = []
    sigma_alpha = []
    for k in range(k_base):
        alpha.append(params[idx]); idx += 1
        if rand_baseline[k]:
            sigma_alpha.append(params[idx]); idx += 1
        else:
            sigma_alpha.append(0.0)

    beta0     = params[idx]; idx += 1

    beta       = []
    sigma_beta = []
    for k in range(k_loc):
        beta.append(params[idx]); idx += 1
        if rand_local[k]:
            sigma_beta.append(params[idx]); idx += 1
        else:
            sigma_beta.append(0.0)

    log_AADT = jnp.log(AADT)   # (N,)

    # — Component A — shape (R, N) —
    log_A    = jnp.full((R, N), alpha0)
    draw_col = 0
    for k in range(k_base):
        xk = baseline_mat[:, k][None, :]    # (1, N)
        if rand_baseline[k]:
            u  = draws[:, :, draw_col]      # (R, N)
            log_A = log_A + (alpha[k] + sigma_alpha[k] * u) * xk
            draw_col += 1
        else:
            log_A = log_A + alpha[k] * xk
    log_A = jnp.clip(log_A, -20.0, 20.0)

    # — Component B — shape (R, N) —
    B = jnp.full((R, N), beta0)
    for k in range(k_loc):
        xk = locals_mat[:, k][None, :]
        if rand_local[k]:
            v = draws[:, :, draw_col]
            B = B + (beta[k] + sigma_beta[k] * v) * xk
            draw_col += 1
        else:
            B = B + beta[k] * xk

    log_mu = log_A + B * log_AADT[None, :]
    if offset is not None:
        log_mu = log_mu + offset[None, :]
    log_mu = jnp.clip(log_mu, -30.0, 30.0)
    mu     = jnp.exp(log_mu)

    if model == 'poisson':
        sim_ll = y[None, :] * log_mu - mu - gammaln(y + 1.0)[None, :]
    elif model == 'nb':
        sim_ll = nb2_logpmf(y[None, :], log_mu, params[idx])
    elif model == 'nb1':
        sim_ll = nb1_logpmf(y[None, :], log_mu, params[idx])
    else:
        raise ValueError(
            f"unknown count family '{model}'; expected poisson, nb or nb1")

    if log_weights is None:
        loglik_i = logsumexp(sim_ll, axis=0) - jnp.log(R)
    else:
        loglik_i = logsumexp(sim_ll + log_weights[:, None], axis=0)
    return -jnp.sum(loglik_i)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# EXPONENTIAL-ELASTICITY FORM  (paper Eq 37-39)
#   Np = A(z1) * AADT^{B(z2)}
#   log A(z1) = alpha0 + sum_k alpha_k * X_ki
#   B(z2)     = beta0 * exp( sum_j beta_j * z_ji )        [beta0 = exp(raw_beta0) > 0]
# so   log_mu_i = log A(z1) + B(z2) * log(AADT_i)
#
# Hierarchical extension keeps per-variable random effects on the
# Component A covariates and on the Component B exponent covariates
# (simulation-based MSL via _mixed_ll_exp).
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def count_params_exp(rand_baseline, rand_local, model):
    n = 1 + len(rand_baseline) + sum(rand_baseline)   # alpha block
    n += 1 + len(rand_local) + sum(rand_local)        # raw_beta0 + beta/exponent block
    if model in ('nb', 'nb1'):
        n += 1
    return n


def _param_labels_exp(selected_baseline, selected_local,
                      rand_baseline, rand_local, model):
    labels = ['alpha0']
    for k, v in enumerate(selected_baseline):
        labels.append(f'alpha[{v}]')
        if rand_baseline[k]:
            labels.append(f'sigma_alpha[{v}]')
    labels.append('log_beta0')
    for k, v in enumerate(selected_local):
        labels.append(f'beta[{v}]')
        if rand_local[k]:
            labels.append(f'sigma_beta[{v}]')
    if model == 'nb':
        labels.append('log_theta')
    elif model == 'nb1':
        labels.append('log_alpha')
    return labels


@partial(jax.jit, static_argnames=('rand_baseline', 'rand_local', 'model'))
def _fixed_ll_exp(params, y, AADT, baseline_mat, locals_mat,
                  rand_baseline, rand_local, model, offset=None):
    """Closed-form log-likelihood for the exp-elasticity form (all fixed)."""
    k_base = baseline_mat.shape[1]
    k_loc  = locals_mat.shape[1]

    idx     = 0
    alpha0  = params[idx]; idx += 1
    alphas  = []
    for k in range(k_base):
        alphas.append(params[idx]); idx += 1
    alpha   = jnp.stack(alphas) if k_base > 0 else jnp.zeros(0)

    raw_beta0 = params[idx]; idx += 1
    beta0   = jnp.exp(raw_beta0)                      # base elasticity > 0
    betas   = []
    for k in range(k_loc):
        betas.append(params[idx]); idx += 1
    beta    = jnp.stack(betas) if k_loc > 0 else jnp.zeros(0)

    log_A = alpha0 + (baseline_mat @ alpha if k_base > 0 else 0.0)
    log_A = jnp.clip(log_A, -20.0, 20.0)
    expo  = locals_mat @ beta if k_loc > 0 else 0.0
    B     = beta0 * jnp.exp(expo)
    log_mu = log_A + B * jnp.log(AADT)
    if offset is not None:
        log_mu = log_mu + offset
    log_mu = jnp.clip(log_mu, -30.0, 30.0)
    mu     = jnp.exp(log_mu)

    if model == 'poisson':
        ll = y * log_mu - mu - gammaln(y + 1.0)
    elif model == 'nb':
        ll = nb2_logpmf(y, log_mu, params[idx])
    elif model == 'nb1':
        ll = nb1_logpmf(y, log_mu, params[idx])
    else:
        raise ValueError(
            f"unknown count family '{model}'; expected poisson, nb or nb1")

    return -jnp.sum(ll)


@partial(jax.jit, static_argnames=('rand_baseline', 'rand_local', 'model'))
def _mixed_ll_exp(params, y, AADT, baseline_mat, locals_mat,
                  rand_baseline, rand_local, draws, model, offset=None):
    """
    Simulation-based log-likelihood for the exp-elasticity form with
    per-variable random effects (hierarchical, MSL).
    draws : (R, N, n_rand) standard normal, pre-generated.
    offset: optional (N,) array of log(exposure) e.g. log(segment length).
    """
    R      = draws.shape[0]
    N      = len(y)
    k_base = baseline_mat.shape[1]
    k_loc  = locals_mat.shape[1]

    idx       = 0
    alpha0    = params[idx]; idx += 1
    alpha       = []
    sigma_alpha = []
    for k in range(k_base):
        alpha.append(params[idx]); idx += 1
        if rand_baseline[k]:
            sigma_alpha.append(params[idx]); idx += 1
        else:
            sigma_alpha.append(0.0)

    raw_beta0 = params[idx]; idx += 1
    beta0    = jnp.exp(raw_beta0)
    beta       = []
    sigma_beta = []
    for k in range(k_loc):
        beta.append(params[idx]); idx += 1
        if rand_local[k]:
            sigma_beta.append(params[idx]); idx += 1
        else:
            sigma_beta.append(0.0)

    log_AADT = jnp.log(AADT)            # (N,)

    # — Component A — shape (R, N) —
    log_A    = jnp.full((R, N), alpha0)
    draw_col = 0
    for k in range(k_base):
        xk = baseline_mat[:, k][None, :]    # (1, N)
        if rand_baseline[k]:
            u = draws[:, :, draw_col]       # (R, N)
            log_A = log_A + (alpha[k] + sigma_alpha[k] * u) * xk
            draw_col += 1
        else:
            log_A = log_A + alpha[k] * xk
    log_A = jnp.clip(log_A, -20.0, 20.0)

    # — Component B — exponential elasticity, shape (R, N) —
    expo    = jnp.zeros((R, N))
    for k in range(k_loc):
        xk = locals_mat[:, k][None, :]
        if rand_local[k]:
            v = draws[:, :, draw_col]
            expo = expo + (beta[k] + sigma_beta[k] * v) * xk
            draw_col += 1
        else:
            expo = expo + beta[k] * xk
    B = beta0 * jnp.exp(expo)

    log_mu = log_A + B * log_AADT[None, :]
    if offset is not None:
        log_mu = log_mu + offset[None, :]
    log_mu = jnp.clip(log_mu, -30.0, 30.0)
    mu     = jnp.exp(log_mu)

    if model == 'poisson':
        sim_ll = y[None, :] * log_mu - mu - gammaln(y + 1.0)[None, :]
    elif model == 'nb':
        sim_ll = nb2_logpmf(y[None, :], log_mu, params[idx])
    elif model == 'nb1':
        sim_ll = nb1_logpmf(y[None, :], log_mu, params[idx])
    else:
        raise ValueError(
            f"unknown count family '{model}'; expected poisson, nb or nb1")

    loglik_i = logsumexp(sim_ll, axis=0) - jnp.log(R)
    return -jnp.sum(loglik_i)


def make_objective_exp(y_jax, AADT_jax, baseline_jax, locals_jax,
                       rand_baseline, rand_local, draws, R, model,
                       offset=None):
    """Return the JAX objective for the exp-elasticity form."""
    rand_baseline_t = tuple(rand_baseline)
    rand_local_t    = tuple(rand_local)
    simulate        = any(rand_baseline_t) or any(rand_local_t)
    if not simulate:
        return lambda p: _fixed_ll_exp(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, model, offset)
    return lambda p: _mixed_ll_exp(
        p, y_jax, AADT_jax, baseline_jax, locals_jax,
        rand_baseline_t, rand_local_t, draws, model, offset)


def spf_loglike(params, y, AADT, baseline_mat, locals_mat,
                rand_baseline, rand_local, draws=None, R=200, model='poisson',
                offset=None):
    """
    Dispatcher: routes to fixed or mixed JIT kernel.
    rand_baseline / rand_local must be tuples (hashable for JIT caching).

    offset: optional (N,) array of log(exposure) e.g. log(segment length).
    """
    rand_baseline = tuple(rand_baseline)
    rand_local    = tuple(rand_local)

    simulate = any(rand_baseline) or any(rand_local)

    if not simulate:
        return _fixed_ll(params, y, AADT, baseline_mat, locals_mat,
                         rand_baseline, rand_local, model, offset)
    else:
        return _mixed_ll(params, y, AADT, baseline_mat, locals_mat,
                         rand_baseline, rand_local, draws, model, offset)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# SCIPY OPTIMIZER BRIDGE
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#
# jax.value_and_grad returns (loss, gradient) in a single forward+backward
# pass.  Wrapping it for scipy.minimize(jac=True) gives exact gradients
# with zero extra cost over evaluating the loss alone.

def make_objective(y_jax, AADT_jax, baseline_jax, locals_jax,
                   rand_baseline, rand_local, draws, R, model,
                   offset=None, log_weights=None,
                   integration='halton', aghq_points=7):
    """
    Returns the raw JAX objective function for use with jaxopt.

    integration:
      'halton' -- maximum simulated likelihood (default)
      'ghq'    -- fixed-node Gauss-Hermite quadrature.  The nodes mean nothing
                  without their weights, so both are rebuilt here when the
                  caller passes no ``log_weights``.
      'aghq'   -- adaptive Gauss-Hermite quadrature (NLMIXED default):
                  nodes centred/scaled at each observation's conditional mode.
    """
    rand_baseline_t = tuple(rand_baseline)
    rand_local_t    = tuple(rand_local)
    simulate        = any(rand_baseline_t) or any(rand_local_t)

    if integration == 'aghq' and simulate:
        return lambda p: _aghq_loglik(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, model, offset, aghq_points)

    if integration == 'ghq' and simulate and log_weights is None:
        draws, log_weights = _ghq_draws(
            len(y_jax), sum(rand_baseline_t) + sum(rand_local_t), aghq_points)

    if not simulate:
        raw_fn = lambda p: _fixed_ll(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, model, offset)
    else:
        raw_fn = lambda p: _mixed_ll(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, draws, model, offset, log_weights)

    return raw_fn


def run_optimizer(objective, p0, method="SLSQP", maxiter=2000, disp=False):
    """
    Optimize using jaxopt.ScipyMinimize so autodiff is handled by JAXopt.
    objective must be a raw JAX function (scalar output); gradients are
    computed via JAX autodiff internally — no manual jac=True needed.
    """
    solver = JaxoptMinimize(
        fun=objective,
        method=method,
        maxiter=maxiter,
        tol=1e-8,
    )
    return solver.run(jnp.array(p0, dtype=jnp.float64))


def run_optimizer_bounded(objective, p0, bounds, method="SLSQP", maxiter=2000):
    """Bounded variant, used by AGHQ to keep the random-effect SDs finite."""
    from jaxopt import ScipyBoundedMinimize
    solver = ScipyBoundedMinimize(
        fun=objective, method=method, maxiter=maxiter, tol=1e-8)
    lb = jnp.array([b[0] for b in bounds], dtype=jnp.float64)
    ub = jnp.array([b[1] for b in bounds], dtype=jnp.float64)
    return solver.run(jnp.array(p0, dtype=jnp.float64), (lb, ub))


def _sigma_bounds(selected_baseline, selected_local, rand_baseline, rand_local,
                  model, limit=20.0, big=50.0):
    """Bounds vector used by the bounded optimiser.

    sigma  -> +/-limit
    log_alpha -> a plausible overdispersion range; an unbounded dispersion is
                 the main cause of the NB2 ridge where mu and alpha diverge
                 together.
    other  -> +/-big (finite, because jaxopt rejects infinite bounds)
    """
    labels = _param_labels(selected_baseline, selected_local,
                           rand_baseline, rand_local, model)
    out = []
    for lbl in labels:
        if lbl.startswith('sigma_'):
            out.append((-limit, limit))
        elif lbl in ('log_alpha', 'log_theta'):
            out.append((-6.0, 6.0))
        else:
            out.append((-big, big))
    return out


def _initial_params(labels, sigma0=0.5):
    """Start vector with sigma seeded away from zero.

    The likelihood is exactly even in each sigma (u and -u give the same
    likelihood), so sigma = 0 is a stationary point: a gradient optimiser
    started there never moves.  Seeding sigma at sigma0 breaks the symmetry.
    """
    p = np.zeros(len(labels), dtype=np.float64)
    for i, lbl in enumerate(labels):
        if lbl.startswith('sigma_'):
            p[i] = sigma0
    return p


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# STANDARD ERRORS  (exact Hessian via JAX autodiff)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def observed_covariance(result, y_jax, AADT_jax, baseline_jax, locals_jax,
                        rand_baseline, rand_local, draws, model, offset=None,
                        integration='halton', ghq_points=7):
    """Full parameter covariance = pinv of the exact observed information.

    ``compute_se`` returns NaN for the covariance when PARTE shrinkage is used,
    so delta-method CMF intervals (which need the off-diagonals) use this.
    """
    rb, rl = tuple(rand_baseline), tuple(rand_local)
    simulate = any(rb) or any(rl)
    n_rand = sum(rb) + sum(rl)
    log_w = None
    if simulate and integration == 'ghq' and n_rand > 0:
        draws, log_w = _ghq_draws(len(y_jax), n_rand, ghq_points)
    if integration == 'aghq' and simulate:
        fn = lambda p: _aghq_loglik(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                    rb, rl, model, offset, ghq_points)
    elif not simulate:
        fn = lambda p: _fixed_ll(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                 rb, rl, model, offset)
    else:
        fn = lambda p: _mixed_ll(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                 rb, rl, draws, model, offset, log_w)
    p_star = jnp.array(result.params if hasattr(result, "params") else result.x)
    H = np.array(jax.hessian(fn)(p_star), dtype=float)
    H = np.where(np.isfinite(H), H, 0.0)
    if np.trace(H) < 0:
        H = -H
    return np.linalg.pinv((H + H.T) / 2)


def identification_report(result, y_jax, AADT_jax, baseline_jax, locals_jax,
                          selected_baseline, selected_local,
                          rand_baseline, rand_local, draws, model,
                          offset=None, integration='halton', ghq_points=7,
                          cond_limit=1e8, eig_tol=1e-6, gain_tol=1e-6):
    """Local identification check from the exact Hessian at the optimum.

    Works on the correlation-scaled information matrix so units do not matter.
    Returns a dict with the condition number, smallest eigenvalue, a boolean
    ``identified`` and, for each weak direction, the parameters that load on
    it.  Sigmas that cannot be separated from zero — collapsed onto the mean,
    or no larger than their own standard error — are reported separately.

    Convergence is checked rather than assumed, on the Newton decrement:
    ``stationarity_gain`` is half the quadratic form g' H^-1 g at the reported
    estimate -- the log-likelihood a full Newton step could still buy -- and
    ``converged`` is ``|stationarity_gain| <= gain_tol``.  The magnitude is what
    has to vanish: a decrement far below zero is an indefinite information
    matrix rather than a point with room to improve, and only a value small
    enough to be rounding at a real optimum sits on either side of zero.  The
    raw ``gradient_inf_norm`` is reported beside it but not tested: it is in
    parameter units, so a coefficient measured in the hundreds carries a
    gradient of ~1e-2 at a point that is the optimum to 1e-7 nats.
    ``identified`` requires a converged point as well as a positive-definite,
    well-conditioned Hessian, because a singular or non-stationary optimum
    cannot identify anything.
    """
    rb, rl = tuple(rand_baseline), tuple(rand_local)
    simulate = any(rb) or any(rl)
    n_rand = sum(rb) + sum(rl)
    log_w = None
    if simulate and integration == 'ghq' and n_rand > 0:
        draws, log_w = _ghq_draws(len(y_jax), n_rand, ghq_points)
    if integration == 'aghq' and simulate:
        fn = lambda p: _aghq_loglik(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                    rb, rl, model, offset, ghq_points)
    elif not simulate:
        fn = lambda p: _fixed_ll(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                 rb, rl, model, offset)
    else:
        fn = lambda p: _mixed_ll(p, y_jax, AADT_jax, baseline_jax, locals_jax,
                                 rb, rl, draws, model, offset, log_w)

    p_star = jnp.array(result.params if hasattr(result, "params") else result.x)
    labels = _param_labels(selected_baseline, selected_local, rand_baseline,
                           rand_local, model)
    H = np.array(jax.hessian(fn)(p_star), dtype=float)
    H = np.where(np.isfinite(H), H, 0.0)
    if np.trace(H) < 0:
        H = -H
    d = np.sqrt(np.clip(np.diag(H), 1e-12, None))
    Hs = H / np.outer(d, d)
    w, V = np.linalg.eigh((Hs + Hs.T) / 2)
    lam_min, lam_max = float(w[0]), float(w[-1])
    cond = float(lam_max / max(lam_min, 1e-300)) if lam_min > 0 else float("inf")
    weak = []
    for k in np.where(w < eig_tol * max(lam_max, 1.0))[0]:
        load = np.abs(V[:, k])
        idx = [labels[i] for i in np.where(load > 0.3)[0]]
        weak.append(idx)
    p_arr = np.asarray(p_star)
    # Stationarity at the reported point: a fit that stopped short of the
    # optimum has an uninverted, and falsely "precise", Hessian.  The test is
    # the Newton decrement, not |grad|: with qld's beta[MCV] = 2.8e-4 on a
    # covariate reaching 1732, the information entry is 1.3e9, so a gradient of
    # 7.3e-3 is three orders of magnitude below the 1e-3 cutoff in *scaled*
    # units and the Newton step it asks for buys 5.7e-8 nats -- invisible to
    # the fit, which is why continuing the optimiser gains nothing.  g' H^-1 g
    # is invariant to rescaling the parameters, so unlike |grad| it carries no
    # dependence on the units a covariate happens to be measured in.
    grad = np.asarray(jax.grad(fn)(p_star), dtype=float)
    grad_inf = float(np.max(np.abs(grad))) if grad.size else 0.0
    g_scaled = grad / d
    try:
        gain = 0.5 * float(g_scaled @ np.linalg.pinv(Hs, hermitian=True) @ g_scaled)
    except np.linalg.LinAlgError:                      # pragma: no cover
        gain = float("inf")
    converged = bool(abs(gain) <= gain_tol)
    # Standard errors come from the same information matrix, rescaled from the
    # correlation-scaled form back to parameter units (SE_i = sqrt((Hs^-1)_ii)
    # / d_i), so "indistinguishable from zero" can be judged against sigma's
    # own precision rather than an absolute cutoff alone.
    try:
        sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(Hs)), 0.0, None)) / d
    except np.linalg.LinAlgError:                      # pragma: no cover
        sd = np.full(len(labels), np.nan)
    flat_sigmas = [l for l, v, s in zip(labels, p_arr, sd)
                   if l.startswith("sigma_") and sigma_is_flat(v, s)]
    sigma_se = {l: float(s) for l, s in zip(labels, sd)
                if l.startswith("sigma_")}
    return {
        "condition_number": cond,
        "min_eigenvalue": lam_min,
        "weak_directions": weak,
        "flat_sigmas": flat_sigmas,
        "sigma_se": sigma_se,
        "gradient_inf_norm": grad_inf,
        "stationarity_gain": gain,
        "converged": converged,
        "hessian_positive_definite": bool(lam_min > 0),
        "identified": bool(converged and lam_min > 0 and cond < cond_limit
                           and not flat_sigmas),
    }


def compute_se(result, y_jax, AADT_jax, baseline_jax, locals_jax,
               rand_baseline, rand_local, draws, R, model, offset=None,
               integration='halton', ghq_points=7):
    """
    Compute standard errors from the observed information matrix.

    Uses jax.hessian (exact second derivatives) at the MLE, which is
    far more accurate than the L-BFGS-B inverse-Hessian approximation.

    offset: optional (N,) array of log(exposure) e.g. log(segment length).
    integration: must match the integration used for the fit ('halton' or
        'ghq'); for 'ghq' the quadrature weights are rebuilt here.

    Returns (se, cov) as numpy arrays.
    """
    rand_baseline_t = tuple(rand_baseline)
    rand_local_t    = tuple(rand_local)
    simulate        = any(rand_baseline_t) or any(rand_local_t)

    n_rand = sum(rand_baseline_t) + sum(rand_local_t)
    log_w = None
    if simulate and integration == 'ghq' and n_rand > 0:
        draws, log_w = _ghq_draws(len(y_jax), n_rand, ghq_points)

    if integration == 'aghq' and simulate:
        raw_fn = lambda p: _aghq_loglik(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, model, offset, ghq_points)
    elif not simulate:
        raw_fn = lambda p: _fixed_ll(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, model, offset)
    else:
        raw_fn = lambda p: _mixed_ll(
            p, y_jax, AADT_jax, baseline_jax, locals_jax,
            rand_baseline_t, rand_local_t, draws, model, offset, log_w)

    hess_fn = jax.jit(jax.hessian(raw_fn))
    # support both jaxopt result (.params) and scipy result (.x)
    p_star  = jnp.array(result.params if hasattr(result, "params") else result.x)

    try:
        H = np.array(hess_fn(p_star))
        H = np.where(np.isfinite(H), H, 0.0)
        # â”€â”€ PARTE-regularized SEs (Alghamdi et al. 2026) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Uses data-adaptive shrinkage per eigen-direction instead of a
        # uniform ridge penalty that collapses to 1/Î» when the Hessian is
        # near-singular (producing identical SEs for all parameters).
        try:
            from regularization import apply_parte_to_fixed_effects
            pr = apply_parte_to_fixed_effects(
                np.asarray(p_star, dtype=float), H, variant="k3d3"
            )
            se = pr.se_parte.copy()
        except Exception:
            # Fallback: plain ridge-regularized Hessian inversion
            eigvals, eigvecs = np.linalg.eigh(H)
            max_ev = float(np.max(np.abs(eigvals)))
            if max_ev > 0 and np.isfinite(max_ev):
                ridge = float(np.clip(max_ev * 1e-6, 1e-12, 1e-4))
                inv_eigvals = 1.0 / (eigvals + ridge)
                cov = (eigvecs * inv_eigvals) @ eigvecs.T
                diag_cov = np.diag(cov)
                diag_cov = np.where(diag_cov > 0, diag_cov, 1.0 / ridge)
                se = np.sqrt(diag_cov)
            else:
                n = len(p_star)
                cov = np.full((n, n), np.nan)
                se  = np.full(n, np.nan)
        n = len(p_star)
        cov = np.full((n, n), np.nan)  # covariance not computed with PARTE
    except np.linalg.LinAlgError:
        print("  WARNING: Hessian singular - returning NaN SEs.")
        n = len(p_star)
        cov = np.full((n, n), np.nan)
        se  = np.full(n, np.nan)

    return se, cov


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# MODEL EVALUATOR  (called inside GA fitness)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _stationary_gradient_converged(objective, params, bounds, tol=1e-5) -> bool:
    """True when a polished point meets the bounded first-order condition."""

    try:
        import jax
        x = np.asarray(params, dtype=float).reshape(-1)
        lb = np.array([b[0] for b in bounds], dtype=float)
        ub = np.array([b[1] for b in bounds], dtype=float)
        g = np.asarray(jax.grad(objective)(jnp.asarray(x)), dtype=float)
    except Exception:
        return False
    if not (np.isfinite(x).all() and np.isfinite(g).all()):
        return False
    free = ~(
        ((x <= lb + 1e-9) & (g > 0.0))
        | ((x >= ub - 1e-9) & (g < 0.0))
    )
    return bool(np.linalg.norm(g[free]) <= float(tol))


def _newton_polish(objective, params, bounds, iters=50, tol=1e-6):
    """Damped Newton finisher using the exact JAX Hessian.

    First-order solvers stall on the alpha0/beta0 ridge (log AADT spans a narrow
    range, so intercept and elasticity are nearly collinear).  Newton steps
    with a backtracking line search and a Levenberg ridge for indefinite
    Hessians converge quadratically once close.  Steps are clipped to bounds.
    Returns (params, f).
    """
    import jax
    lb = np.array([b[0] for b in bounds]); ub = np.array([b[1] for b in bounds])
    grad_fn = jax.jit(jax.grad(objective))
    hess_fn = jax.jit(jax.hessian(objective))
    x = np.clip(np.asarray(params, dtype=np.float64), lb, ub)
    f = float(objective(jnp.array(x)))
    for _ in range(iters):
        g = np.asarray(grad_fn(jnp.array(x)))
        H = np.asarray(hess_fn(jnp.array(x)))
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        free = ~(((x <= lb + 1e-9) & (g > 0)) | ((x >= ub - 1e-9) & (g < 0)))
        if np.linalg.norm(g[free]) < tol:
            break
        Hf, gf = H[np.ix_(free, free)], g[free]
        lam = 0.0
        step = None
        for _try in range(12):
            try:
                step = np.linalg.solve(Hf + lam * np.eye(len(gf)), -gf)
                if np.all(np.isfinite(step)) and gf @ step < 0:
                    break
            except np.linalg.LinAlgError:
                pass
            lam = max(lam * 10.0, 1e-6)
            step = None
        if step is None:
            break
        t, improved = 1.0, False
        for _ls in range(25):
            cand = x.copy()
            cand[free] = x[free] + t * step
            cand = np.clip(cand, lb, ub)
            fc = float(objective(jnp.array(cand)))
            if np.isfinite(fc) and fc < f - 1e-12:
                x, f, improved = cand, fc, True
                break
            t *= 0.5
        if not improved:
            break
    return x, f


def _informed_start(labels, y, AADT, offset=None):
    """Start vector: sigma off its stationary point, intercept at sample rate,
    AADT exponent at 1 (log mu = alpha0 + log(AADT) + offset)."""
    p = _initial_params(labels)
    mean_off = float(np.mean(offset)) if offset is not None else 0.0
    p[labels.index('alpha0')] = (np.log(max(float(np.mean(y)), 1e-6)) - mean_off
                                 - float(np.mean(np.log(AADT))))
    p[labels.index('beta0')] = 1.0
    return p


def _basin_hop(objective, res, f_best, bounds, n_hops=3, step=0.5, seed=0):
    """Basin-hopping ("grasshopper") refinement.

    Randomly jumps away from the incumbent optimum (Gaussian kick scaled by
    ``step``, clipped to the bounds), re-optimises locally, and accepts any
    strictly better finite optimum.  Escapes shallow local optima and the
    sigma = 0 / dispersion ridge that a single local solve can stall on.
    """
    rng = np.random.default_rng(seed)
    lb = np.array([b[0] for b in bounds]); ub = np.array([b[1] for b in bounds])
    for h in range(int(n_hops)):
        cur = np.asarray(res.params, dtype=np.float64)
        scale = step * (1.0 + h)
        cand = np.clip(cur + rng.normal(0.0, scale, cur.shape), lb, ub)
        try:
            r = run_optimizer_bounded(objective, cand, bounds,
                                      method="L-BFGS-B", maxiter=500)
            f = float(objective(jnp.array(r.params)))
        except Exception:
            continue
        if np.isfinite(f) and f < f_best - 1e-6:
            res, f_best = r, f
    return res, f_best


DRAW_DISTRIBUTIONS = ("normal", "uniform", "triangular", "lognormal")

# A random coefficient whose sigma sits below this is indistinguishable from a
# fixed effect: the mixing distribution moves the CMF by under 0.1% at one SD.
# The search still pays a BIC penalty for the parameter, so a selected-but-flat
# sigma is a specification cost, not evidence of heterogeneity.  Shared by the
# identification check and the CMF catalogue so the two cannot disagree.
SIGMA_FLAT_TOL = 1e-3

# A boundary estimate can also be merely badly determined: sigma = 0.09 with
# SE(sigma) = 0.09 leaves the sign uniform across sites just as surely as
# sigma = 0, yet the absolute tolerance above would call it heterogeneity.  A
# sigma therefore also counts as indistinguishable from zero unless its Wald
# interval sigma +/- z*SE(sigma) excludes zero.  sigma is bounded below by
# zero, so this test is conservative (it can only add flags, never remove one).
SIGMA_FLAT_Z = 1.96


def sigma_is_flat(sigma, se, z=SIGMA_FLAT_Z):
    """True when a random-parameter SD cannot be separated from zero.

    Two ways a selected random term fails to be heterogeneous: the mixing
    distribution collapsed onto the mean (``|sigma| < SIGMA_FLAT_TOL``), or the
    point estimate is only a small fraction of its own standard error, so zero
    is not ruled out.  ``se`` may be None, non-finite or zero when no standard
    error is available, in which case only the absolute tolerance applies.
    Shared by the identification check and the CMF catalogue so the two cannot
    disagree about which random terms are identified.
    """
    sigma = abs(float(sigma))
    if not np.isfinite(sigma) or sigma < SIGMA_FLAT_TOL:
        return True
    if se is None:
        return False
    se = float(se)
    if not np.isfinite(se) or se <= 0:
        return False
    return bool(sigma / se < z)


def group_rows(data, group_col):
    """Row -> group index, and the number of groups a draw is shared over.

    Returns ``(None, None)`` when no grouping factor is declared: each row then
    gets its own draw, which is unobserved heterogeneity rather than pooling ---n
    the mixing scale describes a spread across single observations and nothing
    is borrowed between them.

    With a group, one draw is drawn per group and every row in the group repeats
    it.  The coefficient is then constant within a group and random across
    groups, so ``sigma`` is the between-group standard deviation: group-specific
    estimates shrink toward the population mean by the usual factor, and a
    partial-pooling claim has a group to be about.
    """
    if group_col is None:
        return None, None
    if group_col not in data.columns:
        raise KeyError(
            f"pooling group {group_col!r} is not a column of the frame; the "
            f"random coefficients cannot be drawn over a group that is absent")
    uniques, codes = np.unique(np.asarray(data[group_col]), return_inverse=True)
    return np.asarray(codes, dtype=int), int(len(uniques))


def check_quadrature(integration, n_rand, dists=None, rho=0.0, group_col=None):
    """Refuse a specification the quadrature rules would not actually fit.

    Both rules integrate over independent standard normals, one set per row.
    They used to accept a mixing distribution, a correlation or a pooling group
    and fit independent normals anyway.
    """
    if integration not in ('ghq', 'aghq') or not n_rand:
        return
    unsupported = []
    if any(d and d != 'normal' for d in (dists or ())):
        unsupported.append("non-normal mixing distributions")
    if rho and n_rand > 1:
        unsupported.append("correlated coefficients")
    if group_col is not None:
        unsupported.append("a pooling group")
    if unsupported:
        raise InvalidSpecificationError(
            f"integration={integration!r} does not support "
            f"{', '.join(unsupported)}; use integration='halton'")


def check_correlation(rho, q):
    """Raise unless ``q`` variables can all share the correlation ``rho``."""
    if not -1.0 / (q - 1) < rho < 1.0:
        raise InvalidSpecificationError(
            f"a common correlation of {rho} between {q} random terms is not "
            f"possible; it must lie between {-1.0 / (q - 1):.3g} and 1")


def shape_draws(draws, dists=None, rho=0.0):
    """Impose a mixing distribution and an equicorrelation on standard draws.

    Every marginal is standardised to mean 0 and variance 1, so ``sigma`` is
    still the standard deviation and exp(coefficient mean) is still the
    central CMF whatever the distribution.  ``rho`` is the common correlation
    between the random terms (a single extra parameter, profiled by the
    search).  It may be negative, but ``q`` variables cannot all be correlated
    at ``-1 / (q - 1)`` or below, and such a value raises.  ``lognormal`` is
    right-skewed; ``uniform``/``triangular`` are bounded, so effects cannot
    change sign far out in the tails.
    """
    if draws is None or draws.shape[-1] == 0:
        return draws
    q = draws.shape[-1]
    z = draws
    if rho and q > 1:
        check_correlation(rho, q)
        R_ = (1.0 - rho) * np.eye(q) + rho * np.ones((q, q))
        L = np.linalg.cholesky(R_)
        z = jnp.einsum("rnq,pq->rnp", z, jnp.array(L))
    if not dists:
        return z
    cols = []
    for j in range(q):
        d = dists[j] if j < len(dists) else "normal"
        c = z[..., j]
        if d == "uniform":
            c = jnp.sqrt(3.0) * (2.0 * norm_jax.cdf(c) - 1.0)
        elif d == "triangular":
            p = norm_jax.cdf(c)
            t = jnp.where(p < 0.5, jnp.sqrt(2.0 * p) - 1.0,
                          1.0 - jnp.sqrt(2.0 * (1.0 - p)))
            c = t * jnp.sqrt(6.0)
        elif d == "lognormal":
            s = 0.5
            c = (jnp.exp(s * c) - np.exp(s * s / 2.0)) / np.sqrt(
                (np.exp(s * s) - 1.0) * np.exp(s * s))
        elif d != "normal":
            raise ValueError(f"Unknown distribution '{d}'")
        cols.append(c)
    return jnp.stack(cols, axis=-1)


def _draw_dist_names(dists_all, baseline_mask, local_mask,
                     rand_baseline_all, rand_local_all):
    """Names of the distributions for the random columns, in draw order."""
    if dists_all is None:
        return None
    k_base = len(baseline_mask)
    names = []
    for i, (m, r) in enumerate(zip(baseline_mask, rand_baseline_all)):
        if m and r:
            names.append(dists_all[i])
    for i, (m, r) in enumerate(zip(local_mask, rand_local_all)):
        if m and r:
            names.append(dists_all[k_base + i])
    return names


EXPOSURE_OFFSET_MODES = ("log_length", "none", "point")

# The covariate that carries the exposure exponent when the unit offset is
# dropped.  The engine and the search share one name, because the two offset
# paths have to agree on which column is the exposure term.
EXPOSURE_LOG_VAR = "LOGL"


def exposure_offset(data, mode="log_length", require_length=False):
    """Exposure offset for the count models, or None when there is none.

    ``log_length`` is the historical behaviour: log(LENGTH) enters as an offset,
    which fixes the length exponent at exactly one.

    A frame with no LENGTH column gets no offset and no error, because not every
    caller fits segment-length exposure: site-level totals and simulations that
    set LENGTH = 1 pass through here too.  Pass ``require_length=True`` where a
    missing column would silently mean the exponent was fitted as zero; the CMF
    search and the share bundle do.

    ``none`` returns None.  The offset is dropped and a log-length covariate
    (``EXPOSURE_LOG_VAR``) carries the whole exponent, so that covariate's own
    coefficient is the exponent rather than one plus it; use
    ``check_exposure_terms`` to confirm a specification is wired that way.

    Any other string raises, so a typo cannot silently restore the fixed
    exponent that these fits are meant to free.
    """
    if mode not in EXPOSURE_OFFSET_MODES:
        raise ValueError(f"offset_mode must be one of {EXPOSURE_OFFSET_MODES}, "
                         f"not {mode!r}")
    if mode == "none":
        return None
    if mode == "point":
        # Point facilities have no length to normalise: the unit
        # offset leaves AADT as the only exposure term, with its
        # exponent estimated like any other coefficient.
        return None
    if "LENGTH" not in data.columns:
        if require_length:
            raise ValueError(
                "offset_mode='log_length' needs a LENGTH column to form the "
                "offset; pass offset_mode='none' with an "
                f"{EXPOSURE_LOG_VAR} covariate to estimate the exponent "
                "instead, or supply the length column")
        return None
    return np.log(np.asarray(data["LENGTH"], dtype=np.float64))


def check_exposure_terms(upper, lower, mode):
    """Raise unless a specification's covariates and the offset mode agree.

    Only two wirings are self-consistent, and each puts log(length) in exactly
    one place:

    ``log_length``  the unit offset supplies log(length), so the specification
                    must carry no log-length covariate;
    ``none``        the offset is dropped, so the specification must carry
                    ``EXPOSURE_LOG_VAR`` in its upper tier.

    Anything else either counts exposure twice -- offset and covariate, with
    the fitted coefficient silently becoming the exponent minus one -- or not
    at all.  The rule lives next to the offset it guards so that every fit path
    is held to it: the search, the final refit, and scripts that call
    ``fit_final_model`` directly.
    """
    in_upper = EXPOSURE_LOG_VAR in {str(v) for v in upper}
    in_lower = EXPOSURE_LOG_VAR in {str(v) for v in lower}
    if in_lower:
        raise ValueError(
            f"{EXPOSURE_LOG_VAR} in the lower (AADT-dependent) tier would "
            "multiply AADT; a length term belongs in the upper tier")
    if mode == "log_length" and in_upper:
        raise ValueError(
            f"{EXPOSURE_LOG_VAR} is a covariate while the unit log(LENGTH) "
            "offset is applied, so exposure enters twice and the coefficient "
            "would be the exponent minus one; use offset_mode='none' or drop "
            "the covariate")
    if mode == "point" and in_upper:
        raise ValueError(
            f"{EXPOSURE_LOG_VAR} is a length term, but "
            "offset_mode='point' uses AADT as the exposure")
    if mode == "none" and not in_upper:
        raise ValueError(
            "offset_mode='none' drops the unit exposure offset, so "
            f"{EXPOSURE_LOG_VAR} must be an upper-tier covariate; without it "
            "the length exponent would be fitted as zero")


def _optimizer_converged(result) -> bool:
    """Read convergence from jaxopt OptStep.state or a scipy-like result."""

    state = getattr(result, "state", None)
    if state is not None:
        success = getattr(state, "success", None)
        if success is not None:
            try:
                return bool(success)
            except (TypeError, ValueError):
                return False
        err = getattr(state, "error", None)
        if err is not None:
            try:
                import numpy as _np
                err_arr = _np.asarray(err, dtype=float).reshape(-1)
                if err_arr.size and not _np.isfinite(err_arr[0]):
                    return False
            except Exception:
                pass
    success = getattr(result, "success", None)
    if success is not None:
        try:
            return bool(success)
        except (TypeError, ValueError):
            return False
    return True


def evaluate_model(solution,
                   data,
                   baseline_vars,
                   local_vars,
                   use_halton=True,
                   model='poisson',
                   rand_baseline_all=None,
                   rand_local_all=None,
                   R=200,
                   integration='halton',
                   ghq_points=7,
                   n_hops=3,
                   hop_step=0.5,
                   dists_all=None,
                   rho=0.0,
                   offset_mode='log_length',
                   group_col=None):

    k_base = len(baseline_vars)
    k_loc  = len(local_vars)

    baseline_mask = solution[:k_base].astype(bool)
    local_mask    = solution[k_base:k_base+k_loc].astype(bool)

    active_baseline = [v for v, m in zip(baseline_vars, baseline_mask) if m]
    active_local    = [v for v, m in zip(local_vars,    local_mask)    if m]

    # The exposure term and the offset mode must agree before anything is
    # fitted: a layout that puts log(length) in both places (or neither) is not
    # a model of the data, so it raises here rather than returning a number.
    check_exposure_terms(active_baseline, active_local, offset_mode)

    if rand_baseline_all is None:
        rand_baseline_all = [False] * k_base
    if rand_local_all is None:
        rand_local_all = [False] * k_loc
    if len(rand_baseline_all) != k_base or len(rand_local_all) != k_loc:
        raise ValueError("Random-parameter flags must match the candidate variable lists.")

    rand_baseline = tuple(r for r, m in zip(rand_baseline_all, baseline_mask) if m)
    rand_local    = tuple(r for r, m in zip(rand_local_all,    local_mask)    if m)

    k_base_act = len(active_baseline)
    k_loc_act  = len(active_local)

    y_np    = np.asarray(data["FREQ"],  dtype=np.float64)
    AADT_np = np.asarray(data["AADT"],  dtype=np.float64)
    # Exposure offset: log(segment length) by default, which fixes the length
    # exponent at one.  offset_mode='none' drops it so a log-length covariate
    # carries the exponent and the fit estimates it.
    offset_np = exposure_offset(data, offset_mode)
    N       = len(y_np)

    # Standardise continuous predictors (non-binary) to mean=0, sd=1.
    # Critical for stability when candidates span very different scales
    # (e.g. MCV 0-2000 vs 0/1 indicators).  The *reported* model is refitted
    # in original space by fit_final_model, so this only affects search speed.
    bmat_np, bmat_means, bmat_stds, bmat_is_binary = _standardise_matrix(
        data, active_baseline, rand_baseline)
    lmat_np, lmat_means, lmat_stds, lmat_is_binary = _standardise_matrix(
        data, active_local, rand_local)

    # Convert to JAX arrays once — reused across optimizer iterations
    y_jax       = jnp.array(y_np)
    AADT_jax    = jnp.array(AADT_np)
    baseline_jax = jnp.array(bmat_np)
    locals_jax   = jnp.array(lmat_np)
    offset_jax   = jnp.array(offset_np) if offset_np is not None else None

    n_rand = sum(rand_baseline) + sum(rand_local)
    dists = _draw_dist_names(dists_all, baseline_mask, local_mask,
                             rand_baseline_all, rand_local_all)
    check_quadrature(integration, n_rand, dists, rho, group_col)
    if integration == 'aghq':
        draws, log_w = None, None
    elif integration == 'ghq' and n_rand > 0:
        draws, log_w = _ghq_draws(N, n_rand, ghq_points)
    else:
        # One draw per group when a pooling factor is declared, then the rows
        # of each group share it; without one, a draw per row.  A group draw is
        # a random effect, so it is drawn i.i.d. across groups: a stratified
        # Halton block would put nearly the same number in every group.
        gidx, n_groups = group_rows(data, group_col)
        draws = (get_cached_draws(N, R, n_rand, use_halton) if gidx is None
                 else get_group_draws(n_groups, R, n_rand))
        log_w = None
        # A fixed specification has nothing to draw (either helper returns
        # None), and a pooling group then has nothing to expand over its rows.
        # Guarding here is what lets a grouped, fixed-effect search fit run.
        if draws is not None:
            draws = shape_draws(draws, dists, rho)
            if gidx is not None:
                draws = draws[:, jnp.asarray(gidx), :]

    n_params = count_params(rand_baseline, rand_local, model)
    p0       = np.zeros(n_params)

    objective = make_objective(y_jax, AADT_jax, baseline_jax, locals_jax,
                               rand_baseline, rand_local, draws, R, model,
                               offset_jax, log_w, integration, ghq_points)

    # Return standardization info for unstandardizing coefficients later
    std_info = {
        "baseline_means": np.array(bmat_means) if k_base_act > 0 else np.array([]),
        "baseline_stds": np.array(bmat_stds) if k_base_act > 0 else np.array([]),
        "baseline_is_binary": np.array(bmat_is_binary) if k_base_act > 0 else np.array([]),
        "local_means": np.array(lmat_means) if k_loc_act > 0 else np.array([]),
        "local_stds": np.array(lmat_stds) if k_loc_act > 0 else np.array([]),
        "local_is_binary": np.array(lmat_is_binary) if k_loc_act > 0 else np.array([]),
        "fitted_scale": "standardised",
    }

    # Informed start (sigma seeded off its stationary point at 0, intercept
    # matched to the sample mean) plus the bounded solver, tried against the
    # legacy zero start; the better finite optimum is kept.
    labels = _param_labels(active_baseline, active_local,
                           rand_baseline, rand_local, model)
    p_init = _initial_params(labels)
    mean_off = float(np.mean(offset_np)) if offset_np is not None else 0.0
    p_init[0] = (np.log(max(float(y_np.mean()), 1e-6)) - mean_off
                 - float(np.mean(np.log(AADT_np))))
    p_init[1 + k_base_act + sum(rand_baseline)] = 1.0
    bnds = _sigma_bounds(active_baseline, active_local,
                         rand_baseline, rand_local, model)

    best_res, best_f = None, np.inf
    for start in (p_init, p0):
        try:
            r = run_optimizer_bounded(objective, start, bnds,
                                      method="L-BFGS-B", maxiter=1000)
            f = float(objective(jnp.array(r.params)))
        except Exception:
            continue
        if np.isfinite(f) and f < best_f:
            best_res, best_f = r, f
    if best_res is None:
        best_res = run_optimizer(objective, p0, method="SLSQP", maxiter=1000)
    else:
        best_res, best_f = _basin_hop(objective, best_res, best_f, bnds,
                                      n_hops=n_hops, step=hop_step)
    res = best_res

    params    = jnp.array(res.params)
    ll        = -float(objective(params))
    bic       = -2.0 * ll + (n_params + (1 if (rho and n_rand > 1) else 0)) * np.log(N)

    # Coefficient inference from the exact observed-information Hessian.  A
    # diagonal approximation is not a covariance matrix: report unavailable
    # inference when the full Hessian fails validation, never an invented p.
    params    = np.array(params)
    # Site-specific AADT elasticity B_i = beta0 + sum_k beta_k z_ik.  The
    # search may constrain the spread of B_i; the coefficients here are in
    # standardised covariate space, but the spread across sites is invariant
    # to that standardisation (it shifts beta0 by a constant only).
    labels = _param_labels(active_baseline, active_local,
                           rand_baseline, rand_local, model)
    boundary_labels = {
        lbl for lbl in labels if lbl.startswith('sigma_')
    }
    excluded_labels = {
        lbl for lbl in labels
        if lbl.startswith('sigma_') or lbl in ('log_theta', 'log_alpha')
    }
    try:
        hessian = np.asarray(jax.hessian(objective)(jnp.asarray(params)), dtype=float)
        inference = inference_from_hessian(
            hessian,
            params,
            labels,
            expected_sign='positive',
            converged=_optimizer_converged(res),
            boundary_names=boundary_labels,
        )
    except Exception as exc:  # pragma: no cover - numerical safety net
        inference = inference_from_hessian(
            np.full((len(labels), len(labels)), np.nan),
            params,
            labels,
            expected_sign='positive',
            boundary_names=boundary_labels,
        )
        inference.diagnostics['reason'] = (
            f"hessian evaluation failed: {type(exc).__name__}: {exc}"
        )
    terms = inference.as_terms(
        boundary_names=boundary_labels,
        excluded_names=excluded_labels,
    )
    p = dict(zip(labels, params))
    if k_loc_act:
        elasticity = p["beta0"] + lmat_np @ np.asarray(
            [p[f"beta[{v}]"] for v in active_local], dtype=float)
    else:
        elasticity = np.full(N, p["beta0"], dtype=float)
    e05, e95 = np.quantile(elasticity, [0.05, 0.95])
    std_info["elasticity"] = elasticity
    std_info["elasticity_p05"] = float(e05)
    std_info["elasticity_p95"] = float(e95)
    std_info["elasticity_spread"] = float(e95 - e05)
    std_info["elasticity_range"] = float(np.ptp(elasticity))

    required = [t for t in terms if t.required]
    insignificant = [
        t for t in required
        if not (t.available and np.isfinite(t.effective_p_value)
                and t.effective_p_value <= 0.05)
    ]
    n_insig   = len(insignificant)
    penalty   = 5.0 * n_insig

    # Expose the significance screen to the search objective.  The returned
    # BIC still includes the legacy soft penalty above; ``bic`` carries the
    # unpenalised value for the explicit RankingPolicy integration.
    std_info["bic"] = float(bic)
    std_info["fitness"] = float(bic + penalty)
    std_info["p_values"] = {
        str(lbl): float(pv) for lbl, pv in zip(labels, inference.p_values)
    }
    std_info["p_values_available"] = {
        str(lbl): bool(ok) for lbl, ok in zip(labels, inference.available)
    }
    std_info["standard_errors"] = {
        str(lbl): float(se) for lbl, se in zip(labels, inference.standard_errors)
    }
    # The fitted coefficients on the fitted (standardised) scale, keyed by
    # parameter label.  A free-length fit's exposure exponent is its log-length
    # coefficient, so a caller that scores a candidate has to be able to read
    # the exponent the fit actually estimated: BIC cannot distinguish gamma
    # from the old 1 + gamma convention, because both describe one likelihood.
    std_info["coefficients"] = {str(lbl): float(val)
                                for lbl, val in zip(labels, params)}
    std_info["significance_terms"] = terms
    std_info["inference"] = inference
    std_info["p_value_method"] = inference.diagnostics.get("method", "unavailable")
    std_info["inference_available"] = bool(
        inference.diagnostics.get("available", False)
    )
    std_info["inference_diagnostics"] = dict(inference.diagnostics)
    std_info["n_insig"] = int(n_insig)
    std_info["insig_labels"] = [str(t.name) for t in insignificant]

    fmt_b = [f"{v}({'R' if r else 'F'})" for v, r in zip(active_baseline, rand_baseline)]
    fmt_l = [f"{v}({'R' if r else 'F'})" for v, r in zip(active_local,    rand_local)]
    print(f"  BIC={bic:.2f}  pen={penalty:.1f}  fit={bic+penalty:.2f}  "
          f"{model.upper()}  "
          f"A=[{', '.join(fmt_b) if fmt_b else '-'}]  "
          f"B=[{', '.join(fmt_l) if fmt_l else '-'}]")

    return bic + penalty, std_info


def _param_labels(selected_baseline, selected_local, rand_baseline, rand_local, model):
    """Return list of string labels matching the parameter vector order."""
    labels = ['alpha0']
    for k, v in enumerate(selected_baseline):
        labels.append(f'alpha[{v}]')
        if rand_baseline[k]:
            labels.append(f'sigma_alpha[{v}]')
    labels.append('beta0')
    for k, v in enumerate(selected_local):
        labels.append(f'beta[{v}]')
        if rand_local[k]:
            labels.append(f'sigma_beta[{v}]')
    if model == 'nb':
        labels.append('log_theta')
    elif model == 'nb1':
        labels.append('log_alpha')
    return labels


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# SOLVER-BASED SEARCH (MultiStartSA)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def run_ga(data, baseline_vars, local_vars, R=200, corr_threshold=0.8,
           min_baseline=2, min_local=1,
           max_baseline=None, max_local=None):
    """Search for a two-tier CMF specification.

    Dimension bounds (the programme's constraint C3, and the hierarchical
    integrity requirement ``K_L^min >= 1``) are enforced as hard rejections:
    a candidate that violates them is never scored, so it can neither enter
    the incumbent nor be reported.

    ``min_local >= 1`` guarantees that the selected model always retains at
    least one AADT-elasticity modifier, i.e. that the site-specific elasticity
    ``eta_i = beta + sum_k gamma_k z_k`` remains context-dependent.  Without it
    the search will happily return an empty lower tier, which silently discards
    the two-tier interpretation entirely.
    """
    k_base = len(baseline_vars)
    k_loc = len(local_vars)
    D = k_base + k_loc
    offset_rf = D + 2

    if max_baseline is None:
        max_baseline = k_base
    if max_local is None:
        max_local = k_loc

    min_baseline = max(0, int(min_baseline))
    min_local = max(0, int(min_local))
    max_baseline = min(int(max_baseline), k_base)
    max_local = min(int(max_local), k_loc)
    if min_local > k_loc:
        raise ValueError(
            f"min_local={min_local} exceeds the number of lower-tier "
            f"candidates ({k_loc}); the lower tier cannot be populated."
        )
    if min_baseline > max_baseline:
        raise ValueError("min_baseline exceeds max_baseline.")

    # ── Correlation constraint (Eq. 291): |corr(Z_k, Z_k')| <= c for baseline (upper-level) pairs
    # Compute pairwise correlations among baseline candidates from data
    _baseline_corr_matrix = None
    _baseline_corr_valid = set()
    if baseline_vars:
        _avail_baseline = [v for v in baseline_vars if v in data.columns]
        if len(_avail_baseline) >= 2:
            _corr_df = data[_avail_baseline].corr()
            _baseline_corr_matrix = _corr_df.abs()
            _baseline_corr_valid = set(_avail_baseline)

    def _check_corr_constraint(baseline_vars_selected: list[str]) -> bool:
        """Check if a set of baseline variables satisfies the correlation constraint.
        Returns True if all pairwise absolute correlations <= corr_threshold.
        """
        if _baseline_corr_matrix is None or len(baseline_vars_selected) < 2:
            return True
        for i, v1 in enumerate(baseline_vars_selected):
            if v1 not in _baseline_corr_valid:
                continue
            for v2 in baseline_vars_selected[i+1:]:
                if v2 not in _baseline_corr_valid:
                    continue
                try:
                    corr_val = _baseline_corr_matrix.loc[v1, v2]
                    if np.isfinite(corr_val) and corr_val > corr_threshold:
                        return False
                except KeyError:
                    continue
        return True

    class _CMFSearchEvaluator:
        def __init__(self):
            self.vars = [*baseline_vars, *local_vars]
            self.allowed_roles = {v: [0, 1] for v in self.vars}
            self.allowed_distributions = {v: ["normal"] for v in self.vars}

        @staticmethod
        def _to_binary(x):
            return np.asarray(x, dtype=int) % 2

        def decode(self, decision):
            # Solver dimension is 2*D+1: [include(D), random(D), model_bit]
            dec = self._to_binary(decision)
            include = dec[:D]
            random_flags = dec[D:2 * D]
            model_bit = dec[2 * D]

            full = np.zeros(2 * D + 2, dtype=int)
            full[:D] = include
            full[D] = 1  # keep Halton enabled in solver path
            full[D + 1] = model_bit
            full[offset_rf:offset_rf + D] = random_flags
            return full

        def build_spec(self, decision):
            full = self.decode(decision)
            model = "poisson" if int(full[D + 1]) == 0 else "nb"

            baseline_terms = []
            local_terms = []

            for idx, var in enumerate(baseline_vars):
                if int(full[idx]) == 1:
                    role = "R" if int(full[offset_rf + idx]) == 1 else "F"
                    baseline_terms.append((var, role))

            for idx, var in enumerate(local_vars):
                full_idx = k_base + idx
                if int(full[full_idx]) == 1:
                    role = "R" if int(full[offset_rf + full_idx]) == 1 else "F"
                    local_terms.append((var, role))

            # Check correlation constraint on baseline (upper-level) terms
            selected_baseline = [var for var, _ in baseline_terms]
            if {v for v, _ in baseline_terms} & {v for v, _ in local_terms}:
                return None  # one tier per variable
            if not _check_corr_constraint(selected_baseline):
                return None  # Invalid spec - correlation constraint violated

            # Check dimension bounds (C3) and hierarchical integrity (K_L^min >= 1)
            n_base, n_loc = len(baseline_terms), len(local_terms)
            if not (min_baseline <= n_base <= max_baseline):
                return None  # Invalid spec - upper-tier size out of bounds
            if not (min_local <= n_loc <= max_local):
                return None  # Invalid spec - lower-tier size out of bounds

            return {
                "baseline_terms": tuple(sorted(baseline_terms)),
                "local_terms": tuple(sorted(local_terms)),
                "model": model,
            }

        @staticmethod
        def structural_signature(spec_dict):
            if spec_dict is None:
                return None
            return (
                spec_dict["baseline_terms"],
                spec_dict["local_terms"],
                spec_dict["model"],
            )

        def fitness(self, decision):
            full = self.decode(decision)
            model = "poisson" if int(full[D + 1]) == 0 else "nb"

            # Check correlation constraint on baseline terms before evaluating
            baseline_mask = full[:k_base].astype(bool)
            selected_baseline = [v for v, m in zip(baseline_vars, baseline_mask) if m]
            if not _check_corr_constraint(selected_baseline):
                return 1e12  # Large penalty for correlation constraint violation
            _sel_local = [v for v, m in zip(local_vars, full[k_base:k_base + k_loc]) if m]
            if set(selected_baseline) & set(_sel_local):
                return 1e12  # one tier per variable (avoids alpha_v/beta_v collinearity)

            # Hard dimension bounds (C3) and hierarchical integrity (K_L^min >= 1).
            # Enforced here, not only in build_spec, because the optimiser
            # minimises this fitness function directly: without the check it
            # would happily return an empty lower tier, which silently drops
            # the two-tier interpretation.  Rejected candidates are never
            # scored, so no elastic miss-specification can become the incumbent.
            local_mask = full[k_base:k_base + k_loc].astype(bool)
            if not (min_baseline <= len(selected_baseline) <= max_baseline):
                return 1e12  # upper-tier size out of bounds
            n_loc = int(local_mask.sum())
            if not (min_local <= n_loc <= max_local):
                return 1e12  # lower-tier size out of bounds (e.g. K_L^min = 1)

            rand_baseline_all = [bool(full[offset_rf + i]) for i in range(k_base)]
            rand_local_all = [bool(full[offset_rf + k_base + i]) for i in range(k_loc)]
            fitness_val, _ = evaluate_model(
                full,
                data,
                baseline_vars,
                local_vars,
                use_halton=True,
                model=model,
                rand_baseline_all=rand_baseline_all,
                rand_local_all=rand_local_all,
                R=R,
            )
            return fitness_val

    evaluator = _CMFSearchEvaluator()
    dim = 2 * D + 1
    solver = MultiStartSA(
        evaluator=evaluator,
        dimension=dim,
        n_starts=1,
        max_iter=600,
        mutation_rate=0.3,
        step_size=1,
        alpha=0.995,
        min_changes=1,
        max_changes=3,
    )
    solutions, scores = solver.optimize()
    if len(scores) == 0:
        raise RuntimeError("CMF solver returned no candidate solutions.")

    best_idx = int(np.argmin(scores))
    best_decision = solutions[best_idx]
    fitness = float(scores[best_idx])

    solution = evaluator.decode(best_decision)
    baseline_mask = solution[:k_base].astype(bool)
    local_mask = solution[k_base:k_base + k_loc].astype(bool)
    use_halton = True
    model = "poisson" if int(solution[k_base + k_loc + 1]) == 0 else "nb"
    rand_baseline_all = [bool(solution[offset_rf + i]) for i in range(k_base)]
    rand_local_all = [bool(solution[offset_rf + k_base + i]) for i in range(k_loc)]

    selected_baseline = [v for v, m in zip(baseline_vars, baseline_mask) if m]
    selected_local    = [v for v, m in zip(local_vars,    local_mask)    if m]
    rand_baseline     = tuple(r for r, m in zip(rand_baseline_all, baseline_mask) if m)
    rand_local        = tuple(r for r, m in zip(rand_local_all,    local_mask)    if m)

    return (selected_baseline, selected_local,
            rand_baseline, rand_local,
            use_halton, model, fitness)


# ─────────────────────────────────────────────────────────────────────────
# FINAL ESTIMATION
# ─────────────────────────────────────────────────────────────────────────

def _standardise_column(values):
    """Return (standardised_values, mean, sd, is_binary).

    Binary 0/1 columns are left untouched (mean 0, sd 1 in the return) so a
    unit change stays a one-unit change.  Continuous columns are z-scored.
    """
    vals = np.asarray(values, dtype=np.float64)
    uniq = np.unique(vals[~np.isnan(vals)])
    if len(uniq) == 2 and set(uniq).issubset({0, 1}):
        return vals, 0.0, 1.0, True
    mean = np.nanmean(vals)
    sd   = np.nanstd(vals)
    if sd > 0:
        return (vals - mean) / sd, mean, sd, False
    return vals, mean, 1.0, False


def _standardise_matrix(data, cols, rand_flags=None):
    """Build a standardised design matrix and return its column metadata.

    ``rand_flags`` (optional, same length as ``cols``) marks random-parameter
    columns.  Those are deliberately left **raw**: rescaling a random slope
    ``(alpha + sigma u) x`` by ``1/sd`` also produces a term ``-sigma u mean/sd``,
    i.e. an induced random intercept perfectly correlated with the slope.  That
    is a different model, so random covariates must not be standardised if the
    fitted specification is to remain the intended one.
    """
    if not cols:
        return (np.zeros((len(data), 0)), np.array([]), np.array([]),
                np.array([], dtype=bool))
    mats, means, stds, bins = [], [], [], []
    for k, col in enumerate(cols):
        is_rand = bool(rand_flags[k]) if rand_flags is not None else False
        if is_rand:
            vals = np.asarray(data[col], dtype=np.float64)
            uniq = np.unique(vals[~np.isnan(vals)])
            is_bin = len(uniq) == 2 and set(uniq).issubset({0, 1})
            mats.append(vals); means.append(0.0); stds.append(1.0); bins.append(is_bin)
            continue
        m, mean, sd, is_bin = _standardise_column(data[col])
        mats.append(m); means.append(mean); stds.append(sd); bins.append(is_bin)
    return (np.column_stack(mats), np.array(means), np.array(stds),
            np.array(bins, dtype=bool))


def _unstandardise_params(params, selected_baseline, selected_local,
                          rand_baseline, rand_local, model,
                          b_means, b_stds, l_means, l_stds):
    """Map a parameter vector from standardised space to original space.

    For a continuous covariate, ``alpha_std * (x - mean) / sd`` equals
    ``(alpha_std / sd) * x - alpha_std * mean / sd``, so the slope is divided
    by ``sd`` and the intercept (alpha0 or beta0) absorbs the mean term.
    Binary covariates are unaffected because their mean/sd are 0/1.
    """
    p = np.asarray(params, dtype=np.float64).copy()
    labels = _param_labels(selected_baseline, selected_local,
                           rand_baseline, rand_local, model)

    # Alpha block
    i = labels.index('alpha0') + 1
    shift = 0.0
    for k, _ in enumerate(selected_baseline):
        p[i] = p[i] / b_stds[k]
        shift += p[i] * b_means[k]
        i += 1
        if rand_baseline[k]:
            p[i] = p[i] / b_stds[k]
            i += 1
    p[labels.index('alpha0')] -= shift

    # Beta block
    i = labels.index('beta0') + 1
    shift = 0.0
    for k, _ in enumerate(selected_local):
        p[i] = p[i] / l_stds[k]
        shift += p[i] * l_means[k]
        i += 1
        if rand_local[k]:
            p[i] = p[i] / l_stds[k]
            i += 1
    p[labels.index('beta0')] -= shift

    return p


def fit_final_model(data,
                    selected_baseline, selected_local,
                    rand_baseline, rand_local,
                    model='poisson', use_halton=True, R=500,
                    integration='halton', ghq_points=7, seed=42,
                    dists=None, rho=0.0, offset_mode='log_length',
                    start_params=None, group_col=None):
    """
    Re-estimates the GA-selected model at higher R for final inference.

    integration: 'halton' (maximum simulated likelihood, default),
        'ghq' (fixed-node Gauss-Hermite) or 'aghq' (adaptive Gauss-Hermite,
        the rule used by SAS PROC NLMIXED; nodes are centred/scaled at each
        observation's conditional mode).  For quadrature the node count is
        ghq_points ** n_random.

    offset_mode: 'log_length' (default) applies the unit log(LENGTH) offset;
        'none' drops it so an ``EXPOSURE_LOG_VAR`` covariate estimates the
        exponent.  The mode is checked against the specification
        (``check_exposure_terms``), so a fit cannot count exposure twice.

    start_params: parameter vector in the original predictor space, ordered by
        ``_param_labels``, to seed the refit with instead of the informed
        start -- used to re-report a recorded fit.  The vector is polished to a
        stationary point by the usual sequence.

    group_col: the column naming the pooling group.  With it, the random
        coefficients are drawn once per group and shared within it, so their
        scale is a between-group variance; without it, draws are independent per
        row and the mixture is heterogeneity rather than partial pooling.
        Quadrature integration is unaffected: it evaluates every row against the
        same node grid, so it cannot represent a group-level draw.

    Returns (result, y_jax, AADT_jax, baseline_jax, locals_jax, draws,
             std_info, offset_jax).
    """
    y_np    = np.asarray(data["FREQ"],  dtype=np.float64)
    AADT_np = np.asarray(data["AADT"],  dtype=np.float64)
    N       = len(y_np)

    k_base = len(selected_baseline)
    k_loc  = len(selected_local)

    check_exposure_terms(selected_baseline, selected_local, offset_mode)

    # ── Stage 1: fit on the standardised design ───────────────────────────
    # The search fits in standardised space for numerical stability, so the
    # final refit starts from the same representation to reuse the good start.
    bmat_s, b_means, b_stds, b_bin = _standardise_matrix(
        data, selected_baseline, rand_baseline)
    lmat_s, l_means, l_stds, l_bin = _standardise_matrix(
        data, selected_local, rand_local)

    # Original (raw) design, used for the reported estimates and SEs
    bmat_raw = (data[selected_baseline].values.astype(np.float64)
                if k_base > 0 else np.zeros((N, 0)))
    lmat_raw = (data[selected_local].values.astype(np.float64)
                if k_loc  > 0 else np.zeros((N, 0)))

    # Exposure offset; offset_mode='none' frees the length exponent, which a
    # log-length covariate in the specification then carries.
    offset_np = exposure_offset(data, offset_mode)

    y_jax        = jnp.array(y_np)
    AADT_jax     = jnp.array(AADT_np)
    offset_jax   = jnp.array(offset_np) if offset_np is not None else None

    n_rand = sum(rand_baseline) + sum(rand_local)
    check_quadrature(integration, n_rand, dists, rho, group_col)
    if integration == 'aghq':
        draws, log_w = None, None
    elif integration == 'ghq' and n_rand > 0:
        draws, log_w = _ghq_draws(N, n_rand, ghq_points)
    else:
        # The pooling group, when the specification names one: draws are shared
        # by the rows of a group, so sigma is a between-group standard
        # deviation and the group estimates are shrunk toward the mean.
        gidx, n_groups = group_rows(data, group_col)
        # i.i.d. across groups for a pooling factor (see get_group_draws); the
        # stratified block is for per-row integration only.
        draws = (get_cached_draws(N, R, n_rand, use_halton, seed=seed)
                 if gidx is None else
                 get_group_draws(n_groups, R, n_rand, seed=seed))
        log_w = None
        # A fixed specification has nothing to draw: get_cached_draws returns
        # None, and a pooling group then has nothing to expand over its rows.
        # Guarding here is what lets a grouped, fixed-effect fit run at all.
        if draws is not None:
            draws = shape_draws(draws, dists, rho)
            if gidx is not None:
                draws = draws[:, jnp.asarray(gidx), :]

    n_params = count_params(rand_baseline, rand_local, model)
    _labels  = _param_labels(selected_baseline, selected_local,
                             rand_baseline, rand_local, model)
    p_start  = _informed_start(_labels, y_np, AADT_np, offset_np)
    _bnds = _sigma_bounds(selected_baseline, selected_local,
                          rand_baseline, rand_local, model)

    print("  Compiling JAX kernel (first call) …")
    res_std = None
    if start_params is None:
        obj_std = make_objective(y_jax, AADT_jax, jnp.array(bmat_s),
                                 jnp.array(lmat_s), rand_baseline, rand_local,
                                 draws, R, model, offset_jax, log_w,
                                 integration, ghq_points)
        res_std = run_optimizer_bounded(obj_std, p_start, _bnds,
                                        method="SLSQP", maxiter=2000)

    # ── Stage 2: refit in ORIGINAL predictor space ────────────────────────
    # Reporting and inference are on the interpretable scale (CMF per unit,
    # elasticity per original covariate).  The standardised solution is only
    # used to initialise, so the optimum is unchanged but the parameterisation
    # no longer distorts continuous-variable coefficients.
    if res_std is None:
        # A recorded fit is re-reported from where it was reported: the
        # standardised stage only initialises, so it is skipped.
        p0_orig = np.asarray(start_params, dtype=np.float64)
    else:
        p0_orig = _unstandardise_params(
            np.asarray(res_std.params), selected_baseline, selected_local,
            rand_baseline, rand_local, model, b_means, b_stds, l_means, l_stds)

    baseline_jax = jnp.array(bmat_raw)
    locals_jax   = jnp.array(lmat_raw)
    objective = make_objective(y_jax, AADT_jax, baseline_jax, locals_jax,
                               rand_baseline, rand_local, draws, R, model,
                               offset_jax, log_w, integration, ghq_points)

    # Refit from the warm start; also try a zero start and keep the better
    # optimum, since the warm start came from a slightly different
    # (reparameterised) surface and can occasionally settle in a poor basin.
    # Each start is also tried with every sigma negated: the sign of sigma is
    # not identified, and because a fixed finite draw set is not exactly
    # symmetric the stationary point an optimiser reaches depends on the sign
    # it was seeded with, so both signs are seeded and the better kept.
    _is_sigma = np.array([lbl.startswith('sigma_') for lbl in _labels])
    _starts = [p0_orig, p_start]
    if _is_sigma.any():
        _starts += [np.where(_is_sigma, -s, s) for s in _starts]
    res = None
    for _s in _starts:
        _r = run_optimizer_bounded(objective, _s, _bnds,
                                   method="SLSQP", maxiter=2000)
        if res is None or (float(objective(jnp.array(_r.params)))
                           < float(objective(jnp.array(res.params)))):
            res = _r
    res, _ = _basin_hop(objective, res, float(objective(jnp.array(res.params))),
                        _bnds, n_hops=3, step=0.3)
    _xp, _fp = _newton_polish(objective, np.asarray(res.params), _bnds)
    if _fp < float(objective(jnp.array(res.params))):
        from types import SimpleNamespace
        res = SimpleNamespace(
            params=jnp.array(_xp),
            state=SimpleNamespace(
                success=_stationary_gradient_converged(objective, _xp, _bnds)
            ),
        )

    std_info = {
        "baseline_means": b_means,

        "baseline_stds": b_stds,
        "baseline_is_binary": b_bin,
        "local_means": l_means,
        "local_stds": l_stds,
        "local_is_binary": l_bin,
        "fitted_scale": "original",
    }

    return res, y_jax, AADT_jax, baseline_jax, locals_jax, draws, std_info, offset_jax


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# SUMMARY TABLE
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_summary_table(result,
                        selected_baseline, selected_local,
                        rand_baseline, rand_local,
                        model,
                        se):
    """
    se : numpy array of standard errors (from exact Hessian or fallback).
    """
    params = np.array(result.params if hasattr(result, "params") else result.x)
    labels = _param_labels(selected_baseline, selected_local, rand_baseline, rand_local, model)

    # Display sigma parameters as absolute values (|sigma| is the identified quantity)
    display_params = params.copy()
    for i, lbl in enumerate(labels):
        if lbl.startswith('sigma_'):
            display_params[i] = abs(params[i])

    se_arr = np.asarray(se, dtype=float)
    z      = np.full(len(labels), np.nan, dtype=float)
    p      = np.full(len(labels), np.nan, dtype=float)
    for i, (lbl, est, se_i) in enumerate(zip(labels, display_params, se_arr)):
        if not (np.isfinite(se_i) and se_i > 0.0 and np.isfinite(est)):
            continue
        z[i] = float(est / se_i)
        # Random-effect SDs live on the boundary sigma >= 0: ordinary Wald
        # inference is not valid and is left unavailable rather than invented.
        if lbl.startswith('sigma_'):
            continue
        p[i] = normal_wald_pvalue(est, se_i)

    rows = list(zip(labels, display_params, se_arr, z, p))
    return pd.DataFrame(rows, columns=["Parameter", "Estimate", "Std.Err", "z-value", "p-value"])


def print_summary_table(df):
    def stars(p):
        if p < 0.01: return "***"
        if p < 0.05: return "**"
        if p < 0.10: return "*"
        return ""

    def _pval_fmt(p):
        if not np.isfinite(p): return "    n/a"
        if p < 0.001: return "  <0.001"
        return f"  {p:.4f}"

    def _fmt(v, w, sign=False):
        if not np.isfinite(v): return "n/a".rjust(w)
        fspec = f"{{:{'+' if sign else ''}{w}.4f}}" if abs(v) < 1e4 else f"{{:{'+' if sign else ''}{w}.2f}}"
        return fspec.format(v)

    W = 78
    print("\n" + "=" * W)
    print("  MODEL SUMMARY")
    print("=" * W)
    print(f"  {'Parameter':<30}  {'Estimate':>12}  {'Std.Err':>11}  {'z-value':>10}  {'p-value':>8}  Signif")
    print("  " + "-" * 29 + "  " + "-" * 12 + "  " + "-" * 11 + "  " + "-" * 10 + "  " + "-" * 8 + "  " + "-" * 6)

    for _, row in df.iterrows():
        param = str(row["Parameter"])[:30]
        est   = _fmt(row["Estimate"], 12, True)
        se    = _fmt(row["Std.Err"],   11, False)
        z     = _fmt(row["z-value"],   10, True)
        pv    = _pval_fmt(row["p-value"])
        st    = stars(row["p-value"])
        print(f"  {param:<30} {est} {se} {z} {pv}{st}")

    print("")
    print("  Signif: *** p<0.01   ** p<0.05   * p<0.10")
    print("  sigma_* rows: standard deviation of the random parameter distribution")
    print("  SE computed from exact observed information matrix (JAX Hessian + ridge)")
    print("=" * W + "\n")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CMF REPORTING  â€”  traditional road-safety format
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def print_cmf_results(result,
                      selected_baseline, selected_local,
                      rand_baseline, rand_local,
                      AADT_mean,
                      model='poisson'):
    """
    Prints CMFs in traditional road-safety format with full disclosure of
    fixed vs random status and heterogeneity ranges for random parameters.

    Component A  ->  CMF = exp(alpha_k)
      Fixed  : single multiplier applies identically at every site
      Random : CMF ~ LogNormal; 95% range = [exp(alpha +/- 1.96*sigma)]

    Component B  ->  CMF = AADT_mean ^ beta_k
      Fixed  : constant elasticity shift
      Random : elasticity varies; 95% range given
    """
    params = np.array(result.params if hasattr(result, "params") else result.x)
    idx    = 0
    W      = 72
    col_w  = 20

    print("\n" + "=" * W)
    print("   CRASH MODIFICATION FACTORS  â€”  Traditional Reporting Format")
    print("=" * W)
    print(f"   AADT reference (sample mean) : {AADT_mean:,.0f} veh/day")
    print(f"   Model                        : {model.upper()}")
    print()
    print("   [R] = RANDOM parameter  â€” effect varies by site")
    print("   [F] = FIXED  parameter  â€” effect constant across all sites")

    # â”€â”€ Component A â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    alpha0 = params[idx]; idx += 1

    print(f"\n{'=' * W}")
    print("  COMPONENT A  â€”  Site Characteristics  [CMF = exp(alpha_k)]")
    print(f"{'=' * W}")
    print(f"\n  Intercept  alpha0 = {alpha0:+.4f}  ->  exp(alpha0) = {np.exp(alpha0):.4f}")

    hdr = (f"\n  {'Variable':<{col_w}}  {'':>3}  {'alpha':>8}  "
           f"{'CMF':>8}  {'Delta Crashes':>14}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 3))

    for k, v in enumerate(selected_baseline):
        a   = params[idx]; idx += 1
        cmf = np.exp(a)
        pct = (cmf - 1) * 100
        tag = "[R]" if rand_baseline[k] else "[F]"
        print(f"  {v:<{col_w}}  {tag:>3}  {a:>+8.4f}  {cmf:>8.4f}  {pct:>+13.2f}%")
        if rand_baseline[k]:
            sig = params[idx]; idx += 1
            sig_abs = abs(sig)
            lo  = np.exp(a - 1.96 * sig_abs)
            hi  = np.exp(a + 1.96 * sig_abs)
            print(f"  {'':>{col_w}}       sigma = {sig_abs:.4f}  ->  95% CMF range: [{lo:.4f}, {hi:.4f}]")
            print(f"  {'':>{col_w}}       Mean CMF = {cmf:.4f}  "
                  f"(sites range {(lo-1)*100:+.1f}% to {(hi-1)*100:+.1f}%)")

    if any(rand_baseline):
        print()
        print("  NOTE: Mean CMF is the average effect; sigma captures site heterogeneity.")

    # â”€â”€ Component B â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    beta0 = params[idx]; idx += 1

    print(f"\n{'=' * W}")
    print("  COMPONENT B  â€”  AADT Elasticity  [CMF = AADT_mean ^ beta_k]")
    print(f"  Evaluated at mean AADT = {AADT_mean:,.0f} veh/day")
    print(f"{'=' * W}")
    print(f"\n  Base elasticity  beta0 = {beta0:+.4f}")
    print(f"  -> 1% increase in AADT changes crashes by {beta0:.4f}%  (reference site)")

    if selected_local:
        hdr2 = (f"\n  {'Variable':<{col_w}}  {'':>3}  {'beta':>8}  "
                f"{'Eff. elast.':>12}  {'CMF @ mean':>11}  {'Delta Crashes':>14}")
        print(hdr2)
        print("  " + "-" * (len(hdr2) - 3))

        for k, v in enumerate(selected_local):
            b          = params[idx]; idx += 1
            elasticity = beta0 + b
            cmf        = float(AADT_mean) ** b
            pct        = (cmf - 1) * 100
            tag        = "[R]" if rand_local[k] else "[F]"
            print(f"  {v:<{col_w}}  {tag:>3}  {b:>+8.4f}  "
                  f"{elasticity:>12.4f}  {cmf:>11.4f}  {pct:>+13.2f}%")
            if rand_local[k]:
                sig    = params[idx]; idx += 1
                sig_abs = abs(sig)
                e_lo   = elasticity - 1.96 * sig_abs
                e_hi   = elasticity + 1.96 * sig_abs
                cmf_lo = float(AADT_mean) ** (b - 1.96 * sig_abs)
                cmf_hi = float(AADT_mean) ** (b + 1.96 * sig_abs)
                print(f"  {'':>{col_w}}       sigma = {sig_abs:.4f}  ->  "
                      f"95% elast. range: [{e_lo:.4f}, {e_hi:.4f}]")
                print(f"  {'':>{col_w}}       95% CMF @ mean AADT:  [{cmf_lo:.4f}, {cmf_hi:.4f}]")

        if any(rand_local):
            print()
            print("  NOTE: 'Eff. elast.' = beta0 + beta_k (mean elasticity when variable=1).")
            print("  Sigma captures site-level variation in the AADT-crash relationship.")

    # â”€â”€ NB dispersion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if model == 'nb':
        theta = np.exp(params[idx])
        print(f"\n{'=' * W}")
        print("  NEGATIVE BINOMIAL DISPERSION")
        print(f"{'=' * W}")
        print(f"  theta = {theta:.4f}  ->  Var[Y] = mu + mu^2/theta")
        print(f"  Smaller theta = greater overdispersion.")
    elif model == 'nb1':
        alpha = np.exp(params[idx])
        print(f"\n{'=' * W}")
        print("  NEGATIVE BINOMIAL DISPERSION (linear variance)")
        print(f"{'=' * W}")
        print(f"  alpha = {alpha:.4f}  ->  Var[Y] = mu * (1 + alpha)")
        print(f"  Larger alpha = greater overdispersion.")

    # â”€â”€ Consolidated random-parameter summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    any_random = any(rand_baseline) or any(rand_local)
    if any_random:
        print(f"\n{'=' * W}")
        print("  RANDOM PARAMETER SUMMARY  (all heterogeneous variables)")
        print(f"{'=' * W}")
        print(f"\n  {'Variable':<{col_w}}  {'Comp':>5}  {'Mean coef':>10}  "
              f"{'sigma':>8}  {'95% range'}")
        print("  " + "-" * 60)

        p2 = 0; p2 += 1  # skip alpha0
        for k, v in enumerate(selected_baseline):
            a = params[p2]; p2 += 1
            if rand_baseline[k]:
                sig = params[p2]; p2 += 1
                sig_abs = abs(sig)
                lo, hi = np.exp(a - 1.96*sig_abs), np.exp(a + 1.96*sig_abs)
                print(f"  {v:<{col_w}}  {'A':>5}  {a:>+10.4f}  {sig_abs:>8.4f}  "
                      f"CMF in [{lo:.4f}, {hi:.4f}]")

        p2 += 1  # skip beta0
        for k, v in enumerate(selected_local):
            b = params[p2]; p2 += 1
            if rand_local[k]:
                sig  = params[p2]; p2 += 1
                sig_abs = abs(sig)
                eff  = beta0 + b
                e_lo = eff - 1.96*sig_abs
                e_hi = eff + 1.96*sig_abs
                print(f"  {v:<{col_w}}  {'B':>5}  {b:>+10.4f}  {sig_abs:>8.4f}  "
                      f"elast. in [{e_lo:.4f}, {e_hi:.4f}]")

    print("\n" + "=" * W + "\n")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# MAIN
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

if __name__ == "__main__":

    data = pd.read_csv('Ex-16-3.csv')

    baseline_vars = ["URB", "HISNOW", "SLOPE"]
    local_vars    = ["GBRPM", "EXPOSE", "INTPM", "SPEED", "INCLANES"]

    print("=" * 72)
    print("  GA: joint variable + model + random-parameter selection  (JAX backend)")
    print("  Each variable independently: excluded / fixed / random")
    print("=" * 72)

    (selected_baseline, selected_local,
     rand_baseline, rand_local,
     use_halton, model, fitness) = run_ga(data, baseline_vars, local_vars, R=200)

    print("\n" + "-" * 72)
    print("  GA BEST SOLUTION")
    print("-" * 72)
    print(f"  {'Variable':<14}  {'Component':>10}  {'Status':>8}")
    print("  " + "-" * 38)
    for v, r in zip(selected_baseline, rand_baseline):
        print(f"  {v:<14}  {'A':>10}  {'RANDOM' if r else 'fixed':>8}")
    for v, r in zip(selected_local, rand_local):
        print(f"  {v:<14}  {'B':>10}  {'RANDOM' if r else 'fixed':>8}")
    n_rnd = sum(rand_baseline) + sum(rand_local)
    print(f"\n  Model         : {model.upper()}")
    print(f"  Halton draws  : {use_halton}")
    print(f"  Random params : {n_rnd}  "
          f"({sum(rand_baseline)} in A,  {sum(rand_local)} in B)")
    print("-" * 72)

    # â”€â”€ Final estimation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("\nFitting final model (R=500, JAX) â€¦")
    (result,
     y_jax, AADT_jax, baseline_jax, locals_jax,
     draws) = fit_final_model(
        data, selected_baseline, selected_local,
        rand_baseline, rand_local,
        model=model, use_halton=use_halton, R=500
    )

    # â”€â”€ Exact standard errors from JAX Hessian â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("\nComputing exact standard errors (JAX Hessian) â€¦")
    se, cov = compute_se(
        result, y_jax, AADT_jax, baseline_jax, locals_jax,
        rand_baseline, rand_local, draws, R=500, model=model
    )

    # â”€â”€ Coefficient table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    df = build_summary_table(result, selected_baseline, selected_local,
                             rand_baseline, rand_local, model, se)
    print_summary_table(df)

    # â”€â”€ CMF table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    AADT_mean = data["AADT"].mean()
    print_cmf_results(result, selected_baseline, selected_local,
                      rand_baseline, rand_local,
                      AADT_mean, model=model)


def refine_specification(data, selected_baseline, selected_local,
                         rand_baseline, rand_local, model='poisson',
                         integration='aghq', ghq_points=7, R=500, seed=42,
                         min_upper=1, min_lower=1, sigma_tol=0.0,
                         alpha=0.05, max_iter=20, verbose=True):
    """Post-search refinement of a selected structure.

    1. Prunes random parameters that are not identified: |sigma| below
       ``sigma_tol`` or a sigma p-value above ``alpha``.
    2. Guarded backward elimination: removes terms whose p-value exceeds
       ``alpha``, never dropping below the tier floors (so the lower tier
       never empties).

    Significance is judged with the exact observed-information Hessian -- the
    same standard errors that are reported -- which is *not* what the search's
    own fitness used (it used a diagonal approximation).
    """
    sel_b = list(selected_baseline)
    sel_l = list(selected_local)
    rand_b = list(rand_baseline)
    rand_l = list(rand_local)

    def _fit():
        res, y, a, b, l, draws, std_info, off = fit_final_model(
            data, sel_b, sel_l, rand_b, rand_l, model=model, use_halton=True,
            R=R, integration=integration, ghq_points=ghq_points, seed=seed)
        se, _ = compute_se(res, y, a, b, l, rand_b, rand_l, draws, R, model,
                           off, integration=integration, ghq_points=ghq_points)
        tab = build_summary_table(res, sel_b, sel_l, rand_b, rand_l, model, se)
        return res, y, a, b, l, off, se, tab

    def _nll(res, y, a, b, l, off):
        n_rand = sum(rand_b) + sum(rand_l)
        if integration == 'aghq':
            return float(_aghq_loglik(jnp.array(res.params), y, a, b, l,
                                      rand_b, rand_l, model, off, ghq_points))
        if integration == 'ghq':
            d, lw = _ghq_draws(len(y), n_rand, ghq_points)
        else:
            d, lw = generate_draws(len(y), R, n_rand, True, seed=seed), None
        obj = make_objective(y, a, b, l, rand_b, rand_l, d, R, model, off, lw,
                             integration, ghq_points)
        return float(obj(jnp.array(res.params)))

    res, y, a, b, l, off, se, tab = _fit()

    # 1. prune unidentifiable random parameters
    #    Variance components are bounded, so a Wald p-value is unreliable;
    #    use a likelihood-ratio test against the fixed-effect version instead.
    #    lr_crit = 2.71 is the 5% point of chi-square(1), conservative for the
    #    50:50 mixture that applies to a variance component.
    lr_crit = 2.71
    for _ in range(max_iter):
        est = dict(zip(tab["Parameter"], tab["Estimate"]))
        ll_rand = -_nll(res, y, a, b, l, off)
        changed = False

        def _try_drop(tier, k):
            """Drop random flag (tier, k); keep it only if LR test says so."""
            flags = rand_b if tier == 'b' else rand_l
            flags[k] = False
            r2, y2, a2, b2, l2, off2, se2, tab2 = _fit()
            lr = 2.0 * (ll_rand - (-_nll(r2, y2, a2, b2, l2, off2)))
            if lr < lr_crit:
                return (r2, y2, a2, b2, l2, off2, se2, tab2)
            flags[k] = True
            return None

        for k, v in enumerate(sel_b):
            if not rand_b[k]:
                continue
            if sigma_tol > 0 and abs(est.get(f"sigma_alpha[{v}]", 0.0)) < sigma_tol:
                rand_b[k] = False
                res, y, a, b, l, off, se, tab = _fit()
                changed = True
                break
            got = _try_drop('b', k)
            if got is not None:
                res, y, a, b, l, off, se, tab = got
                changed = True
                break
        if changed:
            continue

        for k, v in enumerate(sel_l):
            if not rand_l[k]:
                continue
            if sigma_tol > 0 and abs(est.get(f"sigma_beta[{v}]", 0.0)) < sigma_tol:
                rand_l[k] = False
                res, y, a, b, l, off, se, tab = _fit()
                changed = True
                break
            got = _try_drop('l', k)
            if got is not None:
                res, y, a, b, l, off, se, tab = got
                changed = True
                break
        if not changed:
            break

    # 2. guarded backward elimination
    for _ in range(max_iter):
        pv = dict(zip(tab["Parameter"], tab["p-value"]))
        # Terms carrying an identified random effect are protected: their mean
        # coefficient can be insignificant while their variance is strongly
        # significant, so a Wald test on the mean must not delete the term.
        cands = [(pv.get(f"alpha[{v}]", 1.0), 'b', k)
                 for k, v in enumerate(sel_b) if not rand_b[k]]
        cands += [(pv.get(f"beta[{v}]", 1.0), 'l', k)
                  for k, v in enumerate(sel_l) if not rand_l[k]]
        cands = [c for c in cands if c[0] > alpha]
        if not cands:
            break
        cands.sort(key=lambda t: -t[0])
        dropped = False
        for _, tier, k in cands:
            if tier == 'b' and len(sel_b) - 1 < min_upper:
                continue
            if tier == 'l' and len(sel_l) - 1 < min_lower:
                continue
            if tier == 'b':
                sel_b.pop(k); rand_b.pop(k)
            else:
                sel_l.pop(k); rand_l.pop(k)
            res, y, a, b, l, off, se, tab = _fit()
            dropped = True
            break
        if not dropped:
            break

    ll = -_nll(res, y, a, b, l, off)
    n_par = len(np.asarray(res.params))
    bic = -2.0 * ll + n_par * np.log(len(y))

    if verbose:
        rnd = [v for v, r in zip(sel_b + sel_l, rand_b + rand_l) if r]
        print(f"    refined -> upper={sel_b} lower={sel_l} random={rnd} "
              f"BIC={bic:.2f}")

    return {
        "baseline": sel_b, "local": sel_l,
        "rand_baseline": rand_b, "rand_local": rand_l,
        "model": model, "result": res, "se": se, "table": tab,
        "ll": ll, "bic": bic, "n_params": n_par,
    }
