"""Expected crashes and CMFs of a fitted two-tier model on any data frame.

``refit_and_report`` returns coefficients.  This module turns them into the
quantities a CMF statement is about: the expected crash frequency of a site as
described by a row of data, and the ratio of two such frequencies.  The model is
the one the search fits,

    log mu_i = alpha0 + sum_k (alpha_k + sigma_k u_ik) x_ik
               + (beta0 + sum_k (beta_k + tau_k v_ik) z_ik) log(AADT_i)
               + offset_i,

with the reference AADT equal to 1 (``log(AADT)`` is not centred).

With random coefficients, "the CMF" has three readings that differ, and
:func:`counterfactual_cmf` returns all of them:

``cmf_typical``
    The CMF at the mean coefficient (every ``u`` and ``v`` at zero).
``cmf_mean``
    The average over sites of each site's own CMF, ``E[mu1 / mu0]``.
``cmf_marginal``
    The ratio of expected crashes, ``E[mu1] / E[mu0]``.  This is the one an
    aggregate before/after comparison estimates.  It depends on the starting
    value of a covariate with a random coefficient, not only on the change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .GA_CMF_AADT_JAX import (
    _param_labels, check_correlation, check_exposure_terms, exposure_offset,
    shape_draws)

__all__ = ["predict_cmf_mean", "counterfactual_cmf"]


def _params(fit):
    values = getattr(getattr(fit, "result", fit), "params", fit)
    return np.asarray(values, dtype=float)


def _column(data, name):
    if name not in data.columns:
        raise ValueError(f"column {name!r} is not in the dataframe")
    values = pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"column {name!r} has missing or non-finite values")
    return values


def _predictor(fit, spec, data, offset_mode):
    """Log mean at the mean coefficients, and the loading of each random term."""
    from .cmf_agds_search import offset_mode_for

    upper, lower = list(spec["upper"]), list(spec["lower"])
    rand_upper = [bool(r) for r in spec["rand_upper"]]
    rand_lower = [bool(r) for r in spec["rand_lower"]]
    labels = _param_labels(upper, lower, rand_upper, rand_lower, spec["model"])
    params = _params(fit)
    if params.shape != (len(labels),):
        raise ValueError(
            f"the specification has {len(labels)} parameters but the fit has "
            f"{params.size}")
    p = dict(zip(labels, params))
    mode = offset_mode_for(spec) if offset_mode is None else offset_mode
    check_exposure_terms(upper, lower, mode)

    aadt = _column(data, "AADT")
    if (aadt <= 0).any():
        raise ValueError("AADT must be positive")
    log_aadt = np.log(aadt)
    log_mu = p["alpha0"] + p["beta0"] * log_aadt
    loadings, dists = [], []
    for tier, key, names, rand in (("upper", "alpha", upper, rand_upper),
                                   ("lower", "beta", lower, rand_lower)):
        for name, is_random, dist in zip(names, rand, spec[f"dist_{tier}"]):
            x = _column(data, name)
            if tier == "lower":
                x = x * log_aadt
            log_mu = log_mu + p[f"{key}[{name}]"] * x
            if is_random:
                loadings.append(p[f"sigma_{key}[{name}]"] * x)
                dists.append(dist or "normal")
    if mode == "log_length":
        if "LENGTH" not in data.columns:
            raise ValueError(
                "LENGTH is needed for the exposure offset; pass "
                "offset_mode='point' if the model was fitted without a length")
        if (_column(data, "LENGTH") <= 0).any():
            raise ValueError("LENGTH must be positive")
        log_mu = log_mu + exposure_offset(data, mode, require_length=True)
    loadings = (np.column_stack(loadings) if loadings
                else np.zeros((len(data), 0)))
    return log_mu, loadings, dists


def _correlated_log_mgf(loadings, dists, rho, points=48):
    """log E[exp(sum_k s_k U_k)] for equicorrelated, non-normal ``U``.

    Equicorrelated normals share one factor, z_k = a_k F + sqrt(1 - |rho|) e_k,
    so given F the terms are independent and two nested one-dimensional
    Gauss-Hermite rules are enough for any number of terms.  A negative common
    correlation has this form only for a pair (opposite signs of ``a``).
    """
    q = loadings.shape[1]
    signs = np.ones(q)
    if rho < 0:
        if q > 2:
            raise NotImplementedError(
                "expected crashes with a negative correlation between more "
                "than two non-normal random coefficients are not implemented")
        signs[1] = -1.0
    nodes, weights = np.polynomial.hermite.hermgauss(points)
    nodes = np.sqrt(2.0) * nodes
    log_weights = np.log(weights) - 0.5 * np.log(np.pi)
    total = np.full(loadings.shape[0], -np.inf)
    for factor, log_weight in zip(nodes, log_weights):
        given = np.full(loadings.shape[0], log_weight)
        for k, dist in enumerate(dists):
            z = (signs[k] * np.sqrt(abs(rho)) * factor
                 + np.sqrt(1.0 - abs(rho)) * nodes)
            u = np.asarray(shape_draws(z[:, None], [dist]))[:, 0]
            given += logsumexp(np.outer(loadings[:, k], u) + log_weights, axis=1)
        total = np.logaddexp(total, given)
    return total


def _log_mgf(loadings, dists, rho):
    """log E[exp(sum_k s_k U_k)] for the mixing distributions of the search."""
    loadings = np.asarray(loadings, dtype=float)
    if loadings.shape[1] == 0:
        return np.zeros(loadings.shape[0])
    if "lognormal" in dists:
        raise ValueError(
            "a lognormal random coefficient has no finite expected crash "
            "frequency; use predict_cmf_mean(..., level='typical')")
    if rho and loadings.shape[1] > 1:
        check_correlation(rho, loadings.shape[1])
        if set(dists) != {"normal"}:
            return _correlated_log_mgf(loadings, dists, rho)
        total = loadings.sum(axis=1)
        return 0.5 * ((1.0 - rho) * (loadings ** 2).sum(axis=1)
                      + rho * total ** 2)
    out = np.zeros(loadings.shape[0])
    for s, dist in zip(np.abs(loadings.T), dists):
        if dist == "normal":
            out += 0.5 * s ** 2
            continue
        if dist not in ("uniform", "triangular"):
            raise ValueError(f"Unknown distribution '{dist}'")
        # Uniform on +/-sqrt(3): sinh(a)/a.  Triangular on +/-sqrt(6): the
        # convolution of two uniforms, (sinh(b)/b)^2 with b = a/2.
        a = np.sqrt(3.0) * s if dist == "uniform" else np.sqrt(6.0) * s / 2.0
        small = a < 1e-4
        safe = np.where(small, 1.0, a)
        log_ratio = np.where(
            small, a ** 2 / 6.0,
            safe + np.log1p(-np.exp(-2.0 * safe)) - np.log(2.0 * safe))
        out += log_ratio if dist == "uniform" else 2.0 * log_ratio
    return out


def predict_cmf_mean(fit, spec, data, *, level="population", offset_mode=None):
    """Expected crash frequency of each row of ``data``.

    ``fit`` is a ``refit_and_report`` report (or its parameter vector, on the
    original covariate scale) and ``spec`` the specification it was given.
    ``level="population"`` integrates over the random coefficients, in closed
    form except for correlated non-normal ones, which use quadrature;
    ``level="typical"`` sets them to their means.  The two agree when nothing
    is random.  Columns made by a transform must be built with
    ``fit_forms(...).transform``, so that they keep the training constants.
    """
    if level not in ("population", "typical"):
        raise ValueError("level must be 'population' or 'typical'")
    log_mu, loadings, dists = _predictor(fit, spec, data, offset_mode)
    if level == "population":
        log_mu = log_mu + _log_mgf(loadings, dists, spec.get("rho") or 0.0)
    return np.exp(log_mu)


def counterfactual_cmf(fit, spec, before, after, *, offset_mode=None):
    """CMF of moving each row from ``before`` to ``after``, in physical units.

    The frames describe the same sites in the same order.  Any columns may
    change, including AADT and several covariates at once.  Returns one row per
    site with the expected crashes under each scenario and the three CMFs
    described in the module docstring; ``attrs["network_cmf"]`` is the ratio of
    total expected crashes.
    """
    if not before.index.equals(after.index):
        raise ValueError("before and after must describe the same rows")
    rho = spec.get("rho") or 0.0
    log0, load0, dists = _predictor(fit, spec, before, offset_mode)
    log1, load1, _ = _predictor(fit, spec, after, offset_mode)
    mgf0, mgf1 = _log_mgf(load0, dists, rho), _log_mgf(load1, dists, rho)
    mean0, mean1 = np.exp(log0 + mgf0), np.exp(log1 + mgf1)
    out = pd.DataFrame({
        "crashes_before": mean0,
        "crashes_after": mean1,
        "cmf_typical": np.exp(log1 - log0),
        "cmf_mean": np.exp(log1 - log0 + _log_mgf(load1 - load0, dists, rho)),
        "cmf_marginal": np.exp(log1 - log0 + mgf1 - mgf0),
    }, index=before.index)
    out.attrs["network_cmf"] = float(mean1.sum() / mean0.sum())
    return out
