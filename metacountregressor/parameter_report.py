"""Names, natural-scale values and covariances of the fitted parameters.

The optimiser works on an unconstrained vector: random-parameter SDs and the
dispersion are logged, and the predictors may be standardised.  Everything the
package reports goes through :func:`natural_parameters`, one differentiable map
from that vector to the reported one, so estimates and standard errors
(``J V J'``) always describe the same quantity.  Putting the reported values
into the model with raw predictors gives back the fitted likelihood.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOG_SCALE_DISTS = {"lognormal", "neglognormal"}
SOFTPLUS_SIGMA_MODELS = {"lognormal", "gaussian", "tobit"}
SIGMA_MODELS = SOFTPLUS_SIGMA_MODELS | {"weibull", "loglogistic", "weibull_ph"}

WALD = "wald"
BOUNDARY = "boundary"
NOT_IDENTIFIED = "not identified"


def _names(spec, attribute):
    return list(getattr(spec, attribute, ()) or ())


def parameter_names(spec) -> list[str]:
    """Names in the order of the parameter vector (``build_base_index``).

    Heterogeneity blocks are stored one helper at a time, across all random
    coefficients, because the likelihood reshapes them to (helpers, coefs).
    """
    cor, ind = _names(spec, "random_cor_names"), _names(spec, "random_ind_names")
    grouped, helpers = _names(spec, "grouped_names"), _names(spec, "hetro_names")
    names = _names(spec, "fixed_names")
    names += [f"zi({n})" for n in _names(spec, "zi_names")]
    names += [f"cor_mean({n})" for n in cor]
    names += [f"chol({cor[i]},{cor[j]})"
              for i in range(len(cor)) for j in range(i + 1)]
    names += [f"mean({n})" for n in ind] + [f"sd({n})" for n in ind]
    names += [f"group_mean({n})" for n in grouped]
    names += [f"group_sd({n})" for n in grouped]
    names += [f"hetro({r}|{z})" for z in helpers for r in cor + ind]
    names += [f"hetro_var({r}|{w})"
              for w in _names(spec, "hetro_var_names") for r in cor + ind]
    names += [f"hetro_group({r}|{z})" for z in helpers for r in grouped]
    if getattr(spec, "Kgse", 0) > 0:
        names += [f"gse({r})" for r in cor + ind]
    model = getattr(spec, "model", None)
    if model in {"nb", "nb1"}:
        names.append("dispersion")
    elif model in SIGMA_MODELS:
        names.append("sigma")
    return names


def is_boundary(name: str) -> bool:
    """True for scales, whose zero is on the edge of the parameter space."""
    name = str(name)
    if name.startswith("chol(") and name.endswith(")"):
        row, _, column = name[5:-1].partition(",")
        return row.strip() == column.strip()
    return (name.startswith(("sd(", "group_sd(", "site_sd(", "SD("))
            or name in {"dispersion", "sigma"})


def _cholesky(packed, k):
    import jax.numpy as jnp

    rows, cols = np.tril_indices(k)
    return jnp.zeros((k, k)).at[rows, cols].set(packed)


def natural_parameters(theta, spec, index, scaler=None):
    """Reported values of ``theta``: positive scales, raw predictor units.

    ``scaler`` maps a column to the (mean, sd) used to standardise it.  A
    helper ``(z - m) / s`` also moves the mean, or the SD, of the coefficient
    it acts on, so those are re-expressed at ``z = 0`` in raw units.
    """
    import jax
    import jax.numpy as jnp

    try:
        from .main_hpc import _positive_scale
        from .nb_parameterization import nb2_dispersion
    except ImportError:
        from main_hpc import _positive_scale
        from nb_parameterization import nb2_dispersion

    theta = jnp.asarray(theta, dtype=float)
    scaler = scaler or {}
    out = theta

    def location(names):
        pairs = [scaler.get(n, (0.0, 1.0)) for n in names]
        return (jnp.array([p[0] for p in pairs], dtype=float),
                jnp.array([p[1] for p in pairs], dtype=float))

    def block(key):
        return theta[index[key][0]:index[key][1]]

    def put(key, values):
        nonlocal out
        out = out.at[index[key][0]:index[key][1]].set(jnp.ravel(values))

    fixed = _names(spec, "fixed_names")
    if fixed:
        m, s = location(fixed)
        slopes = block("fixed") / s
        if "__INTERCEPT__" in fixed:
            slopes = slopes.at[fixed.index("__INTERCEPT__")].add(
                -jnp.sum(slopes * m))
        put("fixed", slopes)
    if "zi_beta" in index:
        put("zi_beta", block("zi_beta") / location(_names(spec, "zi_names"))[1])

    cor, ind = _names(spec, "random_cor_names"), _names(spec, "random_ind_names")
    grouped = _names(spec, "grouped_names")

    def on_log_scale(attribute, names):
        dists = _names(spec, attribute) or ["normal"] * len(names)
        return np.array([d in LOG_SCALE_DISTS for d in dists], dtype=bool)

    def convert(names, logs, mean, gamma, omega, loading):
        """(means, log-scale shift, unit) of coefficients, with their helpers."""
        s = location(names)[1]
        unit = jnp.where(logs, 1.0, s)
        shift = jnp.zeros(len(names))
        log_scale = jnp.zeros(len(names))
        new_gamma = new_omega = new_loading = None
        if gamma is not None:
            mz, sz = location(_names(spec, "hetro_names"))
            slope = gamma / sz[:, None]
            shift, new_gamma = shift - mz @ slope, slope / unit
        if omega is not None:
            mw, sw = location(_names(spec, "hetro_var_names"))
            new_omega = omega / sw[:, None]
            log_scale = -mw @ new_omega
        if loading is not None:
            columns = _names(spec, "gse_names")
            mg, sg = location(columns or [None] * len(names))
            slope = loading / sg
            shift, new_loading = shift - mg * slope, slope / unit
        new_mean = jnp.where(logs, mean + shift - jnp.log(s), (mean + shift) / s)
        return new_mean, jnp.exp(log_scale) / unit, new_gamma, new_omega, new_loading

    k = len(cor) + len(ind)
    if k:
        mean = jnp.concatenate([block("cor_mean") if cor else jnp.zeros(0),
                                block("ind_mean") if ind else jnp.zeros(0)])
        logs = np.concatenate([on_log_scale("random_cor_dists", cor),
                               on_log_scale("random_ind_dists", ind)])
        gamma = block("hetro").reshape(-1, k) if "hetro" in index else None
        omega = block("hetro_var").reshape(-1, k) if "hetro_var" in index else None
        loading = block("gse_gamma") if "gse_gamma" in index else None
        mean, factor, gamma, omega, loading = convert(
            cor + ind, logs, mean, gamma, omega, loading)
        if cor:
            put("cor_mean", mean[:len(cor)])
            lower = _cholesky(block("chol"), len(cor))
            diagonal = jnp.diag_indices(len(cor))
            lower = lower.at[diagonal].set(_positive_scale(lower[diagonal]))
            put("chol", (lower * factor[:len(cor), None])[
                np.tril_indices(len(cor))])
        if ind:
            put("ind_mean", mean[len(cor):])
            put("ind_sd", _positive_scale(block("ind_sd")) * factor[len(cor):])
        for key, values in (("hetro", gamma), ("hetro_var", omega),
                            ("gse_gamma", loading)):
            if values is not None:
                put(key, values)
    if grouped:
        gamma = (block("hetro_group").reshape(-1, len(grouped))
                 if "hetro_group" in index else None)
        mean, factor, gamma, _, _ = convert(
            grouped, on_log_scale("grouped_dists", grouped),
            block("group_mean"), gamma, None, None)
        put("group_mean", mean)
        put("group_sd", _positive_scale(block("group_sd")) * factor)
        if gamma is not None:
            put("hetro_group", gamma)

    if "dispersion" in index:
        out = out.at[index["dispersion"]].set(
            nb2_dispersion(theta[index["dispersion"]]))
    if "sigma" in index and spec.model in SOFTPLUS_SIGMA_MODELS:
        out = out.at[index["sigma"]].set(jax.nn.softplus(theta[index["sigma"]]))
    return out


def _helper_averages(data, spec):
    """Average helper and GSE values, on the scale the model was fitted on."""
    def average(key, width):
        values = data.get(key) if width else None
        if values is None or np.size(values) == 0:
            return np.zeros(width)
        values = np.asarray(values, dtype=float)
        return values.reshape(-1, values.shape[-1]).mean(axis=0)

    return (average("Xh", getattr(spec, "Kh", 0)),
            average("Xh_var", getattr(spec, "Kv", 0)),
            average("G", getattr(spec, "Kgse", 0)))


def random_effect_quantities(theta, spec, index, scaler=None, averages=None):
    """Mean, SD and correlation of the random coefficients themselves.

    Evaluated at average helper values and in raw units.  For a bounded
    distribution the fitted scale is a half-width, and for a lognormal one it
    is the SD of the log, so neither is the SD of the coefficient.
    Correlations are those of the underlying normal draws.
    """
    import jax.numpy as jnp

    theta = jnp.asarray(theta, dtype=float)
    zbar, wbar, gbar = averages or (None, None, None)
    # Moving theta to the average helper values and dropping the helpers'
    # locations leaves only the predictor units to convert.
    cor, ind = _names(spec, "random_cor_names"), _names(spec, "random_ind_names")
    grouped = _names(spec, "grouped_names")
    k = len(cor) + len(ind)
    own = set(cor + ind + grouped)
    units = {n: (0.0, v[1]) for n, v in (scaler or {}).items() if n in own}
    natural = natural_parameters(theta, spec, index, units)

    def block(key):
        return natural[index[key][0]:index[key][1]]

    def shift(key, averages_, width):
        if key not in index or averages_ is None:
            return jnp.zeros(width)
        return jnp.asarray(averages_) @ theta[
            index[key][0]:index[key][1]].reshape(-1, width)

    def moments(names, dists, location, scale, mean_shift, log_shift):
        s = jnp.array([units.get(n, (0.0, 1.0))[1] for n in names], dtype=float)
        logs = np.array([d in LOG_SCALE_DISTS for d in dists], dtype=bool)
        location = location + mean_shift / jnp.where(logs, 1.0, s)
        scale = scale * jnp.exp(log_shift)
        divisor = np.array([{"triangular": np.sqrt(6.0),
                             "uniform": np.sqrt(3.0)}.get(d, 1.0) for d in dists])
        sign = np.array([-1.0 if d == "neglognormal" else 1.0 for d in dists])
        safe = jnp.where(logs, scale, 1.0)
        log_mean = jnp.exp(jnp.where(logs, location, 0.0) + 0.5 * safe ** 2)
        mean = jnp.where(logs, sign * log_mean, location)
        sd = jnp.where(logs, log_mean * jnp.sqrt(jnp.expm1(safe ** 2)),
                       scale / divisor)
        return mean, sd

    names, kinds, values = [], [], []
    if k:
        dists = ((_names(spec, "random_cor_dists") or ["normal"] * len(cor))
                 + (_names(spec, "random_ind_dists") or ["normal"] * len(ind)))
        location, scale = [], []
        lower = None
        if cor:
            lower = _cholesky(block("chol"), len(cor))
            location.append(block("cor_mean"))
            scale.append(jnp.sqrt(jnp.sum(lower ** 2, axis=1)))
        if ind:
            location.append(block("ind_mean"))
            scale.append(block("ind_sd"))
        mean_shift = shift("hetro", zbar, k)
        if "gse_gamma" in index and gbar is not None:
            mean_shift = mean_shift + jnp.asarray(gbar) * theta[
                index["gse_gamma"][0]:index["gse_gamma"][1]]
        mean, sd = moments(cor + ind, dists, jnp.concatenate(location),
                           jnp.concatenate(scale), mean_shift,
                           shift("hetro_var", wbar, k))
        names += [f"E({n})" for n in cor + ind] + [f"SD({n})" for n in cor + ind]
        kinds += dists + dists
        values += [mean, sd]
        if len(cor) > 1:
            covariance = lower @ lower.T
            root = jnp.sqrt(jnp.diag(covariance))
            rows, cols = np.tril_indices(len(cor), -1)
            names += [f"Corr({cor[i]},{cor[j]})" for i, j in zip(rows, cols)]
            kinds += [""] * len(rows)
            values.append((covariance / jnp.outer(root, root))[rows, cols])
    if grouped:
        dists = _names(spec, "grouped_dists") or ["normal"] * len(grouped)
        mean, sd = moments(grouped, dists, block("group_mean"), block("group_sd"),
                           shift("hetro_group", zbar, len(grouped)),
                           jnp.zeros(len(grouped)))
        names += [f"E({n}) by group" for n in grouped]
        names += [f"SD({n}) by group" for n in grouped]
        kinds += dists + dists
        values += [mean, sd]
    return names, kinds, (jnp.concatenate(values) if values else jnp.zeros(0))


def delta_method(function, theta, covariance, unreliable=None):
    """``(value, J V J')``; NaN where a parameter without a valid SE enters."""
    import jax
    import jax.numpy as jnp

    theta = jnp.asarray(theta, dtype=float)
    value = np.asarray(function(theta), dtype=float)
    if value.size == 0:
        return value, np.zeros((0, 0))
    jacobian = np.asarray(jax.jacobian(function)(theta), dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    bad = ~np.isfinite(np.diag(covariance))
    if unreliable is not None:
        bad |= np.asarray(unreliable, dtype=bool)
    clean = np.where(bad[:, None] | bad[None, :], 0.0, covariance)
    out = jacobian @ clean @ jacobian.T
    affected = (np.abs(jacobian[:, bad]) > 1e-12).any(axis=1)
    out[affected, :] = np.nan
    out[:, affected] = np.nan
    return value, out


def inference(names, estimates, covariance):
    """``(se, z, p, status)``; no Wald test for a scale or without an SE."""
    from scipy.stats import norm

    estimates = np.asarray(estimates, dtype=float)
    variance = np.diag(covariance) if np.size(covariance) else np.zeros(0)
    se = np.sqrt(np.where(variance > 0, variance, np.nan))
    boundary = np.array([is_boundary(n) for n in names], dtype=bool)
    identified = np.isfinite(se) & (se > 1e-15)
    wald = identified & ~boundary
    z = np.full(len(estimates), np.nan)
    z[wald] = estimates[wald] / se[wald]
    status = [NOT_IDENTIFIED if not ok else BOUNDARY if edge else WALD
              for ok, edge in zip(identified, boundary)]
    return se, z, 2.0 * norm.sf(np.abs(z)), status


def zero_inflation_constant(theta, covariance, spec, index, scaler=None,
                            unreliable=None):
    """``(value, se)`` of the constant implied by centred zero predictors.

    The zero equation has no constant of its own, so standardising its
    predictors leaves one behind in raw units.  ``None`` if there is none.
    """
    import jax.numpy as jnp

    columns = _names(spec, "zi_names")
    if "zi_beta" not in index or not any(c in (scaler or {}) for c in columns):
        return None
    ratio = jnp.array([m / s for m, s in (
        scaler.get(c, (0.0, 1.0)) for c in columns)])
    start, stop = index["zi_beta"]
    value, cov = delta_method(lambda t: -(t[start:stop] @ ratio)[None],
                              theta, covariance, unreliable)
    return float(value[0]), float(np.sqrt(cov[0, 0]))


def random_effects_table(theta, covariance, data, spec, index, scaler=None,
                         unreliable=None) -> pd.DataFrame:
    """Means, SDs and correlations of the random coefficients, with SEs."""
    averages = _helper_averages(data, spec)
    names, kinds, _ = random_effect_quantities(theta, spec, index, scaler, averages)
    values, cov = delta_method(
        lambda t: random_effect_quantities(t, spec, index, scaler, averages)[2],
        theta, covariance, unreliable)
    se, z, p, status = inference(names, values, cov)
    return pd.DataFrame({"Parameter": names, "Distribution": kinds,
                         "Estimate": values, "Std.Err": se, "z-value": z,
                         "p-value": p, "Inference": status})


class ReportDetails:
    """What the printed table leaves out, kept on ``table.attrs['report']``."""

    def __init__(self, **values):
        self.__dict__.update(values)


def align_gse_scores(gse_scores, random_names, site_ids, declared=None,
                     input_order=None):
    """Return GSE scores as (sites, coefficients) in the engine's order.

    A DataFrame indexed by site id, with one column per random coefficient, is
    matched by label.  An array has no labels, so its rows must follow the
    sorted site ids and its columns the random coefficients (correlated terms
    first).  Anything that cannot be matched raises ``ValueError``.
    """
    import warnings

    random_names = [str(n) for n in random_names]
    if not random_names:
        raise ValueError("gse_scores were given but the model has no random "
                         "coefficients for them to act on.")
    site_ids = list(site_ids)
    if isinstance(gse_scores, pd.DataFrame):
        missing = [n for n in random_names if n not in gse_scores.columns]
        extra = [str(c) for c in gse_scores.columns if c not in random_names]
        if missing or extra:
            raise ValueError(f"gse_scores columns do not match the random "
                             f"coefficients {random_names}: missing {missing}, "
                             f"unexpected {extra}.")
        if not gse_scores.index.is_unique:
            raise ValueError("gse_scores has more than one row for a site id.")
        absent = [i for i in site_ids if i not in gse_scores.index]
        if absent:
            raise ValueError(f"gse_scores has no row for {len(absent)} site "
                             f"id(s), e.g. {absent[:3]}.")
        scores = gse_scores.loc[site_ids, random_names].to_numpy(dtype=float)
    else:
        scores = np.asarray(gse_scores, dtype=float)
        if declared is not None and [str(d) for d in declared] != random_names:
            raise ValueError(f"gse_scores columns are {list(declared)} but the "
                             f"random coefficients are {random_names}; the "
                             f"order must match.")
        if scores.ndim not in (2, 3) or scores.shape[-1] != len(random_names):
            raise ValueError(f"GSE scores have shape {scores.shape} but need "
                             f"one column per random coefficient {random_names}.")
        if scores.shape[0] != len(site_ids):
            raise ValueError(f"GSE scores have {scores.shape[0]} rows but the "
                             f"data have {len(site_ids)} sites.")
        if input_order is not None and list(input_order) != site_ids:
            warnings.warn(
                "The data are not sorted by site id. Rows of a gse_scores array "
                "are matched to the sorted ids; pass a DataFrame indexed by site "
                "id to have them matched by label.", RuntimeWarning, stacklevel=3)
    if not np.isfinite(scores).all():
        raise ValueError("gse_scores contain missing or infinite values.")
    return scores
