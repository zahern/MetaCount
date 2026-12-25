"""The distributions a random coefficient can follow.

One list of names, used by every engine and report, so that a distribution
cannot mean one thing in one place and something else (or silently ``normal``)
in another.  ``mean`` and ``scale`` are the fitted location and scale:

==================  ==========================================================
normal              ``mean + scale * z``
lognormal           ``exp(mean + scale * z)``, always positive
neglognormal        ``-exp(mean + scale * z)``, always negative
triangular          symmetric on ``mean +/- scale``
uniform             flat on ``mean +/- scale``
truncated_normal    ``N(mean, scale**2)`` restricted to positive values
==================  ==========================================================

``z`` is a standard normal draw.  The mean and SD of the coefficient itself,
which differ from ``mean`` and ``scale`` for all but the first, come from
:func:`coefficient_moments`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# The codes are stored in decision vectors and saved results: only append.
DIST_CODES = {"normal": 0, "lognormal": 1, "triangular": 2, "uniform": 3,
              "neglognormal": 4, "truncated_normal": 5}
TRUNCATED_NORMAL = DIST_CODES["truncated_normal"]

_ALIASES = {
    "n": "normal", "gaussian": "normal",
    "ln": "lognormal", "ln_n": "lognormal", "ln_normal": "lognormal",
    "log_normal": "lognormal",
    "negative_lognormal": "neglognormal", "negative_log_normal": "neglognormal",
    "neg_lognormal": "neglognormal", "neg_log_normal": "neglognormal",
    "negativelognormal": "neglognormal",
    "triang": "triangular", "t": "triangular",
    "u": "uniform",
    "tn": "truncated_normal", "tn_n": "truncated_normal",
    "tn_normal": "truncated_normal", "trunc_normal": "truncated_normal",
    "truncnormal": "truncated_normal", "truncatednormal": "truncated_normal",
    "truncated": "truncated_normal",
}


def _far(ratio) -> float:
    """Mean/scale ratio below which the tail expansion takes over.

    Single precision runs out of range earlier than double.
    """
    return -20.0 if np.finfo(ratio.dtype).eps < 1e-10 else -10.0


def canonical_distribution(name) -> str:
    """The package's own spelling of a distribution name, or ``ValueError``."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in DIST_CODES:
        raise ValueError(
            f"Unknown random-parameter distribution {str(name)!r}. Use one of "
            f"{list(DIST_CODES)}.")
    return key


def split_term(term) -> tuple[str, str]:
    """``"x:lognormal"`` as ``("x", "lognormal")``; no name means normal."""
    parts = str(term).split(":")
    return parts[0], canonical_distribution(parts[1] if len(parts) > 1 else "normal")


def _special(xp):
    if xp is np:
        from scipy import special
    else:
        from jax.scipy import special
    return special


def _standard_truncated(ratio, z, xp):
    """``w = b / scale`` of the truncated normal with ``ratio = mean / scale``.

    Works with whichever tail is the smaller, ``P(b > t) = Phi(ratio) *
    Phi(-z)`` or its complement, which keeps its precision when almost all of
    the normal lies on one side of zero.
    """
    sp = _special(xp)
    ratio = xp.asarray(ratio)
    limit = _far(ratio)
    far = ratio < limit
    r = xp.where(far, 0.0, ratio)
    upper = sp.ndtr(-z)
    lower = sp.ndtr(-r) + sp.ndtr(r) * sp.ndtr(z)
    from_below = lower < 0.5
    tail = sp.ndtri(xp.where(from_below, lower, sp.ndtr(r) * upper))
    near = xp.maximum(r + xp.where(from_below, tail, -tail), 0.0)

    # P(Z > t) = phi(t) / t * (1 - 1/t^2 + 3/t^4 - ...), solved for t - a.
    a = xp.where(far, -ratio, -limit)
    target = -xp.log(upper)

    def correction(t):
        return xp.log(t) - xp.log1p(-1 / t ** 2 + 3 / t ** 4 - 15 / t ** 6)

    t = xp.sqrt(a * a + 2 * target)
    for _ in range(3):
        t = xp.sqrt(a * a + 2 * (target + correction(a) - correction(t)))
    above = 2 * (target + correction(a) - correction(t)) / (t + a)
    return xp.where(far, above, near)


@lru_cache(maxsize=None)
def _standard_truncated_jax():
    """The same with its exact derivatives, which are simpler than its value."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import log_ndtr

    @jax.custom_jvp
    def standard(ratio, z):
        return _standard_truncated(ratio, z, jnp)

    @standard.defjvp
    def derivative(primals, tangents):
        ratio, z = primals
        w = standard(ratio, z)
        by_ratio = -jnp.expm1(log_ndtr(-z) + w * (0.5 * w - ratio))
        by_z = jnp.exp(log_ndtr(ratio) + 0.5 * ((w - ratio) ** 2 - z ** 2))
        return w, by_ratio * tangents[0] + by_z * tangents[1]

    return standard


def truncated_normal(mean, scale, z, xp=np):
    """Draws of ``N(mean, scale**2)`` restricted to positive values.

    Increasing in the standard normal ``z``.  Pass ``xp=jax.numpy`` for a
    differentiable version.
    """
    if xp is np:
        return scale * _standard_truncated(mean / scale, z, np)
    ratio, z = xp.broadcast_arrays(mean / scale, z)
    return scale * _standard_truncated_jax()(ratio, z)


def _truncated_normal_moments(mean, scale, xp):
    sp = _special(xp)
    ratio = xp.asarray(mean / scale)
    limit = _far(ratio)
    far = ratio < limit
    r = xp.where(far, 0.0, ratio)
    hazard = xp.exp(-0.5 * r ** 2 - 0.5 * np.log(2 * np.pi) - sp.log_ndtr(r))
    a = xp.where(far, -ratio, -limit)
    centre = xp.where(far, 1 / a - 2 / a ** 3 + 10 / a ** 5
                      - 74 / a ** 7 + 706 / a ** 9, r + hazard)
    variance = xp.where(far, 1 / a ** 2 - 6 / a ** 4 + 50 / a ** 6
                        - 518 / a ** 8 + 6354 / a ** 10,
                        1.0 - hazard * (hazard + r))
    return scale * centre, scale * xp.sqrt(variance)


def coefficient_moments(distribution, mean, scale, xp=np):
    """``(mean, SD)`` of a coefficient with fitted ``mean`` and ``scale``."""
    distribution = canonical_distribution(distribution)
    if distribution in ("lognormal", "neglognormal"):
        size = xp.exp(mean + 0.5 * scale ** 2)
        sign = 1.0 if distribution == "lognormal" else -1.0
        return sign * size, size * xp.sqrt(xp.expm1(scale ** 2))
    if distribution == "truncated_normal":
        return _truncated_normal_moments(mean, scale, xp)
    divisor = {"triangular": np.sqrt(6.0), "uniform": np.sqrt(3.0)}
    return mean, scale / divisor.get(distribution, 1.0)


def triangular_inv_cdf(u):
    """Inverse CDF of the symmetric triangular distribution on [-1, 1]."""
    u = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.where(u < 0.5, -1.0 + np.sqrt(2.0 * u),
                    1.0 - np.sqrt(2.0 * (1.0 - u)))


def coefficient_draws(distribution, mean, scale, z):
    """Coefficients for standard normal ``z`` (NumPy)."""
    from scipy.special import ndtr

    distribution = canonical_distribution(distribution)
    if distribution == "normal":
        return mean + scale * z
    if distribution == "lognormal":
        return np.exp(mean + scale * z)
    if distribution == "neglognormal":
        return -np.exp(mean + scale * z)
    if distribution == "triangular":
        return mean + scale * triangular_inv_cdf(ndtr(z))
    if distribution == "uniform":
        return mean + scale * (2.0 * ndtr(z) - 1.0)
    return truncated_normal(mean, scale, z)


def mean_exponential(distribution, mean, scale) -> float:
    """``E[exp(b)]``, the average rate ratio; infinite for a lognormal ``b``."""
    distribution = canonical_distribution(distribution)
    if scale <= 0:
        value = coefficient_draws(distribution, mean, 1e-12, 0.0)
        return float(np.exp(value))
    if distribution == "normal":
        return float(np.exp(mean + 0.5 * scale ** 2))
    if distribution == "lognormal":
        return float("inf")
    # An even grid is accurate for these smooth or bounded coefficients.
    z = np.linspace(-9.0, 9.0 + (scale if distribution == "truncated_normal"
                                 else 0.0), 20001)
    weight = np.exp(-0.5 * z ** 2)
    value = np.exp(coefficient_draws(distribution, mean, scale, z))
    return float(np.sum(weight * value) / np.sum(weight))
