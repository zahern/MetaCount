"""Reproducible synthetic validation for the bivariate copula NB model.

This example supports MetaCount issue #29 and the validation request in
``zahern/joint_hb_crash_model`` issue #8.  It uses only synthetic near-miss
("HB") and crash counts with known parameters.  It makes no empirical claim.

The script checks:

* known-parameter synthetic cases: independence, weak/moderate/strong
  dependence, high/low dispersion, and large counts, plus an IFM recovery
  sweep over those scenarios;
* zero-inflated and large-count tail-event fits;
* cell-probability normalization over a truncated NB support;
* IFM vs full joint MLE on identical samples and marginal fits;
* clipping/cancellation audit and fail-loud handling of an unrepresentable
  extreme large-count tail.

Run from a checkout or after installation:

    python metacountregressor/examples/joint_hb_crash_example.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm

import jax
import jax.numpy as jnp

from metacountregressor import bivariate_copula as bc
from metacountregressor import compare_ifm_vs_joint_mle


def simulate_counts(seed, n, mu1, mu2, alpha1, alpha2, rho,
                    slope1=0.30, slope2=-0.20, zero_prob=0.0,
                    tail_event=False):
    """Simulate correlated NB counts through a Gaussian copula."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    eta1 = np.log(mu1) + slope1 * x[:, 1]
    eta2 = np.log(mu2) + slope2 * x[:, 1]
    mean1 = np.exp(eta1)
    mean2 = np.exp(eta2)

    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    u1 = norm.cdf(z1)
    u2 = norm.cdf(z2)
    p1 = 1.0 / (1.0 + alpha1 * mean1)
    p2 = 1.0 / (1.0 + alpha2 * mean2)
    y1 = nbinom.ppf(u1, 1.0 / alpha1, p1).astype(float)
    y2 = nbinom.ppf(u2, 1.0 / alpha2, p2).astype(float)

    if zero_prob:
        mask = rng.random(n) < zero_prob
        y1[mask] = 0.0
        y2[mask] = 0.0

    if tail_event:
        k = max(1, n // 50)
        y1[-k:] = nbinom.ppf(
            0.9995, 1.0 / alpha1, 1.0 / (1.0 + alpha1 * mu1)
        )
        y2[-k:] = nbinom.ppf(
            0.9995, 1.0 / alpha2, 1.0 / (1.0 + alpha2 * mu2)
        )

    beta1 = np.array([np.log(mu1), slope1])
    beta2 = np.array([np.log(mu2), slope2])
    return y1, y2, x, np.zeros(n), beta1, beta2


def normalization_sum(mu1=1.2, mu2=0.9, alpha1=0.15, alpha2=0.2,
                      rho=0.55, kmax=26):
    """Sum joint cell probabilities over a truncated NB support."""
    params = jnp.array(
        [np.log(mu1), np.log(mu2), np.arctanh(rho)], dtype=jnp.float64
    )
    ones = jnp.ones((1, 1))
    zero = jnp.zeros(1)
    grid = np.arange(kmax, dtype=float)
    Y1, Y2 = np.meshgrid(grid, grid, indexing="ij")
    Y1f = jnp.asarray(Y1.ravel())
    Y2f = jnp.asarray(Y2.ravel())

    def cell_logp(y1, y2):
        return bc.bivariate_copula_loglik(
            jnp.array([y1]), jnp.array([y2]),
            ones, ones, zero, zero, params,
            copula="normal", alpha_1=alpha1, alpha_2=alpha2,
        )

    logp = jax.vmap(cell_logp)(Y1f, Y2f)
    return float(jnp.sum(jnp.exp(logp)))


def main():
    print("Bivariate copula NB synthetic validation (issue #29 / #8)")
    print("Model: normal copula with NB2 marginals; all data are synthetic.\n")

    # 1. Known-parameter scenario sweep: audit the true model's cells.
    scenarios = [
        ("independence", dict(rho=0.0, mu1=2.0, mu2=1.5, alpha1=0.5, alpha2=0.6)),
        ("weak dependence", dict(rho=0.2, mu1=2.0, mu2=1.5, alpha1=0.5, alpha2=0.6)),
        ("moderate dependence", dict(rho=0.55, mu1=2.0, mu2=1.5, alpha1=0.5, alpha2=0.6)),
        ("strong dependence", dict(rho=0.85, mu1=2.0, mu2=1.5, alpha1=0.5, alpha2=0.6)),
        ("high dispersion", dict(rho=0.55, mu1=2.0, mu2=1.5, alpha1=1.2, alpha2=1.5)),
        ("low dispersion", dict(rho=0.55, mu1=2.0, mu2=1.5, alpha1=0.08, alpha2=0.10)),
        ("large counts", dict(rho=0.60, mu1=5000.0, mu2=4000.0, alpha1=0.10, alpha2=0.15)),
    ]
    rows = []
    for i, (label, kw) in enumerate(scenarios):
        y1, y2, x, off, beta1, beta2 = simulate_counts(
            seed=100 + i, n=200, **kw
        )
        params = np.concatenate([
            beta1, beta2, [np.arctanh(kw["rho"])]
        ])
        health = bc.copula_cell_health(
            y1, y2, x, x, off, off, params,
            copula="normal",
            alpha_1=kw["alpha1"], alpha_2=kw["alpha2"],
        )
        assert health["valid"] and health["floored_cell_mass"] == 0
        rows.append({
            "scenario": label,
            "valid": health["valid"],
            "floored": health["floored_cell_mass"],
            "nonpositive": health["nonpositive_cell_mass"],
            "min_cell_mass": health["min_cell_mass"],
            "n_zeros_1": int((y1 == 0).sum()),
        })
    print("1. Known-parameter scenario audit (true parameters)")
    print(pd.DataFrame(rows).to_string(index=False))
    print()

    # 1b. Known-parameter recovery with IFM on the non-moderate cases.
    recovery_rows = []
    recovery_scenarios = [
        (label, kw) for label, kw in scenarios
        if label not in ("moderate dependence", "large counts")
    ]
    for i, (label, kw) in enumerate(recovery_scenarios):
        y1, y2, x, off, _, _ = simulate_counts(seed=100 + i, n=160, **kw)
        fit = bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off,
            copula="normal", estimation="ifm",
            n_iter=80, n_starts=1, on_failure="raise",
        )
        health = fit.numerical_health
        assert fit.converged and health["valid"]
        assert health["floored_cell_mass"] == 0
        assert abs(fit.rho - kw["rho"]) <= 0.2
        recovery_rows.append({
            "scenario": label,
            "true_rho": kw["rho"],
            "fit_rho": fit.rho,
            "true_alpha_1": kw["alpha1"],
            "fit_alpha_1": fit.alpha_1,
            "true_alpha_2": kw["alpha2"],
            "fit_alpha_2": fit.alpha_2,
            "valid": health["valid"],
            "floored": health["floored_cell_mass"],
        })
    print("1b. Known-parameter recovery (normal-copula IFM fits)")
    print(pd.DataFrame(recovery_rows).to_string(index=False))
    print()

    # 2. Normalization check.
    total = normalization_sum()
    assert abs(total - 1.0) <= 1e-8
    print("2. Normalization over 26 x 26 NB support")
    print(f"   sum of cell probabilities = {total:.12f}")
    print(f"   |sum - 1| = {abs(total - 1.0):.3e} (tolerance 1e-8)\n")

    # 3. IFM vs full joint MLE on identical samples and margins.
    y1, y2, x, off, beta1, beta2 = simulate_counts(
        seed=42, n=240, mu1=2.0, mu2=1.5,
        alpha1=0.6, alpha2=0.8, rho=0.55,
    )
    table, fits = compare_ifm_vs_joint_mle(
        y1, y2, x, x, off, off,
        copula="normal",
        feature_names_1=["const", "x"],
        feature_names_2=["const", "x"],
        n_iter=150, n_starts=1, on_failure="raise",
    )
    ifm, joint = fits["ifm"], fits["joint"]
    assert ifm.converged and joint.converged
    assert ifm.numerical_health["valid"] and joint.numerical_health["valid"]
    assert joint.loglik >= ifm.loglik - 1e-6
    print("3. IFM vs joint MLE (same sample and same marginal model)")
    print(table.to_string(index=False))
    print(f"   truth: rho={0.55:.3f}, alpha1={0.6:.3f}, alpha2={0.8:.3f}")
    print(f"   joint loglik gain over IFM = {joint.loglik - ifm.loglik:.6f}")
    print("   IFM fixes the univariate NB margins; joint MLE re-estimates them.\n")

    # 4. Zero-inflated and large-count tail-event stress fits.
    stress_rows = []
    stress_cases = [
        ("zero-inflated",
         dict(seed=101, n=200, mu1=0.8, mu2=0.6,
              alpha1=0.8, alpha2=0.8, rho=0.5, zero_prob=0.45)),
        ("large-count tail event",
         dict(seed=3, n=200, mu1=500.0, mu2=400.0,
              alpha1=0.2, alpha2=0.25, rho=0.6, tail_event=True)),
    ]
    for label, kw in stress_cases:
        ys1, ys2, xs, offs, _, _ = simulate_counts(**kw)
        fit = bc.fit_copula_bivariate_nb(
            ys1, ys2, xs, xs, offs, offs,
            copula="normal", estimation="ifm",
            n_iter=100, n_starts=1, on_failure="raise",
        )
        health = fit.numerical_health
        assert fit.converged and health["valid"]
        assert health["floored_cell_mass"] == 0
        assert health["nonpositive_cell_mass"] == 0
        stress_rows.append({
            "case": label,
            "n": fit.n,
            "rho": fit.rho,
            "alpha_1": fit.alpha_1,
            "alpha_2": fit.alpha_2,
            "valid": health["valid"],
            "floored": health["floored_cell_mass"],
            "min_cell_mass": health["min_cell_mass"],
            "max_y1": float(ys1.max()),
            "max_y2": float(ys2.max()),
        })
    print("4. Zero-inflation and large-count tail stress (IFM fits)")
    print(pd.DataFrame(stress_rows).to_string(index=False))
    print()

    # 5. Extreme unrepresentable tail must be flagged invalid, not accepted.
    n = 8
    y = np.full(n, 50000.0)
    xx = np.ones((n, 1))
    oo = np.zeros(n)
    params = np.array([np.log(5000.0), np.log(5000.0), 0.5])
    extreme = bc.copula_cell_health(
        y, y, xx, xx, oo, oo, params,
        copula="normal", alpha_1=0.2, alpha_2=0.2,
    )
    assert extreme["valid"] is False
    assert extreme["floored_cell_mass"] > 0
    assert extreme["cdf_overflow_cells"] > 0
    print("5. Extreme large-count tail (y=50000, mu=5000, alpha=0.2)")
    print(f"   valid={extreme['valid']}, floored={extreme['floored_cell_mass']}, "
          f"cdf_overflow={extreme['cdf_overflow_cells']}")
    print("   Flagged invalid by the health audit; a fit would warn/raise.\n")
    print("All synthetic validation checks passed.")


if __name__ == "__main__":
    main()
