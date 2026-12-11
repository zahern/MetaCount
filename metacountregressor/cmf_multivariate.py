"""One CMF specification per severity, estimated as a single joint model.

A crash count is really a small vector — total, injury, KSI — and the CMF that
fits total crashes need not be the CMF that fits KSI: the sparse outcome often
cannot support an AADT-varying term, and the two outcomes are correlated at the
same site, which an independent per-severity fit ignores. This module keeps the
per-severity CMF *form* free (each severity gets its own specification, from its
own search if you want) and then estimates the chosen set jointly with a copula,
so the CMFs stay severity-specific while the correlation is in the likelihood.

The link to `cmf_agds_search` is one line of algebra. Its model is

    mu = exp(a0 + sum_upper a_j x_j + (b0 + sum_lower c_j x_j) * ln AADT)

which is linear in the coefficients once you lay the columns out as

    [1, ln AADT, x_upper..., x_lower * ln AADT]

— exactly what :func:`cmf_design` returns and what
`MultivariateCountRegressor` fits, one column block per severity.

    from metacountregressor.cmf_multivariate import (
        search_multivariate_cmf, fit_multivariate_cmf, cmf_table,
    )
    res = search_multivariate_cmf(
        df, {"total": "total", "fi": "fi", "ksi": "ksi"}, VARIABLES,
        cmf_forms={"total": "auto", "fi": "constant", "ksi": "constant"})
    print(res.summary())

Severity-specific forms are the point; `cmf_forms="constant"` gives the
all-constant baseline to compare against, and the joint fit reports its own BIC
so the comparison is on one likelihood rather than three.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .cmf_agds_search import run_agds_search
from .multivariate_count_regressor import MultivariateCountRegressor

__all__ = ["cmf_design", "cmf_table", "fit_multivariate_cmf",
           "search_multivariate_cmf", "MultivariateCMFResult"]

AADT_COL = "AADT"
CMF_FORMS = ("auto", "constant", "varying")


def cmf_design(df: pd.DataFrame, spec: Mapping, aadt_col: str = AADT_COL
               ) -> Tuple[np.ndarray, List[str]]:
    """Design matrix for one severity's CMF specification.

    Columns: intercept, ln AADT, upper-tier covariates, then lower-tier
    covariates multiplied by ln AADT. That is `exp(a0 + a·x + (b0 + c·x)·lnA)`
    written as a linear predictor, which is what the joint fit needs.
    """
    if aadt_col not in df.columns:
        raise ValueError(f"missing AADT column {aadt_col!r}")
    aadt = df[aadt_col].to_numpy(dtype=float)
    if not np.all(np.isfinite(aadt)) or np.any(aadt <= 0):
        raise ValueError("AADT must be finite and positive")
    ln_aadt = np.log(aadt)
    cols = [np.ones(len(df)), ln_aadt]
    names = ["intercept", "ln_aadt"]
    for var in spec.get("upper", []):
        cols.append(df[var].to_numpy(dtype=float))
        names.append(str(var))
    for var in spec.get("lower", []):
        cols.append(df[var].to_numpy(dtype=float) * ln_aadt)
        names.append(f"{var}:ln_aadt")
    return np.column_stack(cols), names


def cmf_table(spec: Mapping, feature_names: Sequence[str],
              coef: Sequence[float], aadt_grid: Sequence[float] = (5_000, 10_000, 25_000, 50_000)
              ) -> List[dict]:
    """CMF of each covariate at several AADTs, relative to the covariate's zero level.

    A covariate in the upper tier contributes exp(a), a constant CMF; one in the
    lower tier contributes exp(c·ln AADT); one in both contributes
    exp(a + c·ln AADT). Continuous covariates are per unit.
    """
    pos = {nm: i for i, nm in enumerate(feature_names)}
    rows: List[dict] = []
    for var in dict.fromkeys(list(spec.get("upper", [])) + list(spec.get("lower", []))):
        a = float(coef[pos[var]]) if var in pos else 0.0
        c = float(coef[pos[f"{var}:ln_aadt"]]) if f"{var}:ln_aadt" in pos else 0.0
        row = {"variable": str(var),
               "tier": ("both" if (var in spec.get("upper", []) and var in spec.get("lower", []))
                        else ("upper" if var in spec.get("upper", []) else "lower")),
               "log_level": a, "log_slope": c}
        for g in aadt_grid:
            row[f"cmf@{int(g):,}".replace(",", "")] = float(np.exp(a + c * np.log(g)))
        rows.append(row)
    return rows


class MultivariateCMFResult:
    """Per-severity CMF specifications, jointly estimated."""

    def __init__(self, outcomes: Mapping[str, str], specs: Mapping[str, Mapping],
                 joint, tables: Mapping[str, List[dict]],
                 search_bic: Mapping[str, float], design_names: Mapping[str, List[str]],
                 aadt_grid: Sequence[float]):
        self.outcomes = dict(outcomes)
        self.specs = {k: dict(v) for k, v in specs.items()}
        self.joint = joint
        self.tables = dict(tables)
        self.search_bic = dict(search_bic)
        self.design_names = dict(design_names)
        self.aadt_grid = tuple(aadt_grid)

    # ── convenience ────────────────────────────────────────────────────
    @property
    def names(self) -> List[str]:
        return list(self.outcomes)

    @property
    def bic(self) -> float:
        return float(self.joint.bic)

    @property
    def correlation(self) -> np.ndarray:
        return np.asarray(self.joint.correlation, dtype=float)

    @property
    def marginal_bic_sum(self) -> float:
        """Sum of the per-severity BICs from the stage-1 marginal fits.

        This is "the same specifications fitted separately", not a nested
        comparator for :attr:`bic`. The copula log-likelihood is the sum of the
        marginal log-likelihoods plus a Gaussian copula *density* term, a
        continuous approximation for discrete counts, so its value is not on the
        same scale as the marginal log-likelihoods and the difference between
        the two BICs carries no evidence either way (it can look hugely negative
        without the copula explaining anything).
        """
        fits = getattr(self.joint, "marginal_fits", None) or []
        bics = [f.get("bic") for f in fits]
        if len(bics) == len(self.names) and all(b is not None and np.isfinite(b) for b in bics):
            return float(sum(bics))
        M = len(self.names)
        k = int(self.joint.k_total) - (M * (M - 1)) // 2
        return float(-2.0 * self.joint.loglik + k * np.log(self.joint.n))

    def summary(self) -> str:
        lines = ["=" * 74,
                 "  Severity-specific CMFs, jointly estimated",
                 f"  Outcomes: {', '.join(self.names)}   n = {self.joint.n:,}",
                 f"  loglik {self.joint.loglik:.2f}   BIC {self.joint.bic:.2f}   "
                 f"AIC {self.joint.aic:.2f}",
                 "=" * 74]
        for m, name in enumerate(self.names):
            spec = self.specs[name]
            lines.append(f"\n  {name}: upper {spec.get('upper', []) or '—'}  "
                         f"lower {spec.get('lower', []) or '—'}")
            coef = self.joint.coef[m]
            se = self.joint.se[m]
            fn = self.joint.feature_names[m]
            for i, nm in enumerate(fn):
                lines.append(f"    {nm:<24s} {coef[i]:+9.4f}  ({se[i]:.4f})")
            for row in self.tables[name]:
                cells = "  ".join(f"{g:,.0f}:{row[f'cmf@{int(g)}']:.3f}"
                                  for g in self.aadt_grid)
                lines.append(f"    CMF {row['variable']:<14s} {cells}")
        corr = self.correlation
        lines.append("\n  Cross-severity correlation")
        lines.append("    " + " " * 12 + "".join(f"{nm:>10s}" for nm in self.names))
        for i, nm in enumerate(self.names):
            lines.append(f"    {nm:<12s}" + "".join(f"{corr[i, j]:+10.3f}"
                                                    for j in range(len(self.names))))
        lines.append("=" * 74)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _check_inputs(df: pd.DataFrame, outcomes: Mapping[str, str], specs: Mapping[str, Mapping],
                  aadt_col: str) -> None:
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    if set(outcomes) != set(specs):
        raise ValueError("outcomes and specs must name the same severities: "
                         f"{sorted(outcomes)} vs {sorted(specs)}")
    missing = [c for c in outcomes.values() if c not in df.columns]
    if missing:
        raise ValueError(f"count columns not in the data: {missing}")
    if aadt_col not in df.columns:
        raise ValueError(f"missing AADT column {aadt_col!r}")
    for name, spec in specs.items():
        for var in list(spec.get("upper", [])) + list(spec.get("lower", [])):
            if var not in df.columns:
                raise ValueError(f"covariate {var!r} for {name!r} not in the data")


def fit_multivariate_cmf(
    df: pd.DataFrame,
    outcomes: Mapping[str, str],
    specs: Mapping[str, Mapping],
    aadt_col: str = AADT_COL,
    copula: str = "gaussian",
    marginal: str = "nb",
    aadt_grid: Sequence[float] = (5_000, 10_000, 25_000, 50_000),
    verbose: bool = False,
    search_bic: Optional[Mapping[str, float]] = None,
) -> MultivariateCMFResult:
    """Fit one CMF specification per severity as a single copula model."""
    _check_inputs(df, outcomes, specs, aadt_col)
    names = list(outcomes)
    X_list, design_names = [], {}
    for name in names:
        X, fn = cmf_design(df, specs[name], aadt_col=aadt_col)
        X_list.append(X)
        design_names[name] = fn
    Y = np.column_stack([df[outcomes[n]].to_numpy(dtype=float) for n in names])

    model = MultivariateCountRegressor(activity_names=names, copula=copula,
                                       marginal=marginal, verbose=verbose)
    fit = model.fit(X_list, Y, feature_names=[design_names[n] for n in names])

    tables = {n: cmf_table(specs[n], fit.feature_names[i], fit.coef[i], aadt_grid)
              for i, n in enumerate(names)}
    return MultivariateCMFResult(outcomes, specs, fit, tables,
                                 search_bic or {}, design_names, aadt_grid)


def search_multivariate_cmf(
    df: pd.DataFrame,
    outcomes: Mapping[str, str],
    variables: Sequence[str],
    cmf_forms: Optional[Mapping[str, str] | str] = None,
    aadt_col: str = AADT_COL,
    seeds: Iterable[int] = (0,),
    pop_size: int = 8,
    generations: int = 6,
    R: int = 40,
    max_terms: int = 6,
    allow_dists: Sequence[str] = (),
    allow_both: bool = True,
    copula: str = "gaussian",
    marginal: str = "nb",
    aadt_grid: Sequence[float] = (5_000, 10_000, 25_000, 50_000),
    verbose: bool = False,
) -> MultivariateCMFResult:
    """Search a CMF form per severity, then fit the chosen set jointly.

    `cmf_forms` is one form for all severities, or a mapping from severity to
    form, which is the point: `{"total": "auto", "ksi": "constant"}` lets the
    sparse outcome keep a constant CMF while the total-crash model scales.
    """
    names = list(outcomes)
    if cmf_forms is None:
        forms = {n: "auto" for n in names}
    elif isinstance(cmf_forms, str):
        forms = {n: cmf_forms for n in names}
    else:
        unknown = set(cmf_forms) - set(names)
        if unknown:
            raise ValueError(f"cmf_forms names severities that are not outcomes: {sorted(unknown)}")
        forms = {n: cmf_forms.get(n, "auto") for n in names}
    for n, form in forms.items():
        if form not in CMF_FORMS:
            raise ValueError(f"cmf_form for {n!r} must be one of {CMF_FORMS}, not {form!r}")

    specs, search_bic = {}, {}
    for n in names:
        frame = df.copy()
        frame["FREQ"] = frame[outcomes[n]].astype(float)
        frame[aadt_col] = frame[aadt_col].astype(float)
        res = run_agds_search(frame, list(variables), seeds=tuple(seeds),
                              pop_size=pop_size, generations=generations, R=R,
                              offset_mode="point", cmf_form=forms[n],
                              allow_dists=tuple(allow_dists),
                              max_terms=max_terms, allow_both=allow_both)
        best = res[0]
        specs[n] = best["spec"]
        search_bic[n] = float(best["fitness"])

    return fit_multivariate_cmf(df, outcomes, specs, aadt_col=aadt_col,
                                copula=copula, marginal=marginal,
                                aadt_grid=aadt_grid, verbose=verbose,
                                search_bic=search_bic)
