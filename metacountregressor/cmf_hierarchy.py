"""Two-level CMF hypotheses: fixed, AADT-varying, random and pooled.

The CMF process in ``cmf_agds_search`` already carries random parameters and
grouped draws, and ``cmf_package.CMFExperimentBuilder`` can fit a manual
specification with both.  What was missing is the experiment layer: a
declared hierarchy (level-1 site covariates, level-2 group covariates,
cross-level products), a hypothesis ladder that maps onto the manual spec,
and the partial-pooling table that makes the shrinkage readable.

This module supplies that layer.

Hypothesis ladder
-----------------
``H0 constant_cmf``
    A fixed CMF: one design coefficient, no AADT interaction.
``H1 aadt_varying_cmf``
    A Chen-Persaud CM-function: the design coefficient plus a design x
    ln(AADT/ref) gradient.  Fitted with the unstandardised NB2 likelihood so
    the reported CMF is on the AADT scale.
``H2 random_parameter_cmf``
    The design coefficient is a site-level random parameter; the population
    mean is the CMF and the SD is the between-site spread.
``H3 partial_pooling_cmf``
    The design coefficient is a group-level random parameter (county, region,
    jurisdiction).  Group means are shrunk toward the population mean.
``H4 two_level_cmf``
    Level-1 design and controls, level-2 context, a cross-level product and
    a site random intercept.  This is the 'parameters at both levels' model;
    the county random CMF is H3, which keeps the two-level model estimable
    on a few hundred sites.

Fixed models are fitted here with statsmodels, unstandardised, so
``fit_fixed_cmf`` returns a directly interpretable CMF and its delta-method
interval.  H2-H4 go through the builder's MSL engine.  That engine
standardises continuous fixed terms, so its continuous coefficients are not
CMF-scale; the binary design coefficient and the variance components are the
stable outputs.  Keep the ladder's random/grouped term binary, or read the
CMF from the unstandardised fixed fit.

``partial_pooling_table`` computes the empirical-Bayes shrinkage weights
``tau^2 / (tau^2 + se_g^2)`` from group-level fixed estimates and the
group SD of the partial-pooling fit.  It is the readable version of the
group BLUPs, not a replacement for them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

try:  # statsmodels is a package dependency; the message is for a lean env
    import statsmodels.api as sm
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "cmf_hierarchy needs statsmodels for the unstandardised fixed "
        "CM-function fit") from exc

try:  # the exposure module owns the AADT grid and the CM-function
    from .cmf_exposure import AADT_GRID, cmf_at, cmf_grid
except ImportError:  # loaded by path: use the sibling module, not the caller
    import importlib.util
    import sys
    from pathlib import Path

    _exposure_path = Path(__file__).with_name("cmf_exposure.py")
    _spec = importlib.util.spec_from_file_location(
        "cmf_exposure", _exposure_path)
    _exposure = importlib.util.module_from_spec(_spec)
    sys.modules["cmf_exposure"] = _exposure
    _spec.loader.exec_module(_exposure)
    from cmf_exposure import AADT_GRID, cmf_at, cmf_grid


def cmf_interval(level: float, gradient: float, ref: float, cov,
                 aadt: float, z: float = 1.959963984540054):
    """Delta-method interval for the CMF at one AADT."""
    ln_ratio = float(np.log(aadt / ref))
    estimate = level + gradient * ln_ratio
    var = (float(cov[0, 0])
           + ln_ratio ** 2 * float(cov[1, 1])
           + 2.0 * ln_ratio * float(cov[0, 1]))
    se = float(np.sqrt(max(var, 0.0)))
    return {
        "cmf": float(np.exp(estimate)),
        "lo": float(np.exp(estimate - z * se)),
        "hi": float(np.exp(estimate + z * se)),
        "se_log": se,
    }


def boundary_lrt(llf_full: float, llf_reduced: float) -> float:
    """One-sided LRT p-value for H0: sigma = 0 against sigma > 0.

    The null lies on the boundary of the parameter space, so the asymptotic
    distribution is the 50:50 mixture of chi2_0 and chi2_1.  The p-value is
    half the chi2_1 tail.
    """
    statistic = 2.0 * (float(llf_full) - float(llf_reduced))
    if not np.isfinite(statistic) or statistic <= 0:
        return 1.0
    return float(0.5 * stats.chi2.sf(statistic, 1))


def fit_fixed_cmf(
    df: pd.DataFrame,
    *,
    y_col: str,
    aadt_col: str,
    candidate_col: str,
    controls=(),
    offset_col: str | None = None,
    ref: float | None = None,
    varying: bool = True,
    group_col: str | None = None,
    group_fixed: bool = False,
) -> dict:
    """Fit a fixed NB2 CMF, unstandardised, with a delta-method interval.

    ``varying=True`` adds the design x ln(AADT/ref) gradient.  ``ref``
    defaults to the geometric mean AADT of the estimation rows, so the design
    coefficient is the CMF at a representative AADT rather than at AADT = 1.
    ``offset_col`` is used as the model offset, already on the log scale
    (pass ``log(years)``, not ``years``); the package's manual fitter uses
    the same convention.  ``group_fixed=True`` adds group dummies; that is
    the no-pooling comparator, not a CMF model to report.
    """
    needed = [y_col, aadt_col, candidate_col, *controls]
    if offset_col is not None:
        needed.append(offset_col)
    if group_fixed:
        if group_col is None:
            raise ValueError("group_fixed needs group_col")
        needed.append(group_col)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in the dataframe: {missing}")
    work = df.dropna(subset=needed).copy()
    if work.empty:
        raise ValueError("no complete rows for the fixed CMF")
    try:
        from .cmf_package import _validate_cmf_offset
    except ImportError:
        try:
            from metacountregressor.cmf_package import _validate_cmf_offset
        except ImportError:
            from cmf_package import _validate_cmf_offset
    _validate_cmf_offset(work, aadt_col, offset_col)
    y = work[y_col].astype(float)
    aadt = work[aadt_col].astype(float)
    if (aadt <= 0).any():
        raise ValueError("aadt_col must be positive")
    ln_aadt = np.log(aadt)
    if ref is None:
        ref = float(np.exp(ln_aadt.mean()))
    ref = float(ref)
    if ref <= 0:
        raise ValueError("ref must be positive")
    ln_centred = ln_aadt - float(np.log(ref))
    candidate = work[candidate_col].astype(float)

    columns = {
        "Intercept": np.ones(len(work)),
        "ln_aadt_c": ln_centred.to_numpy(),
        candidate_col: candidate.to_numpy(),
    }
    interaction = f"{candidate_col}_x_ln_aadt_c"
    if varying:
        columns[interaction] = candidate.to_numpy() * ln_centred.to_numpy()
    for control in controls:
        columns[control] = work[control].astype(float).to_numpy()
    if group_fixed:
        dummies = pd.get_dummies(work[group_col].astype(str),
                                 prefix=str(group_col),
                                 drop_first=True, dtype=float)
        for name in dummies.columns:
            columns[name] = dummies[name].to_numpy()
    x = pd.DataFrame(columns, index=work.index)
    offset = (work[offset_col].astype(float).to_numpy()
              if offset_col is not None else np.zeros(len(work)))
    model = sm.NegativeBinomial(y.to_numpy(), x.to_numpy(),
                                offset=offset)
    result = model.fit(disp=0, maxiter=800)
    names = list(x.columns)
    params = {name: float(result.params[i]) for i, name in enumerate(names)}
    bse = {name: float(result.bse[i]) for i, name in enumerate(names)}
    cov = result.cov_params()
    if isinstance(cov, pd.DataFrame):
        cov = cov.to_numpy()
    level = params[candidate_col]
    level_se = bse[candidate_col]
    gradient = params.get(interaction, 0.0)
    gradient_se = bse.get(interaction, 0.0)
    cov_two = np.array([
        [float(cov[names.index(candidate_col),
                   names.index(candidate_col)]),
         float(cov[names.index(candidate_col),
                   names.index(interaction)])
         if varying else 0.0],
        [float(cov[names.index(interaction),
                   names.index(candidate_col)])
         if varying else 0.0,
         float(cov[names.index(interaction),
                   names.index(interaction)])
         if varying else 0.0],
    ])
    grid = {}
    for aadt_value in AADT_GRID:
        grid[str(int(aadt_value))] = cmf_interval(
            level, gradient, ref, cov_two, aadt_value)
    return {
        "kind": "fixed",
        "candidate": candidate_col,
        "n": int(len(work)),
        "ref": ref,
        "level": level,
        "level_se": level_se,
        "gradient": gradient,
        "gradient_se": gradient_se,
        "cmf": grid,
        "cmf_at_ref": float(np.exp(level)),
        "cmf_sample_mean": float(np.mean(np.exp(
            level + gradient * ln_centred.to_numpy(dtype=float)))),
        "params": params,
        "se": bse,
        "loglik": float(result.llf),
        "bic": float(result.bic),
        "n_params": int(len(params) + 1),
        "alpha": float(result.params[len(names)]),
        "varying": bool(varying),
        "group_fixed": bool(group_fixed),
    }


def _term_name(term: str) -> str:
    return str(term).split(":")[0]


@dataclass
class HierarchySpec:
    """Level-1, level-2 and cross-level terms for one CMF hypothesis.

    ``level2`` columns must be constant within ``group_col``; ``cross`` is a
    tuple of ``(level1, level2)`` pairs and the design adds the product
    ``level1__x__level2``.  A term may not be fixed and random at the same
    time; the builder rejects that, and this spec rejects it with a clearer
    message before a fit starts.
    """

    level1: tuple = ()
    level2: tuple = ()
    cross: tuple = ()
    controls: tuple = ()
    random: tuple = ()
    grouped: tuple = ()
    group_col: str = "group"
    site_col: str | None = None
    group_fixed: bool = False

    @staticmethod
    def cross_name(left: str, right: str) -> str:
        return f"{left}__x__{right}"

    @property
    def cross_terms(self) -> tuple:
        return tuple(self.cross_name(a, b) for a, b in self.cross)

    def design(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate the hierarchy and add the cross-level products."""
        if self.group_col not in df.columns:
            raise ValueError(
                f"group_col {self.group_col!r} is not in the dataframe")
        for col in self.level2:
            if col not in df.columns:
                raise ValueError(
                    f"level-2 column {col!r} is not in the dataframe")
            counts = df.groupby(self.group_col)[col].nunique(dropna=False)
            bad = counts[counts > 1]
            if not bad.empty:
                group = bad.index[0]
                raise ValueError(
                    f"level-2 column {col!r} varies within group {group!r}; "
                    "a level-2 variable must be constant within its group")
        out = df.copy()
        for left, right in self.cross:
            for col in (left, right):
                if col not in out.columns:
                    raise ValueError(
                        f"cross-level column {col!r} is not in the dataframe")
            out[self.cross_name(left, right)] = (
                out[left].astype(float) * out[right].astype(float))
        return out

    def fixed_terms(self) -> tuple:
        return tuple(dict.fromkeys(
            list(self.level1) + list(self.level2)
            + list(self.cross_terms) + list(self.controls)))

    def _check_roles(self) -> None:
        fixed = set(self.fixed_terms())
        for role, terms in (("random", self.random),
                            ("grouped", self.grouped)):
            for term in terms:
                name = _term_name(term)
                if name in fixed:
                    raise ValueError(
                        f"{name!r} is both fixed and {role}; a random "
                        "coefficient carries its own mean, so remove it "
                        "from the fixed terms")

    def manual_spec(self, builder, dispersion: int = 0) -> dict:
        """Map this hierarchy onto ``CMFExperimentBuilder``'s manual spec."""
        self._check_roles()
        grouped = [term if ":" in str(term) else f"{term}:normal"
                   for term in self.grouped]
        random = [term if ":" in str(term) else f"{term}:normal"
                  for term in self.random]
        return builder.make_manual_cmf_spec(
            baseline_fixed=list(self.fixed_terms()),
            baseline_random=random,
            grouped_terms=grouped,
            dispersion=dispersion,
        )


@dataclass
class CMFHypothesis:
    """One rung of the CMF ladder."""

    name: str
    description: str
    spec: HierarchySpec
    fit_kind: str = "package"
    varying: bool = False
    parent: str | None = None
    metadata: dict = field(default_factory=dict)


def hypothesis_ladder(
    candidate_col: str,
    *,
    controls=(),
    level2=(),
    cross=(),
    group_col: str = "group",
    site_col: str | None = None,
) -> list[CMFHypothesis]:
    """The five hypotheses, H0-H4, for one design contrast.

    The random/grouped candidate must be binary for an interpretable mean;
    the fixed H1 is the unstandardised CM-function.
    """
    controls = tuple(controls)
    level2 = tuple(level2)
    cross = tuple(cross)
    return [
        CMFHypothesis(
            name="H0_constant_cmf",
            description="Fixed constant CMF (no AADT interaction).",
            spec=HierarchySpec(level1=(candidate_col,), controls=controls,
                               group_col=group_col, site_col=site_col),
            fit_kind="fixed", varying=False,
        ),
        CMFHypothesis(
            name="H1_aadt_varying_cmf",
            description="Fixed CM-function: CMF + design x ln(AADT/ref).",
            spec=HierarchySpec(level1=(candidate_col,), controls=controls,
                               group_col=group_col, site_col=site_col),
            fit_kind="fixed", varying=True, parent="H0_constant_cmf",
        ),
        CMFHypothesis(
            name="H2_random_parameter_cmf",
            description="Site-level random design coefficient (random CMF).",
            spec=HierarchySpec(random=(candidate_col,), controls=controls,
                               group_col=group_col, site_col=site_col),
            fit_kind="package", parent="H0_constant_cmf",
        ),
        CMFHypothesis(
            name="H3_partial_pooling_cmf",
            description="Group-level random design coefficient (partial "
                        "pooling of the CMF).",
            spec=HierarchySpec(grouped=(candidate_col,), controls=controls,
                               group_col=group_col, site_col=site_col),
            fit_kind="package", parent="H0_constant_cmf",
        ),
        CMFHypothesis(
            name="H4_two_level_cmf",
            description="Level-1 design, level-2 context, cross-level "
                        "product and a site random intercept (parameters "
                        "at both levels).",
            spec=HierarchySpec(level1=(candidate_col,), level2=level2,
                               cross=cross, controls=controls,
                               random=("const",), group_col=group_col,
                               site_col=site_col),
            fit_kind="package", parent="H3_partial_pooling_cmf",
        ),
    ]


def _package_record(hyp: CMFHypothesis, builder, df: pd.DataFrame, *,
                    y_col: str, aadt_col: str, id_col: str,
                    offset_col: str | None, R: int,
                    dispersion: int) -> dict:
    design = hyp.spec.design(df)
    manual = hyp.spec.manual_spec(builder, dispersion=dispersion)
    local_builder = type(builder)(
        df=design, y_col=y_col, aadt_col=aadt_col,
        baseline_vars=builder.baseline_vars, local_vars=builder.local_vars)
    fit = local_builder.fit_manual_cmf_model(
        id_col=id_col, manual_spec=manual, offset_col=offset_col,
        group_id_col=hyp.spec.group_col, model="nb", R=R,
    )
    params = {str(k): float(v) for k, v in fit["params"].items()}
    bse = {str(k): float(v) for k, v in fit["bse"].items()}
    if not all(np.isfinite(value) for value in params.values()):
        raise ValueError(
            "package fit returned non-finite parameters; the optimizer did "
            "not converge")
    if not np.isfinite(float(fit["summary"]["bic"])):
        raise ValueError("package fit returned a non-finite BIC")
    candidate = (next(iter(hyp.spec.level1), None)
                 or next(iter(hyp.spec.grouped or hyp.spec.random), None))
    cmf_mean = None
    if candidate is not None:
        # A fixed level-1 term is the design coefficient itself.  A random
        # or grouped term is represented by its population/group mean, unless
        # a cross-level product identifies the site-level coefficient.
        has_cross = any(left == candidate for left, _ in hyp.spec.cross)
        is_fixed = candidate in hyp.spec.level1 or has_cross
        if is_fixed and candidate in params:
            names = (candidate,)
        else:
            names = (f"mean({candidate})", f"group_mean({candidate})",
                     candidate)
        coefficient = next((params[name] for name in names
                            if name in params), None)
        if coefficient is not None:
            log_cmf = np.full(len(design), float(coefficient), dtype=float)
            for left, right in hyp.spec.cross:
                term = f"{left}__x__{right}"
                if left == candidate and term in params and right in design:
                    log_cmf = log_cmf + params[term] * design[right].to_numpy(
                        dtype=float)
            random_sd = 0.0
            if not is_fixed:
                random_sd = params.get(f"sd({candidate})",
                                       params.get(f"group_sd({candidate})",
                                                  0.0))
            try:
                from .random_distributions import mean_exponential, split_term
            except ImportError:  # loaded by path
                from metacountregressor.random_distributions import (
                    mean_exponential, split_term)
            # E[exp(b)] over the sites or groups, under the fitted distribution.
            dist = next((split_term(t)[1] for t in
                         list(hyp.spec.grouped) + list(hyp.spec.random)
                         if _term_name(t) == candidate), "normal")
            typical = mean_exponential(dist, float(coefficient), random_sd)
            cmf_mean = float(np.mean(
                np.exp(log_cmf - float(coefficient)) * typical))
    sigma = {name: value for name, value in params.items()
             if "sd(" in name}
    return {
        "kind": "package",
        "n": int(fit["summary"].get("n_obs", len(design))),
        "params": params,
        "se": bse,
        "loglik": float(fit["summary"]["loglik"]),
        "bic": float(fit["summary"]["bic"]),
        "n_params": int(len(params)),
        "cmf_mean": cmf_mean,
        "sigma": sigma,
        "manual_spec": manual,
        "status": "ok",
    }


def fit_hypotheses(
    builder,
    df: pd.DataFrame,
    hypotheses,
    *,
    y_col: str,
    aadt_col: str,
    id_col: str,
    offset_col: str | None = None,
    R: int = 200,
    dispersion: int = 0,
) -> list[dict]:
    """Fit every hypothesis, returning records with BIC and variance parts.

    A failed fit is recorded with ``status='error'`` and does not stop the
    ladder; the fixed H0/H1 fits are cheap enough to retry and the package
    fits are the ones that can be data-limited.
    """
    work = df.copy()
    if "const" not in work.columns:
        work["const"] = 1.0
    needed = {y_col, aadt_col, id_col}
    if offset_col is not None:
        needed.add(offset_col)
    for hyp in hypotheses:
        spec = hyp.spec
        needed.add(spec.group_col)
        needed.update(spec.level1)
        needed.update(spec.level2)
        needed.update(spec.controls)
        for left, right in spec.cross:
            needed.update((left, right))
        for term in (*spec.random, *spec.grouped):
            needed.add(_term_name(term))
    missing = [col for col in needed if col not in work.columns]
    if missing:
        raise ValueError(f"columns not in the dataframe: {sorted(missing)}")
    work = work.dropna(subset=list(needed))
    if work.empty:
        raise ValueError("no complete rows for the hypothesis ladder")
    records = []
    for hyp in hypotheses:
        record = {
            "name": hyp.name,
            "description": hyp.description,
            "parent": hyp.parent,
            "kind": hyp.fit_kind,
            "status": "ok",
        }
        try:
            if hyp.fit_kind == "fixed":
                fit = fit_fixed_cmf(
                    work, y_col=y_col, aadt_col=aadt_col,
                    candidate_col=next(iter(hyp.spec.level1)),
                    controls=hyp.spec.controls, offset_col=offset_col,
                    varying=hyp.varying, group_col=hyp.spec.group_col,
                    group_fixed=hyp.spec.group_fixed,
                )
                record.update(fit)
                record["cmf_mean"] = fit["cmf_sample_mean"]
                record["kind"] = "fixed"
            elif hyp.fit_kind == "package":
                record.update(_package_record(
                    hyp, builder, work, y_col=y_col, aadt_col=aadt_col,
                    id_col=id_col, offset_col=offset_col, R=R,
                    dispersion=dispersion))
            else:
                raise ValueError(
                    f"unknown fit_kind {hyp.fit_kind!r}")
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            record.update({
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:400],
                "bic": None,
                "loglik": None,
            })
        records.append(record)
    return records


def comparison_table(records) -> pd.DataFrame:
    """BIC table for a fitted ladder, with the best row marked."""
    rows = []
    for record in records:
        rows.append({
            "hypothesis": record["name"],
            "kind": record.get("kind"),
            "status": record.get("status"),
            "bic": record.get("bic"),
            "delta_bic": None,
            "n_params": record.get("n_params"),
            "cmf_mean": record.get("cmf_mean"),
            "sigma": record.get("sigma"),
            "error": record.get("error", ""),
        })
    table = pd.DataFrame(rows)
    finite = table["bic"].dropna()
    if not finite.empty:
        best = float(finite.min())
        table["delta_bic"] = table["bic"].map(
            lambda value: None if pd.isna(value) else float(value) - best)
        table["best"] = table["bic"].eq(best)
    else:
        table["best"] = False
    return table


def partial_pooling_table(
    group_levels: pd.DataFrame,
    *,
    tau: float,
    population_level: float,
    group_col: str = "group",
) -> pd.DataFrame:
    """Empirical-Bayes shrinkage of group CMFs toward the population mean.

    ``group_levels`` carries one row per group with its fixed estimate and
    standard error.  ``tau`` is the between-group SD from the partial-pooling
    fit.  The weight is ``tau^2 / (tau^2 + se^2)``: an imprecise group
    estimate moves almost all the way to the population value, a precise one
    keeps most of its own.  ``cmf_shrunk`` is the conditional CMF of a group:
    ``exp`` of the posterior mean of that group's level given its own data and
    ``tau``.  ``cmf_population`` is the CMF at the population mean coefficient,
    ``exp(population_level)``; the mean CMF over groups is
    ``exp(population_level + tau**2 / 2)``.  A group-level random effect is
    shared by every site in the group, so the group CMF, not a site CMF, is the
    conditional answer.
    """
    needed = {group_col, "n", "level", "se"}
    missing = needed - set(group_levels.columns)
    if missing:
        raise ValueError(f"group_levels is missing columns: {sorted(missing)}")
    if tau < 0:
        raise ValueError("tau must be non-negative")
    out = group_levels.copy()
    variance = float(tau) ** 2
    denominator = variance + np.square(out["se"].astype(float))
    weight = np.divide(variance, denominator,
                       out=np.zeros(len(out), dtype=float),
                       where=denominator > 0)
    out["weight"] = weight
    out["deviation"] = out["level"].astype(float) - float(population_level)
    out["shrunk_level"] = (out["weight"] * out["level"].astype(float)
                           + (1.0 - out["weight"]) * float(population_level))
    out["cmf"] = np.exp(out["level"].astype(float))
    out["cmf_shrunk"] = np.exp(out["shrunk_level"].astype(float))
    out["cmf_population"] = float(np.exp(population_level))
    return out


def group_conditional_cmf(
    group_levels: pd.DataFrame,
    *,
    tau: float,
    population_level: float,
    group=None,
    group_col: str = "group",
):
    """Conditional CMF of one group, or of every group.

    A grouped random coefficient is shared by every site in its group, so its
    conditional CMF is a property of the group.  It is ``exp`` of the
    empirical-Bayes posterior mean of the group's level, given the group's own
    fixed estimate, its standard error and the between-group SD ``tau``.  The
    CMF at the population mean coefficient is ``exp(population_level)``; the
    mean CMF over groups is ``exp(population_level + tau**2 / 2)``.

    With ``group=None`` the result is a Series indexed by ``group_col``; with a
    group value it is that group's CMF.
    """
    table = partial_pooling_table(
        group_levels, tau=tau, population_level=population_level,
        group_col=group_col,
    )
    cmfs = table.set_index(group_col)["cmf_shrunk"]
    if group is None:
        return cmfs
    return float(cmfs.loc[group])


def fit_group_levels(
    df: pd.DataFrame,
    *,
    group_col: str,
    y_col: str,
    aadt_col: str,
    candidate_col: str,
    controls=(),
    offset_col: str | None = None,
    min_n: int = 15,
    varying: bool = False,
) -> pd.DataFrame:
    """Fixed CMF within each group, for the shrinkage table."""
    rows = []
    for group, part in df.groupby(group_col, sort=False):
        if len(part) < min_n:
            continue
        if part[candidate_col].nunique(dropna=True) < 2:
            continue
        try:
            fit = fit_fixed_cmf(
                part, y_col=y_col, aadt_col=aadt_col,
                candidate_col=candidate_col, controls=controls,
                offset_col=offset_col, varying=varying,
            )
        except Exception as exc:  # noqa: BLE001 - a group can be singular
            rows.append({
                group_col: group, "n": int(len(part)),
                "level": np.nan, "se": np.nan,
                "status": f"{type(exc).__name__}: {exc}"[:160],
            })
            continue
        rows.append({
            group_col: group,
            "n": int(len(part)),
            "level": fit["level"],
            "se": fit["level_se"],
            "status": "ok",
        })
    return pd.DataFrame(rows)
