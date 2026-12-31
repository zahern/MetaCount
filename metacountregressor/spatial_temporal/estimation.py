"""Family estimator adapters for compiled spatial-temporal designs (issue #67).

Each adapter consumes a :class:`~.compiler.CompiledDesign` -- the design
matrix and its *typed* offset -- and fits one model family by maximum
likelihood with statsmodels (the same library used by
:mod:`metacountregressor.nested_validation`, so likelihoods and NB2
dispersion agree across the package):

* ``poisson`` -- log link; log exposure and identity offsets.
* ``nb2``     -- negative binomial, ``Var = mu + alpha * mu**2``.
* ``nb1``     -- negative binomial, ``Var = mu * (1 + alpha)``.
* ``gaussian``-- identity link; identity offsets only.

Capabilities are declared per family (:data:`FAMILY_CAPABILITIES`) using the
specification's capability tokens, so an incompatible specification is
rejected *before* anything is estimated. No adapter implements stochastic
AR1/CAR dependence, so specifications that declare it are rejected rather than
fitted as if independent.

:class:`FittedSpatialTemporalModel` keeps the frozen compiler, coefficients,
covariance and fit statistics; it produces segment-time predictions (also at a
forecast issue time, through the compiler's leakage guard), coefficient and
term-group inference (joint Wald tests from :mod:`metacountregressor.significance`),
and a pure-JSON state for reproducible reloads.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm

from ..significance import Candidate, Term, joint_wald_test
from .compiler import CompiledDesign, SpatialTemporalCompiler
from .specification import (
    EVENT_COVARIATES,
    EVENT_RELATIVE_TIME,
    EVENT_WINDOWS,
    IDENTITY_OFFSET,
    INTERACTIONS,
    LOG_EXPOSURE,
    SPATIAL_FIXED_EFFECTS,
    TEMPORAL_CYCLIC,
    TEMPORAL_HARMONICS,
    TEMPORAL_TREND,
    EstimatorCapabilities,
    SpatialTemporalSpec,
    SpecificationError,
    UnsupportedCapabilityError,
)

__all__ = [
    "FAMILIES",
    "FAMILY_CAPABILITIES",
    "EstimationError",
    "FittedSpatialTemporalModel",
    "check_family_capabilities",
    "fit_spatial_temporal",
]

_DETERMINISTIC = frozenset({
    SPATIAL_FIXED_EFFECTS, TEMPORAL_TREND, TEMPORAL_CYCLIC, TEMPORAL_HARMONICS,
    EVENT_WINDOWS, EVENT_RELATIVE_TIME, EVENT_COVARIATES, INTERACTIONS,
})

#: Capabilities implemented by each family adapter. Stochastic dependence
#: (``dependence:ar1`` / ``dependence:car``) is implemented by none of them.
FAMILY_CAPABILITIES = {
    "poisson": EstimatorCapabilities(
        name="spatial_temporal_poisson",
        supported=_DETERMINISTIC | {LOG_EXPOSURE, IDENTITY_OFFSET}),
    "nb2": EstimatorCapabilities(
        name="spatial_temporal_nb2",
        supported=_DETERMINISTIC | {LOG_EXPOSURE, IDENTITY_OFFSET}),
    "nb1": EstimatorCapabilities(
        name="spatial_temporal_nb1",
        supported=_DETERMINISTIC | {LOG_EXPOSURE, IDENTITY_OFFSET}),
    "gaussian": EstimatorCapabilities(
        name="spatial_temporal_gaussian",
        supported=_DETERMINISTIC | {IDENTITY_OFFSET}),
}
FAMILIES = tuple(FAMILY_CAPABILITIES)
_COUNT_FAMILIES = ("poisson", "nb2", "nb1")
_LINK = {"poisson": "log", "nb2": "log", "nb1": "log", "gaussian": "identity"}
_STATE_FORMAT = "metacountregressor.spatial_temporal.fitted_model"
_STATE_VERSION = 1


class EstimationError(RuntimeError):
    """A spatial-temporal model could not be estimated reliably."""


def check_family_capabilities(spec: SpatialTemporalSpec, family: str) -> None:
    """Raise :class:`UnsupportedCapabilityError` unless ``family`` can fit ``spec``."""
    family = _family(family)
    report = spec.capability_report(FAMILY_CAPABILITIES[family])
    if report["missing"]:
        raise UnsupportedCapabilityError(
            f"family {family!r} cannot fit this specification; unsupported: "
            + ", ".join(report["missing"]))


def _family(family: str) -> str:
    fam = str(family).strip().lower()
    if fam not in FAMILY_CAPABILITIES:
        raise SpecificationError(f"family must be one of {FAMILIES}; got {family!r}")
    return fam


def _logpmf(family: str, y: np.ndarray, mu: np.ndarray, alpha: Optional[float],
            sigma: Optional[float]) -> np.ndarray:
    if family == "poisson":
        return y * np.log(mu) - mu - gammaln(y + 1.0)
    if family == "nb2":
        r = 1.0 / alpha
        return (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    if family == "nb1":
        r = mu / alpha                       # Var = mu (1 + alpha)
        return (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                + r * np.log(1.0 / (1.0 + alpha)) + y * np.log(alpha / (1.0 + alpha)))
    return norm.logpdf(y, loc=mu, scale=sigma)


# ----------------------------------------------------------------------
# fitted model
# ----------------------------------------------------------------------
@dataclass
class FittedSpatialTemporalModel:
    """A fitted spatial-temporal model (frozen compiler + parameters)."""

    compiler: SpatialTemporalCompiler
    family: str
    y_col: str
    coefficients: pd.Series
    covariance: pd.DataFrame
    dispersion: Optional[float]            # NB alpha
    sigma: Optional[float]                 # Gaussian residual SD
    loglik: float
    nobs: int
    converged: bool
    iterations: Optional[int] = None
    groups: Mapping[str, tuple] = field(default_factory=dict)
    column_info: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    dispersion_at_boundary: bool = False

    # -- fit statistics -----------------------------------------------------
    @property
    def n_params(self) -> int:
        extra = 1 if (self.dispersion is not None or self.sigma is not None) else 0
        return int(len(self.coefficients) + extra)

    @property
    def bic(self) -> float:
        return float(-2.0 * self.loglik + self.n_params * math.log(self.nobs))

    @property
    def aic(self) -> float:
        return float(-2.0 * self.loglik + 2.0 * self.n_params)

    @property
    def link(self) -> str:
        return _LINK[self.family]

    @property
    def standard_errors(self) -> pd.Series:
        var = np.diag(self.covariance.to_numpy(dtype=float))
        return pd.Series(np.sqrt(np.where(var > 0, var, np.nan)),
                         index=self.coefficients.index, name="std_err")

    def summary(self) -> pd.DataFrame:
        """Coefficient table: estimate, SE, z, two-sided Wald p, provenance."""
        est = self.coefficients
        se = self.standard_errors
        with np.errstate(divide="ignore", invalid="ignore"):
            z = est / se
        p = pd.Series(2.0 * norm.sf(np.abs(z.to_numpy(dtype=float))), index=est.index)
        prov = pd.Series({c: self.column_info.get(c, {}).get("provenance") for c in est.index})
        group = pd.Series({c: self.column_info.get(c, {}).get("group") for c in est.index})
        out = pd.DataFrame({"estimate": est, "std_err": se, "z": z, "p_value": p,
                            "group": group, "provenance": prov})
        out.attrs.update({"family": self.family, "loglik": self.loglik, "bic": self.bic,
                          "aic": self.aic, "nobs": self.nobs, "dispersion": self.dispersion,
                          "sigma": self.sigma, "converged": self.converged,
                          "dispersion_at_boundary": self.dispersion_at_boundary,
                          "inference_scope": "exploratory"})
        return out

    # -- inference ----------------------------------------------------------
    def term_tests(self) -> pd.DataFrame:
        """Joint Wald test per parameter group (e.g. all hour-of-day levels)."""
        rows = []
        names = list(self.coefficients.index)
        cov = self.covariance.to_numpy(dtype=float)
        for group, cols in self.groups.items():
            cols = [c for c in cols if c in names]
            if not cols or group == "intercept":
                continue
            res = joint_wald_test(cols, self.coefficients.to_numpy(dtype=float), cov,
                                  parameter_names=names)
            rows.append({"group": group, "df": res.df, "statistic": res.statistic,
                         "p_value": res.p_value, "available": res.available,
                         "reason": res.reason})
        return pd.DataFrame(rows, columns=["group", "df", "statistic", "p_value",
                                           "available", "reason"])

    def to_candidate(self, candidate_id: str) -> Candidate:
        """A :class:`metacountregressor.significance.Candidate` with one
        required :class:`Term` per parameter group (joint Wald p-value) and the
        main-effect hierarchy for interaction groups."""
        tests = self.term_tests().set_index("group")
        terms = []
        for group, cols in self.groups.items():
            if group == "intercept" or group not in tests.index:
                continue
            row = tests.loc[group]
            lower = ()
            if group.startswith("interaction:"):
                info = self.column_info.get(cols[0], {})
                lower = tuple(self._group_of_term(t) for t in info.get("terms", ()))
                lower = tuple(g for g in lower if g)
            terms.append(Term(
                name=group, estimate=float("nan"), p_value=float(row["p_value"]),
                kind="term_group", required=True, available=bool(row["available"]),
                reason=str(row["reason"] or ""), components=tuple(cols),
                lower_order_terms=lower,
                metadata={"df": int(row["df"]), "statistic": float(row["statistic"])}))
        return Candidate(id=candidate_id, bic=self.bic, terms=tuple(terms),
                         estimates={k: float(v) for k, v in self.coefficients.items()},
                         covariance=self.covariance.to_numpy(dtype=float),
                         parameter_names=tuple(self.coefficients.index),
                         metadata={"family": self.family, "nobs": self.nobs,
                                   "converged": self.converged})

    def _group_of_term(self, term: str) -> Optional[str]:
        for g, cols in self.groups.items():
            for c in cols:
                info = self.column_info.get(c, {})
                if info.get("source") == term or g.endswith(f":{term}") or \
                        info.get("window") == term:
                    return g
        return None

    # -- prediction ---------------------------------------------------------
    def linear_predictor(self, design: CompiledDesign) -> np.ndarray:
        if tuple(design.columns) != tuple(self.coefficients.index):
            raise SpecificationError("design columns do not match the fitted coefficients")
        eta = design.X @ self.coefficients.to_numpy(dtype=float)
        off = design.linear_offset(self.link)
        return eta if off is None else eta + off

    def predict(self, frame: pd.DataFrame, **transform_kwargs) -> pd.DataFrame:
        """Segment-time predictions for ``frame``.

        Rows are compiled with the frozen mapping (``transform_kwargs`` are
        passed on, e.g. ``forecast_issue_time`` and ``provenance`` for an
        issue-time forecast). Returns the row identity columns, the expected
        value ``mu`` and the model variance, indexed like the input rows.
        """
        design = self.compiler.transform(frame, **transform_kwargs)
        eta = self.linear_predictor(design)
        mu = np.exp(np.clip(eta, -30.0, 30.0)) if self.link == "log" else eta
        if self.family == "poisson":
            var = mu
        elif self.family == "nb2":
            var = mu + self.dispersion * mu ** 2
        elif self.family == "nb1":
            var = mu * (1.0 + self.dispersion)
        else:
            var = np.full_like(mu, self.sigma ** 2)
        out = design.keys.copy()
        out.index = pd.Index(design.row_index)
        out["mu"] = mu
        out["variance"] = var
        out.attrs["schema_fingerprint"] = design.schema_fingerprint
        if "issue_time" in design.diagnostics:
            out.attrs["issue_time"] = dict(design.diagnostics["issue_time"])
        return out

    def score(self, frame: pd.DataFrame, **transform_kwargs) -> dict:
        """Out-of-sample log-likelihood, RMSE and MAE on ``frame``."""
        pred = self.predict(frame, **transform_kwargs)
        y = pd.to_numeric(frame.loc[pred.index, self.y_col], errors="coerce").to_numpy(float)
        if not np.isfinite(y).all():
            raise SpecificationError(f"response {self.y_col!r} has non-finite values")
        mu = pred["mu"].to_numpy(float)
        ll = _logpmf(self.family, y, np.maximum(mu, 1e-300) if self.link == "log" else mu,
                     self.dispersion, self.sigma)
        return {"n": int(len(y)), "loglik": float(ll.sum()),
                "mean_loglik": float(ll.mean()),
                "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
                "mae": float(np.mean(np.abs(y - mu)))}

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict:
        state = {
            "format": _STATE_FORMAT, "format_version": _STATE_VERSION,
            "family": self.family, "y_col": self.y_col,
            "compiler": self.compiler.to_dict(),
            "columns": list(self.coefficients.index),
            "coefficients": [float(v) for v in self.coefficients],
            "covariance": self.covariance.to_numpy(dtype=float).tolist(),
            "dispersion": self.dispersion, "sigma": self.sigma,
            "loglik": self.loglik, "nobs": self.nobs, "converged": self.converged,
            "iterations": self.iterations,
            "dispersion_at_boundary": self.dispersion_at_boundary,
        }
        json.dumps(state, allow_nan=True)
        return state

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "FittedSpatialTemporalModel":
        if state.get("format") != _STATE_FORMAT or state.get("format_version") != _STATE_VERSION:
            raise SpecificationError("not a supported fitted spatial-temporal model state")
        compiler = SpatialTemporalCompiler.from_dict(state["compiler"])
        cols = list(state["columns"])
        if cols != list(compiler.columns_):
            raise SpecificationError("model coefficients do not match the compiler columns")
        info = compiler.schema_["column_info"]
        groups: dict = {}
        for c in cols:
            groups.setdefault(info[c]["group"], []).append(c)
        return cls(compiler=compiler, family=state["family"], y_col=state["y_col"],
                   coefficients=pd.Series(state["coefficients"], index=cols, name="coefficient"),
                   covariance=pd.DataFrame(state["covariance"], index=cols, columns=cols),
                   dispersion=state["dispersion"], sigma=state["sigma"],
                   loglik=float(state["loglik"]), nobs=int(state["nobs"]),
                   converged=bool(state["converged"]), iterations=state.get("iterations"),
                   dispersion_at_boundary=bool(state.get("dispersion_at_boundary", False)),
                   groups={g: tuple(v) for g, v in groups.items()},
                   column_info={c: dict(info[c]) for c in cols})

    @classmethod
    def from_json(cls, text: str) -> "FittedSpatialTemporalModel":
        return cls.from_dict(json.loads(text))


# ----------------------------------------------------------------------
# fitting
# ----------------------------------------------------------------------
def fit_spatial_temporal(spec: SpatialTemporalSpec, frame: pd.DataFrame, y_col: str,
                         family: str = "poisson", *, compiler: Optional[SpatialTemporalCompiler] = None,
                         maxiter: int = 500, **compiler_kwargs) -> FittedSpatialTemporalModel:
    """Compile ``frame`` with ``spec`` and fit ``family`` by maximum likelihood.

    Capabilities are checked first: an incompatible specification raises
    :class:`UnsupportedCapabilityError` without fitting anything. A fit that
    does not converge, or returns non-finite parameters, raises
    :class:`EstimationError`.
    """
    import statsmodels.api as sm

    family = _family(family)
    check_family_capabilities(spec, family)
    if y_col not in frame.columns:
        raise SpecificationError(f"response column {y_col!r} is not in the frame")
    comp = compiler if compiler is not None else SpatialTemporalCompiler(spec, **compiler_kwargs)
    design = comp.compile(frame) if comp.columns_ is None else comp.transform(frame)
    y = pd.to_numeric(frame.loc[list(design.row_index), y_col], errors="coerce").to_numpy(float)
    if not np.isfinite(y).all():
        raise SpecificationError(f"response {y_col!r} has missing or non-numeric values")
    if family in _COUNT_FAMILIES and ((y < 0).any() or not np.allclose(y, np.round(y))):
        raise SpecificationError(f"family {family!r} needs non-negative integer counts")
    X = np.asarray(design.X, dtype=float)
    if X.shape[1] == 0:
        raise SpecificationError("the compiled design has no columns")
    offset = design.linear_offset(_LINK[family])
    off = np.zeros(len(y)) if offset is None else offset
    cols = list(design.columns)

    pois = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if family == "poisson":
                res = sm.Poisson(y, X, offset=off).fit(disp=False, maxiter=maxiter)
            elif family in ("nb2", "nb1"):
                # start from the Poisson estimates (robust near alpha -> 0)
                pois = sm.Poisson(y, X, offset=off).fit(disp=False, maxiter=maxiter)
                start = np.append(np.asarray(pois.params, dtype=float), 0.1)
                res = sm.NegativeBinomial(y, X, loglike_method=family, offset=off).fit(
                    start_params=start, disp=False, maxiter=maxiter)
            else:
                res = sm.OLS(y - off, X).fit()
        except Exception as exc:   # numerical failure
            raise EstimationError(f"{family} fit failed: {exc}") from exc

    params = np.asarray(res.params, dtype=float)
    if not np.isfinite(params).all():
        raise EstimationError(f"{family} fit returned non-finite parameters")
    retvals = getattr(res, "mle_retvals", {}) or {}
    converged = bool(retvals.get("converged", True))
    k = len(cols)
    boundary = False
    if family in ("nb2", "nb1") and 0 < float(params[k]) < 1e-3:
        # Equidispersed data: alpha -> 0 and log(alpha) -> -inf, so the
        # optimiser cannot formally converge. This is a boundary estimate of
        # the dispersion (NB collapses to Poisson), not a failed fit.
        boundary = True
    elif not converged:
        raise EstimationError(f"{family} fit did not converge")
    if boundary:
        # NB has collapsed to Poisson: the Poisson information matrix is the
        # coefficient covariance (statsmodels gives none for this fit)
        cov_full = np.asarray(pois.cov_params(), dtype=float)
    else:
        try:
            cov_full = np.asarray(res.cov_params(), dtype=float)
        except ValueError:
            try:
                H = np.asarray(res.model.hessian(params), dtype=float)
                cov_full = np.linalg.inv(-H)
            except (np.linalg.LinAlgError, ValueError) as exc:
                raise EstimationError(
                    f"{family} fit has no usable covariance (singular information)") from exc
    if not np.isfinite(np.diag(cov_full)[:k]).all():
        raise EstimationError(f"{family} fit has a non-finite covariance")
    beta, cov = params[:k], cov_full[:k, :k]
    dispersion = sigma = None
    if family in ("nb2", "nb1"):
        dispersion = float(params[k])
        if not dispersion > 0:
            raise EstimationError(f"{family} dispersion estimate {dispersion} is not positive")
    eta = X @ beta + off
    if family == "gaussian":
        resid = y - eta
        sigma = float(np.sqrt(np.mean(resid ** 2)))         # MLE scale
        mu = eta
    else:
        mu = np.exp(np.clip(eta, -30.0, 30.0))
    loglik = float(np.sum(_logpmf(family, y, mu, dispersion, sigma)))
    if not np.isfinite(loglik):
        raise EstimationError(f"{family} fit produced a non-finite log-likelihood")
    return FittedSpatialTemporalModel(
        compiler=comp, family=family, y_col=y_col,
        coefficients=pd.Series(beta, index=cols, name="coefficient"),
        covariance=pd.DataFrame(cov, index=cols, columns=cols),
        dispersion=dispersion, sigma=sigma, loglik=loglik, nobs=int(len(y)),
        converged=converged, iterations=retvals.get("iterations"),
        groups={g: tuple(v) for g, v in design.groups.items()},
        column_info={c: dict(design.column_info[c]) for c in cols},
        dispersion_at_boundary=boundary)
