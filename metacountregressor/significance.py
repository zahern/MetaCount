"""Significance-aware candidate ranking and Wald inference helpers.

The search objectives rank many candidate specifications.  A BIC ranking is
blind to whether the estimated coefficients are distinguishable from zero, and
a hard significance gate can silently rank a candidate with missing inference
above a fully identified one.  This module keeps that policy explicit:

* :class:`RankingPolicy` selects ``bic`` (the default and backward-compatible
  mode), ``significance_constrained`` (required terms must be significant and
  available), or ``significance_penalized`` (BIC plus a penalty per
  insignificant or unavailable required term).
* :class:`Candidate` and :class:`Term` describe a fitted specification and its
  coefficient-level inference.
* :func:`evaluate`, :func:`rank`, and :func:`winner` apply the policy.

P-values are *exploratory* when computed on candidates during a search.  They
must not be reported as post-selection inference for the winning model; refit
the selected specification before making final claims.  Boundary variance
parameters are never tested with an ordinary Wald p-value.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import chi2, norm

POST_SELECTION_NOTE = (
    "P-values come from the same data that selected the specification, so they "
    "are exploratory: they ignore the search and are typically too small. "
    "Confirm selected terms on data the search did not use."
)

RANKING_MODES = ("bic", "significance_constrained", "significance_penalized")

_BOUNDARY_KINDS = frozenset(
    {
        "sd",
        "variance",
        "random_sd",
        "group_sd",
        "chol_diag",
        "boundary",
    }
)
_EXCLUDED_FROM_REQUIRED = frozenset({"log_theta", "log_alpha", "dispersion"})


def is_boundary_term_name(name: Any) -> bool:
    """True for random-effect SD names (including diagonal Cholesky terms).

    Off-diagonal Cholesky loadings are ordinary unbounded covariance
    parameters, not boundary SDs, and remain eligible for standard inference.
    """

    text = str(name)
    if text.startswith("sigma_") or text.startswith("sd(") or text.startswith("group_sd("):
        return True
    if text.startswith("chol(") and text.endswith(")"):
        inside = text[5:-1].split(",")
        return len(inside) == 2 and inside[0].strip() == inside[1].strip()
    return False


def is_excluded_term_name(name: Any) -> bool:
    """Terms not required to pass the coefficient significance screen."""

    text = str(name)
    return text in _EXCLUDED_FROM_REQUIRED or is_boundary_term_name(text)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def normal_wald_pvalue(estimate: Any, standard_error: Any) -> float:
    """Two-sided normal Wald p-value, or ``nan`` when inference is invalid.

    ``p = 2 * norm.sf(abs(estimate / se))``.  A zero, negative, or non-finite
    standard error has no usable Wald statistic: returning ``nan`` keeps the
    caller from inventing ``p = 1`` or ``p = 0``.
    """

    est = _as_float(estimate)
    se = _as_float(standard_error)
    if not (np.isfinite(est) and np.isfinite(se)) or se <= 0.0:
        return float("nan")
    return float(2.0 * norm.sf(abs(est / se)))


def boundary_lrt_pvalue(likelihood_ratio: Any) -> float:
    """Boundary-aware p-value for one variance component at zero.

    The null lies on the boundary of ``sigma >= 0``, so the likelihood-ratio
    statistic follows the 50:50 mixture ``0.5 * chi2_0 + 0.5 * chi2_1``.
    """

    lr = _as_float(likelihood_ratio)
    if not np.isfinite(lr) or lr <= 0.0:
        return 0.5
    return float(0.5 * chi2.sf(lr, 1))


@dataclass
class Term:
    """One reported coefficient or variance term in a fitted candidate."""

    name: str
    estimate: float = float("nan")
    se: float = float("nan")
    p_value: Optional[float] = float("nan")
    kind: str = "coefficient"
    required: bool = True
    boundary: bool = False
    boundary_lr: Optional[float] = None
    available: bool = True
    reason: str = ""
    active: bool = True
    components: tuple[str, ...] = ()
    lower_order_terms: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.components = tuple(str(c) for c in (self.components or ()))
        self.lower_order_terms = tuple(
            str(c) for c in (self.lower_order_terms or ())
        )
        if not isinstance(self.metadata, dict):
            self.metadata = dict(self.metadata or {})

    @property
    def is_boundary(self) -> bool:
        return bool(self.boundary or self.kind in _BOUNDARY_KINDS)

    @property
    def effective_p_value(self) -> float:
        return _as_float(self.p_value)


@dataclass
class Candidate:
    """A fitted candidate specification and its inference terms."""

    id: str
    bic: float = float("nan")
    terms: tuple[Term, ...] = ()
    refit_ok: Optional[bool] = None
    estimates: dict[str, float] = field(default_factory=dict)
    covariance: Optional[np.ndarray] = None
    parameter_names: tuple[str, ...] = ()
    inference_scope: str = "exploratory"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Penalty a search already charges in ``bic`` mode (the CMF searches charge
    # 5 per insignificant term).  Kept apart from ``bic`` so that ``bic`` is
    # always the information criterion itself.
    legacy_penalty: float = 0.0

    def __post_init__(self) -> None:
        self.id = str(self.id)
        self.legacy_penalty = float(self.legacy_penalty)
        self.terms = tuple(self.terms or ())
        self.parameter_names = tuple(str(n) for n in (self.parameter_names or ()))
        self.inference_scope = str(self.inference_scope or "exploratory")
        if not isinstance(self.estimates, dict):
            self.estimates = dict(self.estimates or {})
        if not isinstance(self.metadata, dict):
            self.metadata = dict(self.metadata or {})


@dataclass(frozen=True)
class RankingPolicy:
    """Selection policy for candidate ranking.

    Parameters
    ----------
    mode
        ``"bic"`` (default), ``"significance_constrained"``, or
        ``"significance_penalized"``.
    alpha
        Significance level for required terms.
    penalty_per_term
        Penalty added to BIC per insignificant required term in penalized mode.
    penalty_unavailable
        Penalty per unavailable required term.  Defaults to
        ``penalty_per_term``.
    penalty_hierarchy
        Penalty per missing lower-order term in penalized mode.  Defaults to
        ``penalty_per_term``.
    require_refit
        When true, final selection requires ``Candidate.refit_ok is True``.
    exempt_terms
        Names of terms that are never screened, for example
        ``("alpha0", "beta0")``.  The p-value of an intercept depends on the
        units of the covariates (AADT in vehicles or in thousands), so
        screening it changes the ranking of statistically identical models.
        Empty by default, which keeps the historical screen.
    """

    mode: str = "bic"
    alpha: float = 0.05
    penalty_per_term: float = 5.0
    penalty_unavailable: Optional[float] = None
    penalty_hierarchy: Optional[float] = None
    require_refit: bool = False
    exempt_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        exempt = self.exempt_terms
        exempt = (exempt,) if isinstance(exempt, str) else tuple(exempt or ())
        object.__setattr__(self, "exempt_terms", tuple(str(n) for n in exempt))
        mode = str(self.mode).strip().lower()
        if mode not in RANKING_MODES:
            raise ValueError(
                f"Unknown ranking mode {self.mode!r}; choose one of "
                f"{RANKING_MODES}."
            )
        object.__setattr__(self, "mode", mode)
        alpha = float(self.alpha)
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1.")
        object.__setattr__(self, "alpha", alpha)
        for name in ("penalty_per_term", "penalty_unavailable", "penalty_hierarchy"):
            value = getattr(self, name)
            if value is not None:
                value = float(value)
                if not np.isfinite(value) or value < 0.0:
                    raise ValueError(f"{name} must be finite and non-negative.")
                object.__setattr__(self, name, value)

    @property
    def unavailable_penalty(self) -> float:
        return (
            float(self.penalty_per_term)
            if self.penalty_unavailable is None
            else float(self.penalty_unavailable)
        )

    @property
    def hierarchy_penalty(self) -> float:
        return (
            float(self.penalty_per_term)
            if self.penalty_hierarchy is None
            else float(self.penalty_hierarchy)
        )


def coerce_ranking_policy(value: Any = None) -> RankingPolicy:
    """Accept a policy object, a mode name, a mapping, or ``None``."""

    if value is None:
        return RankingPolicy()
    if isinstance(value, RankingPolicy):
        return value
    if isinstance(value, str):
        return RankingPolicy(mode=value)
    if isinstance(value, Mapping):
        return RankingPolicy(**dict(value))
    raise TypeError(
        "ranking_policy must be a RankingPolicy, mode name, mapping, or None."
    )


@dataclass(frozen=True)
class JointWaldResult:
    """Result of a joint Wald test over several coefficients."""

    statistic: float
    df: int
    p_value: float
    available: bool
    reason: str = ""

    @property
    def unavailable(self) -> bool:
        return not self.available


@dataclass
class InferenceResult:
    """Coefficient inference from a validated covariance or Hessian."""

    names: tuple[str, ...]
    estimates: np.ndarray
    standard_errors: np.ndarray
    p_values: np.ndarray
    available: np.ndarray
    reasons: tuple[str, ...]
    covariance: Optional[np.ndarray]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_terms(
        self,
        *,
        required_names: Optional[Iterable[str]] = None,
        boundary_names: Iterable[str] = (),
        excluded_names: Iterable[str] = (),
        kinds: Optional[Mapping[str, str]] = None,
    ) -> tuple[Term, ...]:
        """Convert the result to ranking terms.

        Boundary and excluded terms are not required.  Unavailable terms keep
        ``p_value = nan`` so ranking never mistakes them for evidence.
        """

        boundary = {str(n) for n in (boundary_names or ())}
        excluded = {str(n) for n in (excluded_names or ())}
        required = (
            {str(n) for n in required_names}
            if required_names is not None
            else {n for n in self.names if n not in boundary and n not in excluded}
        )
        kind_map = dict(kinds or {})
        terms: list[Term] = []
        for i, name in enumerate(self.names):
            avail = bool(self.available[i])
            reason = self.reasons[i] if i < len(self.reasons) else ""
            is_boundary = name in boundary
            kind = kind_map.get(name)
            if kind is None:
                kind = "sd" if is_boundary else "coefficient"
            terms.append(
                Term(
                    name=name,
                    estimate=float(self.estimates[i]),
                    se=float(self.standard_errors[i]),
                    p_value=(float(self.p_values[i]) if avail else float("nan")),
                    kind=kind,
                    required=(name in required),
                    boundary=is_boundary,
                    available=avail,
                    reason=reason,
                )
            )
        return tuple(terms)


def covariance_from_hessian(
    hessian: Any,
    *,
    expected_sign: str = "positive",
    eig_tol: float = 1e-10,
    max_condition: float = 1e12,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Invert a Hessian only when its curvature is usable.

    ``hessian`` defaults to the Hessian of a negative log-likelihood, so a
    positive-definite matrix is expected.  Curvature is checked after scaling
    by the square root of its diagonal (so parameters on different units do
    not manufacture a false conditioning failure).  A wrong sign, a
    non-finite or asymmetric matrix, a non-positive eigenvalue, or an
    ill-conditioned curvature returns ``(None, diagnostics)`` rather than a
    pseudo-inverse that would produce invented standard errors.
    """

    diag: dict[str, Any] = {
        "available": False,
        "reason": "",
        "condition_number": float("inf"),
        "min_eigenvalue": float("nan"),
        "max_eigenvalue": float("nan"),
        "n_negative_eigenvalues": 0,
        "method": "scaled_positive_eigenspace",
    }
    try:
        H = np.asarray(hessian, dtype=float)
    except (TypeError, ValueError) as exc:
        diag["reason"] = f"hessian not numeric: {exc}"
        return None, diag
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        diag["reason"] = f"hessian must be square and non-empty, got {H.shape}"
        return None, diag
    if not np.isfinite(H).all():
        diag["reason"] = "hessian contains non-finite values"
        return None, diag
    scale_check = max(float(np.max(np.abs(H))), 1.0)
    asymmetry = float(np.max(np.abs(H - H.T))) / scale_check
    if asymmetry > 1e-6:
        diag["reason"] = f"hessian is not symmetric (asymmetry={asymmetry:.3g})"
        return None, diag
    H = 0.5 * (H + H.T)
    sign = str(expected_sign).lower()
    if sign == "negative":
        H = -H
    elif sign == "auto":
        if float(np.trace(H)) < 0.0:
            H = -H
    elif sign != "positive":
        diag["reason"] = f"expected_sign must be positive, negative, or auto, got {expected_sign!r}"
        return None, diag

    diagonal = np.diag(H)
    curvature = np.sqrt(np.maximum(np.abs(diagonal), 1e-12))
    normalised = H / np.outer(curvature, curvature)
    try:
        eigvals, eigvecs = np.linalg.eigh(normalised)
    except np.linalg.LinAlgError as exc:
        diag["reason"] = f"hessian eigendecomposition failed: {exc}"
        return None, diag
    max_abs = float(np.max(np.abs(eigvals)))
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        diag["reason"] = "hessian is zero"
        return None, diag
    tolerance = max(float(eig_tol), max_abs * 1e-10)
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    n_negative = int(np.sum(eigvals < -tolerance))
    diag["min_eigenvalue"] = min_eig
    diag["max_eigenvalue"] = max_eig
    diag["n_negative_eigenvalues"] = n_negative
    if min_eig <= tolerance:
        if n_negative:
            diag["reason"] = (
                f"hessian is not positive definite ({n_negative} negative "
                f"eigenvalue(s), min={min_eig:.3g})"
            )
        else:
            diag["reason"] = f"hessian is singular or near-singular (min={min_eig:.3g})"
        return None, diag
    condition = float(max_eig / min_eig)
    diag["condition_number"] = condition
    if condition > float(max_condition):
        diag["reason"] = (
            f"hessian is ill-conditioned (condition={condition:.3g} > "
            f"{max_condition:.3g})"
        )
        return None, diag
    inverse_normalised = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    covariance = inverse_normalised / np.outer(curvature, curvature)
    covariance = 0.5 * (covariance + covariance.T)
    if not np.isfinite(covariance).all():
        diag["reason"] = "hessian inverse contains non-finite values"
        return None, diag
    diag["available"] = True
    diag["reason"] = ""
    return covariance, diag


def _covariance_alignment(
    covariance: Any,
    names: Sequence[str],
) -> tuple[Optional[np.ndarray], Optional[str]]:
    try:
        cov = np.asarray(covariance, dtype=float)
    except (TypeError, ValueError) as exc:
        return None, f"covariance not numeric: {exc}"
    n = len(names)
    if cov.ndim != 2 or cov.shape != (n, n):
        return None, f"covariance shape {cov.shape} does not match {n} parameters"
    if not np.isfinite(cov).all():
        return None, "covariance contains non-finite values"
    if float(np.max(np.abs(cov - cov.T))) > 1e-8 * max(
        float(np.max(np.abs(cov))), 1.0
    ):
        return None, "covariance is not symmetric"
    return 0.5 * (cov + cov.T), None


def inference_from_covariance(
    estimates: Any,
    covariance: Any,
    names: Sequence[str],
    *,
    boundary_names: Iterable[str] = (),
    converged: bool = True,
) -> InferenceResult:
    """Wald inference from a covariance matrix and reported estimates.

    ``names`` order defines the covariance rows/columns.  A zero or negative
    diagonal variance, a non-finite estimate, or a boundary term receives a
    ``nan`` p-value and ``available=False`` for that term rather than an
    invented result.
    """

    names_t = tuple(str(n) for n in names)
    try:
        est = np.asarray(estimates, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        est = np.full(len(names_t), np.nan)
    n = len(names_t)
    boundary = {str(n) for n in (boundary_names or ())}
    if est.size != n:
        m = max(n, int(est.size))
        out_names = names_t + tuple(f"term_{i}" for i in range(n, m))
        out_est = np.full(m, np.nan)
        out_est[: est.size] = est
        reason = f"estimate vector length {est.size} does not match {n} names"
        return InferenceResult(
            names=out_names,
            estimates=out_est,
            standard_errors=np.full(m, np.nan),
            p_values=np.full(m, np.nan),
            available=np.zeros(m, dtype=bool),
            reasons=tuple(reason for _ in range(m)),
            covariance=None,
            diagnostics={"available": False, "reason": reason},
        )
    if not converged:
        reasons = tuple("optimizer did not converge" for _ in range(n))
        return InferenceResult(
            names=names_t,
            estimates=est,
            standard_errors=np.full(n, np.nan),
            p_values=np.full(n, np.nan),
            available=np.zeros(n, dtype=bool),
            reasons=reasons,
            covariance=None,
            diagnostics={"available": False, "reason": "optimizer did not converge"},
        )
    cov, reason = _covariance_alignment(covariance, names_t)
    if cov is None:
        reasons = tuple(reason or "covariance is unavailable" for _ in range(n))
        return InferenceResult(
            names=names_t,
            estimates=est,
            standard_errors=np.full(n, np.nan),
            p_values=np.full(n, np.nan),
            available=np.zeros(n, dtype=bool),
            reasons=reasons,
            covariance=None,
            diagnostics={"available": False, "reason": reason},
        )
    diag_cov = np.diag(cov)
    se = np.full(n, np.nan)
    available = np.zeros(n, dtype=bool)
    p_values = np.full(n, np.nan)
    reasons = [""] * n
    for i, name in enumerate(names_t):
        if name in boundary:
            reasons[i] = "boundary variance: ordinary Wald inference unavailable"
            continue
        variance = float(diag_cov[i])
        if not np.isfinite(variance) or variance <= 0.0:
            reasons[i] = (
                "zero or negative variance"
                if np.isfinite(variance)
                else "non-finite variance"
            )
            continue
        se_i = float(np.sqrt(variance))
        if not np.isfinite(se_i) or se_i <= 0.0 or not np.isfinite(est[i]):
            reasons[i] = "non-finite estimate or standard error"
            continue
        se[i] = se_i
        p = normal_wald_pvalue(est[i], se_i)
        if not np.isfinite(p):
            reasons[i] = "Wald p-value unavailable"
            continue
        p_values[i] = p
        available[i] = True
    return InferenceResult(
        names=names_t,
        estimates=est,
        standard_errors=se,
        p_values=p_values,
        available=available,
        reasons=tuple(reasons),
        covariance=cov,
        diagnostics={
            "available": True,
            "method": "wald_covariance",
            "n_available": int(available.sum()),
        },
    )


def inference_from_hessian(
    hessian: Any,
    estimates: Any,
    names: Sequence[str],
    *,
    raw_names: Optional[Sequence[str]] = None,
    expected_sign: str = "positive",
    eig_tol: float = 1e-10,
    max_condition: float = 1e12,
    jacobian: Any = None,
    converged: bool = True,
    boundary_names: Iterable[str] = (),
) -> InferenceResult:
    """Wald inference from a Hessian, with optional delta-method transform.

    Parameters are validated before any p-value is produced: the optimizer
    must have converged, the Hessian must have the expected sign and usable
    conditioning, and the covariance must align with the reported estimates.
    Without ``jacobian``, ``names`` are the parameter names and the Hessian
    dimension must match.  With ``jacobian`` (shape ``reported x raw``),
    ``names`` are the reported term names, ``estimates`` are the already
    transformed estimates, and ``raw_names`` optionally names the Hessian
    columns.  The covariance is transformed by ``J @ cov @ J.T``.
    """

    names_t = tuple(str(n) for n in names)
    n_names = len(names_t)
    try:
        est = np.asarray(estimates, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        est = np.full(n_names, np.nan)

    def _unavailable(reason: str, covariance: Optional[np.ndarray] = None) -> InferenceResult:
        m = est.size if est.size else n_names
        out_names = names_t if est.size in (0, n_names) else tuple(f"term_{i}" for i in range(m))
        return InferenceResult(
            names=out_names,
            estimates=est if est.size else np.full(m, np.nan),
            standard_errors=np.full(m, np.nan),
            p_values=np.full(m, np.nan),
            available=np.zeros(m, dtype=bool),
            reasons=tuple(reason for _ in range(m)),
            covariance=covariance,
            diagnostics={"available": False, "reason": reason},
        )

    if not converged:
        return _unavailable("optimizer did not converge")
    cov_raw, diag = covariance_from_hessian(
        hessian,
        expected_sign=expected_sign,
        eig_tol=eig_tol,
        max_condition=max_condition,
    )
    if cov_raw is None:
        return _unavailable(str(diag.get("reason") or "Hessian is not usable"))
    raw_dim = cov_raw.shape[0]
    if jacobian is None:
        if raw_dim != n_names:
            return _unavailable(
                f"hessian dimension {raw_dim} does not match {n_names} names"
            )
        if raw_names is not None and len(tuple(raw_names)) != raw_dim:
            return _unavailable(
                f"raw_names length {len(tuple(raw_names))} does not match "
                f"hessian dimension {raw_dim}"
            )
        J = None
        cov_rep = cov_raw
    else:
        if raw_names is not None and len(tuple(raw_names)) != raw_dim:
            return _unavailable(
                f"raw_names length {len(tuple(raw_names))} does not match "
                f"hessian dimension {raw_dim}"
            )
        try:
            J = np.asarray(jacobian, dtype=float)
        except (TypeError, ValueError) as exc:
            return _unavailable(f"jacobian not numeric: {exc}")
        if J.ndim != 2 or J.shape[1] != raw_dim:
            return _unavailable(
                f"jacobian shape {J.shape} does not align with {raw_dim} parameters"
            )
        if J.shape[0] != n_names or J.shape[0] != est.size:
            return _unavailable(
                f"jacobian rows {J.shape[0]} do not match {n_names} names and "
                f"{est.size} estimates"
            )
        if not np.isfinite(J).all():
            return _unavailable("jacobian contains non-finite values")
        cov_rep = J @ cov_raw @ J.T
        cov_rep = 0.5 * (cov_rep + cov_rep.T)
    if est.size != n_names:
        return _unavailable(
            f"estimate vector length {est.size} does not match {n_names} names"
        )
    boundary = {str(n) for n in (boundary_names or ())}
    available = np.zeros(n_names, dtype=bool)
    se = np.full(n_names, np.nan)
    p_values = np.full(n_names, np.nan)
    reasons = [""] * n_names
    diag_cov = np.diag(cov_rep)
    for i, name in enumerate(names_t):
        if name in boundary:
            reasons[i] = "boundary variance: ordinary Wald inference unavailable"
            continue
        variance = float(diag_cov[i])
        if not np.isfinite(variance) or variance <= 0.0:
            reasons[i] = (
                "zero or negative variance"
                if np.isfinite(variance)
                else "non-finite variance"
            )
            continue
        se_i = float(np.sqrt(variance))
        if not np.isfinite(se_i) or se_i <= 0.0 or not np.isfinite(est[i]):
            reasons[i] = "non-finite estimate or standard error"
            continue
        se[i] = se_i
        p = normal_wald_pvalue(est[i], se_i)
        if not np.isfinite(p):
            reasons[i] = "Wald p-value unavailable"
            continue
        p_values[i] = p
        available[i] = True
    diagnostics = dict(diag)
    diagnostics.update(
        {
            "method": "hessian_wald",
            "transformed": J is not None,
            "raw_names": list(raw_names) if raw_names is not None else None,
            "n_available": int(available.sum()),
        }
    )
    return InferenceResult(
        names=names_t,
        estimates=est,
        standard_errors=se,
        p_values=p_values,
        available=available,
        reasons=tuple(reasons),
        covariance=cov_rep,
        diagnostics=diagnostics,
    )


def joint_wald_test(
    components: Sequence[str],
    estimates: Mapping[str, float] | Sequence[float],
    covariance: Any,
    *,
    parameter_names: Optional[Sequence[str]] = None,
) -> JointWaldResult:
    """Joint Wald test ``b' Cov^-1 b ~ chi2(df=len(components))``.

    The covariance must be positive definite on the requested sub-block.  A
    missing component, a non-finite estimate, or a singular block returns an
    unavailable result rather than a pseudo-inverse p-value.
    """

    comps = tuple(str(c) for c in components)
    if not comps:
        return JointWaldResult(float("nan"), 0, float("nan"), False, "no components")
    if isinstance(estimates, Mapping):
        est_map = {str(k): _as_float(v) for k, v in estimates.items()}
        names = tuple(str(n) for n in (parameter_names or est_map.keys()))
        missing = [c for c in comps if c not in est_map or c not in names]
        if missing:
            return JointWaldResult(
                float("nan"), len(comps), float("nan"), False,
                f"missing estimate(s): {', '.join(missing)}",
            )
        idx = [names.index(c) for c in comps]
        b = np.array([est_map[c] for c in comps], dtype=float)
    else:
        vals = np.asarray(estimates, dtype=float).reshape(-1)
        names = tuple(str(n) for n in (parameter_names or range(vals.size)))
        missing = [c for c in comps if c not in names]
        if missing or vals.size != len(names):
            return JointWaldResult(
                float("nan"), len(comps), float("nan"), False,
                f"missing estimate(s): {', '.join(missing)}"
                if missing else "estimate/name length mismatch",
            )
        idx = [names.index(c) for c in comps]
        b = vals[idx]
    try:
        cov = np.asarray(covariance, dtype=float)
    except (TypeError, ValueError) as exc:
        return JointWaldResult(float("nan"), len(comps), float("nan"), False,
                               f"covariance not numeric: {exc}")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or len(names) != cov.shape[0]:
        return JointWaldResult(
            float("nan"), len(comps), float("nan"), False,
            "covariance does not align with parameter names",
        )
    if not np.isfinite(cov).all() or not np.isfinite(b).all():
        return JointWaldResult(float("nan"), len(comps), float("nan"), False,
                               "non-finite estimate or covariance")
    sub = cov[np.ix_(idx, idx)]
    sub = 0.5 * (sub + sub.T)
    try:
        eigvals = np.linalg.eigvalsh(sub)
    except np.linalg.LinAlgError as exc:
        return JointWaldResult(float("nan"), len(comps), float("nan"), False,
                               f"covariance eigendecomposition failed: {exc}")
    if float(np.min(eigvals)) <= 1e-12 * max(float(np.max(np.abs(sub))), 1.0):
        return JointWaldResult(float("nan"), len(comps), float("nan"), False,
                               "covariance sub-block is singular")
    stat = float(b @ np.linalg.solve(sub, b))
    if not np.isfinite(stat) or stat < 0.0:
        return JointWaldResult(float("nan"), len(comps), float("nan"), False,
                               "invalid Wald statistic")
    return JointWaldResult(
        statistic=stat,
        df=len(comps),
        p_value=float(chi2.sf(stat, len(comps))),
        available=True,
        reason="",
    )


@dataclass(frozen=True)
class RankingDecision:
    """Outcome of applying a policy to one candidate.

    For an eligible candidate ``score`` is always ``bic`` plus the three
    penalties, so no part of a ranking is hidden inside a single number.
    ``insignificant_terms`` and ``unavailable_terms`` are reported in every
    mode, including ``bic`` where they do not change the score.
    ``unsupported_variance_terms`` lists random-effect scales without
    boundary-valid evidence; a significant mean effect says nothing about them.
    """

    candidate: Candidate
    mode: str
    eligible: bool
    score: float
    bic: float
    reason: str = ""
    insignificant_terms: tuple[str, ...] = ()
    unavailable_terms: tuple[str, ...] = ()
    hierarchy_violations: tuple[str, ...] = ()
    terms: tuple[Term, ...] = ()
    refit_required: bool = False
    significance_penalty: float = 0.0
    unavailable_penalty: float = 0.0
    hierarchy_penalty: float = 0.0
    unsupported_variance_terms: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Serializable summary (without the Candidate object)."""

        return {
            "candidate_id": self.candidate.id,
            "mode": self.mode,
            "eligible": bool(self.eligible),
            "score": self.score,
            "bic": self.bic,
            "significance_penalty": self.significance_penalty,
            "unavailable_penalty": self.unavailable_penalty,
            "hierarchy_penalty": self.hierarchy_penalty,
            "unsupported_variance_terms": list(self.unsupported_variance_terms),
            "inference_note": POST_SELECTION_NOTE,
            "reason": self.reason,
            "insignificant_terms": list(self.insignificant_terms),
            "unavailable_terms": list(self.unavailable_terms),
            "hierarchy_violations": list(self.hierarchy_violations),
            "refit_required": bool(self.refit_required),
            "refit_ok": self.candidate.refit_ok,
            "inference_scope": self.candidate.inference_scope,
            "terms": [
                {
                    "name": t.name,
                    "estimate": float(t.estimate),
                    "se": float(t.se),
                    "p_value": float(t.effective_p_value),
                    "kind": t.kind,
                    "required": bool(t.required),
                    "available": bool(t.available),
                    "reason": t.reason,
                }
                for t in self.terms
            ],
        }


def terms_from_mapping(
    p_values: Mapping[str, Any],
    *,
    estimates: Optional[Mapping[str, Any]] = None,
    standard_errors: Optional[Mapping[str, Any]] = None,
    boundary_names: Iterable[str] = (),
    excluded_names: Iterable[str] = (),
    available: Optional[Mapping[str, Any]] = None,
    required_names: Optional[Iterable[str]] = None,
    kinds: Optional[Mapping[str, str]] = None,
) -> tuple[Term, ...]:
    """Build ranking terms from estimator output mappings.

    Missing or non-finite p-values remain unavailable; boundary SDs are
    required=False and unavailable for ordinary Wald inference.
    """

    boundary = {str(n) for n in (boundary_names or ())}
    excluded = {str(n) for n in (excluded_names or ())}
    required = (
        {str(n) for n in required_names}
        if required_names is not None
        else {str(k) for k in p_values if str(k) not in boundary and str(k) not in excluded}
    )
    est_map = {str(k): v for k, v in (estimates or {}).items()}
    se_map = {str(k): v for k, v in (standard_errors or {}).items()}
    avail_map = {str(k): bool(v) for k, v in (available or {}).items()}
    kind_map = {str(k): str(v) for k, v in (kinds or {}).items()}
    out: list[Term] = []
    for raw_name, raw_p in p_values.items():
        name = str(raw_name)
        is_boundary = name in boundary or kind_map.get(name) in _BOUNDARY_KINDS
        p = _as_float(raw_p)
        avail = avail_map.get(name, True)
        reason = ""
        if is_boundary:
            avail = False
            p = float("nan")
            reason = "boundary variance: ordinary Wald p-value is not valid"
        elif not avail:
            p = float("nan")
            reason = "inference unavailable"
        elif not np.isfinite(p):
            avail = False
            reason = "p-value unavailable"
        out.append(
            Term(
                name=name,
                estimate=_as_float(est_map.get(name, float("nan"))),
                se=_as_float(se_map.get(name, float("nan"))),
                p_value=p,
                kind=kind_map.get(
                    name, "sd" if is_boundary else "coefficient"
                ),
                required=(name in required and not is_boundary),
                boundary=is_boundary,
                available=bool(avail),
                reason=reason,
            )
        )
    return tuple(out)


def _resolve_term(term: Term, candidate: Candidate) -> Term:
    """Resolve a term's p-value, enforcing boundary and availability rules."""

    resolved = replace(term)
    if not resolved.active:
        resolved.p_value = float("nan")
        resolved.available = False
        resolved.reason = "term inactive"
        return resolved
    if resolved.is_boundary:
        resolved.boundary = True
        if resolved.boundary_lr is not None and np.isfinite(
            _as_float(resolved.boundary_lr)
        ):
            resolved.p_value = boundary_lrt_pvalue(resolved.boundary_lr)
            resolved.available = True
            resolved.reason = resolved.reason or "boundary likelihood-ratio test"
        else:
            resolved.p_value = float("nan")
            resolved.available = False
            resolved.reason = (
                "boundary variance: ordinary Wald p-value is not valid"
            )
        return resolved
    # A supplied non-positive standard error is not usable even if a caller
    # also supplied a p-value.
    se = _as_float(resolved.se)
    if np.isfinite(se) and se <= 0.0:
        resolved.p_value = float("nan")
        resolved.available = False
        resolved.reason = "standard error is zero or negative"
        return resolved
    if resolved.components:
        if candidate.covariance is None or not candidate.estimates:
            if resolved.available and np.isfinite(_as_float(resolved.p_value)):
                return resolved
            resolved.p_value = float("nan")
            resolved.available = False
            resolved.reason = "joint test covariance or estimates unavailable"
            return resolved
        joint = joint_wald_test(
            resolved.components,
            candidate.estimates,
            candidate.covariance,
            parameter_names=candidate.parameter_names or None,
        )
        if joint.available:
            resolved.p_value = joint.p_value
            resolved.available = True
            resolved.reason = ""
        else:
            resolved.p_value = float("nan")
            resolved.available = False
            resolved.reason = joint.reason or "joint Wald test unavailable"
        return resolved
    p = _as_float(resolved.p_value)
    if not resolved.available or not np.isfinite(p):
        resolved.p_value = float("nan")
        resolved.available = False
        resolved.reason = resolved.reason or "p-value unavailable"
        return resolved
    resolved.p_value = p
    return resolved


def _hierarchy_violations(terms: Sequence[Term]) -> tuple[str, ...]:
    by_name = {t.name: t for t in terms}
    violations: list[str] = []
    for term in terms:
        if not term.active:
            continue
        for lower in term.lower_order_terms:
            parent = by_name.get(lower)
            if parent is None or not parent.active:
                violations.append(f"{term.name}: missing lower-order term {lower}")
    return tuple(violations)


def evaluate(
    candidate: Candidate,
    policy: Optional[RankingPolicy] = None,
    *,
    final: bool = False,
) -> RankingDecision:
    """Evaluate one candidate under ``policy``.

    The returned decision makes the reason for eligibility or penalty visible;
    it is never necessary to infer the policy outcome from a floating score.
    """

    policy = coerce_ranking_policy(policy)
    bic = _as_float(candidate.bic)
    if not candidate.terms:
        terms: tuple[Term, ...] = ()
    else:
        terms = tuple(_resolve_term(t, candidate) for t in candidate.terms)
    if policy.exempt_terms:
        terms = tuple(
            replace(t, required=False) if t.name in policy.exempt_terms else t
            for t in terms
        )
    required = [t for t in terms if t.active and t.required]
    unavailable_terms = tuple(
        t.name for t in required if not t.available or not np.isfinite(t.effective_p_value)
    )
    insignificant_terms = tuple(
        t.name
        for t in required
        if t.available
        and np.isfinite(t.effective_p_value)
        and t.effective_p_value > policy.alpha
    )
    unsupported_variance = tuple(
        t.name
        for t in terms
        if t.active
        and t.is_boundary
        and not (t.available and t.effective_p_value <= policy.alpha)
    )
    hierarchy = _hierarchy_violations(terms)
    require_refit = bool(policy.require_refit) or (
        final and policy.mode != "bic"
    )

    if policy.mode == "bic":
        eligible = bool(np.isfinite(bic))
        return RankingDecision(
            candidate=candidate,
            mode=policy.mode,
            eligible=eligible,
            score=(
                float(bic) + candidate.legacy_penalty if eligible else float("inf")
            ),
            bic=float(bic),
            reason="" if eligible else "finite BIC unavailable",
            insignificant_terms=insignificant_terms,
            unavailable_terms=unavailable_terms,
            terms=terms,
            significance_penalty=candidate.legacy_penalty,
            unsupported_variance_terms=unsupported_variance,
        )

    reasons: list[str] = []
    if not np.isfinite(bic):
        reasons.append("finite BIC unavailable")
    if candidate.refit_ok is False:
        reasons.append("final refit failed")
    if require_refit and candidate.refit_ok is not True:
        reasons.append("final refit verification missing")
    if policy.mode == "significance_constrained":
        if unavailable_terms:
            reasons.append("required inference unavailable")
        if insignificant_terms:
            reasons.append("required term(s) not significant")
        if hierarchy:
            reasons.append("hierarchy/lower-order restriction violated")
        eligible = not reasons
        return RankingDecision(
            candidate=candidate,
            mode=policy.mode,
            eligible=eligible,
            score=float(bic) if eligible else float("inf"),
            bic=float(bic),
            reason="; ".join(reasons),
            insignificant_terms=insignificant_terms,
            unavailable_terms=unavailable_terms,
            hierarchy_violations=hierarchy,
            terms=terms,
            refit_required=require_refit,
            unsupported_variance_terms=unsupported_variance,
        )

    # significance_penalized keeps candidates in the ranking but adds an
    # explicit penalty for every required term that does not provide
    # significant evidence, and for missing lower-order terms.
    eligible = bool(np.isfinite(bic)) and not (
        candidate.refit_ok is False or (require_refit and candidate.refit_ok is not True)
    )
    significance_penalty = float(policy.penalty_per_term) * len(insignificant_terms)
    unavailable_penalty = float(policy.unavailable_penalty) * len(unavailable_terms)
    hierarchy_penalty = float(policy.hierarchy_penalty) * len(hierarchy)
    score = float("inf")
    if eligible:
        score = (
            float(bic) + significance_penalty + unavailable_penalty + hierarchy_penalty
        )
    if not eligible:
        reasons = [r for r in reasons if r]
    return RankingDecision(
        candidate=candidate,
        mode=policy.mode,
        eligible=eligible,
        score=score,
        bic=float(bic),
        reason="; ".join(reasons),
        insignificant_terms=insignificant_terms,
        unavailable_terms=unavailable_terms,
        hierarchy_violations=hierarchy,
        terms=terms,
        refit_required=require_refit,
        significance_penalty=significance_penalty,
        unavailable_penalty=unavailable_penalty,
        hierarchy_penalty=hierarchy_penalty,
        unsupported_variance_terms=unsupported_variance,
    )


def rank(
    candidates: Iterable[Candidate],
    policy: Optional[RankingPolicy] = None,
    *,
    final: bool = False,
) -> list[RankingDecision]:
    """Rank candidates; eligible decisions come first, ties by candidate id."""

    policy = coerce_ranking_policy(policy)
    decisions = [evaluate(c, policy, final=final) for c in candidates]
    decisions.sort(
        key=lambda d: (
            not d.eligible,
            float(d.score) if np.isfinite(d.score) else float("inf"),
            d.candidate.id,
        )
    )
    return decisions


def winner(
    candidates: Iterable[Candidate],
    policy: Optional[RankingPolicy] = None,
    *,
    final: bool = True,
) -> Optional[RankingDecision]:
    """Return the winning decision, or ``None`` when no candidate is eligible.

    By default this is a final selection: significance modes require the
    selected candidate's refit verification (``refit_ok is True``).  Pass
    ``final=False`` for provisional ranking during a search.
    """

    ranked = rank(candidates, policy, final=final)
    if not ranked or not ranked[0].eligible:
        return None
    return ranked[0]


# Descriptive aliases for callers that prefer explicit names.
evaluate_candidate = evaluate
rank_candidates = rank
select_winner = winner

__all__ = [
    "POST_SELECTION_NOTE",
    "RANKING_MODES",
    "Term",
    "Candidate",
    "RankingPolicy",
    "RankingDecision",
    "JointWaldResult",
    "InferenceResult",
    "coerce_ranking_policy",
    "normal_wald_pvalue",
    "boundary_lrt_pvalue",
    "covariance_from_hessian",
    "inference_from_covariance",
    "inference_from_hessian",
    "joint_wald_test",
    "terms_from_mapping",
    "is_boundary_term_name",
    "is_excluded_term_name",
    "evaluate",
    "rank",
    "winner",
    "evaluate_candidate",
    "rank_candidates",
    "select_winner",
]
