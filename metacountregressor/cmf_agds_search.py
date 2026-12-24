"""SparseEA-AGDS specification search for the two-tier AADT CMF model.

The search perturbs, per candidate variable:
  * whether it is in the model                  (include gene, maskable)
  * which tier it lives in                      (1 = upper/intercept, 2 = lower/AADT slope)
  * whether it is a random parameter and the
    mixing distribution                         (0 fixed, 1 normal, 2 uniform,
                                                 3 triangular, 4 lognormal; maskable)
and globally the count model (Poisson/NB) and the correlation between the
random terms (rho gene).  The winner is refitted and turned into a CMF
catalogue with the AADT attribution of the lower-tier terms.
"""

import copy
import random
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import GA_CMF_AADT_JAX as G
from .metaheuristics import SparseEA_AGDS
try:
    from .search_fingerprint import spec_fingerprint
except ImportError:
    from search_fingerprint import spec_fingerprint
try:
    from .significance import (
        Candidate,
        Term,
        POST_SELECTION_NOTE,
        coerce_ranking_policy,
        evaluate as evaluate_ranking,
        inference_from_hessian,
        is_boundary_term_name,
        is_excluded_term_name,
        rank as rank_candidates,
        terms_from_mapping,
    )
except ImportError:  # flat import fallback
    from significance import (
        Candidate,
        Term,
        POST_SELECTION_NOTE,
        coerce_ranking_policy,
        evaluate as evaluate_ranking,
        inference_from_hessian,
        is_boundary_term_name,
        is_excluded_term_name,
        rank as rank_candidates,
        terms_from_mapping,
    )


def _layout_id(layout) -> str:
    return ",".join(str(int(v)) for v in np.asarray(layout, dtype=int).reshape(-1))


def _agds_verify_candidates(
    data,
    obj,
    candidates,
    policy,
    *,
    final_R: int,
    max_candidates: int,
):
    """Refit top AGDS candidates and rank them under ``policy``.

    ``candidates`` holds ``(layout, spec, search_score)`` tuples ordered by
    search ranking score.  Each selected candidate is refitted at ``final_R``
    and its covariance-based inference is passed through the same ranking
    policy, so a failed final refit or unavailable required inference cannot
    be returned as a significance-mode winner.
    """

    deduped = {}
    for layout, spec, score in candidates:
        try:
            key = tuple(int(v) for v in np.asarray(layout, dtype=int).reshape(-1))
            val = float(score)
        except (TypeError, ValueError):
            continue
        if key not in deduped:
            deduped[key] = (list(key), spec, val if np.isfinite(val) else float("inf"))
    ordered = sorted(deduped.values(), key=lambda item: (item[2], item[0]))
    if max_candidates is not None and int(max_candidates) > 0:
        ordered = ordered[: int(max_candidates)]
    verified = []
    for layout, spec, search_score in ordered:
        cid = _layout_id(layout)
        try:
            spec = spec or obj.spec(layout)
            if spec is None:
                continue
            report = refit_and_report(
                data,
                spec,
                R=int(final_R),
                integration=obj.integration,
                offset_mode=obj.offset_mode,
                with_hessian=True,
            )
            params = np.asarray(report.result.params, dtype=float)
            labels = tuple(str(v) for v in report.labels)
            boundary = {n for n in labels if is_boundary_term_name(n)}
            excluded = {n for n in labels if is_excluded_term_name(n)}
            converged = G._optimizer_converged(report.result)
            hessian = getattr(report, "hessian", None)
            if hessian is None:
                hessian = np.full((len(labels), len(labels)), np.nan)
            inference = inference_from_hessian(
                hessian,
                params,
                labels,
                expected_sign="positive",
                converged=converged,
                boundary_names=boundary,
            )
            terms = inference.as_terms(
                boundary_names=boundary,
                excluded_names=excluded,
            )
            bic = float(report.bic)
            if not np.isfinite(bic):
                bic = float(search_score)
            verified.append(
                Candidate(
                    id=cid,
                    bic=bic,
                    terms=terms,
                    refit_ok=bool(converged),
                    inference_scope="post_selection_refit",
                    metadata={
                        "layout": list(layout),
                        "spec": spec,
                        "converged": bool(converged),
                        "report": report,
                    },
                )
            )
        except Exception as exc:
            verified.append(
                Candidate(
                    id=cid,
                    bic=float(search_score),
                    terms=(),
                    refit_ok=False,
                    metadata={
                        "layout": list(layout),
                        "spec": spec,
                        "refit_error": f"{type(exc).__name__}: {exc}",
                    },
                )
            )
    return rank_candidates(verified, policy, final=True)


def _candidate_from_cmf_info(info, bic, candidate_id):
    payload = dict(info or {})
    terms = payload.get("significance_terms")
    if terms is None:
        p_values = payload.get("p_values")
        if p_values:
            keys = tuple(str(k) for k in p_values)
            terms = terms_from_mapping(
                p_values,
                estimates=payload.get("coefficients"),
                standard_errors=payload.get("standard_errors"),
                available=payload.get("p_values_available"),
                boundary_names={k for k in keys if is_boundary_term_name(k)},
                excluded_names={k for k in keys if is_excluded_term_name(k)},
            )
        else:
            terms = (
                Term(
                    name="__inference__",
                    required=True,
                    available=False,
                    reason="significance inference missing from estimator result",
                ),
            )
    else:
        terms = tuple(terms)
    return Candidate(
        id=str(candidate_id),
        bic=float(bic),
        terms=terms,
        refit_ok=None,
        metadata={"legacy_fitness": float(payload.get("fitness", bic))},
    )
try:
    from .search_errors import (
        InvalidSpecificationError,
        NumericalEstimationError,
        SearchFailureTracker,
        expected_failure,
        failure_fingerprint,
    )
except ImportError:  # flat import fallback
    from search_errors import (
        InvalidSpecificationError,
        NumericalEstimationError,
        SearchFailureTracker,
        expected_failure,
        failure_fingerprint,
    )

DISTS = ("normal", "uniform", "triangular", "lognormal")
RHOS = (0.0, 0.3, 0.6)
MODELS = ("poisson", "nb")

class ConstraintRepairError(ValueError):
    """A layout could not be repaired inside the search's hard constraints.

    Raised instead of returning the layout unchanged.  An unrepaired layout is
    scored with the 1e12 sentinel and never fitted, so handing it back spends
    an evaluation to learn nothing and hides a broken constraint set behind a
    population that simply never improves.  ``violations`` names the rules that
    could not be met, which is what a caller needs to see: it means the
    constraint set is unsatisfiable for these candidates, or a rule has no
    repair and one has to be written for it.
    """

    def __init__(self, instance, layout, violations):
        self.instance = str(instance)
        self.layout = [int(v) for v in layout]
        self.violations = list(violations)
        super().__init__(
            f"{self.instance}: cannot repair a layout to satisfy "
            f"{len(self.violations)} constraint(s): "
            + "; ".join(self.violations))

# A free-length fit estimates the exposure exponent by dropping the unit
# offset and letting this covariate carry it, so the fitted exponent is the
# term's own coefficient rather than one plus it.  The name is the engine's:
# one constant, so the two sides cannot drift apart.
FREE_LENGTH_VAR = G.EXPOSURE_LOG_VAR


def with_free_length(data, variables):
    """Return ``(data, variables)`` with a log-length covariate added.

    Pair this with ``offset_mode='none'``: the unit exposure offset is dropped
    and ``FREE_LENGTH_VAR`` carries the exponent, so ``beta[LOGL]`` itself is
    the estimated exponent.  The objective keeps the term out of the elasticity
    tier -- there it would multiply AADT, which is not what a length term means
    -- and keeps it in every fitted model, so a free-length run always has an
    exposure term.  Refits read the convention back off the specification
    (``offset_mode_for``), so no flag has to travel beside it.
    """
    if "LENGTH" not in data.columns:
        raise ValueError("free length needs a LENGTH column in the data")
    data = data.copy()
    data[FREE_LENGTH_VAR] = np.log(np.asarray(data["LENGTH"], dtype=np.float64))
    variables = list(variables)
    if FREE_LENGTH_VAR not in variables:
        variables.append(FREE_LENGTH_VAR)
    return data, variables


def offset_mode_for(spec):
    """Exposure convention implied by a fitted specification.

    A specification with an upper-tier ``FREE_LENGTH_VAR`` estimates the
    exponent: the unit offset was dropped and the covariate carries it.  Any
    other specification is the conventional fixed-exponent fit.  Deriving the
    mode from the specification, rather than passing a flag beside it, is what
    keeps a refit from applying an offset the searched model did not have --
    or from dropping one it did.

    Raises where the covariates and the convention disagree (a length term in
    the elasticity tier, say), so a malformed specification fails here rather
    than fitting.
    """
    upper = [str(v) for v in spec.get("upper", ())]
    lower = [str(v) for v in spec.get("lower", ())]
    mode = "none" if FREE_LENGTH_VAR in upper else "log_length"
    G.check_exposure_terms(upper, lower, mode)
    return mode


def _is_binary(series) -> bool:
    """True when the column only ever takes 0 or 1."""
    values = pd.unique(np.asarray(series, dtype=float))
    values = values[np.isfinite(values)]
    return len(values) > 0 and bool(np.isin(values, (0.0, 1.0)).all())


# A binary that is an interval of a continuous column is only evidence of a
# dummy/continuous pair if the continuous column has levels to be discretised.
# Below this many distinct values a dummy can line up with an interval by
# coincidence - a 4-level variable offers only a handful of possible blocks.
MIN_DISCRETISED_LEVELS = 8


def _interval_encoding(x, b, min_levels=MIN_DISCRETISED_LEVELS):
    """Is the indicator ``b`` exactly an interval of the values in ``x``?

    Returns ``{"lo", "hi", "lower_tail", "upper_tail", "levels"}`` or None.

    Exact, not approximate.  Every distinct value of ``x`` must map to a single
    class of ``b`` - so one tie straddling the cut rules the pair out, because
    ``b`` is then not a function of ``x`` - and the values with ``b = 1`` must
    form one contiguous run once ``x`` is sorted.  That single test covers a
    threshold (``x >= c``), its reverse, and an interior band
    (``c1 <= x <= c2``), without enumerating the forms.
    """
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float) > 0
    ok = np.isfinite(x)
    x, b = x[ok], b[ok]
    if x.size < min_levels or b.all() or not b.any():
        return None
    order = np.argsort(x, kind="mergesort")
    xs, bs = x[order], b[order]
    uniq, starts = np.unique(xs, return_index=True)
    if uniq.size < min_levels:
        return None
    groups = np.repeat(np.arange(uniq.size),
                       np.diff(np.append(starts, xs.size)))
    # b must be constant within each distinct x value, else it is not a
    # deterministic function of x and the two are merely correlated.
    by_level = pd.Series(bs).groupby(groups)
    if bool((by_level.nunique() > 1).any()):
        return None
    vals = by_level.first().to_numpy()
    ones = np.flatnonzero(vals)
    if ones.size == 0 or ones.size == uniq.size:
        return None
    if ones[-1] - ones[0] + 1 != ones.size:
        return None                      # more than one block: not an interval
    return {
        "lo": float(uniq[ones[0]]),
        "hi": float(uniq[ones[-1]]),
        "lower_tail": bool(ones[0] == 0),
        "upper_tail": bool(ones[-1] == uniq.size - 1),
        "levels": int(uniq.size),
    }


def derive_indicator_pairs(data, variables, min_levels=MIN_DISCRETISED_LEVELS):
    """Binary candidate terms that are a discretised copy of a continuous one.

    ``HSP = 1[SP >= 100]`` is a dummy for its own parent.  Fitted together, the
    coefficient on either is identified only off the other's functional form,
    and the search has no way to know which of the two to charge for the
    information - so a BIC penalty on both is double counting.  The rule is
    exact: the indicator has to be reproducible from the continuous column on
    every row, which is what makes it a re-encoding rather than a correlate.

    Returns dicts with ``reason="encoded"``, ``a`` the indicator and ``b`` its
    parent (matching the ``nested`` convention, where ``a`` is the redundant
    term).
    """
    cols = [v for v in variables if v in data.columns]
    if not cols:
        return []
    X = data[cols].astype(float)
    binary = [c for c in cols if _is_binary(X[c])]
    parents = [c for c in cols if c not in binary]
    found = []
    for b in binary:
        for a in parents:
            enc = _interval_encoding(X[a], X[b] > 0, min_levels)
            if enc is None:
                continue
            if enc["lower_tail"] and enc["upper_tail"]:
                continue                 # both tails: neither tail, impossible
            if enc["upper_tail"]:
                rule = f"{a} >= {enc['lo']:g}"
            elif enc["lower_tail"]:
                rule = f"{a} <= {enc['hi']:g}"
            else:
                rule = f"{enc['lo']:g} <= {a} <= {enc['hi']:g}"
            found.append({
                "a": b, "b": a, "reason": "encoded",
                "detail": (f"{b} is exactly '{rule}' ({enc['levels']} distinct "
                           f"values of {a}), so it re-encodes {a} rather than "
                           f"measuring a separate effect"),
            })
    return found


def correlation_report(data, variables, threshold=0.80):
    """Candidate pairs whose absolute correlation reaches ``threshold``.

    Reported rather than forbidden: two correlated regressors are not
    automatically redundant, and which one to drop is a modelling decision.
    The report exists so the decision is made with the number visible.  Use
    ``corr_threshold`` on :func:`derive_forbidden_pairs` to enforce a cut.

    Returns dicts ``{"a", "b", "r"}`` worst first.
    """
    from itertools import combinations

    cols = [v for v in variables if v in data.columns]
    if len(cols) < 2:
        return []
    corr = data[cols].astype(float).corr()
    out = []
    for a, b in combinations(cols, 2):
        r = corr.loc[a, b]
        if np.isfinite(r) and abs(r) >= float(threshold):
            out.append({"a": a, "b": b, "r": float(r)})
    return sorted(out, key=lambda p: -abs(p["r"]))


def derive_forbidden_pairs(data, variables, corr_threshold=None):
    """Candidate pairs that must not be selected together, derived from the data.

    Three ways a pair can be unidentifiable side by side:

    * **nesting.**  For two 0/1 indicators, if every row with ``A = 1`` also has
      ``B = 1`` (and not conversely), ``A``'s effect is already inside ``B``'s:
      the pair spans the same rows and the coefficient on ``A`` has nothing of
      its own to explain.  This is the `Curve` inside `Curve50` case.
    * **re-encoding** (see :func:`derive_indicator_pairs`).  A 0/1 term that is
      exactly an interval of a continuous candidate in the same list is that
      candidate's dummy; fitting both charges the same information twice.
    * **near-duplication** (opt-in via ``corr_threshold``).  ``|r|`` above the
      threshold is the continuous analogue; it is off by default because
      correlated regressors are not automatically redundant, whereas nesting
      is a structural fact about the design.

    Derived rather than named, so it follows the data: a variable renamed, or
    recomputed on a different sample, cannot silently keep a stale exclusion.

    Returns a list of dicts ``{"a", "b", "reason", "detail"}`` where ``a`` is
    the redundant term: for ``reason="nested"`` it implies ``b``, and for
    ``reason="encoded"`` it is the dummy that copies ``b``.
    """
    from itertools import combinations, permutations

    cols = [v for v in variables if v in data.columns]
    if not cols:
        return []
    X = data[cols].astype(float)
    binary = [c for c in cols if _is_binary(X[c])]

    found: dict[tuple[str, str], dict] = {}
    for a, b in permutations(binary, 2):
        av, bv = X[a] > 0, X[b] > 0
        n_a, n_b = int(av.sum()), int(bv.sum())
        # n_a >= n_b is excluded: equal supports are a duplicate, not a nesting,
        # and the reverse direction is caught on the swapped permutation.  A
        # column that is always on (n_b == len(X)) vacuously contains every
        # indicator, which says nothing about the design, so it cannot be the
        # outer term either.
        if n_a == 0 or n_b == 0 or n_a == len(X) or n_b == len(X):
            continue
        if n_a >= n_b:
            continue
        if int((av & ~bv).sum()) == 0:
            key = tuple(sorted((a, b)))
            found[key] = {
                "a": a, "b": b, "reason": "nested",
                "detail": (f"all {n_a} rows with {a}=1 also have {b}=1, so {a} "
                           f"is nested in {b}"),
            }
    for a, b in permutations(binary, 2):
        av, bv = X[a] > 0, X[b] > 0
        n_a, n_b = int(av.sum()), int(bv.sum())
        if n_a == 0 or n_b == 0 or n_a != n_b:
            continue
        if bool((av == bv).all()):
            key = tuple(sorted((a, b)))
            found.setdefault(key, {
                "a": a, "b": b, "reason": "duplicate",
                "detail": f"{a} and {b} are the same indicator on every row",
            })

    # A dummy and the continuous column it discretises cannot both carry a
    # coefficient: the pair spends two parameters on one piece of information.
    for item in derive_indicator_pairs(X, cols):
        found.setdefault(tuple(sorted((item["a"], item["b"]))), item)

    if corr_threshold is not None:
        corr = X.corr().abs()
        for a, b in combinations(cols, 2):
            r = corr.loc[a, b]
            if not np.isfinite(r) or r < float(corr_threshold):
                continue
            key = tuple(sorted((a, b)))
            found.setdefault(key, {
                "a": a, "b": b, "reason": "correlated",
                "detail": f"|corr({a}, {b})| = {r:.3f}",
            })

    return [found[k] for k in sorted(found)]


def normalise_forbidden(forbidden):
    """Turn dicts or ``(a, b)`` tuples into unordered frozensets."""
    out = []
    for item in forbidden or ():
        if isinstance(item, dict):
            pair = (item.get("a"), item.get("b"))
        else:
            pair = tuple(item)[:2]
        if len(pair) != 2 or pair[0] is None or pair[1] is None:
            raise ValueError(f"cannot read a forbidden pair from {item!r}")
        out.append(frozenset((str(pair[0]), str(pair[1]))))
    return out


def find_violation(spec, forbidden):
    """First forbidden pair present in a specification, or None.

    ``spec`` is the usual ``{"upper": [...], "lower": [...]}`` mapping; a term
    counts as selected whichever tier it sits in, because nesting makes the pair
    unidentifiable regardless of the tier split.
    """
    selected = set(map(str, spec.get("upper", []))) | set(map(str, spec.get("lower", [])))
    for pair in normalise_forbidden(forbidden):
        if pair <= selected:
            return tuple(sorted(pair))
    return None


def pareto_front_2d(points, bic_key="bic", insig_key="n_insig"):
    """Non-dominated points for minimising BIC and the insignificant count.

    The search itself uses the multi-objective branch of SparseEA-AGDS.  This
    helper reduces its evaluated archive to the lower-left staircase: sort by
    BIC ascending, then retain a point only when it improves the best
    insignificant count seen so far.  O(n log n), unlike an all-pairs front.
    """
    valid = []
    seen = set()
    for point in points:
        try:
            bic = float(point[bic_key])
            n_insig = int(point[insig_key])
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(bic) and np.isfinite(n_insig)):
            continue
        if bic >= 1e12 or n_insig >= 10 ** 11:
            continue
        key = (bic, n_insig)
        if key in seen:
            continue
        seen.add(key)
        out = dict(point)
        out[bic_key] = bic
        out[insig_key] = n_insig
        valid.append(out)
    valid.sort(key=lambda p: (p[bic_key], p[insig_key]))
    front = []
    best_insig = float("inf")
    for point in valid:
        if point[insig_key] < best_insig:
            front.append(point)
            best_insig = point[insig_key]
    return front


class CMFAGDSObjective:
    """Adapter exposing the interface SparseEA_AGDS expects."""

    is_multi = False
    maximize = False

    def __init__(self, data, variables, max_terms=None, max_upper=None,
                 max_lower=None, min_lower=0, min_upper=0,
                 min_terms=0, R=100, n_hops=1,
                 allow_models=MODELS, allow_dists=DISTS, allow_rho=RHOS,
                 integration="halton", seed=0, instance_name="run_agds_cmf",
                 max_time=1e9, forbid_together=None, upper_only=None,
                 lower_only=None, require_lower_any=None, shape_vars=None,
                 min_shape_lower=0, min_elasticity_spread=0.0,
                 max_insig=None, pareto=False, offset_mode="log_length",
                 cmf_form="auto", allow_both=True, group=None,
                 group_choices=(), genes="slots", ranking_policy=None,
                 insignificance_penalty=5.0):
        self.ranking_policy = coerce_ranking_policy(ranking_policy)
        # Points ``bic`` mode adds per insignificant term.  5.0 is the rule the
        # archived searches used, so "bic" mode ranks by BIC + 5 * n_insig;
        # pass 0.0 to rank by BIC alone.  The significance modes take their
        # penalties from ``ranking_policy`` and never charge this one as well.
        self.insignificance_penalty = float(insignificance_penalty)
        if (not np.isfinite(self.insignificance_penalty)
                or self.insignificance_penalty < 0):
            raise ValueError(
                "insignificance_penalty must be finite and non-negative")
        # The column the random coefficients are drawn over.  It travels with
        # the objective because it is part of the specification: without it a
        # random parameter is heterogeneity across rows, and the partial-pooling
        # reading of its scale has no group to refer to.
        self.group = group
        # The pooling factors the search may choose between.  Empty keeps the
        # grouping factor a property of the experiment, which is how every
        # archived run was produced; a non-empty tuple adds one structural gene,
        # 0 meaning no pooling and j meaning ``group_choices[j - 1]``, so the
        # search can price a random coefficient both as between-group variance
        # for one partition and as per-observation heterogeneity for none.
        self.group_choices = tuple(str(g) for g in group_choices)
        if self.group_choices and self.group is not None:
            raise ValueError(
                "group fixes the pooling factor and group_choices lets the "
                "search choose between factors; pass one or the other")
        # How the layout encodes tiers.  "slots" is two independent per-tier
        # genes (0 absent, 1 fixed, 2.. random with a mixing distribution), so a
        # covariate can sit in both tiers at once with its own status in each.
        # "v1" is the archived form: one tier gene (1 upper, 2 lower, 3 both)
        # and one mixing gene shared by whichever tiers it occupies.  The two
        # overlap in value -- a v1 tier of 1 or 2 is a legal slot -- so reading
        # one as the other is silent, which is why the encoding is named here
        # rather than guessed.
        if genes not in ("slots", "v1"):
            raise ValueError(f"genes must be 'slots' or 'v1', not {genes!r}")
        self.genes = genes
        # The name a saved layout is stamped with: ``slots+group`` says its last
        # cell is the pooling choice, ``slots`` says there is no such cell.  The
        # sweep and the converter spell the same name
        # (``cmf_spec_encoding.encoding_name``) so one layout is readable by all
        # three; stamping a gene-carrying layout ``slots`` is how a reader drops
        # the pooling factor without noticing.
        self.encoding = f"{genes}+group" if self.group_choices else genes
        self.data = data
        self.offset_mode = offset_mode
        # ``cmf_form`` names the two shapes this search can return, so callers
        # do not have to reach for max_lower/min_lower:
        #   "constant" -- every selected covariate sits in the upper tier, so
        #                 its CMF does not move with AADT (an ordinary CMF);
        #   "auto"     -- either tier, chosen by BIC (the historical behaviour);
        #   "varying"  -- at least one lower-tier term, i.e. the CMF is a
        #                 function of AADT (the hierarchical form).
        if cmf_form not in ("auto", "constant", "varying"):
            raise ValueError(
                "cmf_form must be 'auto', 'constant' or 'varying', "
                f"not {cmf_form!r}")
        if cmf_form == "constant":
            max_lower, min_lower = 0, 0
        elif cmf_form == "varying":
            min_lower = max(int(min_lower), 1)
        self.cmf_form = cmf_form
        # Tier 3 lets one covariate carry a level and an AADT gradient
        # together; without it a CMF is either constant or a pure power
        # term, never exp(a + c*logAADT).
        self.allow_both = bool(allow_both) and cmf_form != "constant"
        self.variables = list(variables)
        self.K = len(self.variables)
        # With no explicit bound every candidate can enter the model.  A
        # supplied bound is still capped at the number that exists, so callers
        # that ask for "all" with a large number behave like max_terms=None.
        self.max_terms = (self.K if max_terms is None
                          else min(int(max_terms), self.K))
        if self.max_terms < 1:
            raise ValueError("max_terms must allow at least one selected term")
        # Optional per-tier caps: K_U^max and K_L^max of the dimension bounds.
        # None leaves the tier unbounded, so max_terms remains the only
        # dimension constraint (the historical behaviour).  Enforced in
        # get_fitness, so a violating layout is never fitted or archived.
        self.max_upper = (None if max_upper is None
                          else min(int(max_upper), self.K))
        self.max_lower = (None if max_lower is None
                          else min(int(max_lower), self.K))
        for _name, _value in (("max_upper", self.max_upper),
                              ("max_lower", self.max_lower)):
            if _value is not None and _value < 0:
                raise ValueError(f"{_name} must be non-negative")
        # Hard floor on the total number of selected covariates, counting both
        # tiers.  This is deliberately separate from max_terms: a model with
        # only the intercept and AADT slope (plus a term or two) is not a
        # multivariate paper model even when its BIC is good.  A violating
        # layout is rejected in get_fitness and never enters the archive.
        self.min_terms = int(min_terms)
        if self.min_terms < 0:
            raise ValueError("min_terms must be non-negative")
        if self.min_terms > self.max_terms:
            raise ValueError(
                f"min_terms={self.min_terms} exceeds max_terms={self.max_terms}")
        # A lower-tier term makes the AADT elasticity covariate-dependent, i.e.
        # a genuinely hierarchical CMF.  With min_lower = 0 the search may
        # return a plain random-parameters model instead; set it to 1 to keep
        # the search inside the hierarchical class.
        self.min_lower = int(min_lower)
        # An upper-tier term is the conventional CMF part.  Requiring at least
        # one keeps a lower-tier-only elasticity model from winning; 0 leaves
        # the constraint off for callers that want it.
        self.min_upper = int(min_upper)
        self.R = R
        self.n_hops = n_hops
        self.integration = integration
        self.allow_models = tuple(allow_models)
        self.allow_dists = tuple(allow_dists)
        self.allow_rho = tuple(allow_rho)
        self.pareto = bool(pareto)
        self.is_multi = self.pareto
        self._obj_1 = "bic"
        self._obj_2 = "n_insig" if self.pareto else None
        self.instance_name = instance_name
        self._seed = seed
        self._max_time = max_time
        self.algorithm = "agds"
        self.Last_Sol = None
        # Pairs that must not be co-selected (nested indicators and the like).
        # Enforced as a hard constraint in get_fitness, alongside max_terms and
        # min_upper/min_lower: a violating layout is never scored, so the
        # search cannot report one as its winner.
        self.forbid_together = normalise_forbidden(forbid_together)
        # Terms whose effect is taken not to scale with AADT: they may only be
        # fitted in the upper tier, where the coefficient is a plain CMF rather
        # than a modifier of the AADT elasticity.  The gene domain removes the
        # choice from the search, and ``decode`` enforces it again so a layout
        # written by hand cannot quietly put one in the lower tier.
        upper_only = {str(v) for v in (upper_only or ())}
        unknown = upper_only - {str(v) for v in self.variables}
        if unknown:
            raise ValueError(
                f"upper_only names not among the candidates: {sorted(unknown)}")
        # The mirror restriction: exposure and traffic-composition counts may
        # only be fitted in the lower tier, where the coefficient modifies the
        # AADT elasticity.  A volume variable is not a treatment, so exp(coef)
        # over its observed range is not a CMF.
        lower_only = {str(v) for v in (lower_only or ())}
        unknown = lower_only - {str(v) for v in self.variables}
        if unknown:
            raise ValueError(
                f"lower_only names not among the candidates: {sorted(unknown)}")
        both = upper_only & lower_only
        if both:
            raise ValueError(
                f"variables declared both upper_only and lower_only: {sorted(both)}")
        if self.offset_mode not in G.EXPOSURE_OFFSET_MODES:
            raise ValueError(
                f"offset_mode must be one of {G.EXPOSURE_OFFSET_MODES}, "
                f"not {self.offset_mode!r}")
        # The search always fits segment-length exposure, so it is the one
        # place that insists the column is there.  The engine's
        # exposure_offset stays lenient for pipelines whose counts are not
        # per unit length; without this check a fixed-exponent run on a frame
        # that had lost LENGTH would fit the exponent as zero and score that
        # as a legitimate model.
        if self.offset_mode == "point":
            # Point facilities (intersections, roundabouts): exposure is
            # AADT with its own estimated exponent, there is no length to
            # normalise by, and no log-length covariate to carry it.
            if "AADT" not in data.columns:
                raise ValueError(
                    "offset_mode='point' needs an AADT column to carry "
                    "the exposure")
            if FREE_LENGTH_VAR in {str(v) for v in self.variables}:
                raise ValueError(
                    f"offset_mode='point' uses AADT as the exposure, so "
                    f"{FREE_LENGTH_VAR} cannot also be a covariate")
        if self.offset_mode == "log_length" and "LENGTH" not in data.columns:
            raise ValueError(
                "offset_mode='log_length' needs a LENGTH column to form the "
                "exposure offset; the search will not fit a length-based "
                "crash model with the exponent fixed at zero")
        # Dropping the unit offset makes the log-length covariate the only
        # exposure term, so it must be a candidate; and it belongs in the upper
        # tier, where it is a plain exposure coefficient.  In the elasticity
        # tier it would multiply AADT, which is meaningless for a length term,
        # so the tier is overridden here rather than trusted from the caller.
        if self.offset_mode == "none":
            if FREE_LENGTH_VAR not in {str(v) for v in self.variables}:
                raise ValueError(
                    "offset_mode='none' estimates the length exponent from the "
                    f"{FREE_LENGTH_VAR} covariate, which is not among the "
                    "candidates; add it with with_free_length()")
            if FREE_LENGTH_VAR in lower_only:
                raise ValueError(
                    f"{FREE_LENGTH_VAR} cannot be lower_only: a length term in "
                    "the elasticity tier would multiply AADT")
            upper_only.add(FREE_LENGTH_VAR)
        self.upper_only = frozenset(upper_only)
        self.lower_only = frozenset(lower_only)
        # A structural family constraint: at least one of these variables must
        # occupy the lower tier, so the fitted AADT elasticity actually depends
        # on the named shape/geometry family.  This is separate from
        # ``lower_only``, which forbids the upper tier but does not require the
        # variable to be selected at all.
        require_lower_any = {str(v) for v in (require_lower_any or ())}
        unknown = require_lower_any - {str(v) for v in self.variables}
        if unknown:
            raise ValueError(
                f"require_lower_any names not among the candidates: {sorted(unknown)}")
        impossible = require_lower_any & upper_only
        if impossible:
            raise ValueError(
                "require_lower_any cannot contain upper_only variables: "
                f"{sorted(impossible)}")
        self.require_lower_any = frozenset(require_lower_any)
        # Require a minimum number of geometry/cross-section terms in the lower
        # tier.  ``require_lower_any`` guarantees at least one named shape term;
        # this stronger form counts the selected shape terms, so a model cannot
        # satisfy the constraint with a single token geometry variable when two
        # shape effects are requested.
        shape_vars = {str(v) for v in (shape_vars or ())}
        unknown = shape_vars - {str(v) for v in self.variables}
        if unknown:
            raise ValueError(
                f"shape_vars names not among the candidates: {sorted(unknown)}")
        self.shape_vars = frozenset(shape_vars)
        self.min_shape_lower = int(min_shape_lower)
        if self.min_shape_lower < 0:
            raise ValueError("min_shape_lower must be non-negative")
        if self.min_shape_lower and not self.shape_vars:
            raise ValueError("min_shape_lower requires a non-empty shape_vars set")
        eligible_shape = self.shape_vars - upper_only
        if self.min_shape_lower > len(eligible_shape):
            raise ValueError(
                "min_shape_lower exceeds the number of lower-eligible shape "
                f"variables: requested {self.min_shape_lower}, eligible "
                f"{len(eligible_shape)}")
        # Require a minimum 5th-to-95th-percentile spread of the site-specific
        # AADT elasticity.  This turns "a shape term is present" into "the
        # shape term materially moves the AADT response".  Zero disables it.
        self.min_elasticity_spread = float(min_elasticity_spread)
        if self.min_elasticity_spread < 0:
            raise ValueError("min_elasticity_spread must be non-negative")
        # Legacy hard significance gate.  In Pareto mode significance is a
        # second objective (``n_insig``), not a rejection rule, so the gate is
        # deliberately disabled.
        self.max_insig = (None if (self.pareto or max_insig is None)
                          else int(max_insig))
        if self.max_insig is not None and self.max_insig < 0:
            raise ValueError("max_insig must be non-negative or None")
        self.cache = {}
        self.fingerprint_cache = {}
        self.failure_tracker = SearchFailureTracker()
        K = self.K
        # One slot domain per tier: 0 absent from that tier, 1 fixed, 2.. random
        # with each mixing distribution.  This is the same code space the
        # project's cmf_spec_encoding uses (slot * 6 + slot) provided
        # ``allow_dists`` keeps its four-value order; a shorter or reordered set
        # would make a sweep state and an engine layout two dialects, so the
        # slot domain is derived from ``allow_dists`` here and nowhere restated.
        slots = [0, 1] + list(range(2, 2 + len(self.allow_dists)))
        self._discrete_values = (
            [[1] if (self.offset_mode == "none" and v == FREE_LENGTH_VAR)
             else [0, 1] for v in self.variables]         # include
            + [[1] if str(v) in self.upper_only
               else ([0] if str(v) in self.lower_only else list(slots))
               for v in self.variables]                   # upper slot
            + [[1] if str(v) in self.lower_only
               else ([0] if str(v) in self.upper_only else list(slots))
               for v in self.variables]                   # lower slot
            + [list(range(1, len(self.allow_models) + 1))]  # model
            + [list(range(len(self.allow_rho)))]          # rho index
            + ([list(range(len(self.group_choices) + 1))]  # group index
               if self.group_choices else [])
        )

    # --- interface used by SparseEA_AGDS ---------------------------------
    def _get_obj1(self):
        return self._obj_1

    def _get_obj2(self):
        return self._obj_2

    def get_num_parameters(self):
        return len(self._discrete_values)

    def is_discrete(self, i):
        return True

    def get_value(self, i, j=None):
        return random.choice(self._discrete_values[i])

    def get_max_time(self):
        return self._max_time

    def get_termination_iter(self):
        return 10 ** 9

    def use_random_seed(self):
        return True

    def set_random_seed(self):
        random.seed(self._seed)
        np.random.seed(self._seed)

    def get_instance_name(self):
        return self.instance_name

    # --- decoding ---------------------------------------------------------
    # --- constrained reproduction --------------------------------------
    def repair_layout(self, layout):
        """Push a layout back inside the hard constraints, or say why not.

        The genetic operators know nothing about the budget, so an
        unconstrained offspring is mostly infeasible: under the Washington
        constraints a uniform draw violates one 97.6% of the time.  A violating
        individual is scored with the 1e12 sentinel and never fitted, so a
        population that keeps proposing them cannot make progress.

        The repair is deterministic given the layout -- its choices come from a
        generator seeded by the include and tier genes -- so the same child
        always repairs to the same specification and a seeded run replays
        exactly.  One pass applies each rule:

          1. tier genes the domain already fixes (``upper_only``,
             ``lower_only``, the free-length covariate) are rewritten;
          2. a forbidden pair is broken by dropping a member that is neither
             kept nor the only term of its tier;
          3. the term count is trimmed to ``max_terms`` (and to what the two
             tier caps can hold), then topped up to ``min_terms``;
          4. the set is made able to host the rules that name variables or
             tiers: a ``require_lower_any`` term, the ``min_shape_lower`` shape
             terms, and enough lower- and upper-eligible terms for the two tier
             floors.  A term that is not selected cannot be moved into a tier,
             so this has to happen before the tiers are chosen;
          5. every selected term is given a tier by ``assign``, which solves the
             four tier rules (``min_upper``, ``min_lower``, ``max_upper``,
             ``max_lower``) as the one count problem they are.

        Meeting the rules one at a time does not work: a floor met by moving a
        term across can empty the other tier, a term added for a requirement can
        re-form a forbidden pair, and two rules on the same tier can each evict
        the other's term.  The passes therefore repeat until every rule in
        :meth:`constraint_violations` holds or nothing changes, and a layout
        still infeasible then raises ``ConstraintRepairError`` naming the rules.
        Returning it unchanged would hand ``get_fitness`` a proposal it is
        certain to reject, which is the waste this hook exists to remove.

        Rules that no layout can satisfy for these candidates (a ``min_terms``
        above the number of candidates, a floor above its cap) raise on the
        first call instead of quietly producing a run that never fits anything.
        """
        K = self.K
        names = [str(v) for v in self.variables]
        lay = [int(v) for v in layout]
        inc = [1 if v else 0 for v in lay[:K]]
        up = [int(v) for v in lay[K:2 * K]]
        lo = [int(v) for v in lay[2 * K:3 * K]]
        # The same normalisation ``decode`` applies, done once here so every
        # count, cap and floor in the repair measures the model that will be
        # fitted: a declared single-tier covariate has no slot in the other
        # tier, and ``allow_both=False`` keeps a term out of both at once.
        for i, n in enumerate(names):
            if n in self.upper_only:
                lo[i] = 0
            elif n in self.lower_only:
                up[i] = 0
            if not self.allow_both and up[i] and lo[i]:
                lo[i] = 0
        # The seed covers both slot vectors, so the repair stays a deterministic
        # function of the layout it is given.
        seed = zlib.crc32(bytes(max(0, min(255, v))
                                for v in inc + up + lo))
        rng = random.Random(seed)
        dual = [i for i in range(K)
                if names[i] not in self.upper_only
                and names[i] not in self.lower_only]
        kept = set() if self.offset_mode != "none" else {
            i for i, n in enumerate(names) if n == FREE_LENGTH_VAR}
        # Terms a rule asks for, or has no choice about.  They are what makes a
        # tight budget feasible -- one term can satisfy the shape floor and the
        # named requirement at once -- so every other rule drops them last.
        named = ((lambda i: names[i] in self.require_lower_any)
                 if self.require_lower_any else (lambda i: False))
        shape = ((lambda i: names[i] in self.shape_vars)
                 if self.min_shape_lower else (lambda i: False))
        wanted = lambda i: named(i) or shape(i) or i in kept
        lower_ok = lambda i: names[i] not in self.upper_only
        upper_ok = lambda i: names[i] not in self.lower_only

        def members():
            upper = {i for i in range(K) if inc[i] and up[i]}
            lower = {i for i in range(K) if inc[i] and lo[i]}
            return upper, lower

        def size():
            # Coefficients, not covariates: a covariate in both tiers carries
            # one per tier, and the budget and the caps bound coefficients.
            return sum(1 for i in range(K) if inc[i] and up[i]) + \
                sum(1 for i in range(K) if inc[i] and lo[i])

        def chosen():
            return {names[i] for i in range(K) if inc[i]}

        def pair_ok(i):
            trial = chosen() | {names[i]}
            return not any(pair <= trial for pair in self.forbid_together)

        def break_pairs():
            """Drop one member of every co-selected forbidden pair."""
            for _ in range(4 * K):
                up, lo = members()
                clash = [p for p in self.forbid_together if p <= chosen()]
                if not clash:
                    return
                victim = []
                for pair in clash:
                    idx = [i for i in range(K) if inc[i] and names[i] in pair]
                    free = [i for i in sorted(idx) if i not in kept]
                    # Never empty a tier that has a floor: the floor would be
                    # refilled straight away and could re-form the pair.
                    spare = [i for i in free
                             if (i in up and len(up) > max(self.min_upper, 1))
                             or (i in lo and len(lo) > max(self.min_lower, 1))]
                    victim = spare or free
                    if victim:
                        break
                if not victim:
                    return
                inc[rng.choice(victim)] = 0

        def trim():
            """Cut the selected set down to what the caps can hold.

            The budget bounds coefficients, so a dual member spends two: when the
            set is one over, its cheaper repair is to leave one tier rather than
            to drop a whole covariate, which would save two.
            """
            limit = self.max_terms
            if self.max_upper is not None and self.max_lower is not None:
                limit = min(limit, self.max_upper + self.max_lower)
            for _ in range(4 * K):
                if size() <= limit:
                    return
                both = [i for i in range(K)
                        if inc[i] and up[i] and lo[i] and i not in kept]
                if size() - limit == 1 and both:
                    # Leave the tier that can spare the member: a floor emptied
                    # here cannot always be refilled later.
                    n_lo = sum(1 for j in range(K) if inc[j] and lo[j])
                    spare = [i for i in both
                             if n_lo - 1 >= max(self.min_lower, 1)]
                    if spare:
                        lo[rng.choice(spare)] = 0
                        continue
                up_m, lo_m = members()
                pool = [i for i in sorted(up_m | lo_m) if i not in kept
                        and not (i in up_m
                                 and len(up_m) <= max(self.min_upper, 1))
                        and not (i in lo_m
                                 and len(lo_m) <= max(self.min_lower, 1))]
                pool = [i for i in pool if not wanted(i)] or pool
                pool = pool or [i for i in sorted(up_m | lo_m) if i not in kept]
                if not pool:
                    return
                inc[rng.choice(pool)] = 0

        def top_up():
            """Reach the ``min_terms`` floor, respecting forbidden pairs."""
            while size() < max(1, self.min_terms):
                cand = [i for i in range(K) if not inc[i] and pair_ok(i)]
                if not cand:
                    return
                inc[rng.choice(cand)] = 1

        def ensure(count, pred):
            """Select ``count`` terms passing ``pred``, at the cap if needed.

            A rule that names variables -- or that asks for a tier -- cannot be
            satisfied by moving a term that was never selected, so the set is
            completed first.  When the budget is already full, a term no rule
            wants is dropped to make room, which is what lets a
            lower-tier-only floor be met at all when the draw happened to pick
            only upper-eligible candidates.
            """
            for _ in range(4 * K):
                have = [i for i in range(K) if inc[i] and pred(i)]
                if len(have) >= count:
                    return
                cand = [i for i in range(K) if not inc[i] and pred(i) and pair_ok(i)]
                if not cand:
                    return
                if size() >= self.max_terms:
                    sel = [i for i in range(K) if inc[i]]
                    # Make room with a term no other rule is currently relying
                    # on: a surplus shape term can go, the last one the floor
                    # needs cannot, and neither can the one term a named rule
                    # is satisfied by.  Dropping the whole class instead of the
                    # surplus is what left the named rule with no term at all.
                    def expendable(j):
                        if j in kept or pred(j):
                            return False
                        if named(j) and len([x for x in sel if named(x)]) <= 1:
                            return False
                        if shape(j) and len([x for x in sel if shape(x)]) <= \
                                self.min_shape_lower:
                            return False
                        return True

                    spare = [j for j in sel if expendable(j)]
                    if not spare:
                        return
                    inc[rng.choice(spare)] = 0
                inc[rng.choice(cand)] = 1

        def assign():
            """Give every selected term a tier inside the caps and floors.

            The four tier rules are one count problem: a floor is met either by
            moving a term across or by adding one, and applying those one at a
            time lets one rule undo the next.  So the lower-tier count is
            chosen once -- the smallest that meets every floor and fits both
            caps -- and terms are then placed in priority order: terms with no
            other tier available, then the named rules' terms (those satisfying
            both rules first), then the flexible ones.
            """
            sel = [i for i in range(K) if inc[i]]
            if not sel:
                return False
            # Selected but in no tier means selected and carrying no coefficient
            # at once; place it where the draw left room.
            for i in sel:
                if not up[i] and not lo[i]:
                    if upper_ok(i):
                        up[i] = 1
                    else:
                        lo[i] = 1

            def n_up():
                return sum(1 for i in sel if up[i])

            def n_lo():
                return sum(1 for i in sel if lo[i])

            lo_floor = max(self.min_lower, self.min_shape_lower,
                           1 if self.require_lower_any else 0)
            lo_cap = self.max_lower if self.max_lower is not None else 10 ** 9
            up_cap = self.max_upper if self.max_upper is not None else 10 ** 9
            # 1. The upper floor.  A draw can select only lower-tier terms, and
            #    under slot genes nothing else would make room for the upper tier
            #    the model needs.
            for _ in range(4 * K):
                if n_up() >= max(self.min_upper, 1):
                    break
                flex_lo = [i for i in sel if i in dual and lo[i] and not up[i]]
                moved = False
                for i in flex_lo:
                    if n_lo() - 1 >= max(self.min_lower, 1):
                        up[i], lo[i], moved = lo[i], 0, True
                        break
                if not moved:
                    for i in flex_lo:
                        if n_up() + 1 <= up_cap:
                            up[i], moved = lo[i], True
                            break
                if not moved:
                    return False
            # 2. The lower floor.  Prefer moving a flexible member across, which
            #    keeps the coefficient count unchanged; when the upper tier cannot
            #    spare one, put it in both tiers instead -- the placement the
            #    single tier gene could not express.
            for _ in range(4 * K):
                if n_lo() >= lo_floor:
                    break
                flex_up = [i for i in sel if i in dual and up[i] and not lo[i]]
                moved = False
                for i in flex_up:
                    if n_up() - 1 >= max(self.min_upper, 1):
                        lo[i], up[i], moved = up[i], 0, True
                        break
                if not moved:
                    for i in flex_up:
                        if n_lo() + 1 <= lo_cap:
                            lo[i], moved = up[i], True
                            break
                if not moved:
                    return False
            # 3. The caps.  A dual member leaves one tier before a whole
            #    covariate is dropped, which would spend two coefficients to
            #    save one.
            for _ in range(4 * K):
                over_up, over_lo = n_up() - up_cap, n_lo() - lo_cap
                if over_up <= 0 and over_lo <= 0:
                    break
                both = [i for i in sel if up[i] and lo[i]]
                if over_up > 0:
                    spare = [i for i in both
                             if n_up() - 1 >= max(self.min_upper, 1)]
                    if spare:
                        up[spare[0]] = 0
                        continue
                if over_lo > 0:
                    spare = [i for i in both
                             if n_lo() - 1 >= max(self.min_lower, 1)]
                    if spare:
                        lo[spare[0]] = 0
                        continue
                    # Nothing dual to demote: carry a flexible lower member up,
                    # which is the move the single tier gene made for every term.
                    movers = [i for i in sel
                              if i in dual and lo[i] and not up[i]
                              and n_up() + 1 <= up_cap]
                    if movers:
                        up[movers[0]], lo[movers[0]] = lo[movers[0]], 0
                        continue
                if over_up > 0:
                    movers = [i for i in sel
                              if i in dual and up[i] and not lo[i]
                              and n_lo() + 1 <= lo_cap]
                    if movers:
                        lo[movers[0]], up[movers[0]] = up[movers[0]], 0
                        continue
                return False
            # 4. The total coefficient budget.  A member in both tiers spends
            #    two coefficients, so meeting the upper floor by doubling a term
            #    can put the layout one over the cap -- which is what a constant
            #    CMF does when its only term is promoted.  Demote a dual member
            #    rather than drop the covariate: the term stays and the budget
            #    is met.
            for _ in range(4 * K):
                if n_up() + n_lo() <= self.max_terms:
                    return True
                both = [i for i in sel if up[i] and lo[i] and i not in kept]
                keep_lo = [i for i in both if n_lo() - 1 >= self.min_lower]
                keep_up = [i for i in both if n_up() - 1 >= self.min_upper]
                if keep_lo:
                    lo[keep_lo[0]] = 0
                elif keep_up:
                    up[keep_up[0]] = 0
                else:
                    return False
            return n_up() + n_lo() <= self.max_terms

        def fix_pass():
            # 1. tiers the gene domains already fix.  The surviving slot keeps
            #    its drawn status, so forcing a tier does not quietly reset a
            #    random coefficient to a fixed one.
            for i, n in enumerate(names):
                if n in self.upper_only:
                    up[i], lo[i] = (up[i] or 1), 0
                elif n in self.lower_only:
                    lo[i], up[i] = (lo[i] or 1), 0
            for i in kept:
                inc[i], up[i], lo[i] = 1, (up[i] or 1), 0
            # 2. forbidden pairs, then 3. the term budget
            break_pairs()
            trim()
            top_up()
            # 4. the terms the rules need to exist at all
            if self.require_lower_any:
                ensure(1, named)
            if self.min_shape_lower:
                ensure(self.min_shape_lower, shape)
            ensure(max(self.min_lower, 1), lower_ok)
            ensure(max(self.min_upper, 1), upper_ok)
            # A dual-tier term cannot fill both floors at once, so the set also
            # has to be long enough to hold them side by side: one term that may
            # sit in either tier is enough for neither when both tiers have a
            # floor of their own.
            lo_need = max(self.min_lower, self.min_shape_lower,
                          1 if self.require_lower_any else 0)
            floor = max(1, self.min_terms, self.min_upper + lo_need)
            while size() < floor and size() < self.max_terms:
                cand = [i for i in range(K) if not inc[i] and pair_ok(i)]
                if not cand:
                    break
                inc[rng.choice(cand)] = 1
            # 5. every tier at once
            for _ in range(2 * K):
                if assign():
                    return
                # The set cannot host the floors inside the caps.  Drop from the
                # group that is over its cap, or -- when nothing is over -- from
                # the upper-only terms, which is what makes room for a
                # lower-eligible term the floor still needs.  Dropping an
                # arbitrary un-wanted term here is what could empty the set
                # while the floor was the thing missing.
                sel = [i for i in range(K) if inc[i]]
                up_only = [i for i in sel if names[i] in self.upper_only]
                lo_only = [i for i in sel if names[i] in self.lower_only]
                if size() < self.max_terms:
                    # More terms are needed, not fewer: two terms cannot fill a
                    # two-term lower requirement and a one-term upper floor.
                    short = (len([i for i in sel if lower_ok(i)]) < lo_need)
                    cand = [i for i in range(K) if not inc[i] and pair_ok(i)
                            and (lower_ok(i) if short else upper_ok(i))]
                    cand = cand or [i for i in range(K)
                                    if not inc[i] and pair_ok(i)]
                    if cand:
                        inc[rng.choice(cand)] = 1
                        continue
                n_up, n_lo = (sum(1 for i in sel if up[i]),
                              sum(1 for i in sel if lo[i]))
                both = [i for i in sel if up[i] and lo[i]]
                if self.max_upper is not None and n_up > self.max_upper and both:
                    spare = [i for i in both
                             if n_up - 1 >= max(self.min_upper, 1)]
                    if spare:
                        up[spare[0]] = 0
                        continue
                if self.max_lower is not None and n_lo > self.max_lower and both:
                    spare = [i for i in both
                             if n_lo - 1 >= max(self.min_lower, 1)]
                    if spare:
                        lo[spare[0]] = 0
                        continue
                if self.max_upper is not None and n_up > self.max_upper:
                    pool = up_only
                elif self.max_lower is not None and n_lo > self.max_lower:
                    pool = lo_only
                elif up_only and not [i for i in sel if lower_ok(i)]:
                    pool = up_only
                else:
                    pool = [i for i in sel if not wanted(i) and i not in kept]
                if not pool:
                    return
                inc[rng.choice(pool)] = 0

        for _ in range(4):
            before = (tuple(inc), tuple(up), tuple(lo))
            fix_pass()
            lay[:K] = inc
            lay[K:2 * K] = up
            lay[2 * K:3 * K] = lo
            if not self.constraint_violations(self.spec(lay)):
                return self._pin_group(lay)
            if (tuple(inc), tuple(up), tuple(lo)) == before:
                break

        lay[:K] = inc
        lay[K:2 * K] = up
        lay[2 * K:3 * K] = lo
        left = self.constraint_violations(self.spec(lay))
        if left:
            raise ConstraintRepairError(self.instance_name, layout, left)
        return self._pin_group(lay)

    def _pin_group(self, lay):
        """Hold the pooling gene to a value the layout can mean.

        Two rules, and both exist so that one model keeps one spelling.  A gene
        outside the declared domain is written back to the nearest legal value
        rather than left to be decoded as a column that was never offered.  And
        when no coefficient in the specification is random, there is nothing to
        pool: the gene is written 0, exactly as ``rho`` is written 0 when fewer
        than two coefficients are random.  Anything else would let a single
        fitted model appear in the search several times under group names that
        cannot change its likelihood.
        """
        if not self.group_choices:
            return lay
        i = 3 * self.K + 2
        gene = int(lay[i]) if len(lay) > i else 0
        gene = min(max(gene, 0), len(self.group_choices))
        lay[i] = gene
        spec = self.spec(lay)
        if not (any(spec.get("rand_upper") or ())
                or any(spec.get("rand_lower") or ())):
            lay[i] = 0
        return lay

    def layout_group(self, layout):
        """The pooling column a layout names, or None for no pooling.

        The gene is present only when the experiment declares choices.  Without
        them the layout carries none and the experiment's fixed group stands,
        so a layout recorded before the gene existed keeps the meaning it was
        fitted under.
        """
        if not self.group_choices:
            return self.group
        i = 3 * self.K + 2
        gene = int(layout[i]) if len(layout) > i else 0
        gene = min(max(gene, 0), len(self.group_choices))
        return self.group_choices[gene - 1] if gene else None

    def decode(self, layout):
        """The two tier masks and their per-tier mixing, from one layout.

        Returns ``(base_m, loc_m, rand_upper, rand_lower, dist_upper,
        dist_lower, model, rho)``.  The mixing lists are K long and aligned to
        ``self.variables``, not to the selected lists, because the caller indexes
        them positionally per covariate.
        """
        K = self.K
        inc = [int(layout[i]) for i in range(K)]
        model = self.allow_models[int(layout[3 * K]) - 1]
        rho = self.allow_rho[int(layout[3 * K + 1])]
        if self.genes == "v1":
            tier = [int(layout[K + i]) for i in range(K)]
            dst = [int(layout[2 * K + i]) for i in range(K)]
            up = [1 if t in (1, 3) else 0 for t in tier]
            lo = [1 if t in (2, 3) else 0 for t in tier]
            shared = [d != 0 for d in dst]
            dists = [self.allow_dists[d - 1] if d else "normal" for d in dst]
            rand_u, rand_l = list(shared), list(shared)
            dist_u, dist_l = list(dists), list(dists)
        else:
            up = [int(layout[K + i]) for i in range(K)]
            lo = [int(layout[2 * K + i]) for i in range(K)]
            rand_u, rand_l, dist_u, dist_l = [], [], [], []
            for u, l in zip(up, lo):
                rand_u.append(u >= 2)
                rand_l.append(l >= 2)
                dist_u.append(self.allow_dists[u - 2] if u >= 2 else "normal")
                dist_l.append(self.allow_dists[l - 2] if l >= 2 else "normal")
        # A declared single-tier covariate cannot occupy the other tier, however
        # the draw filled its slot; ``allow_both`` is the same rule for one run.
        for i, v in enumerate(self.variables):
            name = str(v)
            if name in self.upper_only or (not self.allow_both and up[i] and lo[i]):
                lo[i], rand_l[i], dist_l[i] = 0, False, "normal"
            if name in self.lower_only:
                up[i], rand_u[i], dist_u[i] = 0, False, "normal"
        base_m = np.array([inc[i] and up[i] > 0 for i in range(K)], float)
        loc_m = np.array([inc[i] and lo[i] > 0 for i in range(K)], float)
        return base_m, loc_m, rand_u, rand_l, dist_u, dist_l, model, rho

    def spec(self, layout):
        base_m, loc_m, rand_u, rand_l, dist_u, dist_l, model, rho = \
            self.decode(layout)
        pick = lambda m: [v for v, k in zip(self.variables, m) if k]
        pr = lambda rs, m: [r for r, k in zip(rs, m) if k]
        pn = lambda ds, m: [n for n, k in zip(ds, m) if k]
        return {"upper": pick(base_m), "lower": pick(loc_m),
                "rand_upper": pr(rand_u, base_m),
                "rand_lower": pr(rand_l, loc_m),
                "dist_upper": pn(dist_u, base_m),
                "dist_lower": pn(dist_l, loc_m),
                "model": model, "group": self.layout_group(layout),
                "rho": rho if sum(pr(rand_u, base_m)) + sum(
                    pr(rand_l, loc_m)) > 1 else 0.0}

    def constraint_violations(self, spec):
        """Every hard constraint ``spec`` breaks, as readable strings.

        This is the single definition of feasibility: ``get_fitness`` rejects a
        layout when the list is non-empty, and ``repair_layout`` uses the same
        call to check its own work, so the repair cannot satisfy a rule the
        evaluator reads differently.

        ``spec`` is the ``{"upper": [...], "lower": [...]}`` mapping from
        :meth:`spec`; a term counts as selected whichever tier it sits in.
        """
        out = []
        upper = [str(v) for v in spec.get("upper", ())]
        lower = [str(v) for v in spec.get("lower", ())]
        n_upper, n_lower = len(upper), len(lower)
        n_terms = n_upper + n_lower
        floor = max(1, self.min_terms)
        if self.offset_mode == "none" and FREE_LENGTH_VAR not in upper:
            out.append(f"{FREE_LENGTH_VAR} must be in the upper tier when the "
                       f"exposure offset is dropped")
        if n_terms < floor:
            out.append(f"needs at least {floor} terms, has {n_terms}")
        if n_terms > self.max_terms:
            out.append(f"allows at most {self.max_terms} terms, has {n_terms}")
        if n_upper < self.min_upper:
            out.append(f"needs at least {self.min_upper} upper-tier terms, "
                       f"has {n_upper}")
        if n_lower < self.min_lower:
            out.append(f"needs at least {self.min_lower} lower-tier terms, "
                       f"has {n_lower}")
        if self.max_upper is not None and n_upper > self.max_upper:
            out.append(f"allows at most {self.max_upper} upper-tier terms, "
                       f"has {n_upper}")
        if self.max_lower is not None and n_lower > self.max_lower:
            out.append(f"allows at most {self.max_lower} lower-tier terms, "
                       f"has {n_lower}")
        if self.require_lower_any and not (set(lower) & self.require_lower_any):
            out.append("requires one of "
                       f"{sorted(self.require_lower_any)} in the lower tier")
        if self.min_shape_lower:
            have = len(set(lower) & self.shape_vars)
            if have < self.min_shape_lower:
                out.append(f"needs {self.min_shape_lower} shape terms in the "
                           f"lower tier, has {have}")
        clash = find_violation(spec, self.forbid_together)
        if clash is not None:
            out.append(f"forbids {clash[0]} with {clash[1]}")
        return out
    def get_fitness(self, layout, multi=False, max_routine=2):
        key = tuple(int(v) for v in layout)
        sp = self.spec(layout)
        key = (tuple(sp["upper"]), tuple(sp["lower"]),
               tuple(sp["rand_upper"]), tuple(sp["rand_lower"]),
               tuple(d for d, r in zip(sp["dist_upper"], sp["rand_upper"]) if r),
               tuple(d for d, r in zip(sp["dist_lower"], sp["rand_lower"]) if r),
               sp["model"], sp["rho"], sp["group"])
        spec_fp = spec_fingerprint(sp)
        if key in self.cache:
            out = dict(self.cache[key])
            out["layout"] = list(layout)
            return out
        if spec_fp is not None and spec_fp in self.fingerprint_cache:
            out = copy.deepcopy(self.fingerprint_cache[spec_fp])
            out["layout"] = list(layout)
            self.Last_Sol = dict(out)
            return out
        violations = self.constraint_violations(sp)
        if violations:
            out = {"layout": list(layout), "bic": 1e12, "n_insig": 1e12}
            self.failure_tracker.record(
                InvalidSpecificationError(
                    "Invalid CMF specification: " + "; ".join(violations)
                ),
                fingerprint=failure_fingerprint(sp),
            )
            self.Last_Sol = dict(out)
            return out
        (base_m, loc_m, rand_u, rand_l, dist_u, dist_l, model, rho) = \
            self.decode(layout)
        K = self.K
        sol = np.concatenate([base_m, loc_m])
        # evaluate_model takes the same candidate list for both tiers; the
        # masks decide which tier each variable is in.  The mixing lists are per
        # tier now, so each half is passed its own rather than one shared copy.
        dists_all = list(dist_u) + list(dist_l)
        coefficients = {}
        fp = failure_fingerprint(sp)
        failed = False
        gate_rejected = False
        try:
            fit, info = G.evaluate_model(
                sol, self.data, self.variables, self.variables,
                model=model, rand_baseline_all=list(rand_u),
                rand_local_all=list(rand_l), R=self.R,
                integration=self.integration, n_hops=self.n_hops,
                dists_all=dists_all, rho=sp["rho"],
                offset_mode=self.offset_mode,
                group_col=self.layout_group(layout))
            fit = float(fit)
            raw_value = info.get("bic", fit) if isinstance(info, dict) else fit
            try:
                raw_bic = float(raw_value)
            except (TypeError, ValueError):
                raw_bic = float("nan")
            coefficients = dict((info or {}).get("coefficients") or {})
            n_insig = (info or {}).get("n_insig")
            if n_insig is None:
                n_insig = 1e12
            else:
                n_insig = int(n_insig)
                if self.insignificance_penalty != 5.0 and np.isfinite(raw_bic):
                    # The engine's own return value always charges 5 per term.
                    fit = raw_bic + self.insignificance_penalty * n_insig
            legacy_score = fit
            if not np.isfinite(fit):
                self.failure_tracker.record(
                    NumericalEstimationError(
                        f"non-finite BIC from CMF fit (value={fit!r})"
                    ),
                    fingerprint=fp,
                )
                fit = 1e12
                n_insig = 1e12
                failed = True
            else:
                if self.min_elasticity_spread > 0:
                    spread = (info or {}).get("elasticity_spread")
                    if (spread is None or not np.isfinite(spread)
                            or spread < self.min_elasticity_spread):
                        fit = 1e12
                        gate_rejected = True
                if self.max_insig is not None and n_insig > self.max_insig:
                    fit = 1e12
                    gate_rejected = True
        except Exception as exc:
            expected = expected_failure(exc, context="CMF AGDS evaluation")
            if expected is None and isinstance(exc, RuntimeError):
                # A CMF estimator RuntimeError is a recoverable candidate-fit
                # failure (the legacy objective contract).  Programming errors
                # such as AttributeError/TypeError/IndexError still propagate.
                expected = NumericalEstimationError(f"CMF estimator failed: {exc}")
            if expected is None:
                raise
            self.failure_tracker.record(expected, fingerprint=fp)
            fit = 1e12
            raw_bic = 1e12
            n_insig = 1e12
            coefficients = {}
            failed = True
        ranking_summary = None
        if not failed:
            candidate = _candidate_from_cmf_info(
                info,
                raw_bic,
                ",".join(str(int(v)) for v in layout),
            )
            if self.ranking_policy.mode == "bic" and np.isfinite(raw_bic):
                candidate.legacy_penalty = legacy_score - raw_bic
            decision = evaluate_ranking(candidate, self.ranking_policy, final=False)
            ranking_summary = decision.as_dict()
            if gate_rejected:
                fit = 1e12
            elif self.ranking_policy.mode == "bic":
                fit = min(legacy_score, 1e12)
            elif np.isfinite(decision.score) and decision.score < 1e12:
                fit = float(decision.score)
            else:
                fit = 1e12
        result = {
            "layout": list(layout),
            "bic": fit,
            "bic_raw": raw_bic,
            "n_insig": n_insig,
        }
        if ranking_summary is not None:
            # ``bic`` is the search objective, kept under its historical name;
            # these report its parts: BIC (``bic_raw``), penalties, and the sum.
            result["ranking_score"] = fit
            result["significance_penalty"] = (
                ranking_summary["significance_penalty"]
                + ranking_summary["unavailable_penalty"]
                + ranking_summary["hierarchy_penalty"])
            result["ranking_summary"] = ranking_summary
        if coefficients:
            result["coefficients"] = coefficients
        if not failed and float(fit) < 1e12:
            # Keep successful fits cached, but never cache failed estimates or
            # rule-rejected penalty values as successful fitness.
            self.cache[key] = dict(result)
            if spec_fp is not None:
                self.fingerprint_cache[spec_fp] = copy.deepcopy(result)
        self.Last_Sol = dict(result)
        return result


def run_agds_search(data, variables, seeds=(0,), pop_size=12, generations=10,
                    patience=0, free_length=False, **objective_kwargs):
    """Run SparseEA-AGDS once per seed.

    In Pareto mode the result includes the full evaluated archive reduced to the
    ``(BIC, n_insig)`` Pareto front.  The per-seed ``fitness`` is the selected
    point under the same rule used by the runner: lowest BIC among
    all-significant points, else lowest n_insig then BIC.

    ``free_length=True`` estimates the exposure exponent instead of imposing
    it, and it is the only switch that does: the unit offset log(LENGTH) is
    dropped (``offset_mode='none'``) and log(length) enters as an upper-tier
    covariate, so a selected model's exponent is ``beta[LOGL]`` itself.  The
    objective keeps the term in the upper tier and in every fitted model.
    """
    policy = coerce_ranking_policy(objective_kwargs.get("ranking_policy"))
    objective_kwargs["ranking_policy"] = policy
    ranking_final_R = objective_kwargs.pop("ranking_final_R", None)
    ranking_max_candidates = int(objective_kwargs.pop("ranking_max_candidates", 5) or 5)
    final_R = int(ranking_final_R or 300)
    if free_length:
        if objective_kwargs.pop("offset_mode", "none") != "none":
            raise ValueError(
                "free_length=True drops the unit exposure offset, so it cannot "
                "be combined with offset_mode='log_length'")
        objective_kwargs["offset_mode"] = "none"
        data, variables = with_free_length(data, variables)
    out = []
    for s in seeds:
        obj = CMFAGDSObjective(data, variables, seed=s,
                               instance_name=f"run_agds_cmf_{s}",
                               **objective_kwargs)
        agds = SparseEA_AGDS(obj, _pop_size=pop_size, _max_iter=generations,
                             _patience=patience)
        res = agds.run()
        obj.failure_tracker.summarize()
        diag = obj.failure_tracker.diagnostics()
        convergence = {}
        if obj.is_multi:
            layout, best_struct, pareto_memory, history = res
            archive = getattr(agds, "pareto_archive", pareto_memory)
            archive = [{**p, "layout": list(p["layout"]),
                        "layout_encoding": obj.encoding} for p in archive]
            for point in archive:
                point.setdefault("spec", obj.spec(point["layout"]))
            front = pareto_front_2d(archive)
            if not front:
                front = [{"layout": list(layout),
                          "bic": float(best_struct["bic"]),
                          "n_insig": int(best_struct.get("n_insig", 1e12)),
                          "spec": obj.spec(layout),
                          "layout_encoding": obj.encoding}]
            if policy.mode != "bic":
                ordered_front = sorted(
                    front,
                    key=lambda p: (
                        float(p.get("bic", 1e12)),
                        int(p.get("n_insig", 10**12)),
                    ),
                )
                selected = ordered_front[0] if ordered_front else {
                    "layout": list(layout), "bic": float(best_struct["bic"]),
                    "n_insig": int(best_struct.get("n_insig", 10**12)),
                    "spec": obj.spec(layout),
                }
            else:
                zero = [p for p in front if int(p["n_insig"]) == 0]
                selected = min(zero or front,
                               key=lambda p: (int(p["n_insig"]), float(p["bic"])))
            if history:
                generations_done, gen_best, inc_best = [], [], []
                for item in history:
                    pop = item.get("pop") or []
                    if not pop:
                        continue
                    bic = min(float(p["bic"]) for p in pop)
                    generations_done.append(int(item["gen"]) + 1)
                    gen_best.append(bic)
                    inc_best.append(bic)
                convergence = {"generation": generations_done,
                               "incumbent_bic": inc_best,
                               "generation_best_bic": gen_best}
            fit = float(selected["bic"])
            raw_bic = fit
            if selected.get("bic_raw") is not None:
                try:
                    raw_bic = float(selected["bic_raw"])
                except (TypeError, ValueError):
                    pass
            ranking_score = fit
            spec = selected["spec"]
            selected_layout = list(selected["layout"])
            selected_n_insig = int(selected["n_insig"])
            ranking_payload = None
            ranking_eligible = True
            if policy.mode != "bic":
                ranked = _agds_verify_candidates(
                    data,
                    obj,
                    [
                        (p["layout"], p.get("spec"), p.get("bic", 1e12))
                        for p in sorted(
                            front,
                            key=lambda p: (
                                float(p.get("bic", 1e12)),
                                int(p.get("n_insig", 10**12)),
                            ),
                        )
                    ],
                    policy,
                    final_R=final_R,
                    max_candidates=ranking_max_candidates,
                )
                ranking_payload = {
                    "mode": policy.mode,
                    "ranked": [d.as_dict() for d in ranked],
                    "winner": None,
                    "winner_eligible": False,
                }
                if ranked and ranked[0].eligible:
                    win = ranked[0]
                    cand = win.candidate
                    selected_layout = list(cand.metadata.get("layout", selected_layout))
                    spec = cand.metadata.get("spec", spec)
                    raw_bic = float(win.bic)
                    ranking_score = float(win.score)
                    fit = raw_bic
                    selected_n_insig = len(win.insignificant_terms) + len(win.unavailable_terms)
                    ranking_payload["winner"] = win.as_dict()
                    ranking_payload["winner_eligible"] = True
                else:
                    ranking_eligible = False
                    selected_layout = None
                    spec = None
                    fit = float("inf")
                    raw_bic = float("inf")
                    ranking_score = float("inf")
                    selected_n_insig = 10**12
                    ranking_payload["reason"] = (
                        "no candidate met the final significance and refit requirements"
                    )
            out.append({"seed": s, "fitness": fit,
                        "bic_raw": raw_bic,
                        "layout": selected_layout,
                        # The encoding without which the layout decodes to a
                        # different model: stored beside every saved layout.
                        "layout_encoding": obj.encoding,
                        "spec": spec, "n_evaluated": len(obj.cache),
                        "convergence": convergence,
                        "selected_n_insig": selected_n_insig,
                        "ranking_policy": policy.mode,
                        "ranking_eligible": ranking_eligible,
                        "ranking_score": ranking_score,
                        "significance_penalty": (
                            ranking_score - raw_bic
                            if np.isfinite(raw_bic) else float("nan")),
                        "inference_note": POST_SELECTION_NOTE,
                        "significance_ranking": ranking_payload,
                        "pareto_front": front,
                        "pareto_size": len(front),
                        "failure_counts": dict(diag["failure_counts"]),
                        "failures": [dict(f) for f in diag["failures"]],
                        "failure_diagnostics": diag,
                        "search_diagnostics": getattr(agds, "search_diagnostics", None)})
            print(f"[search] seed {s}: Pareto={len(front)} "
                  f"selected BIC={fit:.3f} n_insig={selected_n_insig} "
                  f"({len(convergence.get('generation', []))} generations)")
        else:
            layout = list(res[0])
            fit = float(res[1])
            raw_bic = fit
            ranking_score = fit
            if policy.mode == "bic" and fit < 1e12:
                # The incumbent score includes the insignificance penalty; the
                # cached evaluation holds the BIC on its own.
                raw_bic = float(obj.get_fitness(layout).get("bic_raw", fit))
            # Single-objective AGDS returns the per-generation incumbent trace
            # as positions 4-6.  Persist it so a completed run can show
            # convergence, not just the final winner.
            if isinstance(res, tuple) and len(res) >= 7:
                _, _, _, _, iter_axis, incumbent_collection, best_collection = res
                convergence = {
                    "generation": [int(g) + 1 for g in iter_axis],
                    "incumbent_bic": [float(v) for v in incumbent_collection],
                    "generation_best_bic": [float(v) for v in best_collection],
                }
            spec = obj.spec(layout)
            ranking_payload = None
            ranking_eligible = True
            if policy.mode != "bic":
                source = []
                for cached in (getattr(obj, "cache", {}) or {}).values():
                    if isinstance(cached, dict) and "layout" in cached:
                        source.append(
                            (
                                cached["layout"],
                                cached.get("spec"),
                                cached.get("bic", 1e12),
                            )
                        )
                source.append((layout, spec, fit))
                ranked = _agds_verify_candidates(
                    data,
                    obj,
                    source,
                    policy,
                    final_R=final_R,
                    max_candidates=ranking_max_candidates,
                )
                ranking_payload = {
                    "mode": policy.mode,
                    "ranked": [d.as_dict() for d in ranked],
                    "winner": None,
                    "winner_eligible": False,
                }
                if ranked and ranked[0].eligible:
                    win = ranked[0]
                    cand = win.candidate
                    layout = list(cand.metadata.get("layout", layout))
                    spec = cand.metadata.get("spec", spec)
                    raw_bic = float(win.bic)
                    ranking_score = float(win.score)
                    fit = raw_bic
                    ranking_payload["winner"] = win.as_dict()
                    ranking_payload["winner_eligible"] = True
                else:
                    ranking_eligible = False
                    layout = None
                    spec = None
                    fit = float("inf")
                    raw_bic = float("inf")
                    ranking_score = float("inf")
                    ranking_payload["reason"] = (
                        "no candidate met the final significance and refit requirements"
                    )
            out.append({"seed": s, "fitness": fit,
                        "bic_raw": raw_bic,
                        "layout": layout,
                        "layout_encoding": obj.encoding,
                        "spec": spec, "n_evaluated": len(obj.cache),
                        "convergence": convergence,
                        "ranking_policy": policy.mode,
                        "ranking_eligible": ranking_eligible,
                        "ranking_score": ranking_score,
                        "significance_penalty": (
                            ranking_score - raw_bic
                            if np.isfinite(raw_bic) else float("nan")),
                        "inference_note": POST_SELECTION_NOTE,
                        "significance_ranking": ranking_payload,
                        "failure_counts": dict(diag["failure_counts"]),
                        "failures": [dict(f) for f in diag["failures"]],
                        "failure_diagnostics": diag,
                        "search_diagnostics": getattr(agds, "search_diagnostics", None)})
            if convergence:
                print(f"[search] seed {s}: best={float(fit):.3f} "
                      f"({len(convergence['generation'])} generations)")
    if policy.mode != "bic":
        def _policy_key(r):
            val = float(r.get("ranking_score", r.get("fitness", float("inf"))))
            if not np.isfinite(val):
                val = float("inf")
            return (0 if r.get("ranking_eligible", True) else 1,
                    val, int(r.get("selected_n_insig", 10**12)))
        return sorted(out, key=_policy_key)
    if any("selected_n_insig" in r for r in out):
        return sorted(out, key=lambda r: (r.get("selected_n_insig", 0),
                                          r["fitness"]))
    return sorted(out, key=lambda r: r["fitness"])


def aadt_attribution(params, selected_baseline, selected_local, rand_baseline,
                     rand_local, data, model="poisson",
                     levels=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """CMF of each lower-tier term at AADT quantiles (CMF = AADT**beta for a
    unit change) plus the mean elasticity of crashes with respect to AADT."""
    labels = G._param_labels(selected_baseline, selected_local,
                             rand_baseline, rand_local, model)
    p = dict(zip(labels, np.asarray(params, float)))
    aadt = data["AADT"].to_numpy(float)
    qs = np.quantile(aadt, levels)
    rows = []
    for v in selected_local:
        for q, a in zip(levels, qs):
            rows.append({"term": v, "quantile": q, "aadt": a,
                         "cmf": float(a ** p[f"beta[{v}]"])})
    elast = p["beta0"] + sum(
        p[f"beta[{v}]"] * float(data[v].mean()) for v in selected_local)
    return pd.DataFrame(rows), float(elast)


def aadt_elasticity(params, selected_baseline, selected_local, rand_baseline,
                    rand_local, data, model="poisson"):
    """Site-specific elasticity of crashes with respect to AADT.

    The model has ``log mu_i = alpha_i + B_i log(AADT_i)``; ``B_i`` is the
    lower-tier contribution and is what varies with the shape covariates.

    The random flags are required, not optional: they decide whether
    ``_param_labels`` emits a ``sigma_*`` entry, so a label list built with them
    forced to False is one entry shorter per random term than ``params``.  Zipping
    the two then shifts every coefficient (beta0 picks up sigma_alpha[..], each
    beta picks up its neighbour) and the reported spread is the spread of the
    wrong model -- for the qld winner, 815.8 where the specification implies 0.5.
    """
    labels = G._param_labels(selected_baseline, selected_local,
                             rand_baseline, rand_local, model)
    p = dict(zip(labels, np.asarray(params, dtype=float)))
    if not selected_local:
        return np.full(len(data), p["beta0"], dtype=float)
    z = data[list(selected_local)].to_numpy(dtype=float)
    beta = np.asarray([p[f"beta[{v}]"] for v in selected_local], dtype=float)
    return p["beta0"] + z @ beta


def boundary_lrt_pvalue(lr):
    """p-value for H0: sigma = 0 against H1: sigma > 0, one variance component.

    The null sits on the boundary of the parameter space (sigma >= 0), so the
    likelihood-ratio statistic is not chi-squared with one degree of freedom: it
    follows the 50:50 mixture 0.5*chi2_0 + 0.5*chi2_1 (Chernoff 1954;
    Self & Liang 1987; Stram & Lee 1994).  In practice that is half the naive
    chi2_1 p-value, and p = 0.5 when the restricted fit is no worse - a nominal
    chi2_1 tail probability would overstate the evidence for heterogeneity.
    """
    lr = float(lr)
    if not np.isfinite(lr) or lr <= 0:
        return 0.5
    return float(0.5 * chi2.sf(lr, 1))


def _sigma_column(spec, tier, k):
    """Draw column and parameter label of one random term.

    Draw order is baseline random terms first, then local ones, so a term's
    column in ``draws`` is its position among the random terms of that order.
    """
    ru = spec["rand_upper"]
    key = "alpha" if tier == "upper" else "beta"
    if tier == "upper":
        col = sum(1 for f in ru[:k] if f)
    else:
        col = sum(ru) + sum(1 for f in spec["rand_lower"][:k] if f)
    return col, f"sigma_{key}[{spec[tier][k]}]"


def _restricted_ll_common_draws(fit, spec, tier, k, R, integration="halton"):
    """Refit with one sigma pinned at zero, on the full model's own draws.

    The restricted model has one fewer random dimension, so fitting it from
    scratch would generate a different Halton set and the two likelihoods would
    differ partly by simulation noise.  Dropping that term's draw column instead
    keeps every other draw identical, which makes the models exactly nested and
    the LR a genuine likelihood-ratio statistic for the simulated likelihood.
    Returns the restricted negative log-likelihood at its optimum.
    """
    labels = G._param_labels(spec["upper"], spec["lower"],
                             spec["rand_upper"], spec["rand_lower"],
                             spec["model"])
    col, sigma_label = _sigma_column(spec, tier, k)
    drop = labels.index(sigma_label)
    keep = [i for i in range(len(labels)) if i != drop]

    ru, rl = list(spec["rand_upper"]), list(spec["rand_lower"])
    (ru if tier == "upper" else rl)[k] = False

    draws = np.delete(np.asarray(fit["draws"]), col, axis=2)
    bounds = [b for i, b in enumerate(G._sigma_bounds(
        spec["upper"], spec["lower"], spec["rand_upper"],
        spec["rand_lower"], spec["model"])) if i != drop]

    obj = G.make_objective(fit["y"], fit["A"], fit["B"], fit["L"],
                           tuple(ru), tuple(rl), draws, R, spec["model"],
                           fit["offset"], None, integration, 7)
    p0 = np.asarray(fit["params"], dtype=float)[keep]
    res = G.run_optimizer_bounded(obj, p0, bounds, method="SLSQP", maxiter=2000)
    best = np.asarray(res.params, dtype=float)
    f = float(obj(G.jnp.array(best)))
    try:
        xp, fp = G._newton_polish(obj, best, bounds)
        if np.isfinite(fp) and fp < f:
            f = float(fp)
    except Exception:                                   # pragma: no cover
        pass
    return f


def sigma_boundary_lrt(data, spec, R=300, integration="halton", ll_full=None,
                       fit=None):
    """One-at-a-time LR test of each random term against sigma = 0.

    Refits the same model with one random term turned fixed (its sigma pinned at
    zero) and compares the simulated likelihoods.  ``fit`` carries the full
    model's ``y``/``A``/``B``/``L``/``draws``/``params``/``offset`` (as returned
    in ``refit_and_report(...).fit_parts``); the restricted model then uses the
    full model's draws with that term's column removed, so the comparison is
    exactly nested rather than partly simulation noise.  Without ``fit`` the
    full model is fitted here first.  Quadrature integration has no draw matrix
    to share, so it falls back to an independent restricted fit.

    Returns ``{(tier, term): {lr, p, ll_restricted}}``; the p-value uses the
    boundary mixture, see ``boundary_lrt_pvalue``.  This is the formal
    counterpart of the sigma/SE screen, which is only a heuristic because the
    Wald interval of a boundary parameter is not trustworthy near zero.
    """
    common = (integration == "halton" and fit is not None
              and fit.get("draws") is not None)
    if fit is None:
        full = refit_and_report(data, spec, R=R, integration=integration)
        ll_full = full.ll if ll_full is None else ll_full
        fit = full.fit_parts
        common = integration == "halton"

    if common and ll_full is None:
        obj = G.make_objective(fit["y"], fit["A"], fit["B"], fit["L"],
                               tuple(spec["rand_upper"]),
                               tuple(spec["rand_lower"]), fit["draws"], R,
                               spec["model"], fit["offset"], None,
                               integration, 7)
        ll_full = -float(obj(G.jnp.array(np.asarray(fit["params"], float))))

    out = {}
    for tier in ("upper", "lower"):
        flags_key = f"rand_{tier}"
        for k, (v, is_rand) in enumerate(zip(spec[tier], spec[flags_key])):
            if not is_rand:
                continue
            if common:
                neg_ll = _restricted_ll_common_draws(fit, spec, tier, k, R,
                                                     integration)
            else:
                restricted = dict(spec)
                restricted["rand_upper"] = list(spec["rand_upper"])
                restricted["rand_lower"] = list(spec["rand_lower"])
                restricted[f"rand_{tier}"] = [
                    False if i == k else f
                    for i, f in enumerate(restricted[f"rand_{tier}"])]
                neg_ll = -refit_and_report(data, restricted, R=R,
                                           integration=integration).ll
            lr = 2.0 * (float(ll_full) + float(neg_ll))
            out[(tier, v)] = {"lr": lr, "p": boundary_lrt_pvalue(lr),
                              "ll_restricted": -float(neg_ll),
                              "common_draws": bool(common)}
    return out


def tier_screen(data, variables, R=20, delta=2.0, model="poisson",
                integration="halton"):
    """Candidates with no evidence of shifting the AADT elasticity.

    Fits each candidate alone in the upper tier and alone in the lower tier and
    compares BIC.  Only a *clear* preference for the upper tier (BIC lower by at
    least ``delta`` on the same rows) is reported as ``upper-only``; anything
    closer stays eligible for either tier.

    The asymmetry is deliberate.  This is a screen, not a test: on a dataset with
    a few hundred crashes it has little power, so treating a failed-to-detect
    interaction as absent would push most candidates out of the only tier that
    makes the model hierarchical.  Requiring the data to prefer upper instead
    means the rule can only fire where the lower placement is actively worse.

    Returns ``{variable: {"bic_upper", "bic_lower", "delta", "verdict"}}`` with
    verdict one of ``upper`` / ``either`` / ``failed``.
    """
    out = {}
    base = dict(model=model, rho=0.0)
    for v in variables:
        if v not in data.columns:
            continue
        specs = {
            "upper": {**base, "upper": [v], "lower": [],
                      "rand_upper": [False], "rand_lower": [],
                      "dist_upper": ["normal"], "dist_lower": []},
            "lower": {**base, "upper": [], "lower": [v],
                      "rand_upper": [], "rand_lower": [False],
                      "dist_upper": [], "dist_lower": ["normal"]},
        }
        rec = {}
        for where, spec in specs.items():
            try:
                rec[where] = float(refit_and_report(
                    data, spec, R=R, integration=integration, lrt=False).bic)
            except Exception as exc:                # pragma: no cover - diagnostic
                rec[where] = float("nan")
                print(f"  [tier] {v} could not be fitted in the {where} tier: {exc}")
        if not (np.isfinite(rec["upper"]) and np.isfinite(rec["lower"])):
            out[v] = {**rec, "delta": float("nan"), "verdict": "failed"}
            continue
        gap = rec["upper"] - rec["lower"]      # < 0 means upper fits better
        out[v] = {**rec, "delta": float(gap),
                  "verdict": "upper" if gap <= -float(delta) else "either"}
    return out


def aadt_variation_screen(data, variables, R=20, alpha=0.05, delta=2.0,
                          model="poisson", integration="halton"):
    """Does each candidate's effect actually vary with AADT?

    ``tier_screen`` asks *where* a term fits better; this asks whether it varies
    at all, which is the prior question.  For each candidate it nests the upper-only
    fit inside the fit where the same term also enters the lower tier — the
    coefficient that multiplies ``log(AADT)`` — so the additional parameter *is*
    the interaction.  One parameter, one likelihood-ratio test:

    * ``varying``  — the interaction is significant (p < ``alpha``) **and** BIC
      improves on the upper-only fit;
    * ``weak``     — significant by the LR test but not worth the BIC penalty;
    * ``none``     — no evidence the effect scales with traffic;
    * ``failed`` / ``unsupported`` — the comparison could not be made, or the term
      has too few observations in its minority class to say anything.

    Splitting ``weak`` out matters: with n in the thousands the BIC penalty
    (~log n per parameter) is far stricter than p < 0.05, so a term can be
    nominally significant and still not earn its place.

    Fits carry no random parameters, so they are deterministic: the result does
    not depend on ``R`` or the draws.
    """
    out = {}
    for v in variables:
        if v not in data.columns:
            continue
        col = pd.to_numeric(data[v], errors="coerce").to_numpy(float)
        col = col[np.isfinite(col)]
        if col.size == 0 or np.ptp(col) == 0:
            out[v] = {"verdict": "unsupported", "reason": "no variation"}
            continue
        if _is_binary(pd.Series(col)):
            minority = int(min((col > 0).sum(), (col == 0).sum()))
            if minority < 10:
                out[v] = {"verdict": "unsupported",
                          "reason": f"only {minority} rows in the minority class"}
                continue
        base = dict(model=model, rho=0.0)
        spec_a = {**base, "upper": [v], "lower": [], "rand_upper": [False],
                  "rand_lower": [], "dist_upper": ["normal"], "dist_lower": []}
        spec_b = {**base, "upper": [v], "lower": [v], "rand_upper": [False],
                  "rand_lower": [False], "dist_upper": ["normal"],
                  "dist_lower": ["normal"]}
        try:
            fa = refit_and_report(data, spec_a, R=R, integration=integration, lrt=False)
            fb = refit_and_report(data, spec_b, R=R, integration=integration, lrt=False)
        except Exception as exc:                    # pragma: no cover - diagnostic
            out[v] = {"verdict": "failed", "reason": str(exc)}
            continue
        lr = 2.0 * (float(fb.ll) - float(fa.ll))
        p = float(chi2.sf(max(lr, 0.0), 1)) if np.isfinite(lr) else float("nan")
        dbic = float(fb.bic) - float(fa.bic)        # < 0: interaction earns its keep
        if not np.isfinite(p):
            verdict = "failed"
        elif p < alpha and dbic < 0:
            verdict = "varying"
        elif p < alpha:
            verdict = "weak"
        else:
            verdict = "none"
        out[v] = {"verdict": verdict, "lr": lr, "p": p, "delta_bic": dbic,
                  "bic_upper": float(fa.bic), "bic_both": float(fb.bic)}
    return out


def implied_correlation(params, labels, rho):
    """Correlation matrix of the random coefficients, with the signs resolved.

    ``rho`` is the correlation of the underlying draws.  A fitted sigma may be
    negative, which reverses that coefficient, so two coefficients whose sigmas
    differ in sign are correlated at ``-rho``.  Reading ``rho`` or the size of
    the sigmas alone would report such a pair with the wrong sign.  Mixing
    distributions other than the normal keep the sign but not the exact value.
    """
    names = [lab for lab in labels if lab.startswith("sigma_")]
    signs = np.array([1.0 if params[labels.index(n)] >= 0 else -1.0
                      for n in names])
    matrix = float(rho or 0.0) * np.outer(signs, signs)
    np.fill_diagonal(matrix, 1.0)
    return pd.DataFrame(matrix, index=names, columns=names)


def refit_and_report(data, spec, R=300, integration="halton", lrt=False,
                     forbid_together=None, upper_only=None, lower_only=None,
                     shape_vars=None, min_shape_lower=0,
                     offset_mode=None, start_params=None,
                     with_hessian=False):
    """Final fit of a winning specification with inference, identification
    check, CMF catalogue and AADT attribution.

    Pass ``forbid_together`` to refuse a specification that co-selects a pair
    the design cannot identify separately — the search never produces one, but a
    specification recorded before the constraint existed can still be refitted
    here, and that should fail loudly rather than fit.  ``shape_vars`` and
    ``min_shape_lower`` are the same final guard for the geometry-count rule.

    ``offset_mode`` defaults to the convention the specification itself implies
    (``offset_mode_for``): a specification with an upper-tier log-length term
    estimates the exponent without the unit offset, and any other is fitted
    with it.  Passing the mode explicitly overrides that, and a specification
    that disagrees with it raises instead of fitting exposure twice.

    ``start_params`` seeds the fit at a recorded parameter vector (a label ->
    value mapping, e.g. a summary's ``searched.params``) instead of the
    informed start, so an archived winner is re-reported through this same
    path rather than by rebuilding a report around the engine.
    """
    if offset_mode is None:
        offset_mode = offset_mode_for(spec)
    shape_lower = sorted(
        set(map(str, spec.get("lower", []))) & set(map(str, shape_vars or ())))
    if len(shape_lower) < int(min_shape_lower):
        raise ValueError(
            f"specification has {len(shape_lower)} lower-tier shape term(s) "
            f"({shape_lower}); at least {int(min_shape_lower)} are required")
    bad = find_violation(spec, forbid_together) if forbid_together else None
    if bad:
        raise ValueError(
            f"specification selects {bad[0]} and {bad[1]} together; that pair "
            "is unidentifiable side by side (see derive_forbidden_pairs)")
    if upper_only:
        stray = sorted(set(map(str, spec.get("lower", []))) & set(map(str, upper_only)))
        if stray:
            raise ValueError(
                f"specification puts {stray} in the lower (AADT-dependent) tier, "
                "but they are declared upper-only: their effect is not modelled "
                "as scaling with AADT")
    if lower_only:
        stray = sorted(set(map(str, spec.get("upper", []))) & set(map(str, lower_only)))
        if stray:
            raise ValueError(
                f"specification puts {stray} in the upper (plain-CMF) tier, "
                "but they are declared lower-only: they are exposure or "
                "traffic-composition counts, whose effect is modelled as "
                "scaling with AADT rather than as a treatment CMF")
    # The tier and pairing rules are the engine's (``check_exposure_terms``),
    # reached through ``fit_final_model``; only the data itself is checked here.
    if offset_mode == "none" and FREE_LENGTH_VAR not in data.columns:
        raise ValueError(
            "offset_mode='none' fits the specification's log-length "
            "covariate; add it to the data with with_free_length()")
    from .cmf_catalogue import build_cmf_catalogue
    ru, rl = spec["rand_upper"], spec["rand_lower"]
    ordered = [d for d, r in zip(spec["dist_upper"], ru) if r] + \
              [d for d, r in zip(spec["dist_lower"], rl) if r]
    if isinstance(start_params, dict):
        start_params = np.array(
            [float(start_params[lbl]) for lbl in G._param_labels(
                spec["upper"], spec["lower"], ru, rl, spec["model"])],
            dtype=float)
    res, y, A, B, L, draws, _, off = G.fit_final_model(
        data, spec["upper"], spec["lower"], ru, rl, model=spec["model"],
        R=R, integration=integration, dists=ordered, rho=spec["rho"],
        offset_mode=offset_mode, start_params=start_params,
        group_col=spec.get("group"))
    cov = G.observed_covariance(res, y, A, B, L, ru, rl, draws,
                                spec["model"], off, integration)
    # A fitted sigma can come back negative because the likelihood is even in
    # sigma: with draws u and -u the model is the same, though a *fixed* finite
    # draw set is not exactly symmetric, so the sign must NOT be flipped here —
    # that would move the parameters off the optimum of the very likelihood the
    # draws define.  For independent terms the sign is simply not identified; the
    # catalogue reports the magnitude, and the reported fit stays exactly where
    # the optimiser left it.  With a correlation the relative signs do carry
    # information, which ``implied_correlation`` reports.
    labels = G._param_labels(spec["upper"], spec["lower"], ru, rl,
                             spec["model"])
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    ident = G.identification_report(res, y, A, B, L, spec["upper"],
                                    spec["lower"], ru, rl, draws,
                                    spec["model"], off, integration)
    cat = build_cmf_catalogue(res.params, se, data, spec["upper"],
                              spec["lower"], ru, rl, spec["model"],
                              dists=ordered)
    cat["lrt"] = np.nan
    cat["lrt_p"] = np.nan
    attr, elast = aadt_attribution(res.params, spec["upper"], spec["lower"],
                                   ru, rl, data, spec["model"])
    elast_site = aadt_elasticity(res.params, spec["upper"], spec["lower"],
                                 ru, rl, data, spec["model"])
    elast_p05, elast_p95 = np.quantile(elast_site, [0.05, 0.95])
    elast_spread = float(elast_p95 - elast_p05)

    # Fit statistics on the SAME draws the refit used, so the searched model
    # and any comparison model can be reported on one scale.
    ll = float("nan")
    bic = float("nan")
    hessian = None
    # A non-zero correlation was chosen from the data, so it costs a parameter
    # here exactly as it does in the search (``evaluate_model``).
    correlated = bool(spec["rho"]) and sum(ru) + sum(rl) > 1
    n_params = int(G.count_params(ru, rl, spec["model"])) + int(correlated)
    try:
        obj = G.make_objective(y, A, B, L, ru, rl, draws, R, spec["model"],
                               off, None, integration, 7)
        ll = -float(obj(G.jnp.array(res.params)))
        if np.isfinite(ll):
            bic = float(-2.0 * ll + n_params * np.log(len(y)))
        if with_hessian:
            hessian = np.asarray(
                G.jax.hessian(obj)(G.jnp.asarray(res.params)), dtype=float
            )
    except Exception as exc:  # pragma: no cover - diagnostics only
        hessian = None
        print(f"  [refit] fit statistics unavailable: {exc}")

    lrt_tests = {}
    if lrt and (any(ru) or any(rl)) and np.isfinite(ll):
        lrt_tests = sigma_boundary_lrt(
            data, spec, R=R, integration=integration, ll_full=ll,
            fit={"y": y, "A": A, "B": B, "L": L, "draws": draws,
                 "params": np.asarray(res.params, dtype=float), "offset": off})
        for (tier, term), t in lrt_tests.items():
            m = (cat["tier"] == tier) & (cat["term"] == term)
            cat.loc[m, "lrt"] = t["lr"]
            cat.loc[m, "lrt_p"] = t["p"]

    return SimpleNamespace(result=res, cov=cov, se=se, identification=ident,
                           catalogue=cat, attribution=attr, ll=ll, bic=bic,
                           lrt=lrt_tests, hessian=hessian,
                           n_params=n_params, n_obs=int(len(y)),
                           labels=labels,
                           correlation=implied_correlation(
                               np.asarray(res.params, dtype=float), labels,
                               spec["rho"]),
                           mean_aadt_elasticity=elast,
                           elasticity_spread=elast_spread,
                           elasticity_p05=float(elast_p05),
                           elasticity_p95=float(elast_p95),
                           elasticity_range=float(np.ptp(elast_site)),
                           fit_parts={"y": y, "A": A, "B": B, "L": L,
                                      "draws": draws,
                                      "params": np.asarray(res.params, dtype=float),
                                      "offset": off})
