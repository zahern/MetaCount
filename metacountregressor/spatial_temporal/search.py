"""Candidate model search over canonical spatial-temporal specifications (issue #67).

A *base* :class:`SpatialTemporalSpec` describes the richest structure worth
considering. :class:`CandidateSpace` turns it into genes, one per term block:

* each spatial fixed effect (in / out),
* trend level (``none`` .. the base trend),
* each cyclic term (in / out),
* each harmonic's order (0 .. base order),
* the event layer (off / windows), its relative-time level and each event
  covariate (only with the event layer on),
* each interaction (only when both of its main effects are present -- the
  main-effect hierarchy),

and decodes any genome back into a valid canonical specification. Exposure,
offset and dependence declarations are carried over unchanged. Different base
specifications therefore produce different candidate sets.

:func:`search_spatial_temporal` pairs candidates with model families, rejects
incompatible pairs *before* estimation (family capabilities), fits the rest
(cached by the package's effective-spec fingerprint), and ranks them with
:mod:`metacountregressor.significance` -- ``bic``,
``significance_constrained`` or ``significance_penalized``, with one
joint-Wald term per parameter group and the interaction hierarchy. Small
spaces are searched exhaustively; larger ones by greedy backward elimination
from the full model. The winner is refitted for verification before final
selection and can be validated on held-out rows.

P-values computed during the search are exploratory (see
:mod:`metacountregressor.significance`); refit the selected specification
before reporting inference.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..search_fingerprint import spec_fingerprint
from ..significance import RankingPolicy, coerce_ranking_policy, evaluate, rank
from .compiler import RankDeficiencyError
from .estimation import (
    FAMILIES,
    EstimationError,
    FittedSpatialTemporalModel,
    check_family_capabilities,
    fit_spatial_temporal,
)
from .specification import SpatialTemporalSpec, SpecificationError, UnsupportedCapabilityError

__all__ = ["CandidateSpace", "Gene", "SearchResult", "search_spatial_temporal"]

_TREND_LEVELS = ("none", "linear", "quadratic")
_RT_LEVELS = ("none", "linear", "quadratic")


@dataclass(frozen=True)
class Gene:
    """One term block of the candidate space."""

    name: str
    kind: str
    choices: tuple

    @property
    def full(self):
        return self.choices[-1]


class CandidateSpace:
    """Genes derived from a base specification, and genome -> spec decoding."""

    def __init__(self, base: SpatialTemporalSpec):
        if not isinstance(base, SpatialTemporalSpec):
            raise SpecificationError("base must be a SpatialTemporalSpec")
        self.base = base
        self._base_dict = base.to_dict()
        sp, tp, ev = base.spatial, base.temporal, base.event
        genes = [Gene(f"fixed:{c}", "fixed", (False, True)) for c in sp.fixed_effects]
        if tp.trend != "none":
            genes.append(Gene("trend", "trend",
                              _TREND_LEVELS[: _TREND_LEVELS.index(tp.trend) + 1]))
        genes += [Gene(f"cyclic:{c}", "cyclic", (False, True)) for c in tp.cyclic]
        genes += [Gene(f"harmonic:{i}", "harmonic", tuple(range(h.order + 1)))
                  for i, h in enumerate(tp.harmonics)]
        if ev is not None:
            genes.append(Gene("event", "event", (False, True)))
            if ev.relative_time != "none":
                genes.append(Gene("relative_time", "relative_time",
                                  _RT_LEVELS[: _RT_LEVELS.index(ev.relative_time) + 1]))
            genes += [Gene(f"event_cov:{c}", "event_cov", (False, True)) for c in ev.covariates]
        genes += [Gene(f"interaction:{it.name}", "interaction", (False, True))
                  for it in base.interactions]
        self.genes = tuple(genes)

    # -- genomes -----------------------------------------------------------
    @property
    def full_genome(self) -> tuple:
        return tuple(g.full for g in self.genes)

    def size(self) -> int:
        n = 1
        for g in self.genes:
            n *= len(g.choices)
        return n

    def describe(self, genome: Sequence) -> dict:
        return {g.name: v for g, v in zip(self.genes, genome)}

    def normalise(self, genome: Sequence) -> Optional[tuple]:
        """Apply hierarchy rules; return ``None`` for a genome with no terms."""
        values = dict(zip((g.name for g in self.genes), genome))
        ev_on = values.get("event", False)
        for g in self.genes:
            if g.kind in ("relative_time", "event_cov") and not ev_on:
                values[g.name] = g.choices[0]
        for it in self.base.interactions:
            key = f"interaction:{it.name}"
            if values.get(key) and not all(self._term_present(t, values)
                                           for t in (it.left, it.right)):
                values[key] = False
        return tuple(values[g.name] for g in self.genes)

    def _term_present(self, term: str, values: Mapping[str, Any]) -> bool:
        sp, tp, ev = self.base.spatial, self.base.temporal, self.base.event
        if term in sp.fixed_effects:
            return bool(values.get(f"fixed:{term}"))
        if term in tp.cyclic:
            return bool(values.get(f"cyclic:{term}"))
        if term == "trend":
            return values.get("trend", "none") != "none"
        if term == "harmonic":
            return any(values.get(f"harmonic:{i}", 0) > 0 for i in range(len(tp.harmonics)))
        if ev is not None:
            if term == "event" or term in {w.name for w in ev.windows}:
                return bool(values.get("event"))
            if term == "relative_time":
                return bool(values.get("event")) and values.get("relative_time", "none") != "none"
            if term in ev.covariates:
                return bool(values.get("event")) and bool(values.get(f"event_cov:{term}"))
        return False

    def decode(self, genome: Sequence) -> SpatialTemporalSpec:
        values = dict(zip((g.name for g in self.genes), self.normalise(genome)))
        d = self._base_dict
        sp = dict(d["spatial"])
        fixed = [c for c in sp["fixed_effects"] if values.get(f"fixed:{c}", True)]
        sp["fixed_effects"] = fixed
        sp["categorical_terms"] = [c for c in sp["categorical_terms"] if c in fixed]
        sp["reference_levels"] = {k: v for k, v in sp["reference_levels"].items() if k in fixed}
        tp = dict(d["temporal"])
        if "trend" in values:
            tp["trend"] = values["trend"]
        tp["cyclic"] = [c for c in tp["cyclic"] if values.get(f"cyclic:{c}", True)]
        tp["reference_levels"] = {k: v for k, v in tp["reference_levels"].items()
                                  if k in tp["cyclic"]}
        harmonics = []
        for i, h in enumerate(tp["harmonics"]):
            order = values.get(f"harmonic:{i}", h["order"])
            if order > 0:
                harmonics.append({**h, "order": order})
        tp["harmonics"] = harmonics
        out = {**d, "spatial": sp, "temporal": tp}
        if d.get("event") is not None:
            if values.get("event"):
                ev = dict(d["event"])
                if "relative_time" in values:
                    ev["relative_time"] = values["relative_time"]
                ev["covariates"] = [c for c in ev["covariates"]
                                    if values.get(f"event_cov:{c}", True)]
                out["event"] = ev
            else:
                out["event"] = None
        out["interactions"] = [it for it, b in zip(d["interactions"], self.base.interactions)
                               if values.get(f"interaction:{b.name}", True)]
        return SpatialTemporalSpec.from_dict(out)

    def enumerate(self) -> list:
        """All distinct valid genomes (hierarchy-normalised, deduplicated)."""
        seen, out = set(), []
        for genome in itertools.product(*(g.choices for g in self.genes)):
            norm = self.normalise(genome)
            if norm in seen:
                continue
            seen.add(norm)
            out.append(norm)
        return out

    def candidate_fingerprints(self) -> set:
        """Fingerprints of every candidate specification in the space."""
        return {spec_fingerprint(self.decode(g).to_dict()) for g in self.enumerate()}

    def reductions(self, genome: Sequence) -> list:
        """Genomes one step simpler than ``genome`` (one gene reduced by a level)."""
        out = []
        for i, g in enumerate(self.genes):
            idx = g.choices.index(genome[i])
            if idx > 0:
                new = list(genome)
                new[i] = g.choices[idx - 1]
                norm = self.normalise(new)
                if norm != tuple(genome):
                    out.append(norm)
        return list(dict.fromkeys(out))


@dataclass
class SearchResult:
    """Outcome of :func:`search_spatial_temporal`."""

    winner: Optional[FittedSpatialTemporalModel]
    winner_id: Optional[str]
    winner_spec: Optional[SpatialTemporalSpec]
    table: pd.DataFrame
    rejected: pd.DataFrame
    failed: pd.DataFrame
    policy: RankingPolicy
    strategy: str
    n_fitted: int
    validation: Optional[dict] = None
    models: dict = field(default_factory=dict, repr=False)

    def predict(self, frame: pd.DataFrame, **kwargs) -> pd.DataFrame:
        if self.winner is None:
            raise EstimationError("no eligible candidate was selected")
        return self.winner.predict(frame, **kwargs)


def _candidate_id(spec: SpatialTemporalSpec, family: str) -> str:
    return f"{family}:{spec_fingerprint(spec.to_dict())}"


def search_spatial_temporal(base: SpatialTemporalSpec, frame: pd.DataFrame, y_col: str, *,
                            families: Sequence[str] = ("poisson", "nb2"),
                            ranking_policy: Any = "significance_penalized",
                            strategy: str = "auto", max_candidates: int = 256,
                            validation_frame: Optional[pd.DataFrame] = None,
                            compiler_kwargs: Optional[Mapping[str, Any]] = None,
                            validation_kwargs: Optional[Mapping[str, Any]] = None
                            ) -> SearchResult:
    """Search candidate specifications derived from ``base`` and select a model.

    Parameters
    ----------
    base : the richest canonical specification to consider.
    frame : training rows (the response column is ``y_col``).
    families : model families to pair with each candidate specification.
    ranking_policy : a :class:`metacountregressor.significance.RankingPolicy`
        or mode name (``"bic"``, ``"significance_constrained"``,
        ``"significance_penalized"``).
    strategy : ``"exhaustive"``, ``"backward"`` (greedy elimination from the
        full model), or ``"auto"`` (exhaustive when the space has at most
        ``max_candidates`` specifications).
    validation_frame : optional held-out rows; the winner is scored on them
        and compared with the intercept-only model (same family and offset).
    """
    policy = coerce_ranking_policy(ranking_policy)
    families = tuple(dict.fromkeys(str(f).lower() for f in families))
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        raise SpecificationError(f"unknown families {unknown}; choose from {FAMILIES}")
    space = CandidateSpace(base)
    if strategy == "auto":
        strategy = "exhaustive" if space.size() <= max_candidates else "backward"
    if strategy not in ("exhaustive", "backward"):
        raise SpecificationError("strategy must be 'auto', 'exhaustive' or 'backward'")
    ckw = dict(compiler_kwargs or {})
    ckw.setdefault("rank_policy", "drop")

    models: dict = {}
    candidates: dict = {}
    rows, rejected, failed = [], [], []

    def consider(genome):
        spec = space.decode(genome)
        out = []
        for fam in families:
            cid = _candidate_id(spec, fam)
            if cid in candidates or cid in {r["candidate_id"] for r in rejected} \
                    or cid in {r["candidate_id"] for r in failed}:
                if cid in candidates:
                    out.append(cid)
                continue
            try:
                check_family_capabilities(spec, fam)        # before estimation
            except UnsupportedCapabilityError as exc:
                rejected.append({"candidate_id": cid, "family": fam,
                                 "genome": space.describe(genome), "reason": str(exc)})
                continue
            try:
                model = fit_spatial_temporal(spec, frame, y_col, fam, **ckw)
            except (EstimationError, RankDeficiencyError, SpecificationError,
                    np.linalg.LinAlgError) as exc:
                failed.append({"candidate_id": cid, "family": fam,
                               "genome": space.describe(genome),
                               "reason": f"{type(exc).__name__}: {exc}"})
                continue
            models[cid] = (model, spec, genome)
            candidates[cid] = model.to_candidate(cid)
            out.append(cid)
        return out

    if strategy == "exhaustive":
        genomes = space.enumerate()
        if len(genomes) > max_candidates:
            raise SpecificationError(
                f"{len(genomes)} candidate specifications exceed max_candidates="
                f"{max_candidates}; use strategy='backward' or raise the limit")
        for g in genomes:
            consider(g)
    else:
        current = space.full_genome
        ids = consider(current)
        best = min((evaluate(candidates[i], policy) for i in ids),
                   key=lambda d: (not d.eligible, d.score), default=None)
        while True:
            trial = []
            for g in space.reductions(current):
                for cid in consider(g):
                    trial.append((evaluate(candidates[cid], policy), g))
            if not trial:
                break
            dec, g = min(trial, key=lambda t: (not t[0].eligible, t[0].score,
                                               t[0].candidate.id))
            better = best is None or (dec.eligible and (not best.eligible or
                                                        dec.score < best.score - 1e-9)) \
                or (not best.eligible and not dec.eligible)
            if not better:
                break
            best, current = dec, g
            if not any(space.reductions(current)):
                break

    # verification refit of the provisional leader (significance modes
    # require refit_ok for a final selection)
    provisional = rank(candidates.values(), policy, final=False)
    winner = winner_id = winner_spec = None
    if provisional and provisional[0].eligible:
        lead = provisional[0].candidate.id
        model, spec, genome = models[lead]
        try:
            refit = fit_spatial_temporal(spec, frame, y_col, model.family, **ckw)
            ok = bool(np.allclose(refit.coefficients.to_numpy(), model.coefficients.to_numpy(),
                                  rtol=1e-6, atol=1e-8))
        except (EstimationError, RankDeficiencyError, SpecificationError):
            ok = False
        candidates[lead].refit_ok = ok
        final = rank(candidates.values(), policy, final=True)
        if final and final[0].eligible:
            winner_id = final[0].candidate.id
            winner, winner_spec, _ = models[winner_id]
        decisions = final
    else:
        decisions = provisional

    for d in decisions:
        model, spec, genome = models[d.candidate.id]
        rows.append({"candidate_id": d.candidate.id, "family": model.family,
                     "bic": model.bic, "score": d.score, "eligible": d.eligible,
                     "reason": d.reason, "n_params": model.n_params,
                     "dispersion_at_boundary": model.dispersion_at_boundary,
                     "genome": space.describe(genome),
                     "selected": d.candidate.id == winner_id})
    table = pd.DataFrame(rows)

    validation = None
    if validation_frame is not None and winner is not None:
        vkw = dict(validation_kwargs or {})
        held = winner.score(validation_frame, **vkw)
        baseline_spec = space.decode(tuple(g.choices[0] for g in space.genes))
        try:
            baseline = fit_spatial_temporal(baseline_spec, frame, y_col, winner.family, **ckw)
            base_score = baseline.score(validation_frame, **vkw)
        except (EstimationError, RankDeficiencyError, SpecificationError) as exc:
            base_score = {"error": str(exc)}
        validation = {"winner": held, "intercept_only": base_score}

    return SearchResult(winner=winner, winner_id=winner_id, winner_spec=winner_spec,
                        table=table, rejected=pd.DataFrame(rejected),
                        failed=pd.DataFrame(failed), policy=policy, strategy=strategy,
                        n_fitted=len(models), validation=validation,
                        models={k: v[0] for k, v in models.items()})
