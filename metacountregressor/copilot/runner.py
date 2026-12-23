"""Deterministic execution layer: validate a spec, build and run the search."""

from __future__ import annotations

import contextlib
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from metacountregressor import (
    CMFExperimentBuilder,
    ExperimentBuilder,
    ModelConstraints,
    SearchOutputConfig,
    load_example16_3_model_data,
)

from .profile import load_data
from .schema import ConstraintTier, ExperimentSpec, VariableDecision

_ROLE_CODES = {
    "excluded": 0,
    "fixed": 1,
    "random_ind": 2,
    "random_cor": 3,
    "grouped": 4,
    "hetero": 5,
    "zi": 6,
    "membership": 7,
    "membership_fixed": 8,
}


def _validate_variables(spec: ExperimentSpec, df: pd.DataFrame) -> None:
    missing = [v for v in spec.included_variables if v not in df.columns]
    if missing:
        raise ValueError(
            f"LLM/spec proposed variables that are not in the data: {missing}"
        )
    if spec.response not in df.columns:
        raise ValueError(f"response {spec.response!r} is not in the data")
    for name in (
        spec.id_col, spec.offset_col, spec.group_id_col,
        spec.event_col, spec.budget_col,
    ):
        if name and name not in df.columns:
            raise ValueError(f"column {name!r} is not in the data")
    if spec.family in {"survival", "hazard", "aft"} and not spec.event_col:
        raise ValueError(
            "survival/hazard experiments need event_col=<0/1 censoring flag>"
        )
    if spec.family == "duration" and not spec.budget_col:
        # Duration searches need a per-period budget column; the historical
        # default is "B" when the caller does not specify one.
        if "B" not in df.columns:
            raise ValueError(
                "duration experiments need budget_col (or a column named 'B')"
            )


def build_constraints(spec: ExperimentSpec) -> ModelConstraints:
    """Turn the tiered proposal into a validated ModelConstraints object."""
    constraints = ModelConstraints()
    known = {v.name for v in spec.variables}

    baseline_vars = set(spec.cmf.get("baseline_vars", []) or [])
    local_vars = list(spec.cmf.get("local_vars", []) or [])

    def _safe(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z_]+", "_", str(name)).strip("_") or "var"

    def _evaluator_name(name: str) -> str:
        """Map friendly CMF upper/lower labels to evaluator columns."""
        if spec.family == "cmf":
            if name in baseline_vars:
                return f"__cmf_baseline__{_safe(name)}"
            for local in local_vars:
                if name == f"{local}@logAADT":
                    return f"__cmf_local__{_safe(local)}"
        return name

    # Variable-level proposals are the base layer; tier rules below can only
    # restrict them further.
    for v in spec.variables:
        name = _evaluator_name(v.name)
        if v.include and v.allowed_roles:
            codes = [_ROLE_CODES[r] for r in v.allowed_roles if r in _ROLE_CODES]
            if codes:
                constraints.set_roles(name, codes)
        if not v.include:
            constraints.exclude(name)

    for tier in spec.constraints:
        if not isinstance(tier, ConstraintTier):
            continue
        for rule in tier.rules:
            method = str(rule.get("method", "")).strip()
            variables = [
                _evaluator_name(str(v))
                for v in rule.get("variables", [])
                if str(v) in known
            ]
            if method == "mutual_exclusion":
                groups = [
                    [
                        _evaluator_name(str(v))
                        for v in group
                        if str(v) in known
                    ]
                    for group in rule.get("groups", [])
                ]
                groups = [g for g in groups if len(g) >= 2]
                if groups:
                    constraints.mutual_exclusion(*groups)
                continue
            if not variables:
                continue
            if method == "allow_random":
                constraints.allow_random(
                    *variables,
                    distributions=rule.get("distributions"),
                )
            elif method == "exclude":
                constraints.exclude(*variables)
            elif method in {
                "force_fixed",
                "force_include",
                "no_zi",
                "no_random",
                "membership_only",
                "allow_membership",
                "outcome_only",
            }:
                getattr(constraints, method)(*variables)
            elif method == "set_roles":
                for v in variables:
                    roles = rule.get("roles", [])
                    codes = [_ROLE_CODES[r] for r in roles if r in _ROLE_CODES]
                    if codes:
                        constraints.set_roles(v, codes)
            else:
                raise ValueError(f"unsupported constraint method {method!r}")

    return constraints


def build_experiment(spec: ExperimentSpec):
    """Return ``(df, builder, evaluator_or_search_problem, metadata)``.

    Count and CMF return a bare evaluator (the legacy copilot path).  The
    other JAX families return their ``family_search`` wrapper (for example
    ``LinearSearchProblem`` or ``DurationSearchProblem``), which owns the
    evaluator and knows how to run the selected solver.
    """
    df = load_data(spec.data_path)
    offset_col = spec.offset_col
    if spec.offset_expr:
        from .derived import evaluate_expression

        df["__mcr_offset__"] = evaluate_expression(spec.offset_expr, df)
        offset_col = "__mcr_offset__"
    _validate_variables(spec, df)
    constraints = build_constraints(spec)
    variables = [v.name for v in spec.variables if v.include]

    if spec.family == "cmf":
        aadt = spec.cmf.get("aadt_col")
        if not aadt or aadt not in df.columns:
            raise ValueError("CMF experiments need cmf['aadt_col'] present in the data")
        baseline = list(spec.cmf.get("baseline_vars", []))
        local = list(spec.cmf.get("local_vars", []))
        if not baseline or not local:
            raise ValueError("CMF experiments need baseline_vars and local_vars")
        # Give the upper-level terms unique column names.  Otherwise a
        # variable that appears in both blocks (e.g. CURVES) collides with
        # the lower-level __cmf_local__CURVES interaction in the CMF
        # constraint translation, and "no random CURVES" would silently
        # switch off the local random effect instead of the upper one.
        baseline_cols = []
        for var in baseline:
            col = f"__cmf_baseline__{re.sub(r'[^0-9A-Za-z_]+', '_', str(var)).strip('_') or 'var'}"
            df[col] = df[var]
            baseline_cols.append(col)
        cmf = CMFExperimentBuilder(
            df=df,
            y_col=spec.response,
            aadt_col=aadt,
            baseline_vars=baseline_cols,
            local_vars=local,
        )
        builder, evaluator, meta = cmf.build_jax_count_evaluator(
            id_col=spec.id_col or "ID",
            offset_col=offset_col,
            constraints=constraints,
            max_latent_classes=spec.max_latent_classes,
            R=spec.R,
        )
        return df, builder, evaluator, {"cmf": meta}

    if spec.family in {"linear", "duration", "tobit", "survival", "hazard", "aft"}:
        builder = ExperimentBuilder(
            df=df,
            id_col=spec.id_col,
            y_col=spec.response,
            offset_col=offset_col,
            group_id_col=spec.group_id_col,
            event_col=spec.event_col,
        )
        # build_search() accepts the same override vocabulary that
        # ModelConstraints.to_evaluator_kwargs() emits.  Passing the
        # ModelConstraints object itself was previously rejected by its
        # _raise_on_unused_kwargs() guard for every non-count family.
        ckw = constraints.to_evaluator_kwargs()
        search_kwargs = {
            "variables": variables,
            "exclude": ckw.get("exclude"),
            "fixed_override": ckw.get("fixed_override"),
            "membership_override": ckw.get("membership_override"),
            "mutual_exclusion": ckw.get("mutual_exclusion"),
            "dist_override": ckw.get("dist_override"),
            "max_latent_classes": spec.max_latent_classes,
            "R": spec.R,
            "mode": "single",
        }
        if spec.family == "duration":
            search_kwargs["budget_col"] = spec.budget_col or "B"
        if spec.family in {"survival", "hazard", "aft"}:
            search_kwargs["family"] = spec.survival_family
        problem = builder.build_search(
            model_family=spec.family, **search_kwargs
        )
        return df, builder, problem, {"family": spec.family}

    if spec.family == "multivariate":
        activity_cols = list(spec.activity_cols or [])
        if not activity_cols:
            raise ValueError(
                "multivariate experiments need activity_cols=<list of outcome columns>"
            )
        missing = [c for c in activity_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"multivariate activity_cols missing from data: {missing}"
            )
        builder = ExperimentBuilder(
            df=df,
            id_col=spec.id_col,
            y_col=spec.response,
            offset_col=offset_col,
            group_id_col=spec.group_id_col,
            event_col=spec.event_col,
        )
        problem = builder.build_search(
            model_family="multivariate",
            activity_cols=activity_cols,
            variables=variables,
            offset_col=offset_col,
        )
        return df, builder, problem, {"family": "multivariate"}

    if spec.family == "pavement":
        from metacountregressor.family_search import PavementSearchProblem

        pavement = dict(spec.pavement or {})
        psi_col = pavement.get("psi_col") or spec.response
        cont_vars = list(pavement.get("cont_vars") or variables)
        cat_vars = list(pavement.get("cat_vars") or [])
        for name in [psi_col, spec.id_col, *cont_vars, *cat_vars]:
            if name and name not in df.columns:
                raise ValueError(f"pavement column {name!r} is not in the data")

        seg_ids = np.sort(df[spec.id_col].unique())
        membership_col = pavement.get("membership_col")
        if membership_col:
            if membership_col not in df.columns:
                raise ValueError(
                    f"pavement membership_col {membership_col!r} is missing"
                )
            first = (
                df.sort_values([spec.id_col])
                  .drop_duplicates(spec.id_col)
                  .set_index(spec.id_col)[membership_col]
            )
            raw_membership = first.reindex(seg_ids).astype(int).to_numpy()
            labels = {int(v): i for i, v in enumerate(sorted(set(raw_membership)))}
            membership = np.array(
                [labels[int(v)] for v in raw_membership], dtype=int
            )
        else:
            membership = np.zeros(len(seg_ids), dtype=int)

        from metacountregressor.pavement_pipeline import (
            Constraints as PavementConstraints,
        )
        pconstraints = PavementConstraints()
        pconstraints.max_clusters = int(
            pavement.get("max_clusters", pconstraints.max_clusters)
        )
        pconstraints.min_cluster_size = int(
            pavement.get("min_cluster_size", pconstraints.min_cluster_size)
        )
        problem = PavementSearchProblem(
            df=df,
            id_col=spec.id_col,
            psi_col=psi_col,
            cont_vars=cont_vars,
            cat_vars=cat_vars,
            membership=membership,
            constraints=pconstraints,
            time_col=str(pavement.get("time_col", "age")),
            treatment_col=pavement.get("treatment_col"),
            hazard_time_mode=str(pavement.get("hazard_time_mode", "recurrent")),
            hazard_frailty=bool(pavement.get("hazard_frailty", True)),
            hazard_default=str(pavement.get("hazard_default", "weibull")),
            pop_size=int(pavement.get("pop_size", 24)),
            generations=int(pavement.get("generations", 20)),
            max_time_s=pavement.get("max_time_s"),
            enable_markov=bool(pavement.get("enable_markov", True)),
            enable_hazard=bool(pavement.get("enable_hazard", True)),
            enable_temporal=bool(pavement.get("enable_temporal", True)),
            temporal_candidates=pavement.get("temporal_candidates"),
            metadata={
                "psi_col": psi_col,
                "cont_vars": cont_vars,
                "cat_vars": cat_vars,
                "membership_col": membership_col,
            },
        )
        return df, None, problem, {"family": "pavement"}

    if spec.family != "count":
        raise ValueError(
            "family must be one of: count, cmf, linear, duration, tobit, "
            "survival, hazard, aft"
        )

    builder = ExperimentBuilder(
        df=df,
        id_col=spec.id_col,
        y_col=spec.response,
        offset_col=offset_col,
        group_id_col=spec.group_id_col,
        event_col=spec.event_col,
    )
    evaluator = builder.build_count_evaluator(
        variables=variables,
        constraints=constraints,
        max_latent_classes=spec.max_latent_classes,
        R=spec.R,
        default_roles=(
            [0, 1, 2, 3, 5, 6, 7, 8]
            if spec.max_latent_classes > 1
            else [0, 1, 2, 3, 5, 6]
        ),
        mode="single",
    )
    return df, builder, evaluator, {}


def run_search(
    spec: ExperimentSpec,
    *,
    verbose: bool = False,
    refit: bool = False,
) -> Dict[str, Any]:
    """Build and run a search, returning a compact result for diagnosis."""
    if spec.algo == "delphos_rl":
        return _run_delphos(spec, verbose=verbose)
    df, builder, evaluator, meta = build_experiment(spec)
    output_config = SearchOutputConfig(
        output_dir=spec.output_dir,
        experiment_name=f"copilot_{spec.family}",
        search_description=(
            f"LLM-orchestrated {spec.family} search; objective={spec.objective}"
        ),
    )

    if _is_search_problem(evaluator):
        return _run_wrapped_search(
            spec, df, builder, evaluator, output_config, refit=refit,
            verbose=verbose,
        )

    # Start the metaheuristic from the same full linear-additive model the
    # RL agent starts from.  Without this warm start a short SA run can
    # return a much worse random configuration even though a sensible
    # incumbent exists.
    seed_decision = _default_decision(evaluator)
    extra = {}
    if spec.algo in {"sa", "hc"}:
        extra = {"n_starts": 1, "init_solutions": [seed_decision]}
    elif spec.algo == "ga":
        extra = {"n_starts": 1, "init_solutions": [seed_decision]}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        result = builder.run(
            evaluator=evaluator,
            algo=spec.algo,
            max_iter=int(spec.max_iter),
            seed=int(spec.seed),
            refit=refit,
            output_config=output_config,
            **extra,
        )
    best_solution = np.asarray(result.get("best_solution", []), dtype=float)
    best_spec = (
        evaluator.build_spec(best_solution) if best_solution.size else None
    )
    summary = _summarise_spec(best_spec)
    return {
        "algorithm": spec.algo,
        "objective": spec.objective,
        "best_score": float(result.get("best_score", 1e12)),
        "best_solution": best_solution.tolist(),
        "best_spec": best_spec,
        "n_active": summary["n_active"],
        "family": summary["family"],
        "n_obs": int(len(df)),
        "evaluations": int(len(getattr(evaluator, "cache", {}))),
        "search_result": result,
        "log_tail": buf.getvalue().splitlines()[-20:],
    }


def _is_search_problem(obj) -> bool:
    """True for the family_search wrappers, false for a bare evaluator."""
    return hasattr(obj, "run") and not hasattr(obj, "vars")


def _run_wrapped_search(
    spec: ExperimentSpec,
    df,
    builder,
    problem,
    output_config,
    *,
    refit: bool,
    verbose: bool,
) -> Dict[str, Any]:
    """Run one of the family_search wrappers (linear/duration/survival/CMF)."""
    family = str(getattr(problem, "family", spec.family)).lower()
    inner = getattr(problem, "evaluator", None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        if family == "multivariate":
            # MultivariateSearchProblem.run() forwards only metaheuristic
            # kwargs; refit/output_config are not part of that driver.
            result = problem.run(
                algo=spec.algo,
                max_imp=int(spec.max_iter),
            )
        elif family == "pavement":
            result = problem.run(
                algo=spec.algo,
                max_iter=int(spec.max_iter),
                seed=int(spec.seed),
            )
        else:
            result = problem.run(
                algo=spec.algo,
                max_iter=int(spec.max_iter),
                seed=int(spec.seed),
                refit=refit,
                output_config=output_config,
            )

    if not isinstance(result, dict):
        result = {"result": result}

    raw_solution = result.get("best_solution")
    if raw_solution is None:
        best_solution = []
        best_solution_vector = np.zeros(0)
    elif isinstance(raw_solution, str):
        # Pavement returns a compact genome string in front_records.
        best_solution = raw_solution
        best_solution_vector = np.zeros(0)
    else:
        best_solution_vector = np.asarray(raw_solution, dtype=float)
        best_solution = best_solution_vector.tolist()
    best_spec = (
        result.get("model_spec")
        or result.get("best_spec")
        or result.get("best_decoded")
    )
    if best_spec is None and best_solution_vector.size and inner is not None:
        best_spec = inner.build_spec(best_solution_vector)
    if best_spec is not None and family == "multivariate":
        best_spec = {**best_spec, "family": "multivariate"}
    summary = _summarise_spec(best_spec)

    best_score = result.get("best_score", result.get("best_bic", 1e12))
    return {
        "algorithm": spec.algo,
        "objective": spec.objective,
        "best_score": float(best_score if best_score is not None else 1e12),
        "best_solution": best_solution,
        "best_spec": best_spec,
        "n_active": summary["n_active"],
        "family": result.get("family", spec.family),
        "n_obs": int(len(df)),
        "evaluations": int(len(getattr(inner, "cache", {}))) if inner else 0,
        "search_result": result,
        "log_tail": buf.getvalue().splitlines()[-20:],
    }


def _default_decision(evaluator) -> np.ndarray:
    """Decision vector for the full linear-additive NB starting model."""
    d = len(evaluator.vars)
    roles = np.zeros(d, dtype=float)
    for i, var in enumerate(evaluator.vars):
        allowed = evaluator.allowed_roles.get(var, [0])
        roles[i] = 1.0 if 1 in allowed else (allowed[0] if allowed else 0)
    parts = [roles, np.zeros(d, dtype=float), np.ones(1, dtype=float)]
    if getattr(evaluator, "max_latent_classes", 1) > 1:
        parts.append(np.zeros(1, dtype=float))  # one class
        parts.append(np.zeros(d, dtype=float))  # class masks
        has_membership = any(
            7 in allowed or 8 in allowed
            for allowed in getattr(evaluator, "allowed_roles", {}).values()
        )
        if has_membership:
            parts.append(np.zeros(d, dtype=float))  # membership masks
    return np.concatenate(parts)


def run_delphos_evaluator(
    evaluator,
    *,
    family: str,
    max_latent_classes: int = 1,
    R: int = 50,
    n_episodes: int = 50,
    seed: int = 0,
    verbose: bool = False,
    meta: Optional[Dict[str, Any]] = None,
    cmf_meta: Optional[Dict[str, Any]] = None,
    df_len: Optional[int] = None,
    objective: str = "bic",
) -> Dict[str, Any]:
    """Run the Delphos DeepSet-Q search on an already-built evaluator.

    Keeping this separate from ``_run_delphos`` lets
    ``family_search.UnifiedCMFSearchProblem`` and other solver wrappers route
    ``algo="delphos_rl"`` through the same state/action/reward machinery
    instead of falling through to the metaheuristic dispatcher.
    """
    import time

    from .delphos.agent import AgentConfig
    from .delphos.env import DelphosCountEnv
    from .delphos.search import DelphosSearch, SearchConfig
    from .delphos.state import ROLE_NAMES, SearchSpace, VariableSpec

    family = str(family or "count").lower()
    meta = dict(meta or {})
    if cmf_meta is None:
        cmf_meta = meta.get("cmf", {}) if isinstance(meta, dict) else {}
    if family == "cmf" and not cmf_meta and isinstance(meta, dict):
        cmf_meta = meta

    specs = []
    for col in evaluator.vars:
        allowed = tuple(
            ROLE_NAMES[int(r)]
            for r in evaluator.allowed_roles.get(col, [])
            if int(r) in ROLE_NAMES
        )
        forced = (
            allowed[0]
            if len(allowed) == 1 and allowed[0] != "excluded"
            else None
        )
        block = "outcome"
        if family == "cmf":
            if col == cmf_meta.get("log_aadt_col"):
                block = "baseline"
            elif col in (cmf_meta.get("interaction_cols") or []):
                block = "local"
            else:
                block = "baseline"
        specs.append(
            VariableSpec(
                name=col,
                transform_columns=(("identity", col),),
                allowed_roles=allowed or ("excluded",),
                allowed_distributions=tuple(
                    evaluator.allowed_distributions.get(col, ("normal",))
                ),
                block=block,
                forced_role=forced,
            )
        )

    if family in {"survival", "hazard", "aft"}:
        max_latent_classes = 1
        allow_dispersion = False
    else:
        allow_dispersion = family in {"count", "cmf"}

    space = SearchSpace(
        tuple(specs),
        max_latent_classes=max_latent_classes,
        allow_dispersion=allow_dispersion,
        family=family,
        task=f"copilot_{family}",
    )
    env = DelphosCountEnv(
        evaluator,
        space,
        max_steps=max(8, 2 * space.n_variables + 2),
        reward_mode="bic",
        start_mode="mixed",
        seed=seed,
    )
    n_episodes = max(1, int(n_episodes))
    if n_episodes > 50:
        print(
            f"  [RL] {n_episodes} episodes requested. Each episode is one "
            "full model fit; use 5-10 for scoping and 100+ only for a real run.",
            flush=True,
        )
    print(
        f"  [RL] starting {n_episodes} episodes "
        f"(R={R}, one model fit per episode)...",
        flush=True,
    )
    cfg = SearchConfig(
        n_episodes=n_episodes,
        seed=seed,
        verbose=verbose,
        log_every=1 if n_episodes <= 50 else 5,
        agent=AgentConfig(),
    )
    t0 = time.time()
    history = DelphosSearch(env, cfg).run(verbose=verbose)
    best_state, best_eval = env.best()
    if best_state is None or best_eval is None:
        # A short RL scoping run can spend its only episode on an infeasible
        # structure (especially for hazard models with sparse events).  Fall
        # back to the linear-additive starting model rather than returning an
        # empty result after a successful search loop.
        fallback_state = space.default_state()
        fallback_eval = env.evaluate_state(fallback_state)
        if fallback_eval.success:
            best_state, best_eval = fallback_state, fallback_eval
            env.best_state, env.best_eval = best_state, best_eval
    best_solution = (
        space.to_decision(
            best_state, include_masks=space.uses_membership_masks
        )
        if best_state is not None else np.zeros(0)
    )
    best_spec = evaluator.build_spec(best_solution) if best_solution.size else None
    if best_spec is not None:
        if family == "cmf":
            best_spec = {**best_spec, "family": "cmf",
                         "metadata": dict(cmf_meta)}
        else:
            best_spec = {**best_spec, "family": family}
    summary = _summarise_spec(best_spec)
    return {
        "algorithm": "delphos_rl",
        "objective": objective,
        "best_score": float(best_eval.bic) if best_eval else 1e12,
        "best_solution": best_solution.tolist(),
        "best_spec": best_spec,
        "n_active": summary["n_active"],
        "family": summary["family"],
        "n_obs": int(df_len if df_len is not None else getattr(evaluator, "N_train", 0)),
        "evaluations": int(len(env._eval_cache)),
        "unique_evaluations": int(env.diagnostics.unique_evaluations),
        "episodes": len(history),
        "elapsed": time.time() - t0,
        "search_diagnostics": env.search_diagnostics,
        "no_distinct_neighbor": bool(
            getattr(env, "no_distinct_neighbor", False)
        ),
        "search_result": {"history": [h.__dict__ for h in history]},
        "log_tail": [],
    }


def _run_delphos(spec: ExperimentSpec, *, verbose: bool = False) -> Dict[str, Any]:
    """Run the DeepSet-Q specification agent on a validated copilot spec."""
    df, builder, evaluator, meta = build_experiment(spec)
    if _is_search_problem(evaluator):
        problem = evaluator
        family = str(getattr(problem, "family", "")).lower()

        if family == "multivariate":
            from metacountregressor.family_search import MultivariateCountObjective
            from .delphos.generic import GenericSearchSpace, run_generic_delphos

            objective = MultivariateCountObjective(
                df=problem.df,
                activity_cols=problem.activity_cols,
                covariate_cols=problem.covariate_cols,
                offset_col=problem.offset_col,
                maxiter=problem.maxiter,
                verbose=problem.verbose,
                search_copula=problem.search_copula,
                search_marginal=problem.search_marginal,
                fixed_copula=problem.fixed_copula,
                fixed_marginal=problem.fixed_marginal,
                min_vars_per_activity=problem.min_vars_per_activity,
                add_intercept=problem.add_intercept,
            )
            n_genes = objective._dim

            def _mv_fitness(decision):
                return float(objective.get_fitness(
                    np.asarray(decision, dtype=int), multi=False
                )["bic"])

            space = GenericSearchSpace(
                [[0, 1]] * n_genes,
                family="multivariate",
                task="copilot_multivariate",
            )
            rl = run_generic_delphos(
                space, _mv_fitness,
                n_episodes=spec.max_iter,
                seed=spec.seed,
                verbose=verbose,
                max_steps=max(8, 2 * n_genes + 2),
                family="multivariate",
            )
            decision = space.from_decision(rl["best_solution"])
            decoded = objective.decode_solution(decision.genes)
            selected = decoded["selected_per_activity"]
            rl["algorithm"] = "delphos_rl"
            rl["driver"] = "delphos_rl"
            rl["best_spec"] = {
                **decoded,
                "family": "multivariate",
                "multivariate_metadata": problem.metadata or {},
            }
            rl["n_active"] = sum(len(list(v)) for v in selected)
            rl["n_obs"] = int(len(problem.df))
            rl["best_solution"] = list(decision.genes)
            return rl

        if family == "pavement":
            from metacountregressor.pavement_search import _genome_high
            from .delphos.generic import GenericSearchSpace, run_generic_delphos

            mo = problem.make_evaluator()
            high = _genome_high(mo)
            space = GenericSearchSpace(
                [list(range(int(h) + 1)) for h in high],
                family="pavement",
                task="copilot_pavement",
            )

            def _pav_fitness(decision):
                return float(mo.fitness(np.asarray(decision, dtype=int))[0])

            rl = run_generic_delphos(
                space, _pav_fitness,
                n_episodes=spec.max_iter,
                seed=spec.seed,
                verbose=verbose,
                max_steps=max(8, 2 * space.n_variables + 2),
                family="pavement",
            )
            decision = space.from_decision(rl["best_solution"])
            decoded = mo.decode(decision.genes)
            active = [
                [
                    mo.base.cont_vars[j]
                    for j in range(mo.p)
                    if decoded["var_mask"][k][j]
                ]
                for k in range(mo.K)
            ]
            rl["algorithm"] = "delphos_rl"
            rl["driver"] = "delphos_rl"
            rl["best_spec"] = {
                **decoded,
                "family": "pavement",
                "active_vars": active,
                "forms": [int(f) for f in decoded["form"]],
            }
            rl["n_active"] = int(sum(len(v) for v in active))
            rl["n_obs"] = int(len(problem.df))
            rl["best_solution"] = list(decision.genes)
            return rl

        inner = getattr(problem, "evaluator", None)
        if inner is None:
            raise TypeError(
                f"{type(problem).__name__} does not expose an evaluator for "
                "the Delphos state catalogue."
            )
        evaluator = inner
        meta = {**(meta or {}), **(getattr(problem, "metadata", None) or {})}

    cmf_meta = meta.get("cmf", {}) if isinstance(meta, dict) else {}
    if spec.family == "cmf" and not cmf_meta and isinstance(meta, dict):
        # CMFExperimentBuilder.build_jax_count_evaluator returns the metadata
        # dict directly; tolerate both shapes.
        cmf_meta = meta

    return run_delphos_evaluator(
        evaluator,
        family=spec.family,
        max_latent_classes=spec.max_latent_classes,
        R=spec.R,
        n_episodes=spec.max_iter,
        seed=spec.seed,
        verbose=verbose,
        meta=meta,
        cmf_meta=cmf_meta,
        df_len=len(df),
        objective=spec.objective,
    )


def _summarise_spec(best_spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not best_spec:
        return {"n_active": 0, "family": "unknown"}
    if "selected_per_activity" in best_spec:
        selected = best_spec.get("selected_per_activity") or []
        n_active = sum(len(list(v)) for v in selected)
        return {"n_active": int(n_active), "family": "multivariate"}
    if str(best_spec.get("family", "")).lower() == "pavement":
        active = best_spec.get("active_vars")
        if active is not None:
            n_active = sum(len(list(v)) for v in active)
        else:
            mask = best_spec.get("var_mask")
            n_active = int(np.asarray(mask, bool).sum()) if mask is not None else 0
        return {"n_active": int(n_active), "family": "pavement"}
    fixed = best_spec.get("fixed_terms") or []
    rdm = best_spec.get("rdm_terms") or []
    rdm_cor = best_spec.get("rdm_cor_terms") or []
    grouped = best_spec.get("grouped_terms") or []
    zi = best_spec.get("zi_terms") or []
    membership = best_spec.get("membership_terms") or []
    lc = int(best_spec.get("latent_classes", 1))
    disp = int(best_spec.get("dispersion", 0))
    n_active = len(fixed) + len(rdm) + len(rdm_cor) + len(grouped) + len(zi) + len(membership)
    declared = str(best_spec.get("family", "") or "").lower()
    model = str(best_spec.get("model", "") or "").lower()
    if declared == "cmf":
        family = "nb" if disp else "poisson"
        if lc > 1:
            family = f"lc{lc}_{family}"
        if rdm or rdm_cor or grouped:
            family = f"rp_{family}"
        if zi:
            family = f"zi_{family}"
        family = f"cmf_{family}"
    elif declared in {"linear", "duration", "tobit", "survival", "hazard", "aft"}:
        # Non-count families carry their likelihood family in ``model``;
        # reporting them as Poisson/NB made the copilot summary useless for
        # hazard and duration searches.
        base = model or declared
        if declared and model and declared != model:
            base = f"{declared}_{model}"
        if lc > 1:
            base = f"lc{lc}_{base}"
        if rdm or rdm_cor or grouped:
            base = f"rp_{base}"
        if zi:
            base = f"zi_{base}"
        family = base
    else:
        family = "nb" if disp else "poisson"
        if lc > 1:
            family = f"lc{lc}_{family}"
        if rdm or rdm_cor or grouped:
            family = f"rp_{family}"
        if zi:
            family = f"zi_{family}"
    return {"n_active": n_active, "family": family}


def diagnose_result(
    spec: ExperimentSpec,
    result: Dict[str, Any],
    advisor=None,
) -> Dict[str, Any]:
    """Combine deterministic checks with an optional LLM diagnosis."""
    issues: List[Dict[str, Any]] = []
    score = result.get("best_score")
    if score is None or not np.isfinite(float(score)) or float(score) >= 1e11:
        issues.append(
            {
                "severity": "error",
                "code": "no_convergence",
                "message": "No finite BIC found; relax constraints or raise the budget.",
                "evidence": {"best_score": score},
                "proposed_patch": {"method": "loosen_roles"},
            }
        )
    best_spec = result.get("best_spec") or {}
    n_active = int(result.get("n_active") or 0)
    n_obs = int(result.get("n_obs") or 0)
    if n_obs and n_active > max(5, n_obs // 8):
        issues.append(
            {
                "severity": "warning",
                "code": "overparameterised",
                "message": (
                    f"{n_active} active terms for {n_obs} observations; "
                    "prune weak terms or tighten the random-parameter allowance."
                ),
                "evidence": {"n_active": n_active, "n_obs": n_obs},
                "proposed_patch": {"method": "prune_weak_terms"},
            }
        )
    zi_terms = best_spec.get("zi_terms") or []
    if zi_terms and n_obs:
        zero_frac = 0.0
        try:
            df = load_data(spec.data_path)
            zero_frac = float((df[spec.response] == 0).mean())
        except Exception:
            pass
        if zero_frac < 0.03:
            issues.append(
                {
                    "severity": "warning",
                    "code": "implausible_zi",
                    "message": (
                        f"Zero-inflation terms {zi_terms} selected, but only "
                        f"{zero_frac:.1%} of responses are zeros."
                    ),
                    "evidence": {"zero_fraction": zero_frac, "zi_terms": zi_terms},
                    "proposed_patch": {
                        "method": "constrain",
                        "rules": [{"method": "no_zi", "variables": zi_terms}],
                    },
                }
            )

    if advisor is not None:
        try:
            llm = advisor.diagnose(
                _profile_for(spec), spec, _compact_result(result)
            )
            for issue in llm.get("issues", []):
                if isinstance(issue, dict):
                    issues.append(issue)
        except Exception:
            pass

    return {
        "summary": _summary_text(issues),
        "issues": issues,
        "result": _compact_result(result),
        "next_spec": _apply_issues(spec, issues),
    }


def _profile_for(spec: ExperimentSpec):
    from .profile import profile_dataframe

    return profile_dataframe(load_data(spec.data_path), spec.data_path)


def _compact_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: result.get(k)
        for k in (
            "algorithm",
            "objective",
            "best_score",
            "n_active",
            "family",
            "n_obs",
            "evaluations",
        )
    }


def _summary_text(issues: List[Dict[str, Any]]) -> str:
    if not issues:
        return "No material problems detected in this search."
    counts = {}
    for issue in issues:
        counts[issue.get("severity", "info")] = counts.get(issue.get("severity", "info"), 0) + 1
    return "Diagnosis: " + ", ".join(f"{k}={v}" for k, v in counts.items())


def _apply_issues(spec: ExperimentSpec, issues: List[Dict[str, Any]]) -> ExperimentSpec:
    """Return a copy of the spec with deterministic patches applied."""
    import copy
    from dataclasses import replace

    new = copy.deepcopy(spec)
    for issue in issues:
        patch = issue.get("proposed_patch") or {}
        method = patch.get("method")
        if method == "loosen_roles":
            new.constraints = [
                t for t in new.constraints if t.tier not in ("structural", "plausibility")
            ]
        elif method == "prune_weak_terms":
            # Conservative default: disable random roles for the least
            # supported terms, keeping fixed effects.
            for v in new.variables:
                if v.allowed_roles:
                    v.allowed_roles = tuple(
                        r for r in v.allowed_roles if not r.startswith("random")
                    ) or v.allowed_roles
        elif method == "constrain":
            rules = patch.get("rules", [])
            if rules:
                new.constraints.append(
                    ConstraintTier(
                        tier="search",
                        rationale="Applied from diagnosis",
                        rules=list(rules),
                    )
                )
    return new

