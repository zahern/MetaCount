"""Estimation environment for Delphos-style count-model specification."""

from __future__ import annotations

import contextlib
import io
import math
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .state import (
    RANDOM_ROLES,
    CountModelState,
    SearchSpace,
    VariableSpec,
)

try:
    from ...search_fingerprint import (
        DEFAULT_SPEC_RETRIES,
        SearchDiagnostics,
        spec_fingerprint,
    )
except ImportError:  # pragma: no cover - direct module execution
    from search_fingerprint import (  # type: ignore
        DEFAULT_SPEC_RETRIES,
        SearchDiagnostics,
        spec_fingerprint,
    )


def state_effective_spec(state, space) -> dict:
    """Canonical decoded-spec dictionary for a Delphos state.

    Genes that cannot affect the likelihood are excluded: an excluded term's
    transform/distribution/class masks, a fixed term's mixing distribution,
    and an inactive admixture coefficient are ignored.  Active transforms are
    compared by the evaluator column they select (so equivalent transform
    encodings collapse) and the model family/class count are retained.
    """
    if hasattr(state, "genes"):
        return {
            "family": str(getattr(state, "family", getattr(space, "family", "generic"))),
            "genes": [int(v) for v in getattr(state, "genes", ())],
        }
    variables = list(getattr(space, "variables", ()) or ())
    terms = list(getattr(state, "terms", ()) or ())
    max_lc = max(int(getattr(space, "max_latent_classes", 1) or 1), 1)
    latent = max(int(getattr(state, "latent_classes", 1) or 1), 1)
    class_active = max_lc > 1 and latent > 1
    fixed: list = []
    rdm: list = []
    rdm_cor: list = []
    grouped: list = []
    hetero: list = []
    hetero_var: list = []
    zi: list = []
    membership: list = []
    class_fixed = [[] for _ in range(max_lc)]
    class_rdm_ind = [[] for _ in range(max_lc)]
    class_rdm_cor = [[] for _ in range(max_lc)]
    class_membership = [[] for _ in range(max(1, max_lc - 1))]
    blocks: list = []

    for idx, term in enumerate(terms):
        var_spec = variables[idx] if idx < len(variables) else None
        role = str(getattr(term, "role", "excluded"))
        active = bool(getattr(term, "active", role != "excluded"))
        forced = getattr(var_spec, "forced_role", None) if var_spec is not None else None
        if forced is not None:
            role = str(forced)
            active = role != "excluded"
        if not active or role == "excluded":
            continue
        variable = str(
            getattr(term, "variable", getattr(var_spec, "name", f"v{idx}"))
        )
        transform = getattr(term, "transform", "identity")
        if var_spec is not None:
            try:
                term_name = str(var_spec.column_for_transform(transform))
            except Exception:
                term_name = variable
        else:
            term_name = variable
        dist = str(getattr(term, "distribution", "normal"))
        block = str(
            getattr(term, "block", getattr(var_spec, "block", "outcome"))
        )
        if block != "outcome":
            blocks.append([term_name, block])
        oc = int(getattr(term, "outcome_class", 0) or 0)
        mc = int(getattr(term, "membership_class", 0) or 0)
        if class_active:
            if oc == 0:
                in_class = [True] * max_lc
            else:
                in_class = [oc == c + 1 for c in range(max_lc)]
        else:
            in_class = [True]

        if role == "fixed":
            fixed.append(term_name)
            if class_active:
                for c, inc in enumerate(in_class):
                    if inc:
                        class_fixed[c].append(term_name)
        elif role == "random_ind":
            term = f"{term_name}:{dist}"
            rdm.append(term)
            if class_active:
                for c, inc in enumerate(in_class):
                    if inc:
                        class_rdm_ind[c].append(term)
        elif role == "random_cor":
            term = f"{term_name}:{dist}"
            rdm_cor.append(term)
            if class_active:
                for c, inc in enumerate(in_class):
                    if inc:
                        class_rdm_cor[c].append(term)
        elif role == "grouped":
            grouped.append(f"{term_name}:{dist}")
        elif role == "hetero":
            hetero.append(term_name)
        elif role == "zi":
            zi.append(term_name)
        elif role == "membership":
            if latent > 1:
                membership.append(term_name)
                if class_active:
                    for c in range(max_lc - 1):
                        if mc == 0 or mc == c + 1:
                            class_membership[c].append(term_name)
        elif role == "membership_fixed":
            fixed.append(term_name)
            if latent > 1:
                membership.append(term_name)
            if class_active:
                for c, inc in enumerate(in_class):
                    if inc:
                        class_fixed[c].append(term_name)
                for c in range(max_lc - 1):
                    if mc == 0 or mc == c + 1:
                        class_membership[c].append(term_name)
        elif role == "hetero_var":
            hetero_var.append(term_name)

    spec = {
        "family": str(getattr(state, "family", getattr(space, "family", "count"))),
        "fixed_terms": fixed,
        "rdm_terms": rdm,
        "rdm_cor_terms": rdm_cor,
        "grouped_terms": grouped,
        "hetro_in_means": hetero,
        "hetro_in_variances": hetero_var,
        "zi_terms": zi,
        "membership_terms": membership,
        "dispersion": int(getattr(state, "dispersion", 0) or 0),
        "latent_classes": latent,
    }
    if class_active:
        spec["class_fixed"] = class_fixed
        spec["class_rdm_ind"] = class_rdm_ind
        spec["class_rdm_cor"] = class_rdm_cor
        spec["class_membership"] = class_membership
    if blocks:
        spec["blocks"] = sorted(blocks)
    return spec


@dataclass(frozen=True)
class Action:
    """One feasible modelling action."""

    kind: str  # role | dist | transform | class | membership | dispersion | latent | terminate
    var_index: int = -1
    value: str = ""
    index: int = -1


class ActionSpace:
    """Fixed action catalogue with state-dependent action masking."""

    def __init__(self, space: SearchSpace):
        self.space = space
        actions: List[Action] = []
        for i, spec in enumerate(space.variables):
            for role in spec.allowed_roles:
                actions.append(Action("role", i, role))
            for dist in spec.allowed_distributions:
                actions.append(Action("dist", i, dist))
            if len(spec.transform_columns) > 1:
                for transform, _ in spec.transform_columns:
                    actions.append(Action("transform", i, transform))
            if space.max_latent_classes > 1 and any(
                r in spec.allowed_roles
                for r in ("fixed", "random_ind", "random_cor",
                          "membership_fixed")
            ):
                # 0 = all classes, 1 = class 1, ..., C = class C.
                for k in range(space.max_latent_classes + 1):
                    actions.append(Action("class", i, str(k)))
            if (
                space.max_latent_classes > 1
                and (
                    "membership" in spec.allowed_roles
                    or "membership_fixed" in spec.allowed_roles
                )
            ):
                # 0 = all non-reference classes, 1 = class 2, ...
                for k in range(space.max_latent_classes):
                    actions.append(Action("membership", i, str(k)))
        if space.allow_dispersion:
            actions.append(Action("dispersion", -1, "toggle"))
        for k in range(1, max(1, space.max_latent_classes) + 1):
            actions.append(Action("latent", -1, str(k)))
        actions.append(Action("terminate", -1, "terminate"))

        # Stable indices
        prepared = [replace(a, index=i) for i, a in enumerate(actions)]
        self.actions: Tuple[Action, ...] = tuple(prepared)
        self.by_index: Tuple[Action, ...] = self.actions
        self._index = {(a.kind, a.var_index, a.value): a.index for a in self.actions}

    @property
    def size(self) -> int:
        return len(self.actions)

    def index_of(self, action: Action) -> int:
        return self._index[(action.kind, action.var_index, action.value)]

    def action(self, index: int) -> Action:
        return self.actions[index]

    def apply(self, state: CountModelState, action: Action) -> CountModelState:
        spec = self.space.variables
        if action.kind == "role":
            term = state.terms[action.var_index]
            v = spec[action.var_index]
            role = v.coerce_role(action.value)
            if v.forced_role is not None:
                role = v.forced_role
            dist = term.distribution
            if role in RANDOM_ROLES:
                dist = v.coerce_distribution(dist)
            return state.with_term(
                action.var_index,
                role=role,
                distribution=dist,
                active=role != "excluded",
                block=v.block,
            )
        if action.kind == "dist":
            v = spec[action.var_index]
            return state.with_term(
                action.var_index,
                distribution=v.coerce_distribution(action.value),
            )
        if action.kind == "transform":
            v = spec[action.var_index]
            transform = (
                action.value
                if action.value in dict(v.transform_columns)
                else v.default_transform
            )
            return state.with_term(
                action.var_index, transform=transform, block=v.block
            )
        if action.kind == "class":
            return state.with_term(
                action.var_index,
                outcome_class=min(
                    max(int(action.value), 0),
                    max(self.space.max_latent_classes, 1),
                ),
            )
        if action.kind == "membership":
            return state.with_term(
                action.var_index,
                membership_class=min(
                    max(int(action.value), 0),
                    max(self.space.max_latent_classes - 1, 0),
                ),
            )
        if action.kind == "dispersion":
            return replace(state, dispersion=1 - int(bool(state.dispersion)))
        if action.kind == "latent":
            k = int(action.value)
            k = min(max(k, 1), max(1, self.space.max_latent_classes))
            return replace(state, latent_classes=k)
        if action.kind == "terminate":
            return state
        raise ValueError(f"unknown action kind {action.kind!r}")

    def mask(
        self,
        state: CountModelState,
        prev_state: Optional[CountModelState] = None,
        *,
        allow_terminate: bool = True,
    ) -> np.ndarray:
        """Boolean mask; True means the action is feasible."""
        mask = np.zeros(self.size, dtype=bool)
        for action in self.actions:
            if action.kind == "role":
                v = self.space.variables[action.var_index]
                term = state.terms[action.var_index]
                role = action.value
                if v.forced_role is not None and role != v.forced_role:
                    continue
                if role not in v.allowed_roles:
                    continue
                if role in ("membership", "membership_fixed") and state.latent_classes <= 1:
                    continue
                target_active = role != "excluded"
                if role == term.role and target_active == bool(term.active):
                    continue
            elif action.kind == "dist":
                term = state.terms[action.var_index]
                v = self.space.variables[action.var_index]
                if not (term.active and term.role in RANDOM_ROLES):
                    continue
                if action.value not in v.allowed_distributions:
                    continue
                if action.value == term.distribution:
                    continue
            elif action.kind == "transform":
                term = state.terms[action.var_index]
                if action.value == term.transform:
                    continue
            elif action.kind == "class":
                term = state.terms[action.var_index]
                if term.role not in ("fixed", "random_ind", "random_cor",
                                     "membership_fixed"):
                    continue
                if state.latent_classes <= 1:
                    continue
                if int(action.value) == int(term.outcome_class):
                    continue
            elif action.kind == "membership":
                term = state.terms[action.var_index]
                if term.role not in ("membership", "membership_fixed"):
                    continue
                if state.latent_classes <= 1:
                    continue
                if int(action.value) == int(term.membership_class):
                    continue
            elif action.kind == "dispersion":
                if not self.space.allow_dispersion:
                    continue
            elif action.kind == "latent":
                if self.space.max_latent_classes <= 1:
                    continue
                if int(action.value) == int(state.latent_classes):
                    continue
            elif action.kind == "terminate":
                if not allow_terminate:
                    continue
            else:  # pragma: no cover - catalogue is built internally
                continue

            if prev_state is not None and action.kind != "terminate":
                nxt = self.apply(state, action)
                if nxt.signature() == prev_state.signature():
                    continue
            mask[action.index] = True
        return mask


@dataclass(frozen=True)
class EvalResult:
    """Outcome of estimating one complete specification."""

    bic: float
    loglik: float
    n_params: int
    n_obs: int
    n_active: int
    family: str
    reward: float
    success: bool
    from_cache: bool = False

    def as_dict(self) -> Dict[str, float]:
        return {
            "bic": self.bic,
            "loglik": self.loglik,
            "n_params": self.n_params,
            "n_obs": self.n_obs,
            "n_active": self.n_active,
            "family": self.family,
            "reward": self.reward,
            "success": bool(self.success),
            "from_cache": bool(self.from_cache),
        }


class DelphosCountEnv:
    """MDP environment that estimates a count-model candidate on terminate.

    The reward follows the Delphos formulation: a bounded improvement in
    log-likelihood per observation relative to a baseline (null) model.
    Failed / invalid specifications receive a fixed penalty of -1.
    """

    def __init__(
        self,
        evaluator,
        space: SearchSpace,
        *,
        max_steps: Optional[int] = None,
        baseline_state: Optional[CountModelState] = None,
        failure_penalty: float = -1.0,
        reward_mode: str = "tanh",
        start_mode: str = "linear",
        seed: int = 0,
        verbose: bool = False,
        action_space=None,
        max_spec_retries: Optional[int] = None,
    ):
        self.evaluator = evaluator
        self.space = space
        self.actions = action_space if action_space is not None else ActionSpace(space)
        self.max_steps = int(max_steps or (2 * space.n_variables + 4))
        self.failure_penalty = float(failure_penalty)
        self.reward_mode = str(reward_mode)
        if self.reward_mode not in ("tanh", "linear", "bic"):
            raise ValueError("reward_mode must be 'tanh', 'linear' or 'bic'")
        self.start_mode = str(start_mode)
        if self.start_mode not in ("linear", "null", "mixed"):
            raise ValueError("start_mode must be 'linear', 'null' or 'mixed'")
        self.rng = np.random.default_rng(seed)
        self.verbose = bool(verbose)

        self._eval_cache: Dict[Tuple, EvalResult] = {}
        self.fingerprint_cache: Dict[str, EvalResult] = {}
        self._evaluated_fps: set = set()
        if max_spec_retries is None:
            try:
                max_spec_retries = int(
                    os.environ.get("METACOUNT_SPEC_RETRIES", DEFAULT_SPEC_RETRIES)
                )
            except (TypeError, ValueError):
                max_spec_retries = DEFAULT_SPEC_RETRIES
        self.max_spec_retries = max(0, int(max_spec_retries))
        self.diagnostics = SearchDiagnostics()
        self.search_diagnostics = self.diagnostics.as_dict()
        self.no_distinct_neighbor = False
        self._baseline = baseline_state
        self._baseline_eval: Optional[EvalResult] = None

        self.state: Optional[CountModelState] = None
        self.prev_state: Optional[CountModelState] = None
        self.steps = 0
        self.history: List[EvalResult] = []
        self.best_state: Optional[CountModelState] = None
        self.best_eval: Optional[EvalResult] = None
        self.n_fits = 0
        self.n_episodes = 0

    # ------------------------------------------------------------------
    # Episode interface
    # ------------------------------------------------------------------
    def reset(self) -> CountModelState:
        if self.start_mode == "linear":
            self.state = self.space.default_state()
        elif self.start_mode == "null":
            self.state = self.space.null_state()
        else:  # mixed
            self.state = (
                self.space.default_state()
                if self.rng.random() < 0.5
                else self.space.null_state()
            )
        self.prev_state = None
        self.steps = 0
        self.n_episodes += 1
        return self.state

    def step(self, action: Action):
        assert self.state is not None, "call reset() first"
        self.steps += 1
        if action.kind == "terminate":
            result = self.evaluate_state(self.state)
            return self.state, result.reward, True, {"eval": result}

        self.prev_state = self.state
        self.state = self.space.normalize(self.actions.apply(self.state, action))

        # Hard episode-length cap: auto-submit rather than dropping the
        # candidate.  This mirrors a modeller who stops after a maximum number
        # of specification edits.
        if self.steps >= self.max_steps:
            result = self.evaluate_state(self.state)
            return self.state, result.reward, True, {
                "eval": result,
                "auto_terminated": True,
            }
        return self.state, 0.0, False, {}

    def action_mask(self, allow_terminate: bool = True) -> np.ndarray:
        assert self.state is not None
        return self.actions.mask(
            self.state, self.prev_state, allow_terminate=allow_terminate
        )

    # ------------------------------------------------------------------
    # Effective-spec guard
    # ------------------------------------------------------------------
    def fingerprint(self, state) -> Optional[str]:
        try:
            normalized = self.space.normalize(state)
            return spec_fingerprint(
                state_effective_spec(normalized, self.space)
            )
        except Exception:
            return None

    def _sync_diagnostics(self) -> None:
        self.search_diagnostics = self.diagnostics.as_dict()

    def choose_distinct_action(self, choose_fn, *, max_retries: Optional[int] = None):
        """Select an action whose resulting effective spec is new/current-different.

        Resamples through ``choose_fn(mask)`` up to the retry budget, then
        falls back to enumerating legal actions deterministically.  When no
        distinct effective action remains, marks ``no_distinct_neighbor`` and
        returns the terminate action (or ``None`` if termination is masked).
        """
        assert self.state is not None, "call reset() first"
        retries = (
            self.max_spec_retries
            if max_retries is None
            else max(0, int(max_retries))
        )
        state = self.state
        current_fp = self.fingerprint(state)
        base_mask = self.action_mask(allow_terminate=True)
        seen_fps = set(self._evaluated_fps)
        if current_fp is not None:
            seen_fps.add(current_fp)
        mask = base_mask.copy()
        terminate_idx = None
        for idx in np.flatnonzero(base_mask):
            if self.actions.action(int(idx)).kind == "terminate":
                terminate_idx = int(idx)
                break

        def _is_distinct(idx: int) -> Tuple[bool, Optional[str]]:
            action = self.actions.action(int(idx))
            if action.kind == "terminate":
                return True, current_fp
            nxt = self.space.normalize(self.actions.apply(state, action))
            fp = self.fingerprint(nxt)
            return (fp is not None and fp not in seen_fps), fp

        for attempt in range(retries + 1):
            if not mask.any():
                break
            try:
                chosen = int(choose_fn(mask))
            except Exception:
                break
            if chosen < 0 or chosen >= len(mask) or not mask[chosen]:
                if 0 <= chosen < len(mask):
                    mask[chosen] = False
                continue
            action = self.actions.action(chosen)
            if action.kind == "terminate":
                nonterm = [
                    int(idx) for idx in np.flatnonzero(base_mask)
                    if self.actions.action(int(idx)).kind != "terminate"
                ]
                has_distinct = any(_is_distinct(idx)[0] for idx in nonterm)
                self.diagnostics.raw_proposals += 1
                self.diagnostics.effective_proposals += 1
                if not has_distinct:
                    self.diagnostics.no_op_proposals += 1
                    self.diagnostics.fallback_enumerations += 1
                    self.diagnostics.no_distinct_neighbor += 1
                    self.diagnostics.status = "no_distinct_neighbor"
                    self.no_distinct_neighbor = True
                self._sync_diagnostics()
                return action, False
            self.diagnostics.raw_proposals += 1
            distinct, _fp = _is_distinct(chosen)
            if distinct:
                self.diagnostics.effective_proposals += 1
                self._sync_diagnostics()
                return action, False
            self.diagnostics.no_op_proposals += 1
            if attempt > 0 or retries > 0:
                self.diagnostics.retries += 1
            mask[chosen] = False
            # terminate is not a heavy resample; keep it available only as
            # an explicit action (never auto-selected during resampling).
            if terminate_idx is not None:
                mask[terminate_idx] = False

        # Bounded retries exhausted: enumerate legal non-terminate actions.
        self.diagnostics.fallback_enumerations += 1
        for idx in np.flatnonzero(base_mask):
            action = self.actions.action(int(idx))
            if action.kind == "terminate":
                continue
            distinct, _fp = _is_distinct(int(idx))
            if distinct:
                self.diagnostics.raw_proposals += 1
                self.diagnostics.effective_proposals += 1
                self._sync_diagnostics()
                return action, True
        self.diagnostics.raw_proposals += 1
        self.diagnostics.effective_proposals += 1
        self.diagnostics.no_op_proposals += 1
        self.diagnostics.no_distinct_neighbor += 1
        self.diagnostics.status = "no_distinct_neighbor"
        self.no_distinct_neighbor = True
        self._sync_diagnostics()
        if terminate_idx is not None:
            return self.actions.action(terminate_idx), True
        return None, True

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
    def _baseline_result(self) -> EvalResult:
        if self._baseline_eval is None:
            state = self._baseline or self.space.null_state()
            try:
                state = self.space.normalize(state)
            except Exception:
                pass
            fp = self.fingerprint(state)
            if fp is not None and fp in self.fingerprint_cache:
                result = self.fingerprint_cache[fp]
                self.diagnostics.cache_hits += 1
                self._sync_diagnostics()
                self._baseline_eval = result
                return result
            # Do not recurse through _reward: the baseline is what the
            # improvement reward is measured against.
            result = self._evaluate_raw(
                state, compute_reward=False
            )
            self._baseline_eval = result
            self.diagnostics.unique_evaluations += 1
            if not result.success:
                self.diagnostics.failed_fits += 1
            if fp is not None:
                self._evaluated_fps.add(fp)
                if result.success:
                    self.fingerprint_cache[fp] = result
            self._sync_diagnostics()
        return self._baseline_eval

    def evaluate_state(self, state: CountModelState) -> EvalResult:
        try:
            state = self.space.normalize(state)
        except Exception:
            pass
        key = tuple(
            self.space.to_decision(
                state, include_masks=self.space.uses_membership_masks
            ).tolist()
        )
        fp = self.fingerprint(state)
        if self._baseline_eval is None:
            self._baseline_result()
        if fp is not None and fp in self.fingerprint_cache:
            self.diagnostics.cache_hits += 1
            self._sync_diagnostics()
            cached = self.fingerprint_cache[fp]
            return replace(cached, from_cache=True)
        if key in self._eval_cache:
            self.diagnostics.cache_hits += 1
            self._sync_diagnostics()
            cached = self._eval_cache[key]
            return replace(cached, from_cache=True)

        result = self._evaluate_raw(state, key=key)
        self.diagnostics.unique_evaluations += 1
        if fp is not None:
            self._evaluated_fps.add(fp)
            if result.success:
                self.fingerprint_cache[fp] = result
        if not result.success:
            self.diagnostics.failed_fits += 1
        self._sync_diagnostics()
        self._eval_cache[key] = result
        self.history.append(result)
        if result.success and (
            self.best_eval is None or result.bic < self.best_eval.bic
        ):
            self.best_eval = result
            self.best_state = state
        return result

    def _evaluate_raw(
        self,
        state: CountModelState,
        key: Optional[Tuple] = None,
        *,
        compute_reward: bool = True,
    ) -> EvalResult:
        decision = self.space.to_decision(
            state, include_masks=self.space.uses_membership_masks
        )
        if key is None:
            key = tuple(decision.tolist())

        self.n_fits += 1
        if self.verbose:
            print(f"  [fit {self.n_fits}] {state.derived_family()}")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                value = self.evaluator.fitness(decision)
        except Exception as exc:  # estimation crash -> infeasible
            if self.verbose:
                print(f"  [fit failed] {exc}")
            return EvalResult(
                bic=1e12,
                loglik=float("-inf"),
                n_params=0,
                n_obs=0,
                n_active=state.n_active,
                family=state.derived_family(),
                reward=self.failure_penalty,
                success=False,
            )

        bic = float(np.asarray(value).reshape(-1)[0])
        success = math.isfinite(bic) and bic < 1e11
        if not success:
            return EvalResult(
                bic=1e12,
                loglik=float("-inf"),
                n_params=0,
                n_obs=0,
                n_active=state.n_active,
                family=state.derived_family(),
                reward=self.failure_penalty,
                success=False,
            )

        fc = getattr(self.evaluator, "_last_fit_cache", None)
        n_params = 0
        n_obs = 0
        loglik = float("nan")
        if fc is not None:
            try:
                n_params = int(len(fc["params"]))
                n_obs = int(np.asarray(fc["data"]["y"]).reshape(-1).shape[0])
                if abs(float(fc.get("bic", bic)) - bic) < 1e-4 * max(1.0, abs(bic)):
                    loglik = 0.5 * (n_params * math.log(n_obs) - bic)
            except Exception:
                n_params = 0
                n_obs = 0
                loglik = float("nan")

        if not math.isfinite(loglik):
            # The evaluator may have returned a value from its own cache, in
            # which case ``_last_fit_cache`` belongs to a different fit.  We
            # can still recover the parameter count and sample size without
            # refitting by building the spec and its parameter index.
            try:
                from metacountregressor.main_hpc import build_param_index

                spec_dict = self.evaluator.build_spec(decision)
                data, spec = self.evaluator.build_data(
                    self.evaluator.df_train,
                    spec_dict,
                    self.evaluator.master_halton_train,
                )
                n_params = int(build_param_index(spec)["total_params"])
                n_obs = int(np.asarray(data["y"]).reshape(-1).shape[0])
                loglik = 0.5 * (n_params * math.log(n_obs) - bic)
            except Exception:
                n_params = n_params or 0
                n_obs = n_obs or 0
                loglik = float("nan")

        reward = (
            self._reward(bic, loglik, n_obs, n_params)
            if compute_reward
            else 0.0
        )
        return EvalResult(
            bic=bic,
            loglik=loglik,
            n_params=n_params,
            n_obs=n_obs,
            n_active=state.n_active,
            family=state.derived_family(),
            reward=reward,
            success=True,
        )

    def _reward(self, bic: float, loglik: float, n_obs: int, n_params: int) -> float:
        base = self._baseline_result()
        if (
            n_obs > 0
            and math.isfinite(loglik)
            and math.isfinite(base.loglik)
            and base.loglik != float("-inf")
        ):
            delta = (loglik - base.loglik) / max(n_obs, 1)
        elif math.isfinite(base.bic):
            delta = (base.bic - bic) / max(n_obs or base.n_obs or 1, 1)
        else:
            delta = 0.0
        if self.reward_mode == "linear":
            return float(np.clip(delta, -5.0, 5.0))
        if self.reward_mode == "bic":
            if math.isfinite(base.bic):
                scale = max(100.0, 0.2 * abs(base.bic))
                return float(np.clip((base.bic - bic) / scale, -5.0, 5.0))
            return float(np.clip((base.bic - bic) / 1000.0, -5.0, 5.0))
        return float(np.tanh(delta))

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def current_decision(self) -> np.ndarray:
        assert self.state is not None
        return self.space.to_decision(
            self.state, include_masks=self.space.uses_membership_masks
        )

    def best(self) -> Tuple[Optional[CountModelState], Optional[EvalResult]]:
        return self.best_state, self.best_eval
