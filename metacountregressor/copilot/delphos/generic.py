"""Generic Delphos environment for non-count search genomes.

The count / CMF state is a set of modelling terms.  Multivariate and pavement
searches use fixed integer genomes instead (activity-inclusion bits, forms,
Markov/hazard flags, temporal codes, ...).  This module adapts those genomes
to the same Delphos agent/reward loop without pretending they are count
terms.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

from .env import Action, DelphosCountEnv
from .state import VariableSpec


@dataclass(frozen=True)
class GenericTerm:
    """Agent-encoder-compatible term for one integer genome position."""

    variable: str
    transform: str = "identity"
    role: str = "excluded"
    distribution: str = "normal"
    block: str = "outcome"
    active: bool = False
    outcome_class: int = 0
    membership_class: int = 0


@dataclass(frozen=True)
class GenericState:
    genes: Tuple[int, ...]
    family: str = "generic"
    task: str = ""

    @property
    def terms(self) -> Tuple[GenericTerm, ...]:
        return tuple(
            GenericTerm(
                variable=f"g{i}",
                role="fixed" if int(g) != 0 else "excluded",
                active=int(g) != 0,
            )
            for i, g in enumerate(self.genes)
        )

    @property
    def n_active(self) -> int:
        return sum(1 for g in self.genes if int(g) != 0)

    @property
    def has_random(self) -> bool:
        return False

    @property
    def has_zi(self) -> bool:
        return False

    @property
    def latent_classes(self) -> int:
        return 1

    @property
    def dispersion(self) -> int:
        return 0

    def derived_family(self) -> str:
        return self.family


class GenericSearchSpace:
    """Small SearchSpace-compatible catalogue for an integer genome."""

    family: str
    task: str
    max_latent_classes = 1
    allow_dispersion = False
    uses_membership_masks = False

    def __init__(
        self,
        allowed_values: Sequence[Sequence[int]],
        *,
        family: str,
        task: str = "",
        names: Optional[Sequence[str]] = None,
        defaults: Optional[Sequence[int]] = None,
    ):
        values = tuple(tuple(int(v) for v in vals) for vals in allowed_values)
        if not values or any(not vals for vals in values):
            raise ValueError("allowed_values must contain non-empty value lists")
        self.allowed_values = values
        self.family = str(family)
        self.task = str(task or family)
        names = list(names or [f"g{i}" for i in range(len(values))])
        self.variables = tuple(
            VariableSpec(
                name=names[i],
                transform_columns=(("identity", names[i]),),
                allowed_roles=("excluded", "fixed"),
                allowed_distributions=("normal",),
            )
            for i in range(len(values))
        )
        self.n_variables = len(values)
        self.n_columns = len(values)
        self.column_index = {f"g{i}": i for i in range(len(values))}
        self.column_to_var = {f"g{i}": i for i in range(len(values))}
        self.columns = tuple(f"g{i}" for i in range(len(values)))
        self.defaults = tuple(
            int(defaults[i]) if defaults is not None else int(values[i][0])
            for i in range(len(values))
        )

    def null_state(self) -> GenericState:
        return GenericState(self.defaults, family=self.family, task=self.task)

    def default_state(self) -> GenericState:
        # Mid-range values give the agent a non-degenerate starting point.
        return GenericState(
            tuple(int(vals[len(vals) // 2]) for vals in self.allowed_values),
            family=self.family,
            task=self.task,
        )

    def to_decision(self, state: GenericState, **_: Any) -> np.ndarray:
        return np.asarray(state.genes, dtype=float)

    def from_decision(self, decision: Sequence[float]) -> GenericState:
        dec = np.asarray(decision, dtype=float).reshape(-1)
        genes = []
        for i, vals in enumerate(self.allowed_values):
            if i < len(dec):
                genes.append(int(vals[int(round(dec[i])) % len(vals)]))
            else:
                genes.append(int(vals[0]))
        return GenericState(tuple(genes), family=self.family, task=self.task)

    def normalize(self, state: GenericState) -> GenericState:
        genes = []
        for i, vals in enumerate(self.allowed_values):
            value = int(state.genes[i]) if i < len(state.genes) else int(vals[0])
            genes.append(int(vals[value % len(vals)]))
        return replace(state, genes=tuple(genes))


class GenericActionSpace:
    """One set-value action per (gene, allowed value), plus terminate."""

    def __init__(self, space: GenericSearchSpace):
        actions = []
        for i, vals in enumerate(space.allowed_values):
            for value in vals:
                actions.append(Action("gene", i, str(int(value))))
        actions.append(Action("terminate", -1, "terminate"))
        prepared = [replace(a, index=i) for i, a in enumerate(actions)]
        self.space = space
        self.actions = tuple(prepared)
        self.by_index = self.actions
        self._index = {
            (a.kind, a.var_index, a.value): a.index for a in self.actions
        }

    @property
    def size(self) -> int:
        return len(self.actions)

    def action(self, index: int) -> Action:
        return self.actions[index]

    def index_of(self, action: Action) -> int:
        return self._index[(action.kind, action.var_index, action.value)]

    def apply(self, state: GenericState, action: Action) -> GenericState:
        if action.kind == "terminate":
            return state
        if action.kind != "gene":
            raise ValueError(f"unknown action kind {action.kind!r}")
        genes = list(state.genes)
        while len(genes) < self.space.n_variables:
            genes.append(0)
        genes[action.var_index] = int(action.value)
        return replace(state, genes=tuple(genes))

    def mask(
        self,
        state: GenericState,
        prev_state: Optional[GenericState] = None,
        *,
        allow_terminate: bool = True,
    ) -> np.ndarray:
        mask = np.zeros(self.size, dtype=bool)
        for action in self.actions:
            if action.kind == "terminate":
                mask[action.index] = bool(allow_terminate)
                continue
            genes = state.genes
            current = int(genes[action.var_index]) if action.var_index < len(genes) else None
            if current == int(action.value):
                continue
            mask[action.index] = True
        return mask


class GenericFitnessEvaluator:
    """Expose a scalar objective with the evaluator attributes Delphos needs."""

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        *,
        n_variables: int,
        family: str,
    ):
        self.fitness_fn = fitness_fn
        self.vars = [f"g{i}" for i in range(n_variables)]
        self.allowed_roles = {v: [0, 1] for v in self.vars}
        self.allowed_distributions = {v: ["normal"] for v in self.vars}
        self.cache: dict = {}
        self._last_fit_cache = None
        self.family = family

    def fitness(self, decision) -> float:
        key = tuple(np.asarray(decision).astype(int).tolist())
        if key in self.cache:
            return self.cache[key]
        value = float(self.fitness_fn(np.asarray(decision)))
        self.cache[key] = value
        return value


def run_generic_delphos(
    space: GenericSearchSpace,
    fitness_fn: Callable[[np.ndarray], float],
    *,
    n_episodes: int,
    seed: int = 0,
    verbose: bool = False,
    max_steps: Optional[int] = None,
    family: str = "generic",
) -> dict[str, Any]:
    """Run Delphos over a generic integer genome and return a compact result."""
    from .search import DelphosSearch, SearchConfig

    evaluator = GenericFitnessEvaluator(
        fitness_fn, n_variables=space.n_variables, family=family
    )
    env = DelphosCountEnv(
        evaluator,
        space,
        max_steps=max_steps or (2 * space.n_variables + 2),
        reward_mode="bic",
        start_mode="mixed",
        seed=seed,
        action_space=GenericActionSpace(space),
    )
    history = DelphosSearch(
        env,
        SearchConfig(
            n_episodes=max(1, int(n_episodes)),
            seed=seed,
            verbose=verbose,
            log_every=1,
        ),
    ).run()
    best_state, best_eval = env.best()
    if best_state is None:
        best_state = space.default_state()
        best_eval = env.evaluate_state(best_state)
    return {
        "algorithm": "delphos_rl",
        "family": family,
        "best_score": float(best_eval.bic) if best_eval else 1e12,
        "best_solution": (
            space.to_decision(best_state).tolist()
            if best_state is not None else []
        ),
        "episodes": len(history),
        "evaluations": int(len(env._eval_cache)),
        "unique_evaluations": int(env.diagnostics.unique_evaluations),
        "search_diagnostics": env.search_diagnostics,
        "no_distinct_neighbor": bool(
            getattr(env, "no_distinct_neighbor", False)
        ),
        "search_result": {"history": [h.__dict__ for h in history]},
    }
