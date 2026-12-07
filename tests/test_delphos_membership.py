"""Delphos state/action support for latent-class membership masks."""

from __future__ import annotations

import numpy as np

from metacountregressor.copilot.delphos.env import Action, DelphosCountEnv
from metacountregressor.copilot.delphos.state import (
    SearchSpace,
    VariableSpec,
)


class _FakeEvaluator:
    def __init__(self):
        self.vars = ["x"]
        self.allowed_roles = {"x": [0, 1, 7]}
        self.allowed_distributions = {"x": ["normal"]}
        self.cache = {}
        self._last_fit_cache = None
        self.last_decision = None

    def fitness(self, decision):
        self.last_decision = np.asarray(decision)
        return 100.0


def _space():
    return SearchSpace(
        (
            VariableSpec(
                "x",
                (("identity", "x"),),
                ("excluded", "fixed", "membership"),
            ),
        ),
        max_latent_classes=2,
        allow_dispersion=False,
        family="count",
    )


def test_membership_mask_round_trip_and_actions():
    space = _space()
    assert space.uses_membership_masks

    state = space.default_state()
    state = space.normalize(
        state.with_term(0, role="membership", active=True, membership_class=1)
    )
    state = space.normalize(
        type(state)(
            terms=state.terms,
            dispersion=0,
            latent_classes=2,
            family="count",
            task="",
        )
    )
    decision = space.to_decision(state, include_masks=True)
    assert decision.shape == (4 * space.n_columns + 2,)
    back = space.from_decision(decision)
    assert back.terms[0].role == "membership"
    assert back.terms[0].membership_class == 1
    assert back.latent_classes == 2

    evaluator = _FakeEvaluator()
    env = DelphosCountEnv(evaluator, space, max_steps=4, seed=0)
    env.reset()
    env.state = state
    result = env.evaluate_state(state)
    assert result.success
    assert evaluator.last_decision.shape == (4 * space.n_columns + 2,)

    membership_actions = [
        a for a in env.actions.actions
        if a.kind == "membership" and a.var_index == 0
    ]
    assert {a.value for a in membership_actions} == {"0", "1"}
    env.state = state
    env.prev_state = None
    env.step(membership_actions[0])
    assert env.state.terms[0].membership_class == 0


def test_outcome_class_mask_round_trip_and_actions():
    space = _space()
    state = space.default_state()
    state = space.normalize(
        state.with_term(0, role="fixed", active=True, outcome_class=1)
    )
    state = space.normalize(
        type(state)(
            terms=state.terms,
            dispersion=0,
            latent_classes=2,
            family="count",
            task="",
        )
    )
    decision = space.to_decision(state, include_masks=True)
    assert decision.shape == (4 * space.n_columns + 2,)
    assert decision[2 * space.n_columns + 2] == 1
    back = space.from_decision(decision)
    assert back.terms[0].outcome_class == 1

    evaluator = _FakeEvaluator()
    env = DelphosCountEnv(evaluator, space, max_steps=4, seed=0)
    env.reset()
    env.state = state
    class_actions = [
        a for a in env.actions.actions
        if a.kind == "class" and a.var_index == 0
    ]
    assert {a.value for a in class_actions} == {"0", "1", "2"}
    env.step(class_actions[2])
    assert env.state.terms[0].outcome_class == 2
