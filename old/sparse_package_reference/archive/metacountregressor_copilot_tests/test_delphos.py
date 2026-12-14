"""Unit tests for the Delphos-style count-model search prototype."""

from __future__ import annotations

import numpy as np

from metacountregressor.copilot.delphos.agent import AgentConfig, DeepSetQAgent
from metacountregressor.copilot.delphos.env import DelphosCountEnv
from metacountregressor.copilot.delphos.search import DelphosSearch, SearchConfig
from metacountregressor.copilot.delphos.state import (
    DISTRIBUTIONS,
    ROLE_CODES,
    SearchSpace,
    VariableSpec,
)


class FakeEvaluator:
    """Cheap deterministic stand-in for the JAX count evaluator."""

    def __init__(self):
        self.vars = ["a", "b", "c"]
        self.allowed_roles = {v: [0, 1, 2, 3, 5, 6] for v in self.vars}
        self.allowed_distributions = {v: list(DISTRIBUTIONS) for v in self.vars}
        self.cache = {}
        self._last_fit_cache = None

    def fitness(self, decision):
        key = tuple(np.asarray(decision).tolist())
        if key in self.cache:
            return self.cache[key]
        d = len(self.vars)
        roles = np.asarray(decision[:d]).astype(int)
        dists = np.asarray(decision[d : 2 * d]).astype(int)
        disp = int(decision[2 * d]) if len(decision) > 2 * d else 0
        bic = 100.0 + 5 * sum(r != 0 for r in roles) + 3 * sum(r in (2, 3) for r in roles)
        bic += 2 * disp
        if roles[0] == 1:
            bic -= 8
        if roles[1] == 2 and dists[1] == 0:
            bic -= 6
        if roles[2] == 0:
            bic -= 2
        k = 2 + sum(r != 0 for r in roles)
        self._last_fit_cache = {
            "params": np.zeros(k),
            "data": {"y": np.zeros((200, 1, 1))},
            "bic": bic,
        }
        self.cache[key] = bic
        return bic


def make_space():
    specs = tuple(
        VariableSpec(
            name=v,
            transform_columns=(("identity", f"{v}_identity"), ("log1p", f"{v}_log1p")),
            allowed_roles=tuple(ROLE_CODES),
            allowed_distributions=DISTRIBUTIONS,
        )
        for v in ("a", "b", "c")
    )
    return SearchSpace(specs, max_latent_classes=2)


def test_state_decision_round_trip():
    space = make_space()
    state = space.default_state()
    state = state.with_term(0, role="fixed", active=True)
    state = state.with_term(1, role="random_ind", distribution="lognormal", active=True)
    state = space.normalize(
        type(state)(terms=state.terms, dispersion=1, latent_classes=2, family="count")
    )
    decision = space.to_decision(state)
    assert decision.shape == (2 * space.n_columns + 2,)
    back = space.from_decision(decision)
    assert back.signature() == state.signature()
    assert back.derived_family() == "rp_lc2_nb"


def test_action_mask_blocks_noops_and_membership_without_lc():
    space = make_space()
    env = DelphosCountEnv(FakeEvaluator(), space)
    state = env.reset()
    mask = env.action_mask()
    # current role -> same role is a no-op
    current = state.terms[0].role
    for action in env.actions.actions:
        if action.kind == "role" and action.var_index == 0 and action.value == current:
            assert not mask[action.index]
    # membership roles require latent classes > 1
    for action in env.actions.actions:
        if action.kind == "role" and action.value in ("membership", "membership_fixed"):
            assert not mask[action.index]
    # terminate is always feasible
    terminate = [a for a in env.actions.actions if a.kind == "terminate"][0]
    assert mask[terminate.index]


def test_environment_reward_and_cache():
    space = make_space()
    env = DelphosCountEnv(FakeEvaluator(), space)
    state = env.reset()
    # build a decent fixed model
    for i in range(3):
        state = env.actions.apply(state, env.actions.action(env.actions.index_of(
            type(env.actions.actions[0])("role", i, "fixed")
        )))
    env.state = state
    result = env.evaluate_state(state)
    assert result.success
    assert np.isfinite(result.bic)
    first = env.n_fits
    cached = env.evaluate_state(state)
    assert cached.from_cache
    assert env.n_fits == first


def test_agent_forward_and_training_are_finite():
    space = make_space()
    env = DelphosCountEnv(FakeEvaluator(), space, max_steps=5)
    agent = DeepSetQAgent(
        space, env.actions, AgentConfig(warmup_episodes=1, batch_size=8), seed=0
    )
    q = agent.q_values(env.reset())
    assert q.shape == (env.actions.size,)
    assert np.all(np.isfinite(q))

    # collect a few episodes
    for _ in range(4):
        state = env.reset()
        done = False
        while not done:
            mask = env.action_mask()
            idx = agent.act(
                state,
                mask,
                0.5,
                feature_kwargs=dict(step_frac=0.1, best_reward=0.0, baseline_bic=100.0),
            )
            nxt, reward, done, info = env.step(env.actions.action(idx))
            next_mask = (
                np.zeros(env.actions.size, dtype=bool)
                if done
                else env.action_mask()
            )
            agent.remember(
                state,
                dict(step_frac=0.1, best_reward=0.0, baseline_bic=100.0),
                idx,
                reward,
                nxt,
                dict(step_frac=0.2, best_reward=0.0, baseline_bic=100.0),
                done,
                next_mask,
            )
            state = nxt
    loss = agent.train(3)
    assert loss is not None
    assert np.isfinite(loss)


def test_search_runs_and_returns_history():
    space = make_space()
    env = DelphosCountEnv(FakeEvaluator(), space, max_steps=5)
    search = DelphosSearch(
        env,
        SearchConfig(
            n_episodes=6,
            seed=1,
            verbose=False,
            agent=AgentConfig(warmup_episodes=2, batch_size=8),
        ),
    )
    history = search.run()
    assert len(history) == 6
    assert all(h.episode == i + 1 for i, h in enumerate(history))
    best_state, best_eval = env.best()
    assert best_state is not None and best_eval is not None

