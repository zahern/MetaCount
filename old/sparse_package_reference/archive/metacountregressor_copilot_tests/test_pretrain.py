"""Tests for multitask pretraining and expert-demonstration warm-start."""

from __future__ import annotations

import numpy as np

from metacountregressor.copilot.delphos.agent import AgentConfig, DeepSetQAgent
from metacountregressor.copilot.delphos.demonstrations import (
    action_sequence,
    add_demonstration,
    state_from_mapping,
)
from metacountregressor.copilot.delphos.env import DelphosCountEnv
from metacountregressor.copilot.delphos.pretrain import MultiTaskTrainer, PretrainConfig
from metacountregressor.copilot.delphos.state import DISTRIBUTIONS, ROLE_CODES, SearchSpace, VariableSpec


class FakeEvaluator:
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
        bic = 100.0 + 5 * sum(r != 0 for r in roles) + 2 * int(decision[2 * d])
        if roles[0] == 1:
            bic -= 8
        if roles[1] == 2:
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
    return SearchSpace(specs, max_latent_classes=1)


def make_env(space):
    return DelphosCountEnv(
        FakeEvaluator(), space, max_steps=5, reward_mode="linear", start_mode="linear"
    )


def test_state_mapping_and_action_sequence():
    space = make_space()
    env = make_env(space)
    target = state_from_mapping(
        space,
        {
            "a": {"role": "fixed"},
            "b": {"role": "random_ind", "distribution": "normal"},
        },
        dispersion=0,
    )
    actions = action_sequence(env, target)
    assert actions[-1].kind == "terminate"
    assert any(a.kind == "role" for a in actions)
    assert any(a.kind == "dispersion" for a in actions)


def test_multitask_pretraining_and_demonstration():
    space = make_space()
    envs = [make_env(space), make_env(space)]
    agent = DeepSetQAgent(
        space,
        envs[0].actions,
        AgentConfig(warmup_episodes=1, batch_size=8),
        seed=0,
    )
    trainer = MultiTaskTrainer(
        envs,
        agent=agent,
        config=PretrainConfig(n_episodes=2, updates_per_episode=1, verbose=False),
    )
    history = trainer.fit()
    assert len(history) == 2
    assert {h.task for h in history} == {"task0", "task1"}

    target = state_from_mapping(
        space, {"a": {"role": "fixed"}, "b": {"role": "fixed"}}, dispersion=1
    )
    reward = add_demonstration(agent, envs[0], target, repeats=1, train_updates=1)
    assert np.isfinite(reward)
    assert agent.buffer.size > 0

