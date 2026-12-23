"""Showcase: multitask pretraining fixes the cold-start caveat.

Run from the repository root:

    python examples/showcase_pretraining.py
    python examples/showcase_pretraining.py --pretrain-episodes 10 --finetune-episodes 5

The workflow is the one from the Delphos multitask paper:

    several related tasks (bootstrap crash samples, same schema)
        -> one shared DeepSet-Q policy
        -> fine-tune on the target task

A cold-start agent with the same fine-tuning budget is run as a reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metacountregressor.copilot.delphos.agent import AgentConfig, DeepSetQAgent
from metacountregressor.copilot.delphos.demonstrations import state_from_mapping, warm_start_with_experts
from metacountregressor.copilot.delphos.env import DelphosCountEnv
from metacountregressor.copilot.delphos.experiment import build_bootstrap_count_tasks, build_count_task
from metacountregressor.copilot.delphos.pretrain import MultiTaskTrainer, PretrainConfig
from metacountregressor.copilot.delphos.search import DelphosSearch, SearchConfig

SA_BEST = {
    "SPEED": {"role": "random_cor", "distribution": "normal"},
    "GRADEBR": {"role": "fixed"},
    "WIDTH": {
        "role": "random_cor",
        "transform": "log1p",
        "distribution": "neglognormal",
    },
}


def _make_env(task) -> DelphosCountEnv:
    _, evaluator = task.make_evaluator()
    return DelphosCountEnv(
        evaluator,
        task.space,
        max_steps=8,
        reward_mode="linear",
        start_mode="mixed",
        seed=0,
    )


def _agent_config(args) -> AgentConfig:
    return AgentConfig(
        hidden=128,
        embedding=64,
        learning_rate=3e-3,
        batch_size=32,
        warmup_episodes=2,
        updates_per_episode=4,
        epsilon_start=0.9,
        epsilon_end=0.10,
        epsilon_decay_frac=0.8,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--pretrain-episodes", type=int, default=6)
    parser.add_argument("--finetune-episodes", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="one task, short run")
    args = parser.parse_args()
    if args.quick:
        args.tasks = 1
        args.pretrain_episodes = 2
        args.finetune_episodes = 2

    print("=" * 74)
    print("1. Build related tasks (same schema, bootstrap samples)")
    print("=" * 74)
    tasks = build_bootstrap_count_tasks(
        n_tasks=args.tasks,
        sample_frac=0.7,
        R=5,
        max_latent_classes=1,
        seed=0,
    )
    print(f"tasks: {[t.name for t in tasks]}")
    print(f"variables: {tasks[0].space.n_variables} | "
          f"columns: {tasks[0].space.n_columns}")
    envs = [_make_env(t) for t in tasks]

    print("\n" + "=" * 74)
    print(f"2. Multitask pretraining ({args.pretrain_episodes} episodes)")
    print("=" * 74)
    trainer = MultiTaskTrainer(
        envs,
        config=PretrainConfig(
            n_episodes=args.pretrain_episodes,
            updates_per_episode=4,
            verbose=True,
            log_every=1,
        ),
        agent_config=_agent_config(args),
        seed=0,
    )
    history = trainer.fit()
    print("\nper-task best during pretraining:")
    for task_name, (_state, ev) in sorted(trainer.best.items()):
        print(f"  {task_name:<14} best BIC={ev.bic:.3f} family={ev.family}")

    print("\n" + "=" * 74)
    print("3. Fine-tune the pretrained policy on the full target task")
    print("=" * 74)
    target = build_count_task(R=5, max_latent_classes=1)
    target_env = _make_env(target)
    ft_history = trainer.fine_tune(
        target_env, n_episodes=args.finetune_episodes, verbose=True
    )
    pretrained_state, pretrained_eval = target_env.best()
    pretrained_bic = pretrained_eval.bic if pretrained_eval else float("inf")
    print(f"pretrained + fine-tuned BIC: {pretrained_bic:.3f}")

    print("\n" + "=" * 74)
    print("4. Cold-start reference (same fine-tuning budget)")
    print("=" * 74)
    cold_env = _make_env(target)
    cold_cfg = SearchConfig(
        n_episodes=args.finetune_episodes,
        seed=0,
        verbose=True,
        log_every=1,
        agent=_agent_config(args),
    )
    DelphosSearch(cold_env, cold_cfg).run()
    _cold_state, cold_eval = cold_env.best()
    cold_bic = cold_eval.bic if cold_eval else float("inf")
    print(f"cold-start BIC: {cold_bic:.3f}")

    print("\n" + "=" * 74)
    print("4b. Expert-demonstration warm-start (SA-best seed)")
    print("=" * 74)
    expert_env = _make_env(target)
    expert_agent = DeepSetQAgent(
        target.space,
        expert_env.actions,
        _agent_config(args),
        seed=0,
    )
    demo_state = state_from_mapping(target.space, SA_BEST, dispersion=1)
    demo_eval = expert_env.evaluate_state(demo_state)
    print(f"oracle seed BIC: {demo_eval.bic:.3f}")
    warm_start_with_experts(
        expert_agent,
        expert_env,
        [demo_state],
        repeats=2,
        train_updates=8,
    )
    expert_cfg = SearchConfig(
        n_episodes=args.finetune_episodes,
        seed=0,
        verbose=True,
        log_every=1,
        agent=expert_agent.config,
    )
    DelphosSearch(expert_env, expert_cfg, agent=expert_agent).run()
    _expert_state, expert_eval = expert_env.best()
    expert_bic = expert_eval.bic if expert_eval else float("inf")
    print(f"expert-warm-started BIC: {expert_bic:.3f}")

    print("\n" + "=" * 74)
    print("5. Comparison")
    print("=" * 74)
    print(f"  pretrained (multitask) : {pretrained_bic:.3f}")
    print(f"  cold start             : {cold_bic:.3f}")
    print(f"  expert demonstration   : {expert_bic:.3f}")
    print(f"  pretrain vs cold       : {cold_bic - pretrained_bic:+.3f} BIC")
    print(f"  expert vs cold         : {cold_bic - expert_bic:+.3f} BIC")
    print("\nNote: BIC values from bootstrap tasks are not comparable across")
    print("different sample sizes; the comparison above is on the same target.")
    print("The expert demonstration is an oracle seed (SA-best structure);")
    print("it shows the warm-start mechanism, not a discovery result.")
    print("Multitask transfer needs many more episodes/datasets than this demo;")
    print("scale --pretrain-episodes to 100+ for a meaningful comparison.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

