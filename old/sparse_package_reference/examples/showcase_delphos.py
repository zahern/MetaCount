"""Showcase: the Delphos state, actions, reward, and warm-start.

Run from the repository root:

    python examples/showcase_delphos.py
    python examples/showcase_delphos.py --episodes 6

The script uses the real Example 16-3 data.  It:
  1. prints the searchable term catalogue,
  2. evaluates the null and linear-additive starting models,
  3. builds the SA-best heterogeneous structure as an explicit state,
  4. converts that state into an action sequence and a demonstration,
  5. fine-tunes the shared DeepSet-Q agent for a few episodes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metacountregressor.copilot.delphos.agent import AgentConfig, DeepSetQAgent
from metacountregressor.copilot.delphos.demonstrations import (
    action_sequence,
    add_demonstration,
    state_from_mapping,
)
from metacountregressor.copilot.delphos.env import DelphosCountEnv
from metacountregressor.copilot.delphos.experiment import build_count_task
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    args = parser.parse_args()

    print("=" * 74)
    print("1. Catalogue")
    print("=" * 74)
    task = build_count_task(R=5, max_latent_classes=1)
    print(f"task: {task.name}")
    print(f"variables: {task.space.n_variables}")
    for spec in task.space.variables:
        print(
            f"  {spec.name:<10} transforms={[t for t, _ in spec.transform_columns]} "
            f"roles={spec.allowed_roles}"
        )
    print(f"action catalogue: {len(task.space.variables)} variables, "
          f"{2 * task.space.n_columns + 1} decision genes")

    _, evaluator = task.make_evaluator()
    env = DelphosCountEnv(
        evaluator,
        task.space,
        max_steps=10,
        reward_mode="linear",
        start_mode="linear",
    )

    print("\n" + "=" * 74)
    print("2. Starting points")
    print("=" * 74)
    print("null (reward baseline):")
    print(env.space.null_state().pretty())
    print("\nlinear-additive episode start:")
    print(env.space.default_state().pretty())

    print("\n" + "=" * 74)
    print("3. SA-best structure as a Delphos state")
    print("=" * 74)
    target = state_from_mapping(task.space, SA_BEST, dispersion=1)
    print(target.pretty())
    target_eval = env.evaluate_state(target)
    print(f"\nBIC={target_eval.bic:.3f}  family={target_eval.family}  "
          f"reward={target_eval.reward:.3f}")

    print("\nCanonical action sequence from the linear start:")
    for action in action_sequence(env, target):
        print(f"  {action.kind:<10} var={action.var_index:<2} value={action.value}")

    print("\n" + "=" * 74)
    print("4. Expert demonstration warm-start")
    print("=" * 74)
    agent = DeepSetQAgent(
        task.space,
        env.actions,
        AgentConfig(
            hidden=64,
            embedding=32,
            warmup_episodes=1,
            batch_size=16,
            updates_per_episode=4,
            epsilon_start=0.8,
            epsilon_end=0.1,
        ),
        seed=0,
    )
    reward = add_demonstration(agent, env, target, repeats=2, train_updates=8)
    print(f"demonstration terminal reward: {reward:.3f}")
    print(f"replay buffer: {agent.buffer.size} transitions")

    print("\n" + "=" * 74)
    print(f"5. Fine-tune for {args.episodes} episodes")
    print("=" * 74)
    cfg = SearchConfig(
        n_episodes=args.episodes,
        seed=0,
        verbose=True,
        log_every=1,
        agent=agent.config,
    )
    history = DelphosSearch(env, cfg, agent=agent).run()
    best_state, best_eval = env.best()
    print("\nbest spec:")
    print(best_state.pretty() if best_state else "(none)")
    print(f"best BIC: {best_eval.bic:.3f}" if best_eval else "no successful fit")

    print("\n" + "=" * 74)
    print("6. Reproduce the cold-start vs pretraining comparison")
    print("=" * 74)
    print("  python -m metacountregressor.copilot.delphos.experiment --task count --episodes 60 --fits 60 "
          "--R 10 --max-latent-classes 1 --max-steps 10")
    print("  python examples/showcase_pretraining.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

