"""Showcase: conversational experiment setup with the rule-based advisor.

Run from the repository root:

    python examples/showcase_copilot.py
    python examples/showcase_copilot.py --run --episodes 3

The script uses the real Example 16-3 crash data, shows the variable screen,
adds two variables back, builds the tiered constraint hierarchy, and (with
--run) runs a tiny Delphos RL search through the copilot.

No API key is required.  To use an LLM instead, start the CLI with --llm or
set METACOUNT_LLM_BASE_URL / METACOUNT_LLM_MODEL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metacountregressor import load_example16_3_model_data

from metacountregressor.copilot import ExperimentCopilot


def _answers() -> list[str]:
    return [
        "FREQ",          # response
        "count",         # family
        "ID",            # panel / site ID
        "OFFSET",        # exposure offset
        "none",          # grouping column
        "include WIDTH, SLOPE",  # variable screen: add two back
        "accept",        # random-parameter scope
        "accept",        # constraint hierarchy
        "bic",           # objective
        "delphos_rl",    # search driver
        "1",             # max latent classes
        "3",             # max_iter = number of RL episodes
        "5",             # simulation draws
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run a tiny search")
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    data_path = Path(__file__).resolve().parent / "_demo_data.csv"
    load_example16_3_model_data().to_csv(data_path, index=False)

    print("=" * 74)
    print("1. Profile the data source")
    print("=" * 74)
    cp = ExperimentCopilot(max_iter=args.episodes, R=5, max_latent_classes=1)
    turn = cp.start(str(data_path))
    print(f"rows={cp.profile.n_rows} cols={cp.profile.n_cols}")
    print(f"response candidates : {cp.profile.response_candidates[:6]}")
    print(f"ID candidates       : {cp.profile.id_candidates}")
    print(f"offset candidates   : {cp.profile.offset_candidates}")

    print("\n" + "=" * 74)
    print("2. Answer the setup turns")
    print("=" * 74)
    for answer in _answers():
        print(f"\n? {turn.question}")
        if turn.options:
            print(f"  options  : {', '.join(map(str, turn.options[:8]))}")
        if turn.examples:
            print(f"  examples : {' | '.join(map(str, turn.examples[:3]))}")
        print(f"> {answer}")
        turn = cp.answer(answer)
        if turn.done:
            break

    spec = cp.build_spec()
    print("\n" + "=" * 74)
    print("3. Validated specification")
    print("=" * 74)
    print(f"family      : {spec.family}")
    print(f"response    : {spec.response}")
    print(f"id / offset : {spec.id_col} / {spec.offset_col}")
    print(f"variables   : {spec.included_variables}")
    print(f"constraints : {[(t.tier, len(t.rules)) for t in spec.constraints]}")
    print(f"search      : {spec.algo}, max_iter={spec.max_iter}, R={spec.R}")

    print("\nConstraint hierarchy")
    for tier in spec.constraints:
        print(f"  [{tier.tier}] {tier.rationale}")
        for rule in tier.rules:
            print(f"    - {rule}")

    if args.run:
        print("\n" + "=" * 74)
        print("4. Run the Delphos RL driver through the copilot")
        print("=" * 74)
        result = cp.run(verbose=True)
        print(f"best BIC : {result['best_score']:.3f}")
        print(f"family   : {result['family']}")
        print(f"terms    : {result['n_active']}")
        print(f"fits     : {result['evaluations']}")

        print("\n" + "=" * 74)
        print("5. Diagnose and propose a constraint patch")
        print("=" * 74)
        diagnosis = cp.diagnose()
        print(diagnosis["summary"])
        for issue in diagnosis["issues"]:
            print(f"  [{issue['severity']}] {issue['code']}: {issue['message']}")
        if diagnosis.get("next_spec") is not None:
            print("  patched spec available: call cp.apply_diagnosis()")
            cp.apply_diagnosis()
            print(
                "  new constraint tiers: "
                f"{[(t.tier, len(t.rules)) for t in cp.spec.constraints]}"
            )
    else:
        print("\n(no search run; pass --run to execute 3 RL episodes)")

    print("\n" + "=" * 74)
    print("6. Drive the same setup from the command line")
    print("=" * 74)
    print("  python -m metacountregressor.copilot")
    print(
        "  python -m metacountregressor.copilot --auto --data examples/_demo_data.csv "
        "--response FREQ --family count --id-col ID --offset-col OFFSET "
        "--algo delphos_rl --max-iter 3 --R 5 --run --diagnose"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

