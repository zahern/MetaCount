"""Run the controlled synthetic LC3 NB2 recovery campaign.

Examples
--------
Full proposed campaign (all four scenarios, five datasets each):
    python scripts/run_lc3_recovery.py --output-dir results/lc3_recovery

Focused membership-covariate fixture first (priority recommendation):
    python scripts/run_lc3_recovery.py --scenarios membership membership_strong \
        --output-dir results/lc3_recovery_e04
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metacountregressor.lc3_recovery import run_lc3_campaign  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["membership", "membership_strong", "well_separated",
                 "well_separated_strong", "overlapping", "two_class_fit_three"],
        help="scenario names or aliases (LC3-E01..LC3-E04)",
    )
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--datasets", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--n-starts", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--start-scale", type=float, default=0.35)
    parser.add_argument("--output-dir", default="results/lc3_recovery")
    parser.add_argument(
        "--parte-shrinkage-in-loop",
        action="store_true",
        help="use production PARTE default (off by default to isolate EM)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smaller deterministic smoke configuration",
    )
    args = parser.parse_args(argv)

    if args.quick:
        n = min(int(args.n), 300)
        datasets = min(int(args.datasets), 1)
        n_starts = min(int(args.n_starts), 2)
        max_iter = min(int(args.max_iter), 20)
    else:
        n = int(args.n)
        datasets = int(args.datasets)
        n_starts = int(args.n_starts)
        max_iter = int(args.max_iter)

    seeds = [int(args.seed_start) + i for i in range(datasets)]
    out = Path(args.output_dir)
    result = run_lc3_campaign(
        scenarios=args.scenarios,
        dataset_seeds=seeds,
        n=n,
        n_starts=n_starts,
        max_iter=max_iter,
        tol=float(args.tol),
        output_dir=str(out),
        parte_shrinkage_in_loop=bool(args.parte_shrinkage_in_loop),
        start_scale=float(args.start_scale),
    )
    manifest = {
        "schema": "lc3_recovery_manifest_v1",
        "output_dir": str(out),
        "python": sys.version,
        "platform": platform.platform(),
        "settings": result["settings"],
        "row_counts": {
            "attempts": len(result["attempts"]),
            "comparison": len(result["comparison"]),
        },
    }
    (out / "lc3_recovery_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
