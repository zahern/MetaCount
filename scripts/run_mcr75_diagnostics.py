"""Run MetaCount issue #75 local diagnostic phases 1-3.

Examples
--------
Compact local smoke (default):
    python scripts/run_mcr75_diagnostics.py --output-dir .

Full synthetic settings for a clean/HPC receipt:
    python scripts/run_mcr75_diagnostics.py --output-dir results/mcr75 \
        --full --seeds 0 1 2 3 4 --R-values 200 500 1000
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

# Keep the repository root importable when this script is run directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metacountregressor.mcr75_diagnostics import (  # noqa: E402
    NO_ZERO_INFLATION_POLICY,
    run_hb_proxy_integration,
    run_rp_recovery,
    write_capability_report,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=".", help="directory for deliverables")
    parser.add_argument("--full", action="store_true", help="use full issue #75 simulation settings")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--R-values", nargs="+", type=int, default=None)
    parser.add_argument("--rp-n", type=int, default=None)
    parser.add_argument("--hb-n", type=int, default=None)
    parser.add_argument("--hb-gamma", type=float, default=None)
    parser.add_argument("--skip-pypi-check", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.full:
        seeds = tuple(args.seeds or (0, 1, 2, 3, 4))
        R_values = tuple(args.R_values or (200, 500, 1000))
        rp_n = int(args.rp_n or 180)
        hb_n = int(args.hb_n or 400)
        hb_gamma = float(args.hb_gamma if args.hb_gamma is not None else 0.9)
        quick = False
    else:
        seeds = tuple(args.seeds or (75,))
        R_values = tuple(args.R_values or (10,))
        rp_n = int(args.rp_n or 60)
        hb_n = int(args.hb_n or 150)
        hb_gamma = float(args.hb_gamma if args.hb_gamma is not None else 0.9)
        quick = True

    cap = write_capability_report(
        out / "mcr75_capability_report.json",
        run_prediction_probe=True,
        query_pypi=not args.skip_pypi_check,
    )
    rp = run_rp_recovery(
        seeds=seeds,
        R_values=R_values,
        n=rp_n,
        output_path=out / "mcr75_rp_recovery.csv",
        quick=quick,
    )
    hb = run_hb_proxy_integration(
        seed=75,
        n=hb_n,
        gamma=hb_gamma,
        R=int(R_values[0]),
        output_path=out / "mcr75_proxy_integration.csv",
        quick=quick,
    )
    receipt = {
        "schema": "mcr75_hpc_receipt_v1",
        "status": "pending_hpc_execution" if not args.full else "local_full_run_completed_hpc_pending",
        "local_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "source_tree": True,
            "package_version": cap.get("package_version"),
            "module_file": cap.get("module_file"),
            "capability_status": cap.get("capability_status"),
        },
        "zero_inflation_policy": NO_ZERO_INFLATION_POLICY,
        "settings": {
            "seeds": list(seeds),
            "R_values": list(R_values),
            "rp_n": rp_n,
            "hb_n": hb_n,
            "hb_gamma": hb_gamma,
            "quick": quick,
        },
        "outputs": {
            "mcr75_capability_report.json": cap.get("capability_status"),
            "mcr75_rp_recovery.csv": {
                "rows": int(len(rp)),
                "ok": int((rp["status"] == "ok").sum()),
            },
            "mcr75_proxy_integration.csv": {
                "rows": int(len(hb)),
                "ok": int((hb["status"] == "ok").sum()),
            },
        },
        "note": (
            "QUT Aqua PBS execution is still pending; this receipt records the "
            "local provenance and diagnostic artifacts only. It is not a claim "
            "of completed HPC verification."
        ),
    }
    (out / "mcr75_hpc_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
