"""ST-A07: the spatial-temporal layer runs with CMF modules blocked (issue #65).

A fresh interpreter installs an import hook that refuses every CMF module
(any module whose name contains ``cmf``, case-insensitive), then runs the
production path: import, compile, issue-time transform, serialise and
reload. Any transitive CMF import fails the run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(r"""
    import importlib.abc, json, re, sys

    BLOCK = re.compile(r"cmf", re.IGNORECASE)
    attempted = []

    class BlockCMF(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if BLOCK.search(name):
                attempted.append(name)
                raise ImportError(f"CMF module blocked in this test: {name}")
            return None

    sys.meta_path.insert(0, BlockCMF())

    import numpy as np
    import pandas as pd
    from metacountregressor.spatial_temporal import (
        EventSpec, EventWindow, InteractionTerm, SpatialSpec, SpatialTemporalCompiler,
        SpatialTemporalSpec, TemporalSpec, HarmonicTerm)

    kick = pd.Timestamp("2024-01-06 19:00")
    rows = []
    for day in range(2):
        for seg in ("a", "b", "c"):
            for h in range(12, 24):
                ts = pd.Timestamp("2024-01-05") + pd.Timedelta(days=day, hours=h)
                k = kick - pd.Timedelta(days=1 - day)
                rows.append({"unit_id": seg, "timestamp": ts,
                             "lanes": 2.0 + (seg == "b") + (h % 2),
                             "road": {"a": "art", "b": "loc", "c": "art"}[seg],
                             "event_id": f"E{day}", "event_start": k,
                             "event_end": k + pd.Timedelta(hours=2),
                             "scheduled_at": pd.Timestamp("2024-01-01"),
                             "exposure": 1.0 + h / 10})
    df = pd.DataFrame(rows)
    spec = SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes", "road"), categorical_terms=("road",),
                            reference_levels={"road": "art"}),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-01-01", trend="linear",
                              harmonics=(HarmonicTerm(24.0, 1),)),
        event=EventSpec(windows=(EventWindow("pre", -2.0, 0.0), EventWindow("during", 0.0, 2.0))),
        interactions=(InteractionTerm("road", "during"),),
        exposure_col="exposure")
    issue = pd.Timestamp("2024-01-05 23:00")
    hist, fut = df[df.timestamp <= issue], df[df.timestamp > issue]
    comp = SpatialTemporalCompiler(spec, rank_policy="drop").fit(hist)
    prov = {"lanes": {"source_type": "observed", "available_at": "2024-01-01"},
            "road": {"source_type": "static"},
            "event_start": {"source_type": "scheduled", "available_at": "scheduled_at"},
            "exposure": {"source_type": "forecast", "available_at": "2024-01-02"}}
    d = comp.transform(fut, forecast_issue_time=issue, provenance=prov)
    reloaded = SpatialTemporalCompiler.from_json(comp.to_json())
    d2 = reloaded.transform(fut, forecast_issue_time=issue, provenance=prov)
    assert np.array_equal(d.X, d2.X)
    loaded_cmf = sorted(m for m in sys.modules if BLOCK.search(m))
    print(json.dumps({"columns": len(d.columns), "rows": d.n_rows,
                      "attempted": attempted, "loaded_cmf": loaded_cmf}))
""")


def test_st_a07_compile_and_transform_with_cmf_modules_blocked():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True,
                         cwd=str(ROOT), env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["attempted"] == []            # nothing even tried to import CMF
    assert result["loaded_cmf"] == []
    assert result["columns"] > 5 and result["rows"] > 0


def test_spatial_temporal_modules_do_not_reference_cmf():
    import metacountregressor.spatial_temporal as st
    pkg = Path(st.__file__).resolve().parent      # installed or source tree
    files = sorted(pkg.glob("*.py"))
    assert files, pkg
    for path in files:
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert "cmf" not in stripped.lower(), (path.name, stripped)
