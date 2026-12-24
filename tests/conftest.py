"""Make the test suite import this checkout's metacountregressor package first."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])

# A machine-wide .pth hook can force imports to another checkout's pkg_src.
# Remove that finder for this test process so tests exercise this checkout.
for _finder in list(sys.meta_path):
    if (type(_finder).__name__ == "_TreeFirst"
            and type(_finder).__module__ == "cmf_pkg_src_guard"):
        sys.meta_path.remove(_finder)

if not sys.path or sys.path[0] != _ROOT:
    sys.path.insert(0, _ROOT)
