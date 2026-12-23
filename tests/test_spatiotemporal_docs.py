"""Every Python example in docs/spatial_temporal.md must run (issue #65)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1] / "docs" / "spatial_temporal.md"
BLOCKS = re.findall(r"```python\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S) \
    if DOC.exists() else []


@pytest.mark.skipif(not DOC.exists(), reason="docs are not shipped with the wheel")
@pytest.mark.parametrize("index", range(len(BLOCKS)) if BLOCKS else [0])
def test_documented_example_runs(index):
    assert BLOCKS, "no python examples found in docs/spatial_temporal.md"
    exec(compile(BLOCKS[index], f"{DOC.name}[example {index + 1}]", "exec"), {})
