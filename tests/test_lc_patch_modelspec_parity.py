"""Regression guard for the latent-class ``ModelSpec`` monkey-patch.

``main_hpc_lc_patch`` replaces ``main_hpc.ModelSpec`` with an extended
dataclass.  The base class is read in a fresh interpreter because, once the
patch module is imported, ``main_hpc.ModelSpec`` is the extended class and
the original definition is no longer reachable from the test process.

The extended class must keep every base field, in the same order, with the
same default.  If it does not, base-only calls such as
``ModelSpec(Kf=1, Kr_ind=0, Kr_cor=0, Kg=0, Kh=0, model="nb")`` raise
``TypeError`` -- but only when the patch happens to be imported first, which
makes the failure look random.
"""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_MARKER = "@@modelspec_fields@@"
_REQUIRED = "<required>"

_BASE_PROBE = (
    "import dataclasses, json\n"
    "import metacountregressor.main_hpc as hpc\n"
    "fields = [\n"
    f"    (f.name, {_REQUIRED!r} if f.default is dataclasses.MISSING "
    "else repr(f.default))\n"
    "    for f in dataclasses.fields(hpc.ModelSpec)\n"
    "]\n"
    f"print({_MARKER!r} + json.dumps("
    "{'module': hpc.ModelSpec.__module__, 'fields': fields}))\n"
)


def _signature(cls):
    """Return ``(name, repr(default))`` for each field."""
    return [
        [
            field.name,
            _REQUIRED if field.default is dataclasses.MISSING else repr(field.default),
        ]
        for field in dataclasses.fields(cls)
    ]


def _fresh_base_spec():
    result = subprocess.run(
        [sys.executable, "-c", _BASE_PROBE],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    for line in result.stdout.splitlines():
        if line.startswith(_MARKER):
            return json.loads(line[len(_MARKER):])
    raise AssertionError(
        "the fresh interpreter did not report the base ModelSpec fields; "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


def test_patched_modelspec_mirrors_base_fields_and_defaults():
    from metacountregressor.main_hpc_lc_patch import (  # noqa: PLC0415
        ModelSpec as PatchedModelSpec,
    )

    base = _fresh_base_spec()
    assert base["module"] == "metacountregressor.main_hpc", (
        "the fresh interpreter must see the unpatched base ModelSpec, got "
        f"{base['module']!r}"
    )
    base_fields = base["fields"]
    patched_fields = _signature(PatchedModelSpec)

    assert patched_fields[: len(base_fields)] == base_fields, (
        "main_hpc_lc_patch.ModelSpec must keep every base field in the same "
        "order with the same default.  Otherwise base-only calls such as "
        "ModelSpec(Kf=1, Kr_ind=0, Kr_cor=0, Kg=0, Kh=0) fail when the patch "
        "is imported first.\n"
        f"base:    {base_fields}\n"
        f"patched: {patched_fields[: len(base_fields)]}"
    )


def test_patch_replaces_the_base_modelspec():
    import metacountregressor.main_hpc as hpc  # noqa: PLC0415
    import metacountregressor.main_hpc_lc_patch as lc_patch  # noqa: PLC0415

    assert hpc.ModelSpec is lc_patch.ModelSpec
