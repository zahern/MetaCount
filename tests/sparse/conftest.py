"""Run the sparse tests against this checkout, not some other source tree.

Normally ``import metacountregressor`` already resolves to this repository
(when the package is installed editable from here, or when pytest runs from the
repository root). If an import hook or an editable install points the name at a
different tree, the checkout is loaded explicitly so the tests still exercise
the code in this repository.
"""

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "metacountregressor"


def _comes_from_this_checkout(module) -> bool:
    origin = getattr(module, "__file__", None)
    if not origin:
        return False
    return PACKAGE_ROOT.resolve() in Path(origin).resolve().parents


def _load_checkout_package() -> None:
    existing = sys.modules.get("metacountregressor")
    if existing is None:
        try:
            existing = importlib.import_module("metacountregressor")
        except ImportError:
            existing = None
    if existing is not None and _comes_from_this_checkout(existing):
        return

    # Drop the foreign package and anything it already registered.
    for name in [
        name
        for name in sys.modules
        if name == "metacountregressor" or name.startswith("metacountregressor.")
    ]:
        del sys.modules[name]

    spec = importlib.util.spec_from_file_location(
        "metacountregressor",
        PACKAGE_ROOT / "__init__.py",
        submodule_search_locations=[str(PACKAGE_ROOT)],
    )
    if spec is None or spec.loader is None:  # pragma: no cover - broken checkout
        raise ImportError(f"cannot load metacountregressor from {PACKAGE_ROOT}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["metacountregressor"] = module
    spec.loader.exec_module(module)


_load_checkout_package()


def _subprocess_can_import_the_package() -> bool:
    """Whether a fresh interpreter can import this checkout's package.

    Joblib's process backend imports the functions it runs inside worker
    processes. A machine-level import hook that pins ``metacountregressor`` to
    another source tree makes that impossible, so the process-parallel tests
    cannot run in that environment.
    """
    try:
        completed = subprocess.run(
            [sys.executable, "-c", "import metacountregressor.sparse"],
            capture_output=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return False
    return completed.returncode == 0


_PROCESS_PARALLEL_TESTS = {
    "test_bootstrap_full_feature_and_parallel_map",
    "test_variant_runner_parallel_matches_sequential",
}


def pytest_collection_modifyitems(config, items):
    if _subprocess_can_import_the_package():
        return
    reason = (
        "joblib worker processes cannot import metacountregressor.sparse: "
        "an import hook in this interpreter pins metacountregressor to a "
        "different source tree"
    )
    for item in items:
        if item.name in _PROCESS_PARALLEL_TESTS:
            item.add_marker(pytest.mark.skip(reason=reason))
