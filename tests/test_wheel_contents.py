"""Wheel and sdist content contract for the packaged runtime.

The wheel is the artifact users install, so this builds one from the working
tree and asserts that generated GUI output, package-local tests, legacy code
and the research scripts stay out of it, while the nested compatibility shims
and the runtime CSV/template resources remain.  The sdist is the artifact
downstream builders unpack, so it must not carry the same generated trees,
the top-level test suite or the research archive either.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN_PREFIXES = (
    "metacountregressor/application_gui/",
    "metacountregressor/tests/",
    "metacountregressor/legacy_old_do_not_use/",
    "metacountregressor/Re_ CMF/",
    "metacountregressor/build/",
)
ROOT_TEST_MODULE = re.compile(r"^metacountregressor/test_[^/]+\.py$")
REQUIRED_MEMBERS = (
    "metacountregressor/__init__.py",
    "metacountregressor/metacountregressor/__init__.py",
    "metacountregressor/metacountregressor/cmf_package.py",
    "metacountregressor/metacountregressor/main_hpc.py",
    "metacountregressor/metacountregressor/experiment_package.py",
    "metacountregressor/metacountregressor/_version.py",
    "metacountregressor/metacountregressor/data/Ex-16-3.csv",
    "metacountregressor/data/rural_int.csv",
)
REQUIRED_TEMPLATES = (
    "metacountregressor/metacountregressor/templates/00_quickstart.ipynb",
    "metacountregressor/metacountregressor/templates/01_crash_frequency_search.ipynb",
    "metacountregressor/metacountregressor/templates/02_latent_class_fc_validation.ipynb",
    "metacountregressor/metacountregressor/templates/03_cmf_aadt_search.ipynb",
    "metacountregressor/metacountregressor/templates/04_linear_speed_prediction.ipynb",
    "metacountregressor/metacountregressor/templates/05_batch_script_tutorial.ipynb",
)
MIN_NESTED_MODULES = 19
SDIST_FORBIDDEN_PREFIXES = FORBIDDEN_PREFIXES + ("tests/", "research/")
SDIST_REQUIRED_MEMBERS = (
    "pyproject.toml",
    "version.txt",
    "MANIFEST.in",
    "README.md",
    "LICENSE.txt",
    "metacountregressor/__init__.py",
    "metacountregressor/metacountregressor/_version.py",
    "metacountregressor/metacountregressor/main_hpc.py",
    "metacountregressor/data/rural_int.csv",
    "metacountregressor/metacountregressor/templates/00_quickstart.ipynb",
)
SDIST_MAX_MEMBERS = 300
# The trimmed wheel has ~160 members; the generated GUI tree alone adds ~1,800.
MAX_MEMBERS = 500


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory):
    """Build the wheel once, from the working tree, without dependencies."""
    out = tmp_path_factory.mktemp("wheel-out")
    cwd = tmp_path_factory.mktemp("wheel-cwd")
    build_dir = REPO / "build"
    egg_info = REPO / "metacountregressor.egg-info"
    had_egg = egg_info.exists()
    # A stale build/lib can leak removed modules into the wheel.
    shutil.rmtree(build_dir, ignore_errors=True)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "wheel", str(REPO), "--no-deps", "-w", str(out)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
        )
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
        if not had_egg:
            shutil.rmtree(egg_info, ignore_errors=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        pytest.fail(f"`pip wheel` failed (exit {proc.returncode}):\n{tail}")
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1, f"expected one wheel, built {wheels}"
    return wheels[0]


def _members(wheel_path: Path) -> list[str]:
    with zipfile.ZipFile(wheel_path) as archive:
        return archive.namelist()


def test_wheel_excludes_generated_and_test_trees(wheel_path: Path) -> None:
    members = _members(wheel_path)
    violations = [
        name
        for name in members
        if name.startswith(FORBIDDEN_PREFIXES) or ROOT_TEST_MODULE.match(name)
    ]
    assert not violations, (
        "the wheel still ships generated, test or legacy content:\n"
        + "\n".join(violations[:20])
    )
    assert len(members) < MAX_MEMBERS, (
        f"the wheel has {len(members)} members (cap {MAX_MEMBERS}); "
        "an excluded tree is being packaged again"
    )


def test_wheel_keeps_runtime_and_compatibility_resources(wheel_path: Path) -> None:
    members = _members(wheel_path)
    missing = [name for name in REQUIRED_MEMBERS if name not in members]
    assert not missing, f"the wheel is missing runtime modules: {missing}"
    missing_templates = [name for name in REQUIRED_TEMPLATES if name not in members]
    assert not missing_templates, f"the wheel lost nested templates: {missing_templates}"
    assert sum(
        name.startswith("metacountregressor/data/") and name.endswith(".csv")
        for name in members
    ) >= 1, "the wheel lost its packaged CSV data"
    nested_modules = [
        name
        for name in members
        if name.startswith("metacountregressor/metacountregressor/")
        and name.count("/") == 2
        and name.endswith(".py")
    ]
    assert len(nested_modules) >= MIN_NESTED_MODULES, (
        f"only {len(nested_modules)} nested compatibility modules remain "
        f"(expected at least {MIN_NESTED_MODULES})"
    )


@pytest.fixture(scope="module")
def installed_wheel(wheel_path, tmp_path_factory):
    """Install the trimmed wheel without dependencies into a temp target."""
    target = tmp_path_factory.mktemp("wheel-install")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--quiet",
            "--target",
            str(target),
            str(wheel_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-20:])
        pytest.fail(f"wheel install failed:\n{tail}")
    return target


def test_trimmed_wheel_imports_outside_the_repo(installed_wheel, tmp_path):
    # Host installs can add meta path finders that redirect package imports to
    # another source tree.  Keep only Python's own finders so the wheel is the
    # package under test.
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(installed_wheel)!r})\n"
        "standard = {'BuiltinImporter', 'FrozenImporter', 'PathFinder'}\n"
        "sys.meta_path[:] = [\n"
        "    finder for finder in sys.meta_path\n"
        "    if getattr(finder, '__name__', type(finder).__name__) in standard\n"
        "]\n"
        "import metacountregressor\n"
        "import metacountregressor.cmf_package\n"
        "import metacountregressor.cmf_hierarchy\n"
        "import metacountregressor.copilot\n"
        "import metacountregressor.main_hpc\n"
        "import metacountregressor.experiment_package\n"
        "import metacountregressor.metacountregressor.cmf_package\n"
        "print(metacountregressor.__file__)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(installed_wheel)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert str(installed_wheel) in proc.stdout

@pytest.fixture(scope="module")
def sdist_path(tmp_path_factory):
    """Build the sdist once, from a tree with no stale metadata."""
    out = tmp_path_factory.mktemp("sdist-out")
    build_dir = REPO / "build"
    egg_info = REPO / "metacountregressor.egg-info"
    # A stale egg-info/SOURCES.txt leaks removed trees into the sdist.
    shutil.rmtree(build_dir, ignore_errors=True)
    shutil.rmtree(egg_info, ignore_errors=True)
    cmd = [
        sys.executable,
        "-m",
        "build",
        "--sdist",
        "--outdir",
        str(out),
    ]
    isolated_proc = None
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=600,
        )
        output = proc.stdout + proc.stderr
        if proc.returncode != 0 and "Failed to create venv" in output:
            # `build` makes an isolated venv with ensurepip.  Some hosts have
            # a broken ensurepip; build from this environment instead when
            # the backend is already installed.
            isolated_proc = proc
            cmd.insert(3, "--no-isolation")
            proc = subprocess.run(
                cmd,
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0 and "Missing dependencies" in (
                proc.stdout + proc.stderr
            ):
                pytest.skip(
                    "cannot build sdist: isolated venv creation failed and "
                    "no local build backend is available"
                )
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
        shutil.rmtree(egg_info, ignore_errors=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        if isolated_proc is not None:
            isolated_tail = "\n".join(
                (isolated_proc.stdout + isolated_proc.stderr).splitlines()[-10:]
            )
            tail = f"{tail}\n\nisolated build output:\n{isolated_tail}"
        pytest.fail(f"`python -m build --sdist` failed (exit {proc.returncode}):\n{tail}")
    sdists = sorted(out.glob("*.tar.gz"))
    assert len(sdists) == 1, f"expected one sdist, built {sdists}"
    return sdists[0]


def _sdist_members(sdist_path: Path) -> list[str]:
    with tarfile.open(sdist_path) as archive:
        names = [member.name for member in archive.getmembers() if member.isfile()]
    root = names[0].split("/")[0]
    return [name[len(root) + 1:] for name in names if name.startswith(root + "/")]


def test_sdist_excludes_generated_and_test_trees(sdist_path: Path) -> None:
    members = _sdist_members(sdist_path)
    violations = [
        name
        for name in members
        if name.startswith(SDIST_FORBIDDEN_PREFIXES) or ROOT_TEST_MODULE.match(name)
    ]
    assert not violations, (
        "the sdist still ships generated, test or legacy content:\n"
        + "\n".join(violations[:20])
    )
    missing = [name for name in SDIST_REQUIRED_MEMBERS if name not in members]
    assert not missing, "the sdist is missing build sources or resources:\n" + "\n".join(missing)
    assert len(members) < SDIST_MAX_MEMBERS, (
        f"the sdist has {len(members)} members (cap {SDIST_MAX_MEMBERS}); "
        "an excluded tree is being packaged again"
    )
