"""Checks behind ``python -m metacountregressor.doctor``.

Only the standard library is imported at module level, so the checks still run
when a dependency is missing or broken. Anything that imports a third-party
package runs in a child process: a binary wheel built for a newer CPU can kill
the interpreter outright, and that has to be reported rather than suffered.
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

PACKAGE = "metacountregressor"
OK, WARN, FAIL = "ok", "warn", "fail"

_RESULT_PREFIX = "@@metacount-probe "
_PROBE_TIMEOUT = 600  # seconds; a cold import on a network filesystem is slow


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check."""

    name: str
    status: str
    detail: str


class ProbeError(RuntimeError):
    """A child-process probe failed or crashed."""


# ---------------------------------------------------------------- metadata


def _packaging():
    """Return ``packaging``'s requirements and specifiers modules.

    ``packaging`` is not a declared dependency, so fall back to pip's copy.
    """
    for root in ("packaging", "pip._vendor.packaging"):
        try:
            return (
                importlib.import_module(f"{root}.requirements"),
                importlib.import_module(f"{root}.specifiers"),
            )
        except ImportError:
            continue
    raise RuntimeError(
        "cannot read requirement metadata: neither 'packaging' nor 'pip' is "
        "importable; run: python -m ensurepip"
    )


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def required_distributions(extras: Iterable[str] = ()) -> list[Any]:
    """Return the requirements that apply here, from the installed metadata.

    Extras are followed through other packages (``jax[cuda12]``) and through
    self references (``metacountregressor[gis]``).
    """
    requirement_type = _packaging()[0].Requirement
    found: list[Any] = []
    visited: set[tuple[str, str]] = set()

    def visit(dist_name: str, extra: str) -> None:
        key = (_normalize(dist_name), _normalize(extra))
        if key in visited:
            return
        visited.add(key)
        for text in metadata.requires(dist_name) or ():
            requirement = requirement_type(text)
            marker = requirement.marker
            applies_always = marker is None or marker.evaluate({"extra": ""})
            if extra:
                if applies_always or not marker.evaluate({"extra": extra}):
                    continue
            elif not applies_always:
                continue
            if _normalize(requirement.name) != PACKAGE:
                found.append(requirement)
            for nested in sorted(requirement.extras):
                try:
                    visit(requirement.name, nested)
                except metadata.PackageNotFoundError:
                    pass  # already in ``found``; reported as not installed

    visit(PACKAGE, "")
    declared = {
        _normalize(name)
        for name in metadata.metadata(PACKAGE).get_all("Provides-Extra") or ()
    }
    for extra in extras:
        if _normalize(extra) not in declared:
            raise ValueError(
                f"unknown extra {extra!r}; declared extras: "
                + ", ".join(sorted(declared))
            )
        visit(PACKAGE, extra)
    return found


def import_names(dist: metadata.Distribution) -> list[str]:
    """Return the public modules that ``dist`` installs at the top level."""
    declared = (dist.read_text("top_level.txt") or "").split()
    names = set(declared)
    if not names:
        for path in dist.files or ():
            parts = path.parts
            if len(parts) == 2 and parts[1] == "__init__.py":
                names.add(parts[0])
            elif len(parts) == 1 and path.suffix in {".py", ".pyd", ".so"}:
                names.add(parts[0].split(".")[0])
    public = sorted(n for n in names if n.isidentifier() and not n.startswith("_"))
    own_name = _normalize(dist.metadata["Name"] or "").replace("-", "_")
    # Prefer the namesake: matplotlib, for example, also ships ``pylab``.
    return [own_name] if own_name in public else public


# ----------------------------------------------------------- child process


def _describe_exit(code: int) -> str:
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    if code > 0xFFFF:  # Windows NTSTATUS, e.g. 0xC000001D illegal instruction
        return f"crashed with code 0x{code:08X}"
    return f"exited with code {code}"


def run_probe(name: str, *args: str) -> dict[str, Any]:
    """Run a probe in a child interpreter and return its result."""
    with tempfile.TemporaryDirectory() as scratch:
        # Leave nothing behind: no bytecode, no Matplotlib font cache.
        env = {**os.environ, "MPLCONFIGDIR": scratch, "MPLBACKEND": "Agg"}
        try:
            done = subprocess.run(
                [sys.executable, "-B", "-m", f"{PACKAGE}.installation_checks",
                 name, *args],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                stdin=subprocess.DEVNULL,
                timeout=_PROBE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise ProbeError(f"no answer after {_PROBE_TIMEOUT} s") from None
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(_RESULT_PREFIX):
            payload = json.loads(line[len(_RESULT_PREFIX):])
            if "error" in payload:
                raise ProbeError(payload["error"])
            return payload["result"]
    last = (done.stderr.strip().splitlines() or [""])[-1]
    raise ProbeError(f"{_describe_exit(done.returncode)} {last}".strip())


def _probe_import(*modules: str) -> dict[str, Any]:
    for module in modules:
        importlib.import_module(module)
    return {}


def _probe_jax() -> dict[str, Any]:
    from ._jax_config import configure_jax

    # Configure JAX the way every estimator does, then measure the outcome:
    # the dtype says whether x64 is on, the setting only says it was asked for.
    configure_jax()
    import jax
    import jax.numpy as jnp

    values = jnp.arange(4.0)
    total = float(jax.jit(lambda v: (v * v).sum())(values))
    if total != 14.0:
        raise RuntimeError(f"JAX computed {total} instead of 14.0")
    return {
        "version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "x64": str(values.dtype) == "float64",
    }


def _probe_nb2() -> dict[str, Any]:
    """Fit a small synthetic panel with the production NB2 estimator."""
    import numpy as np

    from . import ExperimentBuilder, make_synthetic_count_data

    n_obs, n_periods = 100, 2
    frame = make_synthetic_count_data(n_obs=n_obs, n_periods=n_periods, seed=7)
    fit = ExperimentBuilder(frame, id_col="id", y_col="y").fit_manual_model(
        {"fixed_terms": ["x1", "x2"], "dispersion": 1},
        model="nb",
        R=2,
        continuous_de_warm_start=False,
    )
    loglik = float(fit["summary"]["loglik"])
    params = {name: float(value) for name, value in fit["params"].items()}
    predictions = np.asarray(fit["predictions"], dtype=float)
    problems = []
    if not np.isfinite(loglik):
        problems.append(f"log-likelihood is {loglik}")
    if len(params) != 4 or not np.isfinite(list(params.values())).all():
        problems.append(f"expected 4 finite coefficients, got {params}")
    if predictions.shape != (n_obs, n_periods):
        problems.append(f"predictions have shape {predictions.shape}")
    elif not (np.isfinite(predictions).all() and (predictions >= 0).all()):
        problems.append("predictions are not finite and non-negative")
    if problems:
        raise RuntimeError("; ".join(problems))
    return {"loglik": loglik, "params": params, "n_predictions": predictions.size}


_PROBES = {"import": _probe_import, "jax": _probe_jax, "nb2": _probe_nb2}


def _probe_main(argv: Sequence[str]) -> int:
    try:
        payload = {"result": _PROBES[argv[0]](*argv[1:])}
    except Exception as error:
        message = " ".join(str(error).split())
        payload = {"error": f"{type(error).__name__}: {message}"[:500]}
    print(f"\n{_RESULT_PREFIX}{json.dumps(payload)}", flush=True)
    return 1 if "error" in payload else 0


# ------------------------------------------------------------------ checks


def check_python() -> CheckResult:
    """Check the interpreter against the installed ``Requires-Python``."""
    version = platform.python_version()
    required = metadata.metadata(PACKAGE).get("Requires-Python")
    if required:
        allowed = _packaging()[1].SpecifierSet(required)
        if not allowed.contains(version, prereleases=True):
            return CheckResult("Python", FAIL, f"{version}; needs {required}")
    return CheckResult("Python", OK, f"{version} ({sys.executable})")


def check_package() -> CheckResult:
    """Report the installed version and where it is imported from."""
    try:
        dist = metadata.distribution(PACKAGE)
    except metadata.PackageNotFoundError:
        return CheckResult(
            PACKAGE, FAIL, "NOT INSTALLED in this environment; run: pip install ."
        )
    location = Path(importlib.import_module(PACKAGE).__file__).resolve().parent
    detail = f"{dist.version} ({location})"
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct_url.get("dir_info", {}).get("editable"):
        return CheckResult(PACKAGE, OK, f"{detail}, editable")
    if not {"site-packages", "dist-packages"} & set(location.parts):
        return CheckResult(
            PACKAGE,
            WARN,
            f"{detail}: this is a source folder, not the installed copy; "
            "run the doctor from another directory to check the installation",
        )
    return CheckResult(PACKAGE, OK, detail)


def check_requirement(requirement: Any) -> CheckResult:
    """Tell a missing, outdated, broken and working dependency apart."""
    name = requirement.name
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return CheckResult(name, FAIL, f"NOT INSTALLED (needs {requirement})")
    version = dist.version
    if not requirement.specifier.contains(version, prereleases=True):
        return CheckResult(
            name, FAIL, f"WRONG VERSION {version} (needs {requirement.specifier})"
        )
    try:
        run_probe("import", *import_names(dist))
    except ProbeError as error:
        return CheckResult(name, FAIL, f"INSTALLED BUT BROKEN {version}: {error}")
    return CheckResult(name, OK, version)


def check_requirements(extras: Iterable[str] = ()) -> list[CheckResult]:
    """Check every dependency declared by the installed distribution."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check_requirement, required_distributions(extras)))


def check_jax(*, strict: bool = False) -> list[CheckResult]:
    """Run a small JAX computation; report backend, devices and precision."""
    try:
        info = run_probe("jax")
    except ProbeError as error:
        return [CheckResult("JAX computation", FAIL, str(error))]
    results = [
        CheckResult(
            "JAX computation",
            OK,
            f"{info['version']}, backend {info['backend']}, "
            f"devices {', '.join(info['devices'])}",
        )
    ]
    if info["x64"]:
        results.append(CheckResult("JAX x64", OK, "enabled"))
    else:
        results.append(
            CheckResult(
                "JAX x64",
                FAIL if strict else WARN,
                "disabled; estimation needs double precision",
            )
        )
    return results


def check_nb2_smoke() -> CheckResult:
    """Fit the production NB2 estimator on a small synthetic panel."""
    try:
        fit = run_probe("nb2")
    except ProbeError as error:
        return CheckResult("NB2 smoke fit", FAIL, str(error))
    return CheckResult(
        "NB2 smoke fit",
        OK,
        f"log-likelihood {fit['loglik']:.4f}, {len(fit['params'])} finite "
        f"coefficients, {fit['n_predictions']} finite predictions",
    )


def run_checks(
    *, extras: Iterable[str] = (), strict: bool = False, smoke: bool = False
) -> list[CheckResult]:
    """Run the doctor's checks without changing the environment."""
    package = check_package()
    if package.status == FAIL:
        return [package]
    results = [package]
    try:
        results.append(check_python())
        results.extend(check_requirements(extras))
    except (RuntimeError, ValueError) as error:
        results.append(CheckResult("requirements", FAIL, str(error)))
    results.extend(check_jax(strict=strict))
    if smoke:
        results.append(check_nb2_smoke())
    return results


if __name__ == "__main__":
    raise SystemExit(_probe_main(sys.argv[1:]))
