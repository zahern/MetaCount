"""Keep ``docs/cmf_capability_audit.md`` true, and check the two engines agree."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metacountregressor import predict_cmf_mean
from metacountregressor.cmf_agds_search import refit_and_report
from metacountregressor.cmf_package import CMFExperimentBuilder

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs" / "cmf_capability_audit.md"
ITEMS = ([f"FF{i:02}" for i in range(1, 7)] + [f"EXP{i:02}" for i in range(1, 7)]
         + [f"RP{i:02}" for i in range(1, 7)] + [f"CR{i:02}" for i in range(1, 9)]
         + [f"SIG{i:02}" for i in range(1, 11)]
         + [f"GSE{i:02}" for i in range(1, 11)] + [f"E{i}" for i in range(1, 8)])


def _references(text):
    return re.findall(r"`(\w+\.py)::(\w+)`", text)


def _rows():
    pattern = r"^\| ((?:FF|EXP|RP|CR|SIG|GSE|E)\d+) \|[^|]*\| (\w+) \|(.*)\|$"
    return re.findall(pattern, AUDIT.read_text(encoding="utf-8"), re.M)


def _defined(filename):
    folder = "tests" if filename.startswith("test_") else "metacountregressor"
    tree = ast.parse((ROOT / folder / filename).read_text(encoding="utf-8-sig"))
    return {node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def test_every_item_is_classified_once_and_backed_by_evidence():
    rows = _rows()
    assert [item for item, _, _ in rows] == ITEMS
    for item, status, evidence in rows:
        cited = _references(evidence)
        tests = [f for f, _ in cited if f.startswith("test_")]
        if status == "TESTED":
            assert tests, f"{item} claims TESTED without a test"
        elif status == "IMPLEMENTED":
            assert cited, f"{item} claims IMPLEMENTED without naming the code"
        else:
            assert status in ("MISSING", "BLOCKED"), (item, status)
            assert not cited, f"{item} is {status} but cites code"


def test_every_function_and_test_named_in_the_audit_exists():
    references = set(_references(AUDIT.read_text(encoding="utf-8")))
    assert len(references) > 40
    names = {f: _defined(f) for f, _ in references}
    assert [r for r in sorted(references) if r[1] not in names[r[0]]] == []


@pytest.mark.parametrize("model", ["poisson", "nb"])
def test_both_engines_fit_the_same_two_tier_model(model):
    rng = np.random.default_rng(4)
    n = 400
    frame = pd.DataFrame({
        "AADT": np.exp(rng.normal(8.4, 0.6, n)),
        "LENGTH": rng.uniform(0.4, 2.0, n),
        "x": rng.normal(size=n), "z": rng.uniform(0, 2, n), "ID": np.arange(n)})
    mean = np.exp(-4.0 + 0.3 * frame["x"] + np.log(frame["LENGTH"])
                  + (0.65 + 0.03 * frame["z"]) * np.log(frame["AADT"]))
    noise = rng.gamma(2.0, 0.5, n) if model == "nb" else 1.0
    frame["FREQ"] = rng.poisson(mean * noise).astype(float)
    frame["OFFSET"] = np.log(frame["LENGTH"])

    builder = CMFExperimentBuilder(frame, "FREQ", "AADT", ["x"], ["z"])
    mixed = builder.fit_manual_cmf_model(
        id_col="ID", offset_col="OFFSET", model=model, R=20,
        manual_spec=builder.make_manual_cmf_spec(
            baseline_fixed=["x"], local_fixed=["z"],
            dispersion=int(model == "nb")))
    spec = {"upper": ["x"], "lower": ["z"], "rand_upper": [False],
            "rand_lower": [False], "dist_upper": ["normal"],
            "dist_lower": ["normal"], "model": model, "rho": 0.0, "group": None}
    two_tier = refit_and_report(frame, spec, R=20)

    assert mixed["summary"]["bic"] == pytest.approx(two_tier.bic, abs=1e-2)
    np.testing.assert_allclose(
        np.ravel(mixed["predictions"]),
        predict_cmf_mean(two_tier, spec, frame), rtol=2e-3)
