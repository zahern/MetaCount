"""Decision-vector dimension tests for latent-class / membership searches."""

from __future__ import annotations

import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder
from metacountregressor.main_hpc import structure_dimension


def _builder(n=20, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ID": np.arange(n),
        "Y": rng.poisson(2.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    return ExperimentBuilder(df, id_col="ID", y_col="Y")


def test_membership_roles_add_the_fourth_gene_block():
    builder = _builder()
    evaluator = builder.build_count_evaluator(
        variables=["X", "Z"],
        max_latent_classes=2,
        R=3,
        default_roles=[0, 1, 2, 3, 5, 7, 8],
    )
    D = len(evaluator.vars)
    assert structure_dimension(evaluator) == 4 * D + 2


def test_latent_class_without_membership_uses_three_gene_blocks():
    builder = _builder()
    evaluator = builder.build_count_evaluator(
        variables=["X", "Z"],
        max_latent_classes=2,
        R=3,
        default_roles=[0, 1, 2, 3, 5],
    )
    D = len(evaluator.vars)
    assert structure_dimension(evaluator) == 3 * D + 2


def test_membership_mask_maps_to_the_requested_class():
    builder = _builder()
    evaluator = builder.build_count_evaluator(
        variables=["X"],
        max_latent_classes=3,
        R=3,
        default_roles=[0, 1, 7, 8],
    )
    # decision layout for D=1: role, dist, dispersion, lc_code,
    # class mask, membership mask.
    decision = np.array([7, 0, 0, 1, 0, 1], dtype=float)
    spec = evaluator.build_spec(decision)
    assert spec["latent_classes"] == 2
    assert spec["class_membership"][0] == ["X"]
    assert spec["class_membership"][1] == []


def test_single_class_uses_two_gene_blocks():
    builder = _builder()
    evaluator = builder.build_count_evaluator(
        variables=["X", "Z"],
        max_latent_classes=1,
        R=3,
    )
    D = len(evaluator.vars)
    assert structure_dimension(evaluator) == 2 * D + 1
