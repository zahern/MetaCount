"""Grouped-fold nested model search with no test outcome access.

This example runs a full grouped-fold model search on synthetic
segment-level crash counts:

1. Rows carry a spatial block ID, a road class and a shuffled,
   non-consecutive row index.
2. Outer folds are grouped by spatial block, so no block appears in both
   the training and the test rows of one fold.
3. Inside each outer fold, a training-only transform standardises three
   covariates.  A generated feature, the mean crash count per road class,
   is cross-fitted with inner grouped folds.
4. Poisson and NB2 candidates are scored on the inner test rows only.
5. The winning candidate is fit on the outer training rows and predicts
   the held-out rows.

The script then checks two properties:

* Same seed, same result: a second run gives identical predictions,
  log PMF values and selection scores.
* No test outcome access: replacing the held-out response of one outer
  fold with a large constant leaves that fold's predictions unchanged.
  The response is read only after the predictions are made, to score
  the held-out log PMF.

Run from the repository root:

    python -m metacountregressor.examples.grouped_fold_model_search
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from metacountregressor import (
    CountModelCandidate,
    NestedValidationResult,
    ValidationFolds,
    make_folds,
    nested_select_fit_predict,
)

RESPONSE = "crashes"
OFFSET = "log_exposure"
GROUP = "spatial_block"
SEED = 2026

CANDIDATES = (
    CountModelCandidate("intercept_only", ()),
    CountModelCandidate(
        "speed_curves",
        ("speed_kmh", "curves_per_km"),
    ),
    CountModelCandidate(
        "main_effects",
        ("speed_kmh", "curves_per_km", "truck_share"),
    ),
    CountModelCandidate(
        "main_effects_nb",
        ("speed_kmh", "curves_per_km", "truck_share"),
        family="nb",
    ),
    CountModelCandidate(
        "with_class_mean",
        ("speed_kmh", "curves_per_km", "truck_share", "class_mean_crashes"),
    ),
    CountModelCandidate(
        "with_class_mean_nb",
        ("speed_kmh", "curves_per_km", "truck_share", "class_mean_crashes"),
        family="nb",
    ),
)


class Standardise:
    """Transform: centre and scale columns on the fit rows only."""

    def __init__(self, columns: tuple[str, ...]) -> None:
        self.columns = columns

    def fit(self, frame: pd.DataFrame) -> "Standardise":
        self.fit_index_ = frame.index.copy()
        self.mean_ = frame.loc[:, self.columns].mean()
        self.std_ = (
            frame.loc[:, self.columns].std(ddof=0).replace(0.0, 1.0)
        )
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return (frame.loc[:, self.columns] - self.mean_) / self.std_


class ClassCrashMean:
    """Generated feature: mean training crash count per road class.

    Unseen road classes fall back to the training mean.  The generator
    reads ``y``, so the workflow cross-fits it with inner folds.
    """

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "ClassCrashMean":
        self.fit_index_ = frame.index.copy()
        target = pd.Series(np.asarray(y, dtype=float), index=frame.index)
        self.means_ = target.groupby(frame["road_class"]).mean()
        self.default_ = float(target.mean())
        return self

    def transform(self, frame: pd.DataFrame) -> pd.Series:
        values = frame["road_class"].map(self.means_).fillna(self.default_)
        return values.rename("class_mean_crashes")


def make_crash_data(
    n_blocks: int = 12,
    segments_per_block: int = 15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Make synthetic crash counts with spatial blocks and shuffled IDs."""
    rng = np.random.default_rng(seed)
    n_rows = n_blocks * segments_per_block
    blocks = np.repeat(
        [f"BLOCK-{index + 1:02d}" for index in range(n_blocks)],
        segments_per_block,
    )
    road_class = rng.choice(
        ["local", "collector", "arterial"],
        size=n_rows,
        p=[0.4, 0.35, 0.25],
    )
    exposure = rng.uniform(0.4, 2.5, size=n_rows)
    speed = rng.normal(85.0, 10.0, size=n_rows)
    curves = rng.poisson(2.0, size=n_rows).astype(float)
    truck_share = rng.uniform(0.02, 0.25, size=n_rows)
    block_effect = rng.normal(0.0, 0.35, size=n_blocks)
    class_effect = {
        "local": -0.2,
        "collector": 0.0,
        "arterial": 0.45,
    }
    eta = (
        0.3
        + np.log(exposure)
        + 0.025 * (speed - 85.0)
        + 0.12 * curves
        + 0.8 * (truck_share - 0.10)
        + np.array([class_effect[name] for name in road_class])
        + np.repeat(block_effect, segments_per_block)
    )
    crashes = rng.poisson(np.exp(eta))
    ids = rng.permutation(np.arange(10_000, 10_000 + n_rows))
    frame = pd.DataFrame(
        {
            "crashes": crashes,
            "speed_kmh": speed,
            "curves_per_km": curves,
            "truck_share": truck_share,
            "road_class": road_class,
            "spatial_block": blocks,
            "log_exposure": np.log(exposure),
        },
        index=pd.Index(ids, name="segment_id"),
    )
    return frame.iloc[rng.permutation(n_rows)]


def run_search(
    data: pd.DataFrame,
    folds: ValidationFolds,
    seed: int = SEED,
) -> NestedValidationResult:
    """Run the nested workflow with transforms, generator and offset."""
    return nested_select_fit_predict(
        data,
        RESPONSE,
        candidates=CANDIDATES,
        folds=folds,
        groups=data[GROUP],
        inner_splits=3,
        random_state=seed,
        transforms={
            "standardise": Standardise(
                ("speed_kmh", "curves_per_km", "truck_share")
            )
        },
        generated={"class_outcome": ClassCrashMean()},
        offset=OFFSET,
    )


def main() -> None:
    data = make_crash_data()
    folds = make_folds(
        data,
        groups=data[GROUP],
        n_splits=4,
        random_state=SEED,
    )

    print("Grouped-fold nested model search")
    print(
        f"rows: {len(data)}, spatial blocks: {data[GROUP].nunique()}, "
        f"outer folds: {len(folds)}"
    )
    print(f"row index sample: {list(data.index[:5])}")

    for fold in folds:
        train_groups = set(data.loc[fold.train_index, GROUP])
        test_groups = set(data.loc[fold.test_index, GROUP])
        if train_groups & test_groups:
            raise RuntimeError(
                f"Fold {fold.fold_id!r} shares a spatial block between "
                "train and test."
            )

    result = run_search(data, folds)

    print("\nSelected candidate by outer fold")
    for fit in result.fits:
        dispersion = (
            "none (Poisson)"
            if fit.alpha is None
            else f"{fit.alpha:.3f} ({fit.dispersion_parameterisation})"
        )
        print(
            f"  fold {fit.fold_id}: {fit.candidate.name} "
            f"[{fit.family}], converged={fit.converged}, "
            f"dispersion={dispersion}, "
            f"train rows={len(fit.train_index)}"
        )

    print("\nSelection counts")
    print(result.selection_counts.to_string())
    print("\nMean inner-test log PMF per candidate")
    print(result.selection_scores.round(3).to_string())
    print(f"\nHeld-out log PMF (mean): {result.logpmf.mean():.4f}")
    print(
        "Predictions keep the original row labels: "
        f"{result.predictions.index.equals(data.index)}"
    )

    # Training-only transforms and generated features.
    for fit in result.fits:
        scaler = fit.transforms["standardise"]
        if not scaler.fit_index_.equals(fit.train_index):
            raise RuntimeError(
                f"Fold {fit.fold_id!r} fit a transform on rows that are "
                "not outer-train rows."
            )
        generator = fit.generated["class_outcome"]
        if not generator.fit_index_.equals(fit.train_index):
            raise RuntimeError(
                f"Fold {fit.fold_id!r} fit the generated feature on rows "
                "that are not outer-train rows."
            )
        if not fit.cross_fitted_features.index.equals(fit.train_index):
            raise RuntimeError(
                f"Fold {fit.fold_id!r} has cross-fitted features on rows "
                "that are not outer-train rows."
            )
    print(
        "Transforms and cross-fitted features saw outer-train rows only: "
        "True"
    )

    # Same seed, same result.
    repeat = run_search(data, folds)
    pd.testing.assert_series_equal(
        result.predictions, repeat.predictions
    )
    pd.testing.assert_series_equal(result.logpmf, repeat.logpmf)
    pd.testing.assert_frame_equal(
        result.selection_scores, repeat.selection_scores
    )
    print("Reproducible with the same seed: True")

    # No test outcome access: mask each outer fold's held-out response
    # and check that this fold's predictions and selection do not change.
    masked_value = int(data[RESPONSE].max()) + 10
    for fold in folds:
        masked = data.copy()
        masked.loc[fold.test_index, RESPONSE] = masked_value
        masked_result = run_search(masked, folds)
        if not np.array_equal(
            result.predictions.loc[fold.test_index].to_numpy(),
            masked_result.predictions.loc[fold.test_index].to_numpy(),
        ):
            raise RuntimeError(
                "Held-out predictions changed when the test outcome of "
                f"fold {fold.fold_id!r} was masked."
            )
        if (
            masked_result.selected[fold.fold_id]
            != result.selected[fold.fold_id]
        ):
            raise RuntimeError(
                "Model selection changed when the test outcome of "
                f"fold {fold.fold_id!r} was masked."
            )
    print(
        "Held-out outcome masking left predictions and selection "
        f"unchanged in all {len(folds)} folds: True"
    )


if __name__ == "__main__":
    main()
