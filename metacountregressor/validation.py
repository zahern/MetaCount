"""Deterministic external, grouped and spatial validation folds.

A fold is a pair of integer row positions in a table.  The original index
travels with each fold, so non-consecutive, shuffled and string row IDs stay
intact when rows are selected with ``.iloc``.

Fold choice never reads the response.  When a response is supplied, it is
checked for alignment only, so held-out outcomes cannot leak into model
selection.

For a spatial split, pass each row's spatial block ID as ``groups``.  Set
``n_splits`` to the number of unique groups for leave-one-group-out.
Groups may also accompany explicit fold IDs or a holdout split; the folds
then fail if any group crosses the train/test boundary.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Fold", "ValidationFolds", "make_folds"]

FoldLabel = Hashable


@dataclass(frozen=True)
class Fold:
    """One train/test split of a table's rows.

    ``train_positions`` and ``test_positions`` index the source table, not its
    labels.  Select rows with ``take_train``/``take_test`` or ``.iloc`` so the
    original row IDs are kept.
    """

    fold_id: FoldLabel
    train_positions: np.ndarray
    test_positions: np.ndarray
    index: pd.Index

    @property
    def train_index(self) -> pd.Index:
        """Index labels of the training rows, in table order."""
        return self.index.take(self.train_positions)

    @property
    def test_index(self) -> pd.Index:
        """Index labels of the test rows, in table order."""
        return self.index.take(self.test_positions)

    def take_train(
        self, data: pd.DataFrame | pd.Series
    ) -> pd.DataFrame | pd.Series:
        """Select the training rows by position, keeping their labels."""
        return data.iloc[self.train_positions]

    def take_test(
        self, data: pd.DataFrame | pd.Series
    ) -> pd.DataFrame | pd.Series:
        """Select the test rows by position, keeping their labels."""
        return data.iloc[self.test_positions]


@dataclass(frozen=True)
class ValidationFolds:
    """One complete set of folds for a table.

    ``assignments`` gives the test fold of each row.  Rows that are only in
    the training side of a single holdout split get ``-1``.
    """

    index: pd.Index
    folds: tuple[Fold, ...]
    assignments: np.ndarray
    seed: int | None = None

    def __post_init__(self) -> None:
        _check_folds(self.index, self.folds, self.assignments)

    def __iter__(self) -> Iterator[Fold]:
        return iter(self.folds)

    def __len__(self) -> int:
        return len(self.folds)

    def __getitem__(self, item: int) -> Fold:
        return self.folds[item]

    def split(self) -> Iterator[tuple[pd.Index, pd.Index]]:
        """Yield ``(train_index, test_index)`` label pairs."""
        for fold in self.folds:
            yield fold.train_index, fold.test_index


def make_folds(
    data_or_index: pd.DataFrame | pd.Series | pd.Index | Sequence,
    *,
    fold_ids: Sequence | None = None,
    test_ids: Sequence | None = None,
    train_ids: Sequence | None = None,
    groups: Sequence | None = None,
    n_splits: int = 5,
    random_state: int | None = None,
    response: pd.Series | Sequence | None = None,
) -> ValidationFolds:
    """Build deterministic folds without reading the response.

    Give one fold definition:

    * ``fold_ids``: one fold label per row, for example the shared crash and
      HB folds.  Each row is tested in the fold named by its label.
    * ``test_ids`` and/or ``train_ids``: row IDs for one holdout split.  If
      one side is omitted, the other rows fill it.
    * ``groups``: one group or spatial block per row.  Alone, this builds
      grouped folds.  With ``fold_ids`` or train/test IDs, it only checks
      that no group crosses the train/test boundary.  Set ``n_splits`` to
      the number of unique groups for leave-one-group-out.
    * no definition: random row folds.

    ``response`` is optional.  Its length, and its index for pandas objects,
    must align with the rows.  Its values are never used, so the response
    cannot steer fold choice.

    A pandas Series passed as ``fold_ids`` or ``groups`` must already be
    aligned with the table index; a different index raises.
    """

    index = _as_index(data_or_index)
    n_samples = len(index)
    if n_samples == 0:
        raise ValueError("Cannot make folds for an empty table.")
    if response is not None:
        _check_response(response, index)

    if fold_ids is not None and (
        test_ids is not None or train_ids is not None
    ):
        raise ValueError(
            "Use only one of fold_ids or test_ids/train_ids."
        )

    group_labels = (
        None if groups is None else _check_groups(groups, index)
    )

    if fold_ids is not None:
        labels = _as_labels(fold_ids, index, "fold_ids")
        assignments = np.asarray(labels)
        folds = _folds_from_assignments(index, labels)
        if group_labels is not None:
            _check_group_exclusion(assignments, group_labels)
        return ValidationFolds(
            index=index, folds=folds, assignments=assignments
        )
    if test_ids is not None or train_ids is not None:
        folds = _single_fold(index, test_ids, train_ids)
        assignments = np.full(n_samples, -1, dtype=int)
        assignments[folds[0].test_positions] = 0
        if group_labels is not None:
            _check_group_exclusion(assignments, group_labels)
        return ValidationFolds(
            index=index, folds=folds, assignments=assignments
        )
    if group_labels is not None:
        folds, assignments = _grouped_folds(
            index, group_labels, n_splits, random_state
        )
        _check_group_exclusion(assignments, group_labels)
        return ValidationFolds(
            index=index,
            folds=folds,
            assignments=assignments,
            seed=random_state,
        )

    folds, assignments = _random_folds(index, n_splits, random_state)
    return ValidationFolds(
        index=index,
        folds=folds,
        assignments=assignments,
        seed=random_state,
    )


def _as_index(data_or_index) -> pd.Index:
    if isinstance(data_or_index, (pd.DataFrame, pd.Series)):
        index = data_or_index.index
    elif isinstance(data_or_index, pd.Index):
        index = data_or_index
    else:
        index = pd.Index(data_or_index)
    index = pd.Index(index)
    if not index.is_unique:
        raise ValueError(
            "The row index must be unique; folds select rows by position "
            "and keep the original labels."
        )
    return index


def _check_series_alignment(
    values, index: pd.Index, name: str
) -> None:
    if isinstance(values, pd.Series) and not values.index.equals(index):
        raise ValueError(
            f"{name} is a pandas Series whose index does not match the row "
            "index; reindex it to the table before making folds."
        )


def _as_labels(values: Sequence, index: pd.Index, name: str) -> pd.Index:
    _check_series_alignment(values, index, name)
    n_samples = len(index)
    if len(values) != n_samples:
        raise ValueError(
            f"{name} must have one label per row: got {len(values)}, "
            f"need {n_samples}."
        )
    labels = pd.Index(values)
    if labels.hasnans:
        raise ValueError(f"{name} must not contain missing labels.")
    return labels


def _check_response(
    response: pd.Series | Sequence, index: pd.Index
) -> None:
    if len(response) != len(index):
        raise ValueError(
            "response must have one value per row: got "
            f"{len(response)}, need {len(index)}."
        )
    if isinstance(response, (pd.Series, pd.DataFrame)):
        if not response.index.equals(index):
            raise ValueError(
                "response index does not match the row index; align the "
                "response before making folds."
            )
    if getattr(response, "ndim", 1) != 1:
        raise ValueError("response must be one-dimensional.")


def _check_groups(groups: Sequence, index: pd.Index) -> pd.Index:
    _check_series_alignment(groups, index, "groups")
    n_samples = len(index)
    if len(groups) != n_samples:
        raise ValueError(
            "groups must have one group per row: got "
            f"{len(groups)}, need {n_samples}."
        )
    labels = pd.Index(groups)
    if labels.hasnans:
        raise ValueError("groups must not contain missing values.")
    return labels


def _check_group_exclusion(
    assignments: np.ndarray, groups: pd.Index
) -> None:
    frame = pd.DataFrame(
        {"group": np.asarray(groups), "fold": np.asarray(assignments)}
    )
    crossing = frame.groupby(
        "group", sort=False, observed=True
    )["fold"].nunique()
    crossing = crossing[crossing > 1]
    if len(crossing):
        raise ValueError(
            "Groups must not cross folds; these do: "
            f"{list(crossing.index[:5])}"
        )


def _positions_for(
    index: pd.Index, ids: Sequence, name: str
) -> np.ndarray:
    if isinstance(ids, (str, bytes)) or np.isscalar(ids):
        ids = [ids]
    labels = pd.Index(ids)
    if labels.empty:
        raise ValueError(f"{name} is empty; give at least one row.")
    if not labels.is_unique:
        raise ValueError(f"{name} contains duplicate row IDs.")
    positions = index.get_indexer(labels)
    missing = labels[positions < 0]
    if len(missing):
        raise ValueError(
            f"{name} contains row IDs that are not in the index: "
            f"{list(missing[:5])}"
        )
    return np.sort(positions)


def _single_fold(
    index: pd.Index,
    test_ids: Sequence | None,
    train_ids: Sequence | None,
) -> tuple[Fold, ...]:
    test_positions = (
        None
        if test_ids is None
        else _positions_for(index, test_ids, "test_ids")
    )
    train_positions = (
        None
        if train_ids is None
        else _positions_for(index, train_ids, "train_ids")
    )
    all_positions = np.arange(len(index))
    if test_positions is None:
        test_positions = np.setdiff1d(all_positions, train_positions)
    if train_positions is None:
        train_positions = np.setdiff1d(all_positions, test_positions)

    if np.intersect1d(test_positions, train_positions).size:
        raise ValueError(
            "test_ids and train_ids overlap; a row cannot be in both."
        )
    if test_positions.size + train_positions.size != len(index):
        raise ValueError(
            "test_ids and train_ids together must cover every row."
        )
    if test_positions.size == 0:
        raise ValueError(
            "The test set is empty; give at least one test row."
        )
    if train_positions.size == 0:
        raise ValueError(
            "The train set is empty; leave at least one row for training."
        )
    return (
        Fold(
            fold_id=0,
            train_positions=train_positions,
            test_positions=test_positions,
            index=index,
        ),
    )


def _check_n_splits(n_splits: int) -> None:
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2.")


def _random_folds(
    index: pd.Index, n_splits: int, random_state: int | None
) -> tuple[tuple[Fold, ...], np.ndarray]:
    _check_n_splits(n_splits)
    n_samples = len(index)
    if n_splits > n_samples:
        raise ValueError(
            f"n_splits={n_splits} is more than the {n_samples} rows; each "
            "fold needs at least one test row."
        )
    rng = np.random.default_rng(random_state)
    order = rng.permutation(n_samples)
    assignments = np.empty(n_samples, dtype=int)
    assignments[order] = np.arange(n_samples) % n_splits
    folds = tuple(
        Fold(
            fold_id=fold_id,
            train_positions=np.flatnonzero(assignments != fold_id),
            test_positions=np.flatnonzero(assignments == fold_id),
            index=index,
        )
        for fold_id in range(n_splits)
    )
    return folds, assignments


def _grouped_folds(
    index: pd.Index,
    groups: pd.Index,
    n_splits: int,
    random_state: int | None,
) -> tuple[tuple[Fold, ...], np.ndarray]:
    _check_n_splits(n_splits)
    codes, unique_groups = pd.factorize(groups, sort=False)
    if n_splits > len(unique_groups):
        raise ValueError(
            f"n_splits={n_splits} is more than the {len(unique_groups)} "
            "unique groups; each fold needs at least one group."
        )
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(len(unique_groups))
    group_fold = np.empty(len(unique_groups), dtype=int)
    group_fold[shuffled] = np.arange(len(unique_groups)) % n_splits
    assignments = group_fold[codes]
    folds = tuple(
        Fold(
            fold_id=fold_id,
            train_positions=np.flatnonzero(assignments != fold_id),
            test_positions=np.flatnonzero(assignments == fold_id),
            index=index,
        )
        for fold_id in range(n_splits)
    )
    return folds, assignments


def _folds_from_assignments(
    index: pd.Index, labels: pd.Index
) -> tuple[Fold, ...]:
    folds = []
    for fold_id in pd.unique(labels):
        is_test = np.asarray(labels == fold_id)
        folds.append(
            Fold(
                fold_id=fold_id,
                train_positions=np.flatnonzero(~is_test),
                test_positions=np.flatnonzero(is_test),
                index=index,
            )
        )
    return tuple(folds)


def _check_folds(
    index: pd.Index,
    folds: tuple[Fold, ...],
    assignments: np.ndarray,
) -> None:
    n_samples = len(index)
    if len(assignments) != n_samples:
        raise ValueError(
            "assignments must have one label per row: got "
            f"{len(assignments)}, need {n_samples}."
        )
    if not folds:
        raise ValueError("At least one fold is required.")
    fold_ids = [fold.fold_id for fold in folds]
    if len(set(fold_ids)) != len(fold_ids):
        raise ValueError("Fold IDs must be unique.")
    seen = np.zeros(n_samples, dtype=bool)
    for fold in folds:
        train = np.asarray(fold.train_positions, dtype=int)
        test = np.asarray(fold.test_positions, dtype=int)
        if train.size == 0 or test.size == 0:
            raise ValueError(
                f"Fold {fold.fold_id!r} is empty; every fold needs a "
                "non-empty train and test set."
            )
        if (
            min(train.min(), test.min()) < 0
            or max(train.max(), test.max()) >= n_samples
        ):
            raise ValueError(
                f"Fold {fold.fold_id!r} has row positions outside the table."
            )
        if np.unique(test).size != test.size:
            raise ValueError(
                f"Fold {fold.fold_id!r} repeats a test row."
            )
        if np.intersect1d(train, test).size:
            raise ValueError(
                f"Fold {fold.fold_id!r} shares rows between train and test."
            )
        if seen[test].any():
            raise ValueError(
                f"Fold {fold.fold_id!r} repeats a test row from another "
                "fold; test folds must be disjoint."
            )
        seen[test] = True
    if len(folds) > 1 and not seen.all():
        raise ValueError("Every row must be tested in exactly one fold.")
    assigned = np.asarray(assignments)
    for fold in folds:
        if not np.all(assigned[fold.test_positions] == fold.fold_id):
            raise ValueError(
                f"Fold {fold.fold_id!r} does not match its assignments."
            )
