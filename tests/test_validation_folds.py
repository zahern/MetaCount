"""Tests for deterministic validation folds."""

import numpy as np
import pandas as pd
import pytest

import metacountregressor
from metacountregressor.validation import Fold, ValidationFolds, make_folds

INDEX = pd.Index([101, 7, 42, 3, 88, 15, 64, 29])


def test_public_exports():
    assert metacountregressor.Fold is Fold
    assert metacountregressor.ValidationFolds is ValidationFolds
    assert metacountregressor.make_folds is make_folds


def test_nonconsecutive_index_folds_keep_labels_and_cover_rows():
    fold_ids = [0, 1, 0, 1, 0, 1, 0, 1]

    folds = make_folds(INDEX, fold_ids=fold_ids)

    assert isinstance(folds, ValidationFolds)
    assert len(folds) == 2
    assert folds.assignments.tolist() == fold_ids
    for fold in folds:
        assert isinstance(fold, Fold)
        expected = INDEX.take(
            [i for i, label in enumerate(fold_ids) if label == fold.fold_id]
        )
        assert fold.test_index.equals(expected)
        assert set(fold.train_index) | set(fold.test_index) == set(INDEX)
        assert set(fold.train_index).isdisjoint(fold.test_index)


def test_shuffled_rows_keep_the_original_row_ids():
    labels = pd.Index([f"row-{i}" for i in range(23)])
    order = np.random.default_rng(0).permutation(len(labels))
    shuffled = labels.take(order)
    frame = pd.DataFrame({"x": np.arange(len(shuffled))}, index=shuffled)

    folds = make_folds(frame, n_splits=5, random_state=13)

    assert folds.index.equals(shuffled)
    for fold in folds:
        assert fold.take_train(frame).index.equals(fold.train_index)
        assert fold.take_test(frame).index.equals(fold.test_index)
        assert set(fold.train_index).isdisjoint(fold.test_index)
    tested = np.concatenate([fold.test_positions for fold in folds])
    np.testing.assert_array_equal(np.sort(tested), np.arange(len(shuffled)))


def test_same_seed_repeats_and_other_seed_changes():
    first = make_folds(INDEX, n_splits=4, random_state=21)
    second = make_folds(INDEX, n_splits=4, random_state=21)
    other = make_folds(INDEX, n_splits=4, random_state=22)

    np.testing.assert_array_equal(first.assignments, second.assignments)
    assert not np.array_equal(first.assignments, other.assignments)


def test_string_fold_labels_round_trip():
    labels = ["left", "right", "left", "right", "left", "right", "left",
              "right"]

    folds = make_folds(INDEX, fold_ids=labels)

    assert [fold.fold_id for fold in folds] == ["left", "right"]
    assert folds.assignments.tolist() == labels


def test_grouped_folds_keep_groups_whole_and_reproducible():
    groups = np.array(["A", "A", "B", "B", "C", "D", "D", "E"])

    first = make_folds(INDEX, groups=groups, n_splits=3, random_state=4)
    second = make_folds(INDEX, groups=groups, n_splits=3, random_state=4)

    np.testing.assert_array_equal(first.assignments, second.assignments)
    held_out = []
    for fold in first:
        train_groups = set(groups[fold.train_positions])
        test_groups = set(groups[fold.test_positions])
        assert test_groups
        assert train_groups.isdisjoint(test_groups)
        held_out.extend(test_groups)
    assert sorted(held_out) == sorted(set(groups))


def test_external_fold_ids_must_not_split_groups():
    groups = ["A", "A", "B", "B", "C", "C", "D", "D"]

    with pytest.raises(ValueError, match="cross folds"):
        make_folds(
            INDEX,
            fold_ids=[0, 1, 0, 1, 0, 1, 0, 1],
            groups=groups,
        )

    folds = make_folds(
        INDEX,
        fold_ids=[0, 0, 1, 1, 0, 0, 1, 1],
        groups=groups,
    )
    assert len(folds) == 2


def test_external_holdout_must_not_split_groups():
    groups = ["A", "A", "B", "B", "C", "C", "D", "D"]

    with pytest.raises(ValueError, match="cross folds"):
        make_folds(INDEX, test_ids=[101], groups=groups)

    folds = make_folds(INDEX, test_ids=[101, 7], groups=groups)
    assert folds[0].test_index.tolist() == [101, 7]


def test_pandas_series_fold_ids_must_be_aligned_by_index():
    values = [0, 0, 1, 1, 0, 0, 1, 1]
    misaligned = pd.Series(
        values, index=INDEX.take([2, 0, 1, 3, 4, 5, 6, 7])
    )

    with pytest.raises(ValueError, match="index"):
        make_folds(INDEX, fold_ids=misaligned)

    aligned = pd.Series(values, index=INDEX)
    folds = make_folds(INDEX, fold_ids=aligned)
    assert folds.assignments.tolist() == values


def test_pandas_series_groups_must_be_aligned_by_index():
    values = ["A", "A", "B", "B", "C", "C", "D", "D"]
    misaligned = pd.Series(
        values, index=INDEX.take([1, 0, 2, 3, 4, 5, 6, 7])
    )

    with pytest.raises(ValueError, match="index"):
        make_folds(INDEX, groups=misaligned, n_splits=2, random_state=0)

    aligned = pd.Series(values, index=INDEX)
    folds = make_folds(INDEX, groups=aligned, n_splits=2, random_state=0)
    assert len(folds) == 2


def test_spatial_blocks_never_cross_folds():
    blocks = np.array(
        ["north", "north", "south", "east", "east", "west", "west", "west"]
    )

    folds = make_folds(INDEX, groups=blocks, n_splits=2, random_state=8)
    for fold in folds:
        assert set(blocks[fold.train_positions]).isdisjoint(
            set(blocks[fold.test_positions])
        )

    leave_one_out = make_folds(
        INDEX, groups=blocks, n_splits=4, random_state=8
    )
    for fold in leave_one_out:
        assert len(set(blocks[fold.test_positions])) == 1


def test_explicit_test_ids_form_one_holdout_in_table_order():
    folds = make_folds(INDEX, test_ids=[15, 42])

    assert len(folds) == 1
    fold = folds[0]
    assert fold.test_index.tolist() == [42, 15]
    assert fold.train_index.tolist() == [101, 7, 3, 88, 64, 29]
    assert folds.assignments[fold.test_positions].tolist() == [0, 0]
    assert set(folds.assignments[fold.train_positions]) == {-1}


def test_explicit_train_ids_fill_the_test_side():
    train_ids = [101, 7, 42, 3, 88]

    folds = make_folds(INDEX, train_ids=train_ids)

    assert folds[0].train_index.tolist() == train_ids
    assert folds[0].test_index.tolist() == [15, 64, 29]


def test_response_is_checked_but_never_used():
    response = pd.Series(np.arange(len(INDEX)), index=INDEX)
    flipped = pd.Series(response.values[::-1], index=INDEX)

    base = make_folds(INDEX, n_splits=4, random_state=3, response=response)
    leaked = make_folds(INDEX, n_splits=4, random_state=3, response=flipped)

    np.testing.assert_array_equal(base.assignments, leaked.assignments)
    with pytest.raises(ValueError, match="one value per row"):
        make_folds(
            INDEX, n_splits=4, random_state=3, response=response.iloc[:-1]
        )
    with pytest.raises(ValueError, match="index"):
        make_folds(
            INDEX,
            n_splits=4,
            random_state=3,
            response=pd.Series(response.values),
        )


def test_zero_length_and_bad_folds_are_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        make_folds(INDEX, n_splits=1, random_state=0)
    with pytest.raises(ValueError, match="more than"):
        make_folds(INDEX, n_splits=9, random_state=0)
    with pytest.raises(ValueError, match="unique groups"):
        make_folds(
            INDEX,
            groups=["a", "a", "a", "a", "b", "b", "b", "b"],
            n_splits=3,
            random_state=0,
        )
    with pytest.raises(ValueError, match="empty"):
        make_folds(INDEX, test_ids=[])
    with pytest.raises(ValueError, match="empty"):
        make_folds(INDEX, test_ids=list(INDEX))
    with pytest.raises(ValueError, match="empty"):
        make_folds(INDEX, fold_ids=[0] * len(INDEX))


def test_bad_row_definitions_are_rejected():
    with pytest.raises(ValueError, match="one label per row"):
        make_folds(INDEX, fold_ids=[0, 1])
    with pytest.raises(ValueError, match="only one"):
        make_folds(
            INDEX,
            fold_ids=[0, 0, 0, 0, 1, 1, 1, 1],
            test_ids=[101],
        )
    with pytest.raises(ValueError, match="unique"):
        make_folds(pd.Index([1, 1, 2, 3]), n_splits=2, random_state=0)
    with pytest.raises(ValueError, match="missing"):
        make_folds(
            INDEX,
            groups=["a"] * 7 + [None],
            n_splits=2,
            random_state=0,
        )
    with pytest.raises(ValueError, match="not in the index"):
        make_folds(INDEX, test_ids=[999])
    with pytest.raises(ValueError, match="duplicate"):
        make_folds(INDEX, test_ids=[42, 42])
    with pytest.raises(ValueError, match="overlap"):
        make_folds(INDEX, test_ids=[42], train_ids=[42, 15])
    with pytest.raises(ValueError, match="cover every row"):
        make_folds(INDEX, test_ids=[42, 15], train_ids=[3, 88])
