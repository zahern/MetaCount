"""A11 / P0.3: categorical blocks use one fixed reference and valid groups.

Checks the production reference-coded road-class x phase block, baseline
stability, parent restoration and group-level neighbour changes.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    TemporalSpec,
    build_temporal_design,
    temporal_neighbours,
)


def _frames():
    rows = 24
    relative_pattern = np.array([-1.0, 0.5, 3.0, 2.5])
    train = pd.DataFrame(
        {
            "hour_of_day": (8.0 + np.arange(rows) * 0.7) % 24.0,
            "weekday": np.arange(rows) % 7,
            "relative_hour": relative_pattern[np.arange(rows) % 4],
            "road_class": ["A", "B", "C"] * 8,
        }
    )
    test = pd.DataFrame(
        {
            "hour_of_day": [9.0, 18.0],
            "weekday": [1, 4],
            "relative_hour": [-0.5, 3.0],
            "road_class": ["B", "C"],
        }
    )
    spec = TemporalSpec(
        "fourier",
        order=1,
        calendar="none",
        event="phases",
        interaction="road_class_phase",
    )
    return train, test, spec


def test_a11_categorical_block_reference_groups_and_baseline_are_consistent():
    train, test, spec = _frames()
    design = build_temporal_design(train, spec)
    interaction_columns = (
        "road_class_B",
        "road_class_B_pre",
        "road_class_B_post",
        "road_class_C",
        "road_class_C_pre",
        "road_class_C_post",
    )
    assert design.groups["interaction"] == interaction_columns
    assert design.columns == list(dict.fromkeys(design.columns))
    assert set(design.groups["general"]).isdisjoint(design.groups["event"])
    assert set(design.groups["general"]).isdisjoint(interaction_columns)
    assert set(design.groups["event"]).isdisjoint(interaction_columns)
    assert design.baseline.road_class_reference == "A"
    assert design.baseline.road_class_levels == ("A", "B", "C")
    assert "road_class_A" not in design.columns
    assert "road_class_A_pre" not in design.columns
    assert "road_class_A_post" not in design.columns

    reference_rows = train["road_class"].eq("A")
    np.testing.assert_allclose(
        design.features.loc[reference_rows, list(interaction_columns)].to_numpy(),
        0.0,
        rtol=0,
        atol=0,
    )
    assert design.parents["road_class_B_pre"] == ("road_class_B", "pre_game")
    assert design.parents["road_class_C_post"] == ("road_class_C", "post_game")

    test_design = build_temporal_design(
        test, spec, baseline=design.baseline
    )
    assert test_design.baseline == design.baseline
    assert test_design.features.columns.tolist() == design.features.columns.tolist()
    assert test_design.features.loc[0, "road_class_B_pre"] == 1.0
    assert test_design.features.loc[1, "road_class_C_post"] == 1.0

    # Restoring a child also restores its parent terms before the child.
    restored = design.with_heredity(["road_class_B_post"])
    assert restored == ["road_class_B", "post_game", "road_class_B_post"]
    assert design.with_heredity(["clock_sin_1"]) == ["clock_sin_1"]


def test_a11_invalid_parent_and_group_neighbour_changes_are_clean():
    train, _, spec = _frames()
    with pytest.raises(ValueError, match="event='phases'"):
        TemporalSpec(
            general="fourier",
            order=1,
            calendar="none",
            event="none",
            interaction="road_class_phase",
        )

    design = build_temporal_design(train, spec)
    neighbours = temporal_neighbours(spec)
    assert neighbours
    base_hash = spec.canonical_hash()
    hashes = [neighbour.canonical_hash() for neighbour in neighbours]
    assert len(hashes) == len(set(hashes))
    assert base_hash not in hashes
    for neighbour in neighbours:
        neighbour.validate()
        # Removing event would orphan road_class_phase, so such proposals are
        # skipped instead of crashing the neighbour builder.
        assert neighbour.event == "phases"

    no_interaction = next(
        neighbour for neighbour in neighbours if neighbour.interaction == "none"
    )
    changed = build_temporal_design(
        train, no_interaction, baseline=design.baseline
    )
    assert "interaction" not in changed.groups
    assert set(design.columns) - set(changed.columns) == set(
        design.groups["interaction"]
    )
    assert set(changed.columns).issubset(set(design.columns))
    assert changed.groups["general"] == design.groups["general"]
    assert changed.groups["event"] == design.groups["event"]
