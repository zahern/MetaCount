"""The AADT basis must be declared, derived and guarded, not assumed.

Before ``cmf_exposure`` the package carried one ``AADT`` column.  A
roundabout total entering AADT, an approach entering AADT and a segment
two-way count were interchangeable by accident, which is exactly the
exposure mismatch a CMF cannot survive.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE = (Path(__file__).resolve().parents[1]
          / "metacountregressor" / "cmf_exposure.py")
SPEC = importlib.util.spec_from_file_location("cmf_exposure_test", MODULE)
exposure = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = exposure
SPEC.loader.exec_module(exposure)


def test_total_entering_sums_leg_entering_aadts():
    df = pd.DataFrame({
        "site": [1, 1, 1, 2, 2],
        "approach": ["N", "E", "S", "N", "S"],
        "entering": [1000.0, 1500.0, 2000.0, 800.0, 900.0],
    })
    definition = exposure.AADTDefinition(
        "roundabout_total_entering", site_col="site",
        approach_col="approach", entering_col="entering")
    out = definition.derive(df)
    assert out.loc[out.site.eq(1), "AADT"].tolist() == [4500.0] * 3
    assert out.loc[out.site.eq(2), "AADT"].tolist() == [1700.0] * 2


def test_total_entering_from_two_way_legs_uses_the_share():
    df = pd.DataFrame({
        "site": [1, 1],
        "approach": ["N", "S"],
        "two_way": [2000.0, 3000.0],
    })
    definition = exposure.AADTDefinition(
        "roundabout_total_entering", site_col="site",
        approach_col="approach", two_way_col="two_way",
        directional_share=0.5)
    out = definition.derive(df)
    assert out["AADT"].tolist() == [2500.0, 2500.0]


def test_four_leg_two_road_site_sums_both_road_aadts():
    total, rule = exposure.two_way_roads_to_entering(
        [10_000.0, 5_000.0], approaches=4)
    assert total == 15_000.0
    assert rule == "sum_of_roads"


def test_three_leg_site_halves_the_minor_road():
    total, rule = exposure.two_way_roads_to_entering(
        [10_000.0, 5_000.0], approaches=3)
    assert total == 12_500.0
    assert rule == "major_plus_half_minor"


@pytest.mark.parametrize("roads,approaches,total,rule", [
    ([100.0] * 4, 4, 200.0, "half_of_roads"),
    ([100.0] * 3, 3, 150.0, "half_of_roads"),
    ([100.0] * 3, 5, 250.0, "major_plus_half_minor"),
    ([100.0] * 2, 2, 100.0, "half_of_roads"),
    ([100.0] * 2, 3, 150.0, "major_plus_half_minor"),
    ([100.0] * 2, 4, 200.0, "sum_of_roads"),
    ([100.0] * 2, 5, 200.0, "sum_of_roads"),
    ([100.0] * 2, 6, 200.0, "sum_of_roads"),
    ([100.0] * 3, 4, 200.0, "major_plus_half_minor"),
    ([100.0] * 3, 6, 300.0, "sum_of_roads"),
])
def test_through_roads_are_counted_from_the_approach_excess(
        roads, approaches, total, rule):
    assert exposure.two_way_roads_to_entering(
        roads, approaches=approaches) == (total, rule)


def test_unknown_approaches_assume_all_roads_are_through():
    assert exposure.two_way_roads_to_entering(
        [100.0, 100.0], approaches=None) == (200.0, "sum_of_roads")


def test_a_single_road_is_flagged_not_called_total_entering():
    total, rule = exposure.two_way_roads_to_entering([8_000.0], approaches=4)
    assert total == 8_000.0
    assert rule == "single_road"


def test_total_entering_refuses_a_major_road_count_without_legs():
    df = pd.DataFrame({"site": [1, 2], "two_way": [20_000.0, 10_000.0]})
    definition = exposure.AADTDefinition(
        "roundabout_total_entering", site_col="site",
        two_way_col="two_way")
    with pytest.raises(ValueError, match="not a total entering AADT"):
        definition.derive(df)


def test_guard_refuses_cross_basis_application():
    exposure.guard_aadt_basis(
        "roundabout_total_entering", "roundabout_total_entering")
    with pytest.raises(ValueError, match="cannot be applied"):
        exposure.guard_aadt_basis(
            "roundabout_total_entering", "roundabout_approach_entering")
    with pytest.raises(ValueError, match="cannot be applied"):
        exposure.guard_aadt_basis(
            "segment_two_way", "roundabout_total_entering")


def test_missing_or_nonpositive_aadt_is_refused():
    df = pd.DataFrame({"AADT": [1000.0, np.nan]})
    definition = exposure.AADTDefinition("segment_two_way")
    with pytest.raises(ValueError, match="missing or non-numeric"):
        definition.derive(df)
    with pytest.raises(ValueError, match="non-positive"):
        exposure.AADTDefinition("segment_two_way").derive(
            pd.DataFrame({"AADT": [1000.0, 0.0]}))


def test_cmf_at_is_one_at_the_reference():
    assert exposure.cmf_at(0.0, 0.0, 5_000, ref=5_000) == 1.0
    assert exposure.cmf_at(0.2, 0.3, 10_000, ref=10_000) == pytest.approx(
        np.exp(0.2))
    assert exposure.cmf_at(0.0, 0.5, 20_000, ref=10_000) == pytest.approx(
        np.sqrt(2.0))


def test_total_entering_from_roads_returns_one_row_per_site():
    df = pd.DataFrame({
        "site": [1, 1, 2, 2],
        "road_aadt": [10_000.0, 5_000.0, 4_000.0, 2_000.0],
        "approaches": [4, 4, 3, 3],
    })
    out = exposure.total_entering_from_roads(
        df, site_col="site", road_aadt_col="road_aadt",
        approaches_col="approaches")
    assert len(out) == 2
    row = out.set_index("site").loc[1]
    assert row["AADT"] == 15_000.0
    assert row["aadt_rule"] == "sum_of_roads"
    row = out.set_index("site").loc[2]
    assert row["AADT"] == 5_000.0
    assert row["aadt_rule"] == "major_plus_half_minor"


def test_describe_basis_names_the_prediction_ratio():
    text = exposure.describe_basis("roundabout_total_entering")
    assert "sum of entering AADT" in text
    with pytest.raises(ValueError, match="unknown AADT basis"):
        exposure.describe_basis("major_road")
