"""Shared fixture data and small helpers for the MetaCount test suite."""

from __future__ import annotations

import pandas as pd

from metacountregressor.sparse.risk_predictor import build_fixture_dataframe

FIXTURES = [
    ("NRL Broncos-Panthers", "2026-03-06T19:00"),
    ("NRL Broncos-Eels", "2026-03-12T19:00"),
    ("SuperRugby Reds-Tahs", "2026-03-14T18:35"),
    ("NRL Dolphins-Titans", "2026-03-15T17:15"),
    ("ALeague Roar-Phoenix", "2026-03-21T14:00"),
    ("NRL Broncos-Dolphins", "2026-03-27T19:00"),
]
ATTENDANCES = [45566, 39015, 18087, 16073, 4826, 45882]
COLUMNS = [
    "fixture_id",
    "attendance",
    "kickoff_hour",
    "kickoff_iso",
    "fixture_type",
]
FIXTURE_TYPES = {
    "NRL Broncos-Panthers": "NRL",
    "NRL Broncos-Eels": "NRL",
    "SuperRugby Reds-Tahs": "SuperRugby",
    "NRL Dolphins-Titans": "NRL",
    "ALeague Roar-Phoenix": "ALeague",
    "NRL Broncos-Dolphins": "NRL",
}


def fixtures_df() -> pd.DataFrame:
    return build_fixture_dataframe(FIXTURES, ATTENDANCES, FIXTURE_TYPES)


def future_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "attendance": 30000,
                "kickoff_hour": 19.0,
                "fixture_type": "NRL",
                "kickoff_iso": "2026-07-03T19:00",
            }
        ]
    )


def posts(n_posts: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "node_id": list(range(1, n_posts + 1)),
            "lat": [0.0] * n_posts,
            "lon": [0.0] * n_posts,
            "rank": list(range(1, n_posts + 1)),
        }
    )
