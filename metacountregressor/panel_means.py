"""Averages over the observed rows of a padded panel."""

import numpy as np


def panel_mean(values, mask=None):
    """Mean of ``values`` (N, P, K) over each site's observed rows: (N, K).

    Sites with fewer than P rows are padded with zeros, which a plain
    ``mean(axis=1)`` would count as data.  ``mask`` is (N, P) or (N, P, 1), one
    for observed rows; without it every row counts.  Works for NumPy and JAX.
    """
    if mask is None:
        return values.mean(axis=1)
    weight = mask.reshape(values.shape[0], -1, 1)
    return (values * weight).sum(axis=1) / weight.sum(axis=1).clip(1.0)


def group_mean(values, mask, codes, n_groups=1):
    """Mean of ``values`` (N, P, K) over each group's observed rows: (G, K).

    ``codes`` (N,) is the group of each site and G is at least ``n_groups``.
    NumPy only.
    """
    n_groups = max(n_groups, int(np.max(codes, initial=0)) + 1)
    values = np.asarray(values, dtype=float)
    weight = np.asarray(mask, dtype=float).reshape(values.shape[0], -1, 1)
    totals = np.zeros((n_groups, values.shape[2]))
    counts = np.zeros((n_groups, 1))
    np.add.at(totals, codes, (values * weight).sum(axis=1))
    np.add.at(counts, codes, weight.sum(axis=1))
    return totals / counts.clip(1.0)
