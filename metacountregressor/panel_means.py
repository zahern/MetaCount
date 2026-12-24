"""Averages over the observed rows of a padded panel."""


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
