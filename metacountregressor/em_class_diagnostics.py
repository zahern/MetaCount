"""Read-only class responsibility diagnostics shared by LC estimators.

No E-step weights or model parameters are modified.
"""
from __future__ import annotations
import numpy as np


def class_responsibility_diagnostics(responsibilities, *, min_effective_share=0.05):
    tau = np.asarray(responsibilities, dtype=float)
    if tau.ndim != 2 or tau.shape[0] == 0 or tau.shape[1] < 2:
        raise ValueError("responsibilities must be a nonempty N x C matrix (C >= 2)")
    if not np.isfinite(tau).all() or (tau < 0).any() or (tau > 1).any():
        raise ValueError("responsibilities must be finite probabilities")
    if not np.allclose(tau.sum(axis=1), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("responsibility rows must sum to one")
    threshold = float(min_effective_share)
    if not np.isfinite(threshold) or threshold < 0 or threshold > 1:
        raise ValueError("min_effective_share must lie in [0,1]")
    counts = tau.sum(axis=0)
    shares = counts / tau.shape[0]
    hard = np.bincount(np.argmax(tau, axis=1), minlength=tau.shape[1])
    return {
        "n": int(tau.shape[0]), "n_classes": int(tau.shape[1]),
        "effective_counts": counts.tolist(),
        "effective_shares": shares.tolist(),
        "hard_counts": hard.astype(int).tolist(),
        "min_effective_share": threshold,
        "collapsed_classes": [int(i) for i in np.flatnonzero(shares < threshold)],
        "has_collapse": bool(np.any(shares < threshold)),
    }
