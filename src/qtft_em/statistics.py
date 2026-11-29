"""Errors of the metrics: bootstrap over independent units and the spread over replicas.

The unit is what is independent: an agglomerate in one imaged volume (FIB-SEM), a replica of a simulation run (the
agglomerates of one box are not independent), a cell (SEM). Ported from the HEK pipeline (notebook 06) without
changing what they compute. No file I/O, no matplotlib.
"""

from __future__ import annotations

import numpy as np

from .metrics_3d import loglog_slope


def bootstrap_slope_se(profiles, weights, R, fit_mask, n_boot: int, seed: int = 0) -> float:
    """SD of the log-log slope of Σ profiles / Σ weights over a fixed window when the rows (units) are resampled
    with replacement. profiles: (n_units, len R)."""
    profiles, weights = np.asarray(profiles, float), np.asarray(weights, float)
    fit_mask = np.asarray(fit_mask, bool)
    n = len(weights)
    if n < 2 or fit_mask.sum() < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    x = np.log(np.asarray(R, float)[fit_mask])
    slopes = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        w = weights[idx].sum()
        if w > 0:
            slopes[b] = loglog_slope(x, (profiles[idx].sum(0) / w)[fit_mask])
    return float(np.nanstd(slopes))


def bootstrap_fit_units(n, rg, unit, units, n_boot: int, seed: int = 0) -> float:
    """Unit bootstrap of D_f: resample whole units (replicas) and refit log N against log Rg on their pooled
    agglomerates. n, rg, unit: one entry per agglomerate."""
    n, rg, unit = np.asarray(n, float), np.asarray(rg, float), np.asarray(unit)
    units = list(units)
    if len(units) < 2 or len(n) < 3:
        return np.nan
    rows = {u: np.flatnonzero(unit == u) for u in units}
    rng = np.random.default_rng(seed)
    slopes = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = np.concatenate([rows[units[k]] for k in rng.integers(0, len(units), len(units))])
        if len(idx) >= 3 and len(np.unique(rg[idx])) > 1:
            slopes[b] = np.polyfit(np.log(rg[idx]), np.log(n[idx]), 1)[0]
    return float(np.nanstd(slopes))


def per_unit(profiles, weights, labels, unit_of: dict, units) -> tuple[np.ndarray, np.ndarray]:
    """Sum per-agglomerate profiles and weights over the agglomerates of each unit. Units without agglomerates
    keep zero rows (a replica without large agglomerates is a valid bootstrap draw)."""
    profiles = np.asarray(profiles, float)
    pos = {u: k for k, u in enumerate(units)}
    P = np.zeros((len(units), profiles.shape[1]))
    W = np.zeros(len(units))
    for row, w, g in zip(profiles, weights, labels):
        P[pos[unit_of[g]]] += row
        W[pos[unit_of[g]]] += w
    return P, W


def spread(values) -> tuple[float, float, int]:
    """(mean, SD, n) over the finite values (one per replica)."""
    v = np.array([x for x in values if np.isfinite(x)], float)
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan, int(len(v)))
