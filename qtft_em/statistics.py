"""Errors and comparisons: bootstrap over independent units, the spread over replicas, and the statistics of the SEM
pipeline.

The unit is what is independent: an agglomerate in one imaged volume (FIB-SEM), a replica of a simulation run (the
agglomerates of one box are not independent), a cell (SEM), a block of virtual sections (SEM of a simulation). Ported
from the HEK pipeline (notebook 06) and the SEM pipeline (notebooks 02a, 04a) without changing what they compute.
`s` is the SEM settings object (n_boot, n_perm, min_cells_for_stats). No file I/O, no matplotlib.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
from scipy.stats import rankdata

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
    """Unit bootstrap of D_f: resample whole units (replicas) and refit log R_g against log N on their pooled
    agglomerates (D_f = 1/slope). n, rg, unit: one entry per agglomerate."""
    n, rg, unit = np.asarray(n, float), np.asarray(rg, float), np.asarray(unit)
    units = list(units)
    if len(units) < 2 or len(n) < 3:
        return np.nan
    rows = {u: np.flatnonzero(unit == u) for u in units}
    rng = np.random.default_rng(seed)
    slopes = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = np.concatenate([rows[units[k]] for k in rng.integers(0, len(units), len(units))])
        if len(idx) >= 3 and len(np.unique(n[idx])) > 1:
            nu = np.polyfit(np.log(n[idx]), np.log(rg[idx]), 1)[0]          # R_g = a N^nu, D_f = 1/nu (fits.py)
            slopes[b] = 1 / nu if nu > 0 else np.nan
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


# ------------------------------------------------------------------------------------------------ SEM (02a, 04a)
def rng_for(seed: int, *parts) -> np.random.Generator:
    """Own random stream per test (e.g. round, measure, condition)."""
    return np.random.default_rng([seed, zlib.crc32("|".join(map(str, parts)).encode())])


def boot_median_ci(v, s, rng: np.random.Generator, B=None):
    """95 % interval of the median by resampling the values (NaN with fewer than s.min_cells_for_stats)."""
    B = s.n_boot if B is None else B
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < s.min_cells_for_stats:
        return np.nan, np.nan
    m = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def unit_ci(values, units, s, stat=np.median, B=2000, seed=0):
    """95 % interval of `stat` when whole units (cells, replicas, blocks of sections) are resampled (04a)."""
    v, u = np.asarray(values, float), np.asarray(units)
    ok = ~np.isnan(v)
    v, u = v[ok], u[ok]
    uu = np.unique(u)
    if len(uu) < s.min_cells_for_stats:
        return np.nan, np.nan
    idx = {k: np.flatnonzero(u == k) for k in uu}
    rng = np.random.default_rng(seed)
    bs = [stat(v[np.concatenate([idx[k] for k in rng.choice(uu, len(uu))])]) for _ in range(B)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def auc(a, b):
    """Probability that a value of a is larger than one of b (ties count 1/2)."""
    return ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b))


def compare(arm, ref, s, rng: np.random.Generator, B=None, P=None) -> dict:
    """Median difference and AUC with resampled 95 % intervals, permutation p (Mann-Whitney U)."""
    B = s.n_boot if B is None else B
    P = s.n_perm if P is None else P
    arm, ref = np.asarray(arm, float), np.asarray(ref, float)
    arm, ref = arm[~np.isnan(arm)], ref[~np.isnan(ref)]
    res = dict(n_arm=len(arm), n_ref=len(ref),
               median_diff=np.median(arm) - np.median(ref) if len(arm) and len(ref) else np.nan,
               auc=auc(arm, ref) if len(arm) and len(ref) else np.nan)
    if min(len(arm), len(ref)) < s.min_cells_for_stats:
        return {**res, "diff_lo": np.nan, "diff_hi": np.nan, "auc_lo": np.nan, "auc_hi": np.nan, "p": np.nan}
    ia = rng.integers(0, len(arm), (B, len(arm)))
    ir = rng.integers(0, len(ref), (B, len(ref)))
    diffs = np.median(arm[ia], axis=1) - np.median(ref[ir], axis=1)
    A, R = arm[ia], ref[ir]
    aucs = ((A[:, :, None] > R[:, None, :]).sum((1, 2)) + 0.5 * (A[:, :, None] == R[:, None, :]).sum((1, 2))) / (
        len(arm) * len(ref))
    pooled = np.concatenate([arm, ref])
    rk = rankdata(pooled)
    na, nr = len(arm), len(ref)
    u_obs = rk[:na].sum() - na * (na + 1) / 2
    perm = np.argsort(rng.random((P, na + nr)), axis=1)[:, :na]
    u_perm = rk[perm].sum(1) - na * (na + 1) / 2
    p = (1 + (np.abs(u_perm - na * nr / 2) >= abs(u_obs - na * nr / 2) - 1e-9).sum()) / (P + 1)
    return {**res, "diff_lo": np.percentile(diffs, 2.5), "diff_hi": np.percentile(diffs, 97.5),
            "auc_lo": np.percentile(aucs, 2.5), "auc_hi": np.percentile(aucs, 97.5), "p": p}


def holm(p):
    """Holm-adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    m, run = len(idx), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def wilson(k, n, z=1.96):
    """Wilson 95 % interval of a share k / n."""
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h
