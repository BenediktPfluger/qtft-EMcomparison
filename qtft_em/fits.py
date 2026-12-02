"""Trend fits shared by the FIB-SEM and SEM analyses (no matplotlib, no file I/O).

| function | what |
|---|---|
| `power_fit` | y = a x^b by least squares on log y against log x (x exact, scatter in y) |
| `resampled` | 95 % interval and SD of a statistic when whole units (replicas, cells) or single rows are resampled |
| `powerlaw_tail` | discrete power law P(k) ∝ k^-tau from k_min on: maximum likelihood, k_min by the smallest KS distance |
| `plateau_window` | the fit window of a log-log curve: the widest stretch within limits (≥ a minimum span in R) where its local slope is flat |

The radius of gyration grows as R_g = a N^nu (N exact, R_g scattered), so nu is fitted on log R_g against log N
and D_f = 1/nu; fitting log N against log R_g instead biases D_f low (regression dilution).
"""

from __future__ import annotations

import numpy as np

BOOT = 1000                      # resamples of the intervals
MIN_TAIL = 10                    # agglomerates in the tail of a power-law fit
MIN_TAIL_SPAN = 3.0              # the tail must span at least this factor in size (largest / k_min)
TAIL_SCAN = 25                   # k_min candidates tried (the smallest sizes present)


def power_fit(x, y) -> tuple[float, float, float]:
    """(b, ln a, SE of b) of y = a x^b, least squares on log y against log x; all NaN with < 2 distinct x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    lx, ly = np.log(x[ok]), np.log(y[ok])
    if len(np.unique(lx)) < 2:
        return np.nan, np.nan, np.nan
    if len(lx) == 2:
        b, c = np.polyfit(lx, ly, 1)
        return float(b), float(c), np.nan
    (b, c), cov = np.polyfit(lx, ly, 1, cov=True)
    return float(b), float(c), float(np.sqrt(cov[0, 0]))


def resampled(stat, n_rows: int, units=None, n_boot: int = BOOT, seed: int = 0) -> tuple[float, float, float]:
    """(2.5 %, 97.5 %, SD) of stat(indices) over resamples: of whole units (units: one label per row; needs ≥ 2
    units) or, with units=None, of single rows. NaN if no resample gives a finite value."""
    rng = np.random.default_rng(seed)
    if units is not None:
        units = np.asarray(units)
        uniq = np.unique(units)
        if len(uniq) < 2:
            return np.nan, np.nan, np.nan
        rows = {u: np.flatnonzero(units == u) for u in uniq}
        draw = lambda: np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq))])   # noqa: E731
    else:
        if n_rows < 3:
            return np.nan, np.nan, np.nan
        draw = lambda: rng.integers(0, n_rows, n_rows)                                     # noqa: E731
    v = np.array([stat(draw()) for _ in range(n_boot)], float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(v, ddof=1))


# ------------------------------------------------------------------------------------------------ size tail
def _tau_mle(k: np.ndarray, kmin: int) -> float:
    """Maximum-likelihood exponent of P(k) = k^-tau / zeta(tau, kmin), k >= kmin integers."""
    from scipy.optimize import minimize_scalar
    from scipy.special import zeta
    s = np.log(k).sum()
    n = len(k)
    nll = lambda t: n * np.log(zeta(t, kmin)) + t * s                                       # noqa: E731
    r = minimize_scalar(nll, bounds=(1.01, 15.0), method="bounded")
    return float(r.x)


def _ks(k: np.ndarray, kmin: int, tau: float) -> float:
    """KS distance between the empirical and the fitted CCDF of the tail."""
    from scipy.special import zeta
    k = np.sort(k)
    u = np.unique(k)
    emp = 1 - np.searchsorted(k, u, side="left") / len(k)          # P(K >= u)
    fit = zeta(tau, u) / zeta(tau, kmin)
    return float(np.max(np.abs(emp - fit)))


def powerlaw_tail(sizes, min_tail: int = MIN_TAIL, min_span: float = MIN_TAIL_SPAN) -> dict:
    """Discrete power law P(k) ∝ k^-tau for k >= k_min (Clauset, Shalizi and Newman 2009): tau by maximum
    likelihood, k_min the candidate with the smallest KS distance among those leaving >= min_tail sizes that span
    at least min_span (largest / k_min; a shorter tail has no power law to fit). Returns dict(tau, kmin, n_tail,
    ks); tau NaN if no candidate is possible."""
    k = np.asarray(sizes, float)
    k = np.round(k[np.isfinite(k) & (k >= 1)]).astype(int)
    best = dict(tau=np.nan, kmin=None, n_tail=0, ks=np.nan)
    for kmin in np.unique(k)[:TAIL_SCAN]:
        tail = k[k >= kmin]
        if len(tail) < min_tail or len(np.unique(tail)) < 2 or tail.max() < min_span * kmin:
            break
        tau = _tau_mle(tail, int(kmin))
        d = _ks(tail, int(kmin), tau)
        if not np.isfinite(best["ks"]) or d < best["ks"]:
            best = dict(tau=tau, kmin=int(kmin), n_tail=int(len(tail)), ks=d)
    return best


def tail_ccdf(kmin: int, tau: float, k_max: float, fraction_at_kmin: float) -> tuple[np.ndarray, np.ndarray]:
    """The fitted tail as fraction of all agglomerates with >= k (for drawing over the empirical CCDF)."""
    from scipy.special import zeta
    k = np.unique(np.round(np.geomspace(kmin, max(kmin + 1, k_max), 40)))
    return k, fraction_at_kmin * zeta(tau, k) / zeta(tau, kmin)


# ------------------------------------------------------------------------------------------------ fit windows
def plateau_window(R, local_slope, lo_nm: float, hi_nm: float, min_span: float, tol: float):
    """Fit window (i0, i1) of a log-log curve on the grid R, or None: among the points with lo_nm <= R <= hi_nm and
    a finite local slope, the run of consecutive points spanning at least min_span in R (R[i1] / R[i0]) whose local
    slopes all lie within ±tol of the run's median; of those the widest (ties: the smallest spread of the slope).
    The span, not the number of points, is required: a finer grid adds points but no scale range."""
    R, s = np.asarray(R, float), np.asarray(local_slope, float)
    ok = np.flatnonzero((R >= lo_nm) & (R <= hi_nm) & np.isfinite(s))
    if len(ok) < 2:
        return None
    best, key = None, None
    for run in np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1):
        for a in range(len(run)):
            for b in range(len(run) - 1, a, -1):
                if R[run[b]] / R[run[a]] < min_span:
                    break
                seg = s[run[a]:run[b] + 1]
                if np.all(np.abs(seg - np.median(seg)) <= tol):
                    k = (R[run[b]] / R[run[a]], -float(np.std(seg)))
                    if key is None or k > key:
                        best, key = (int(run[a]), int(run[b])), k
                    break
    return best
