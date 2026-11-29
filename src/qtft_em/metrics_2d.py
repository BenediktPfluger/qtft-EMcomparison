"""2D SEM metrics of Qt in fields of view (FOVs), the same functions for the SEM images and the virtual sections of a
simulation.

Ported from the SEM pipeline (notebook 02a and its module semmetrics.py) without changing what they compute. The
settings that 02a kept as notebook globals are one SemSettings object passed to every function, and random numbers
come from generators passed in (no module state).

| Function | Quantity |
|---|---|
| `link_pairs`, `groups_from_pairs` | agglomerates of one frame: linked groups (centres <= link, transitive), >= min_qt |
| `Window` | analysed area of one FOV: the frame minus rectangles counted in earlier FOVs (overlaps); edge correction |
| `point_metrics` | per frame: counted Qt and agglomerates, NN histogram, g(r) numerator / denominator, linking sweep |
| `fov_metrics` | point_metrics of the image and the mean of N_RANDOM random placements of the same number of Qt |
| `cluster_shape` | per agglomerate: R_g, max diameter, elongation, hull area, Qt area fraction, coordination, NN inside |
| `fractal_fit` | slope of log n against log R_g with a resampled 95 % interval |
| `boot_median_ci`, `compare`, `holm`, `wilson` | statistics of 02a |

Positions in nm, (x, y) in the image frame. No file I/O, no matplotlib.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import rankdata


@dataclass(frozen=True)
class SemSettings:
    """Settings of the SEM metrics (defaults of notebook 02a)."""
    link_nm: float = 75.0                       # agglomerate: linked groups ...
    min_qt: int = 5                             # ... with at least this many Qt
    link_sweep_nm: tuple = tuple(range(40, 125, 5))
    nn_max_nm: float = 400
    nn_bin_nm: float = 5
    gr_max_nm: float = 600
    gr_bin_nm: float = 20
    n_random: int = 20                          # random placements per FOV
    n_random_sweep: int = 5                     # ... of which used for the linking sweep
    min_dist_percentile: float = 1.0            # minimum centre distance of the random placement: this percentile
    d_min_nm: float | None = None               #   of the observed NN distances (set when the reference is built)
    edge_nm: float | None = None                # agglomerate touches the border: Qt centre within this (None = link)
    exclude_edge_clusters: bool = True          # border agglomerates: counted, not used for shape measures
    size_classes: tuple = ((5, 10), (11, 20), (21, None))
    fractal_min_clusters: int = 20
    fractal_min_size_range: float = 3
    min_fovs_per_cell: int = 1                  # 02a 'auto': 1 for a selection filtered on FOVs, else 3
    n_boot: int = 10000
    n_perm: int = 9999
    min_cells_for_stats: int = 5
    seed: int = 0
    image_width_px: int = 1024                  # analysed frame = image_width_px x data_bar_row pixels
    data_bar_row: int = 725

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def edge(self) -> float:
        return self.link_nm if self.edge_nm is None else self.edge_nm

    @property
    def nn_edges(self) -> np.ndarray:
        return np.arange(0, self.nn_max_nm + self.nn_bin_nm, self.nn_bin_nm)

    @property
    def gr_edges(self) -> np.ndarray:
        return np.arange(0, self.gr_max_nm + self.gr_bin_nm, self.gr_bin_nm)

    @property
    def gr_r(self) -> np.ndarray:
        e = self.gr_edges
        return 0.5 * (e[1:] + e[:-1])

    @property
    def sweep(self) -> np.ndarray:
        return np.array(self.link_sweep_nm, float)

    @property
    def rmax(self) -> float:
        return max(self.gr_max_nm, self.sweep.max(), self.link_nm)

    @property
    def size_class_names(self) -> list[str]:
        return [f"clusters_{lo}_{hi}" if hi else f"clusters_{lo}plus" for lo, hi in self.size_classes]


# ------------------------------------------------------------------------------------------------ agglomerates
def link_pairs(xy, rmax):
    """Index pairs within rmax and their distances."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    pr = cKDTree(xy).query_pairs(rmax, output_type="ndarray")
    d = np.hypot(*(xy[pr[:, 0]] - xy[pr[:, 1]]).T) if len(pr) else np.zeros(0)
    return pr, d


def groups_from_pairs(n, pr, d, link, min_qt):
    """Agglomerate label per point (-1 = not in one), numbered by decreasing size."""
    if n == 0:
        return np.zeros(0, int)
    keep = d <= link
    A = coo_matrix((np.ones(keep.sum()), (pr[keep, 0], pr[keep, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    size = np.bincount(lab)
    lab = np.where(size[lab] >= min_qt, lab, -1)
    order = pd.Series(lab[lab >= 0]).value_counts().index
    remap = {c: i for i, c in enumerate(order)}
    return np.array([remap.get(c, -1) for c in lab])


def partition(labels) -> set:
    """The agglomerates of a label array as a set of member sets (to compare two labellings)."""
    labels = np.asarray(labels)
    return {frozenset(np.flatnonzero(labels == c)) for c in set(labels.tolist()) - {-1}}


# ------------------------------------------------------------------------------------------------ window
class Window:
    """Frame W x H (nm) of one FOV minus rectangles owned by earlier FOVs.

    owned(xy): which positions are counted in this FOV; overlap(dx, dy): area of {a owned: a + (dx, dy) in frame},
    the edge correction of the pair correlation for reference points in the owned area and partners anywhere in the
    frame."""

    def __init__(self, W, H, px, rects_px=()):
        self.W, self.H, self.px = W, H, px
        self.rects = [(u0 * px, v0 * px, u1 * px, v1 * px) for u0, v0, u1, v1, *_ in rects_px]
        self.foreign = 0.0
        if self.rects:
            nx, ny = int(round(W / px)), int(round(H / px))
            yy, xx = (np.mgrid[0:ny, 0:nx] + 0.5) * px
            U = ~self.owned(np.c_[xx.ravel(), yy.ravel()]).reshape(ny, nx)
            self.S = np.zeros((ny + 1, nx + 1))
            self.S[1:, 1:] = U.cumsum(0).cumsum(1)                     # integral image (pixels)
            self.foreign = U.sum() * px * px
        self.area = W * H - self.foreign

    def owned(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        m = np.ones(len(xy), bool)
        for x0, y0, x1, y1 in self.rects:
            m &= ~((xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1))
        return m

    def overlap(self, dx, dy):
        base = (self.W - np.abs(dx)) * (self.H - np.abs(dy))
        if not self.rects:
            return base
        ny, nx = self.S.shape[0] - 1, self.S.shape[1] - 1
        i0 = np.clip(np.round(np.maximum(0, -dx) / self.px).astype(int), 0, nx)
        i1 = np.clip(np.round(np.minimum(self.W, self.W - dx) / self.px).astype(int), 0, nx)
        j0 = np.clip(np.round(np.maximum(0, -dy) / self.px).astype(int), 0, ny)
        j1 = np.clip(np.round(np.minimum(self.H, self.H - dy) / self.px).astype(int), 0, ny)
        f = self.S[j1, i1] - self.S[j0, i1] - self.S[j1, i0] + self.S[j0, i0]
        return np.maximum(base - f * self.px * self.px, 1e-9)


# ------------------------------------------------------------------------------------------------ per FOV
def random_points(n, W, H, dmin, rng, max_tries=200000):
    """n points uniformly in [0, W] x [0, H] with a minimum distance dmin (sequential rejection)."""
    pts = np.empty((n, 2))
    m = tries = 0
    while m < n:
        c = rng.uniform((0, 0), (W, H), size=(max(16, 2 * (n - m)), 2))
        for p in c:
            tries += 1
            if m == 0 or np.min(np.hypot(*(pts[:m] - p).T)) >= dmin:
                pts[m] = p
                m += 1
                if m == n:
                    break
        if tries > max_tries:
            raise RuntimeError(f"could not place {n} points with minimum distance {dmin} nm")
    return pts


def point_metrics(xy, win: Window, s: SemSettings, sweep=True, own=None) -> dict:
    """All measures of one frame. xy: ALL Qt centres of the image (nm); win: which part is counted here.
    Counted: Qt whose centre is owned; agglomerates (found on all Qt) whose centroid is owned. Neighbours (NN, g(r),
    agglomerate membership) may be any Qt of the image."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    n_all = len(xy)
    if own is None:
        own = win.owned(xy) if n_all else np.zeros(0, bool)
    own = np.asarray(own, bool)
    pr, d = link_pairs(xy, s.rmax)
    lab = groups_from_pairs(n_all, pr, d, s.link_nm, s.min_qt)
    counted = [c for c in range(lab.max() + 1 if (lab >= 0).any() else 0) if win.owned(xy[lab == c].mean(0))[0]]
    sizes = np.array([(lab == c).sum() for c in counted], int)
    out = dict(n=int(own.sum()), n_all=n_all, n_clusters=len(counted), n_in_clusters=int(((lab >= 0) & own).sum()),
               sizes=sizes, labels=lab, owned=own)
    nn = cKDTree(xy).query(xy[own], k=2)[0][:, 1] if n_all > 1 and own.any() else np.zeros(0)
    out["nn_hist"] = np.histogram(nn, s.nn_edges)[0]
    out["nn_le_link"] = int((nn <= s.link_nm).sum())
    # pair correlation: reference Qt = counted (owned), partners = any other Qt of the image; edge correction = area of
    # {a owned : a + d in frame} (translation correction; = (W-|dx|)(H-|dy|) without overlaps)
    gr_r = s.gr_r
    S = np.zeros(len(gr_r))
    if len(pr):
        i, j = pr[:, 0], pr[:, 1]
        keep = d < s.gr_max_nm
        i, j, dd = i[keep], j[keep], d[keep]
        dxy = xy[j] - xy[i]
        dist = np.concatenate([dd[own[i]], dd[own[j]]])                    # ordered pairs (ref, partner)
        disp = np.concatenate([dxy[own[i]], -dxy[own[j]]])
        w = 1.0 / win.overlap(disp[:, 0], disp[:, 1])
        S = (np.histogram(dist, s.gr_edges, weights=w)[0] * win.area * (win.W * win.H)
             / (2 * np.pi * gr_r * s.gr_bin_nm))
    out["gr_num"] = S            # g(r) of the frame = gr_num / gr_den; several frames: sums of both
    out["gr_den"] = int(own.sum()) * (n_all - 1)
    if sweep:
        out["sweep_in"] = np.array([((groups_from_pairs(n_all, pr, d, L, s.min_qt) >= 0) & own).sum()
                                    for L in s.sweep])
    return out


def rng_of_key(key: str, seed: int) -> np.random.Generator:
    """Random stream of one FOV: seeded by the seed and the image key (as 02a)."""
    return np.random.default_rng([seed, int(hashlib.md5(key.encode()).hexdigest()[:8], 16)])


def fov_metrics(key, xy, win: Window, W, H, s: SemSettings, own=None) -> dict:
    """Observed metrics of one FOV and the mean of s.n_random random placements of the same number of Qt in the whole
    frame, counted with the same window (the dict 02a cached per FOV)."""
    if s.d_min_nm is None:
        raise ValueError("SemSettings.d_min_nm is not set")
    n_sw = min(s.n_random_sweep, s.n_random)
    obs = point_metrics(xy, win, s, own=own)
    rng = rng_of_key(key, s.seed)
    rnd = [point_metrics(random_points(len(xy), W, H, s.d_min_nm, rng), win, s, sweep=j < n_sw)
           for j in range(s.n_random)]

    def mean(k, sl, shape=()):
        return np.mean([q[k] for q in rnd[sl]], axis=0) if rnd[sl] else np.full(shape, np.nan)

    return dict(obs=obs,
                rnd_n_clusters=mean("n_clusters", slice(None)),
                rnd_n_in_clusters=mean("n_in_clusters", slice(None)),
                rnd_nn_hist=mean("nn_hist", slice(None), len(s.nn_edges) - 1),
                rnd_nn_le_link=mean("nn_le_link", slice(None)),
                rnd_gr_num=mean("gr_num", slice(None), len(s.gr_r)),
                rnd_sweep_in=mean("sweep_in", slice(0, n_sw), len(s.sweep)))


def size_class_counts(sizes, s: SemSettings) -> list[int]:
    sizes = np.asarray(sizes)
    return [int(((sizes >= lo) & ((sizes <= hi) if hi else True)).sum()) for lo, hi in s.size_classes]


def d_min_from_nn(nn_owned, percentile: float) -> float:
    """Minimum centre distance of the random placement: a percentile of the observed NN distances."""
    return float(np.percentile(np.asarray(nn_owned, float), percentile))


# ------------------------------------------------------------------------------------------------ shapes
def hull_area_perimeter(xy):
    """Area and perimeter of the convex hull of the centres (collinear points: area 0, perimeter 2 x length)."""
    xy = np.asarray(xy, float)
    if len(xy) < 3:
        L = np.hypot(*(xy.max(0) - xy.min(0))) if len(xy) else 0.0
        return 0.0, 2 * L
    try:
        h = ConvexHull(xy)
        return float(h.volume), float(h.area)                       # 2D: volume = area, area = perimeter
    except Exception:
        return 0.0, 2 * float(pdist(xy).max())


def cluster_shape(xy, diam, W=None, H=None, link=75.0, edge_nm=None) -> dict:
    """Shape measures of ONE agglomerate. xy: (n, 2) centres (nm); diam: Qt diameters (nm, array or scalar);
    W, H: frame size (nm) for the border test (centre within edge_nm, default link, of a frame side)."""
    xy = np.asarray(xy, float)
    n = len(xy)
    diam = np.broadcast_to(np.asarray(diam, float), (n,))
    edge_nm = link if edge_nm is None else edge_nm
    c = xy.mean(0)
    dxy = xy - c
    rg = float(np.sqrt((dxy ** 2).sum(1).mean()))
    ev = np.sort(np.linalg.eigvalsh(dxy.T @ dxy / n))[::-1]
    elong = float(np.sqrt(ev[0] / ev[1])) if ev[1] > 1e-9 else np.inf
    dmax_c = float(pdist(xy).max()) if n > 1 else 0.0
    r_mean = float(diam.mean() / 2)
    A_h, P_h = hull_area_perimeter(xy)
    A_env = A_h + P_h * r_mean + np.pi * r_mean ** 2              # hull grown by the mean Qt radius (Steiner)
    A_qt = float((np.pi * diam ** 2 / 4).sum())
    tree = cKDTree(xy)
    nb = np.array([len(x) - 1 for x in tree.query_ball_point(xy, link)])
    nn_in = tree.query(xy, k=2)[0][:, 1] if n > 1 else np.full(n, np.nan)
    touches = bool(W is not None and H is not None and
                   ((xy[:, 0] < edge_nm) | (xy[:, 0] > W - edge_nm) | (xy[:, 1] < edge_nm)
                    | (xy[:, 1] > H - edge_nm)).any())
    return dict(n_qt=n, rg_nm=rg, max_diameter_nm=dmax_c + float(diam.mean()), elongation=elong,
                hull_area_um2=A_env / 1e6, qt_area_fraction=A_qt / A_env, qt_per_um2_inside=n / (A_env / 1e6),
                coordination=float(nb.mean()), intra_nn_nm=float(np.nanmean(nn_in)), mean_qt_diam_nm=float(diam.mean()),
                centroid_x_nm=float(c[0]), centroid_y_nm=float(c[1]), touches_edge=touches)


def clusters_of_points(xy, diam, W, H, s: SemSettings):
    """Agglomerate labels and a list of shape dicts, for one frame."""
    xy = np.asarray(xy, float)
    pr, d = link_pairs(xy, s.link_nm)
    lab = groups_from_pairs(len(xy), pr, d, s.link_nm, s.min_qt)
    out = []
    for cl in range(lab.max() + 1 if len(lab) and lab.max() >= 0 else 0):
        m = lab == cl
        out.append(dict(cluster=cl, **cluster_shape(xy[m], np.asarray(diam)[m], W, H, s.link_nm, s.edge)))
    return lab, out


def near_outer_border(xy, frames, edge):
    """True for points within `edge` of the outer border of the union of the frames (x0, y0, x1, y1); borders that
    continue into another frame of an overlap group do not count."""
    xy = np.asarray(xy, float)

    def inside(p):
        m = np.zeros(len(p), bool)
        for x0, y0, x1, y1 in frames:
            m |= (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        return m

    out = np.zeros(len(xy), bool)
    for dd in ((edge, 0), (-edge, 0), (0, edge), (0, -edge)):
        out |= ~inside(xy + dd)
    return out


def fractal_fit(d: pd.DataFrame, s: SemSettings, rng: np.random.Generator, unit: str = "cell_id") -> dict:
    """Slope of log(n) on log(R_g); 95 % interval from resampling units (cells; simulation: blocks of sections)."""
    out = dict(n_clusters=len(d), n_cells=d[unit].nunique(), df=np.nan, intercept=np.nan, df_lo=np.nan, df_hi=np.nan)
    d = d[d.rg_nm > 0]
    if len(d) < s.fractal_min_clusters or d.n_qt.max() < s.fractal_min_size_range * d.n_qt.min():
        return out
    x, y = np.log(d.rg_nm.to_numpy()), np.log(d.n_qt.to_numpy())
    out["df"], out["intercept"] = np.polyfit(x, y, 1)
    cells = d[unit].to_numpy()
    uc = np.unique(cells)
    if len(uc) >= s.min_cells_for_stats:
        idx = {u: np.flatnonzero(cells == u) for u in uc}
        sl = []
        for _ in range(2000):
            ii = np.concatenate([idx[u] for u in rng.choice(uc, len(uc))])
            if len(np.unique(x[ii])) > 1:
                sl.append(np.polyfit(x[ii], y[ii], 1)[0])
        out["df_lo"], out["df_hi"] = np.percentile(sl, [2.5, 97.5])
    return out


# ------------------------------------------------------------------------------------------------ statistics
def rng_for(seed: int, *parts) -> np.random.Generator:
    """Own random stream per test (e.g. round, measure, condition)."""
    return np.random.default_rng([seed, zlib.crc32("|".join(map(str, parts)).encode())])


def boot_median_ci(v, s: SemSettings, rng: np.random.Generator, B=None):
    """95 % interval of the median by resampling the values (NaN with fewer than min_cells_for_stats)."""
    B = s.n_boot if B is None else B
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < s.min_cells_for_stats:
        return np.nan, np.nan
    m = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def auc(a, b):
    """Probability that a value of a is larger than one of b (ties count 1/2)."""
    return ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b))


def compare(arm, ref, s: SemSettings, rng: np.random.Generator, B=None, P=None) -> dict:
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
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h
