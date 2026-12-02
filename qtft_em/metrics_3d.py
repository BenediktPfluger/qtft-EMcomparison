"""3D metrics of cages and agglomerates (FIB-SEM modes), the same functions for experiment and simulation.

Ported from the HEK pipeline (notebook 06_analyse_cluster_structure) without changing what they compute; only
the names follow this package (agglomerate instead of cluster, `neighbours_within_radius` for N(R),
`volume_within_radius` for M(R)). Positions in nm, axes (z, y, x).

| Function | Quantity |
|---|---|
| `agglomeration_summary` | counts, share of cages agglomerated / isolated, largest agglomerate |
| `size_distribution` | number of agglomerates per size |
| `nearest_neighbour` | distance of every cage to the nearest other cage (all cages; minimum image in a box) |
| `agglomerate_table` | per agglomerate: size, centre, extent, NN inside, Rg, gyration tensor (κ², axis ratios) |
| `packing_fraction` | particle volume / convex hull around the particles |
| `fit_rg` | ensemble fractal dimension D_f from N ∝ Rg^D_f |
| `pair_correlation` | g(r) inside agglomerates, pooled, density = N / hull volume of the centres |
| `neighbours_within_radius` | ⟨N(R)⟩: other cage centres within R of a cage centre (slope d_n) |
| `volume_within_radius` | ⟨M(R)⟩: occupied volume within R of a cage centre (slope d_m) |

Pure functions: arrays in, numbers / tables out. No file I/O, no matplotlib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree

from .agglomerates import _as_points, _box

# size thresholds (cages per agglomerate) of the legacy analysis
NN_MIN = 6              # nearest neighbours inside an agglomerate
SHAPE_MIN = 10          # gyration-tensor shape (κ², axis ratios)
LARGE_MIN = 10          # packing, g(r), neighbours / volume within radius
DF_MIN_N = 10           # agglomerates entering the D_f fit
MIN_FIT_LEN = 6         # minimum datapoints in a fit window of the within-radius curves


# ------------------------------------------------------------------------------------------------ cages
def groups_of(points, labels) -> dict[int, np.ndarray]:
    """{label: member positions (m, 3)} for every label > 0, in label order."""
    P = _as_points(points)
    lab = np.asarray(labels)
    return {int(g): P[lab == g] for g in np.unique(lab) if g > 0}


def agglomeration_summary(groups: pd.DataFrame) -> dict:
    """Counts and shares from the table of `agglomerates.linked_groups`."""
    n = len(groups)
    agg = groups.loc[groups["agglomerated"], "agglomerate"]
    sizes = agg.value_counts()
    small = (~groups["agglomerated"]) & (~groups["isolated"])
    return {
        "n_qt": int(n),
        "n_agglomerates": int(len(sizes)),
        "frac_agglomerated": float(groups["agglomerated"].mean()) if n else np.nan,
        "frac_isolated": float(groups["isolated"].mean()) if n else np.nan,
        "frac_small_groups": float(small.mean()) if n else np.nan,   # in linked groups below the minimum size
        "largest_agglomerate_qt": int(sizes.max()) if len(sizes) else 0,
        "mean_agglomerate_qt": float(sizes.mean()) if len(sizes) else np.nan,
        "median_agglomerate_qt": float(sizes.median()) if len(sizes) else np.nan,
    }


def size_distribution(sizes) -> pd.DataFrame:
    """Number of agglomerates with exactly n cages, and the cumulative count."""
    s = pd.Series(np.asarray(sizes, int))
    out = s.value_counts().sort_index().rename_axis("n_qt").reset_index(name="n_agglomerates")
    out["cumulative_agglomerates"] = out["n_agglomerates"].cumsum()
    return out


def nearest_neighbour(points, box=None) -> np.ndarray:
    """Distance (nm) of every cage to the nearest other cage; minimum image in a periodic box."""
    P = _as_points(points)
    if len(P) < 2:
        return np.full(len(P), np.nan)
    L = _box(box, P)
    tree = cKDTree(P, boxsize=L) if L is not None else cKDTree(P)
    return tree.query(P, k=2)[0][:, 1]


# ------------------------------------------------------------------------------------------------ agglomerates
def gyration(X) -> tuple[float, float, float, float, np.ndarray]:
    """Gyration tensor of equal-weight points X (m, 3) in nm.

    Returns Rg, κ² (relative shape anisotropy, 0 = sphere, 1 = line), b/a, c/a and the eigenvalues
    λ1 ≥ λ2 ≥ λ3 (nm²). Rg = √(λ1 + λ2 + λ3) = root-mean-square distance from the centroid.
    """
    X = np.asarray(X, float)
    Xc = X - X.mean(0)
    S = (Xc.T @ Xc) / len(Xc)
    lam = np.clip(np.sort(np.linalg.eigvalsh(S))[::-1], 0.0, None)
    tr = lam.sum()
    Rg = float(np.sqrt(tr))
    kappa2 = float(1 - 3 * (lam[0] * lam[1] + lam[1] * lam[2] + lam[0] * lam[2]) / tr**2) if tr > 0 else 0.0
    ba = float(np.sqrt(lam[1] / lam[0])) if lam[0] > 0 else np.nan
    ca = float(np.sqrt(lam[2] / lam[0])) if lam[0] > 0 else np.nan
    return Rg, kappa2, ba, ca, lam


def nn_within(groups: dict[int, np.ndarray], min_n: int = NN_MIN) -> dict[int, np.ndarray]:
    """Nearest-neighbour distances inside every agglomerate with at least min_n cages."""
    out = {}
    for g, P in groups.items():
        if len(P) >= min_n:
            out[g] = cKDTree(P).query(P, k=2)[0][:, 1]
    return out


def agglomerate_table(groups: dict[int, np.ndarray], nn_min: int = NN_MIN, shape_min: int = SHAPE_MIN) -> pd.DataFrame:
    """One row per agglomerate: n_qt, centre and extent (nm), NN inside (mean, median, SD; n >= nn_min),
    Rg (n >= 2), κ², axis ratios and eigenvalues (n >= shape_min). Positions must be unwrapped."""
    ids = list(groups)
    t = pd.DataFrame(index=pd.Index(ids, name="agglomerate"))
    t["n_qt"] = [len(groups[g]) for g in ids]
    for i, a in enumerate("zyx"):
        t[f"center_{a}_nm"] = [groups[g][:, i].mean() for g in ids]
    for i, a in enumerate("zyx"):
        t[f"extent_{a}_nm"] = [np.ptp(groups[g][:, i]) for g in ids]
    cols = ["nn_mean_nm", "nn_median_nm", "nn_std_nm", "Rg_nm", "kappa2", "axis_ba", "axis_ca",
            "lambda1_nm2", "lambda2_nm2", "lambda3_nm2"]
    for c in cols:
        t[c] = np.nan
    for g, nn in nn_within(groups, nn_min).items():
        t.loc[g, ["nn_mean_nm", "nn_median_nm", "nn_std_nm"]] = [nn.mean(), np.median(nn), nn.std()]
    for g in ids:
        P = groups[g]
        if len(P) < 2:
            continue
        Rg, k2, ba, ca, lam = gyration(P)
        t.loc[g, "Rg_nm"] = Rg
        if len(P) >= shape_min:
            t.loc[g, cols[4:]] = [k2, ba, ca, *lam]
    return t


# ------------------------------------------------------------------------------------------------ packing
def envelope_points(P, radii, n_dirs: int = 64) -> np.ndarray:
    """Points on the surface of every particle (centre + r × direction, Fibonacci directions): their convex hull
    is the hull of the particles, not of their centres."""
    i = np.arange(n_dirs) + 0.5
    phi = np.arccos(1 - 2 * i / n_dirs)
    th = np.pi * (1 + 5**0.5) * i
    dirs = np.c_[np.cos(phi), np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th)]
    P = np.asarray(P, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(P),))
    return (P[:, None, :] + radii[:, None, None] * dirs[None]).reshape(-1, 3)


def packing_fraction(P, radii) -> tuple[float, float, float]:
    """(hull volume of the centres, hull volume around the particles, packing fraction) in nm³ / 1.

    Particle volume = Σ 4/3 π r³; packing = particle volume / hull around the particles. NaN for a degenerate
    (flat) agglomerate."""
    P = np.asarray(P, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(P),))
    try:
        v_centres = float(ConvexHull(P).volume)
    except Exception:
        return np.nan, np.nan, np.nan
    v_env = float(ConvexHull(envelope_points(P, radii)).volume)
    v_part = float((4 / 3 * np.pi * radii**3).sum())
    return v_centres, v_env, v_part / v_env


# ------------------------------------------------------------------------------------------------ Rg vs N
def fit_rg(n, rg) -> tuple[float, float, float]:
    """Fractal dimension from R_g = a N^nu, fitted on log R_g against log N (N exact, the scatter in R_g; fits.py):
    (D_f = 1/nu, c0 with N = e^c0 R_g^D_f, SE of D_f = SE(nu)/nu²); SE NaN with 2 points, all NaN with fewer."""
    from .fits import power_fit
    n, rg = np.asarray(n, float), np.asarray(rg, float)
    if len(n) < 2:
        return np.nan, np.nan, np.nan
    nu, b, se = power_fit(n, rg)
    if not np.isfinite(nu) or nu <= 0:
        return np.nan, np.nan, np.nan
    return float(1 / nu), float(-b / nu), float(se / nu**2) if np.isfinite(se) else np.nan


# ------------------------------------------------------------------------------------------------ homogeneity
def radius_grid(r_min_nm: float, r_max_nm: float, n: int) -> np.ndarray:
    """Log-spaced radii for the within-radius curves."""
    return np.logspace(np.log10(r_min_nm), np.log10(r_max_nm), n)


def pair_correlation(groups: dict[int, np.ndarray], hull_volumes: dict[int, float], edges) -> tuple:
    """g(r) inside agglomerates, pooled: observed and expected ordered pair counts summed over the agglomerates,
    then divided. Expected pairs in a shell for N centres in hull volume V: N(N-1)/V × shell volume.

    Returns (bin centres, g, observed per agglomerate (k, bins), expected per agglomerate (k, bins), labels).
    """
    edges = np.asarray(edges, float)
    mid = 0.5 * (edges[:-1] + edges[1:])
    shell = 4 / 3 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    ids = [g for g in groups if g in hull_volumes]
    obs = np.zeros((len(ids), len(mid)))
    exp = np.zeros((len(ids), len(mid)))
    for k, g in enumerate(ids):
        P = groups[g]
        N, tree = len(P), cKDTree(P)
        obs[k] = np.diff(tree.count_neighbors(tree, edges))
        exp[k] = N * (N - 1) / hull_volumes[g] * shell
    o, e = obs.sum(0), exp.sum(0)
    gr = np.divide(o, e, out=np.full(len(mid), np.nan), where=e > 0)
    return mid, gr, obs, exp, ids


def neighbours_within_radius(groups: dict[int, np.ndarray], R) -> tuple[np.ndarray, np.ndarray, list]:
    """Per agglomerate: number of (centre, other centre) pairs within R, summed over its centres, and the number
    of centres (weights). ⟨N(R)⟩ = Σ profiles / Σ weights. Returns (profiles (k, len R), weights, labels)."""
    R = np.asarray(R, float)
    ids = list(groups)
    prof = np.array([cKDTree(groups[g]).count_neighbors(cKDTree(groups[g]), R) - len(groups[g]) for g in ids],
                    float).reshape(len(ids), len(R))
    return prof, np.array([len(groups[g]) for g in ids], float), ids


def volume_within_radius(groups: dict[int, np.ndarray], voxels: dict[int, np.ndarray], R,
                         volume_per_voxel_nm3: float) -> tuple[np.ndarray, np.ndarray, list]:
    """Per agglomerate: occupied voxels within R of each centre, summed over its centres, × volume per voxel;
    weights = number of centres. ⟨M(R)⟩ = Σ profiles / Σ weights (nm³). Only agglomerates with voxels.
    `voxels[g]` are voxel positions (nm) in the frame of the centres; thinned voxels need a larger volume each."""
    R = np.asarray(R, float)
    ids = [g for g in groups if voxels.get(g) is not None and len(voxels[g])]
    prof = np.array([cKDTree(groups[g]).count_neighbors(cKDTree(voxels[g]), R) for g in ids],
                    float).reshape(len(ids), len(R)) * volume_per_voxel_nm3
    return prof, np.array([len(groups[g]) for g in ids], float), ids


def sphere_offsets(r_nm: float, voxel_nm: float) -> np.ndarray:
    """Integer voxel offsets (k, 3) of a ball of radius r_nm."""
    r_vox = r_nm / voxel_nm
    rr = int(np.ceil(r_vox))
    g = np.mgrid[-rr:rr + 1, -rr:rr + 1, -rr:rr + 1].reshape(3, -1).T
    return g[(g**2).sum(1) <= r_vox**2]


def sphere_union_voxels(P, r_nm: float, voxel_nm: float) -> np.ndarray:
    """Voxel indices (unique, int) of the union of spheres of radius r_nm centred at P (nm). Voxel i sits at
    i × voxel_nm, the convention of the FIB-SEM centroids (z_nm = z_vox × 4)."""
    centre = np.round(np.asarray(P, float) / voxel_nm).astype(np.int64)
    offs = sphere_offsets(r_nm, voxel_nm)
    return np.unique((centre[:, None, :] + offs[None]).reshape(-1, 3), axis=0)


# ------------------------------------------------------------------------------------------------ slopes
def loglog_slope(log_x, y) -> float:
    """Slope of log(y) against log_x over finite, positive y."""
    y = np.asarray(y, float)
    good = np.isfinite(y) & (y > 0)
    if good.sum() < 2:
        return np.nan
    return float(np.polyfit(np.asarray(log_x)[good], np.log(y[good]), 1)[0])


def local_slope(curve, R) -> np.ndarray:
    """d log(curve) / d log R."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.gradient(np.log(np.asarray(curve, float)), np.log(np.asarray(R, float)))


def fit_window(n_points: int, window) -> tuple[np.ndarray, int, int]:
    """Boolean mask of a fit window given as datapoint indices (i0, i1), both inclusive, clipped to the grid;
    all points if fewer than 2 remain."""
    i0, i1 = max(0, int(window[0])), min(n_points - 1, int(window[1]))
    mask = np.zeros(n_points, bool)
    mask[i0:i1 + 1] = True
    if mask.sum() < 2:
        mask[:] = True
        i0, i1 = 0, n_points - 1
    return mask, i0, i1


def slope_vs_start(curve, R, i1: int, starts, min_len: int = MIN_FIT_LEN) -> np.ndarray:
    """Window diagnostic: fitted slope for each start index, end fixed at i1."""
    lx = np.log(np.asarray(R, float))
    curve = np.asarray(curve, float)
    out = np.full(len(starts), np.nan)
    for k, s0 in enumerate(starts):
        m = np.zeros(len(lx), bool)
        m[s0:i1 + 1] = True
        if m.sum() >= min_len:
            out[k] = loglog_slope(lx, np.where(m, curve, np.nan))
    return out


def window_systematic(starts, slopes, chosen: int, jitter: int) -> float:
    """SD of the slopes for start indices within ±jitter of the chosen start."""
    slopes = np.asarray(slopes, float)
    m = (np.abs(np.asarray(starts) - chosen) <= jitter) & np.isfinite(slopes)
    return float(np.std(slopes[m])) if m.sum() >= 2 else np.nan
