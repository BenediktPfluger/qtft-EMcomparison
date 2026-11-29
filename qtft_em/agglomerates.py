"""Agglomerates from cage centres: linked groups, the same rule for experiment and simulation.

Two cages are linked if their centres are at most `link_nm` apart; linked groups are the connected components of
these links (transitive). A component with at least `min_qt` cages is an **agglomerate**; the other cages are
*not agglomerated* (a component of one cage is *isolated*). Defaults: 75 nm, 5 Qt, in every mode.

Positions are in nm, axes (z, y, x). In a periodic box (simulation) the links use the minimum image (`box` = box
lengths, positions in [0, L)); `unwrap_groups` then puts every component together across the periodic faces and
flags components that wrap around the box (percolating). `touches_border` flags components that reach the border
of a finite imaged volume.

Giant split (`split_giants`, applied after the linking, to experiment and simulation alike): an agglomerate of at
least `SPLIT_MIN_QT` cages is binned into a coarse occupancy grid, dilated, and cut by a distance-transform
watershed at its thin necks (at most `SPLIT_MAX_PIECES` pieces; solid agglomerates without two separated density
lobes stay whole). Ported from the HEK pipeline (notebook 02, phase 2b) with its settings.

Pure functions: arrays in, arrays / tables out. No file I/O, no matplotlib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

LINK_NM = 75.0          # centre-to-centre linking distance (nm)
MIN_QT = 5              # cages per agglomerate (at least)
AXES = ("z", "y", "x")  # axis order of the position arrays
UNWRAP_TOL_NM = 1e-6

# giant split (legacy HEK settings)
SPLIT_MIN_QT = 2800     # only agglomerates with at least this many cages are split candidates
SPLIT_BIN_NM = 80.0     # occupancy-grid resolution (about one shell diameter)
SPLIT_DILATE = 1        # dilation of the occupancy grid (bins)
SPLIT_SEED_NM = 300.0   # minimum distance between lobe centres
SPLIT_SMOOTH = 2.0      # Gaussian smoothing of the distance transform (bins)
SPLIT_MAX_PIECES = 4    # at most this many pieces per giant


# ------------------------------------------------------------------------------------------------ helpers
def _as_points(points, dims=(3,)) -> np.ndarray:
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] not in dims:
        raise ValueError(f"positions must have shape (n, {' or '.join(map(str, dims))}), got {P.shape}")
    return P


def _box(box, P) -> np.ndarray | None:
    """Box lengths as an array, and a check that the positions lie in [0, L)."""
    if box is None:
        return None
    L = np.broadcast_to(np.asarray(box, float), (3,)).copy()
    if len(P) and ((P < 0).any() or (P >= L).any()):
        raise ValueError("periodic positions must lie in [0, L) along every axis (wrap them first)")
    return L


def minimum_image(d: np.ndarray, box) -> np.ndarray:
    """Difference vectors d (…, 3) mapped to their minimum image in a periodic box (no change without a box)."""
    if box is None:
        return d
    L = np.asarray(box, float)
    return d - L * np.round(d / L)


def link_pairs(points, link_nm: float = LINK_NM, box=None) -> np.ndarray:
    """Index pairs (m, 2), i < j, of cages whose centres are at most link_nm apart (minimum image with a box)."""
    P = _as_points(points)
    L = _box(box, P)
    if len(P) < 2:
        return np.empty((0, 2), int)
    tree = cKDTree(P, boxsize=L) if L is not None else cKDTree(P)
    return tree.query_pairs(r=link_nm, output_type="ndarray").astype(int)


def pair_distances(points, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i < j) within r and their distances, for 2D (image) or 3D positions without a box. With the
    distances, linked groups at any link distance <= r follow from one neighbour search (linking sweep)."""
    P = _as_points(points, (2, 3))
    if len(P) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    pr = cKDTree(P).query_pairs(r, output_type="ndarray")
    if not len(pr):
        return pr, np.zeros(0)
    dv = P[pr[:, 0]] - P[pr[:, 1]]
    d = np.hypot(*dv.T) if P.shape[1] == 2 else np.sqrt((dv ** 2).sum(1))
    return pr, d


def component_labels(n: int, pairs, dist=None, link_nm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Linked groups of n points from index pairs (only pairs with dist <= link_nm if given): the component of every
    point (1..K, 1 = largest; ties by the smallest member index) and its size. The one rule of linked groups, used in
    3D (linked_groups) and in 2D (metrics_2d)."""
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    if link_nm is not None:
        pairs = pairs[np.asarray(dist) <= link_nm]
    comp = _number_by_size(_components(n, pairs))
    return comp, (np.bincount(comp)[comp] if len(comp) else np.empty(0, int))


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    """Component index (0..K-1, arbitrary order) of n nodes linked by pairs."""
    if n == 0:
        return np.empty(0, int)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else \
        coo_matrix((n, n))
    return connected_components(graph, directed=False)[1]


def _number_by_size(comp: np.ndarray) -> np.ndarray:
    """Renumber components 1..K by size (1 = largest; ties by the smallest member index)."""
    if not len(comp):
        return comp
    sizes = np.bincount(comp)
    first = np.full(len(sizes), len(comp))
    np.minimum.at(first, comp, np.arange(len(comp)))
    order = np.lexsort((first, -sizes))                    # largest first, then by first member
    new = np.empty(len(sizes), int)
    new[order] = np.arange(1, len(sizes) + 1)
    return new[comp]


# ------------------------------------------------------------------------------------------------ public
def linked_groups(points, link_nm: float = LINK_NM, min_qt: int = MIN_QT, box=None) -> pd.DataFrame:
    """Linked groups of cages: one row per cage, in input order.

    Columns: `component` (1 = largest linked group, every cage has one), `component_size`, `agglomerate`
    (component number if component_size >= min_qt, else 0), `agglomerated` (bool), `isolated` (no other cage
    within link_nm).
    """
    P = _as_points(points)
    comp, size = component_labels(len(P), link_pairs(P, link_nm, box))
    agg = np.where(size >= min_qt, comp, 0)
    return pd.DataFrame({"component": comp, "component_size": size, "agglomerate": agg,
                         "agglomerated": agg > 0, "isolated": size == 1})


def unwrap_groups(points, labels, box, link_nm: float = LINK_NM, axes=AXES) -> tuple[np.ndarray, pd.Series]:
    """Put every group (label > 0) together across the periodic faces.

    Along a spanning tree of the links inside a group, each cage is placed at its parent + the minimum-image
    vector between them; the first cage of a group stays where it is. A group whose links cannot all keep their
    minimum-image vector wraps around the box along those axes (`spans`, e.g. "x" or "zy"); its unwrapped shape
    is not defined (percolating). Returns the unwrapped positions and `spans` per label ('' = does not wrap).
    """
    P = _as_points(points)
    lab = np.asarray(labels)
    L = _box(box, P)
    U = P.copy()
    ids = sorted(int(v) for v in np.unique(lab) if v > 0)
    spans = pd.Series("", index=pd.Index(ids, name="label"), dtype=object)
    if L is None or not ids:
        return U, spans
    pairs = link_pairs(P, link_nm, L)
    pairs = pairs[(lab[pairs[:, 0]] == lab[pairs[:, 1]]) & (lab[pairs[:, 0]] > 0)]
    n = len(P)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    for g in ids:
        members = np.flatnonzero(lab == g)
        if len(members) < 2:
            continue
        order, pred = breadth_first_order(graph, members[0], directed=False, return_predecessors=True)
        for node in order[1:]:                                   # parents come before their children
            parent = pred[node]
            U[node] = U[parent] + minimum_image(P[node] - P[parent], L)
    # links whose unwrapped vector differs from their minimum image: the group wraps around these axes
    if len(pairs):
        diff = np.abs((U[pairs[:, 1]] - U[pairs[:, 0]]) - minimum_image(P[pairs[:, 1]] - P[pairs[:, 0]], L))
        bad = diff > UNWRAP_TOL_NM
        for k in np.flatnonzero(bad.any(1)):
            g = int(lab[pairs[k, 0]])
            spans[g] = "".join(a for i, a in enumerate(axes) if bad[k, i] or a in spans[g])
    return U, spans


def touches_border(points, labels, lower, upper, margin_nm: float = 0.0) -> pd.Series:
    """Per label > 0: does a member centre lie within margin_nm of a face of the volume [lower, upper]?"""
    P = _as_points(points)
    lab = np.asarray(labels)
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    near = ((P - lo) < margin_nm).any(1) | ((hi - P) < margin_nm).any(1)
    ids = sorted(int(v) for v in np.unique(lab) if v > 0)
    hit = pd.Series(False, index=pd.Index(ids, name="label"))
    for g in np.unique(lab[near & (lab > 0)]):
        hit[int(g)] = True
    return hit


def split_cluster_watershed(P, bin_nm: float = SPLIT_BIN_NM, dilate_iter: int = SPLIT_DILATE,
                            seed_min_dist_nm: float = SPLIT_SEED_NM, smooth_bins: float = SPLIT_SMOOTH,
                            max_pieces: int | None = SPLIT_MAX_PIECES) -> np.ndarray:
    """Split one agglomerate (member positions P, nm) at its necks: piece 1..k per member (all 1 = not split).

    The centres are binned into an occupancy grid (bin_nm), dilated, and the Gaussian-smoothed distance transform
    is flooded from its peaks (at least seed_min_dist_nm apart; the max_pieces strongest kept). Members in an
    occupancy piece without a seed join the piece of their nearest seeded member.
    """
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    P = _as_points(P)
    m = len(P)
    if m < 4:
        return np.ones(m, int)
    idx = np.floor((P - P.min(0)) / bin_nm).astype(int) + dilate_iter + 1
    occ = np.zeros(idx.max(0) + dilate_iter + 2, bool)
    occ[tuple(idx.T)] = True
    if dilate_iter > 0:
        occ = ndi.binary_dilation(occ, iterations=dilate_iter)
    edt = ndi.distance_transform_edt(occ)
    edt = ndi.gaussian_filter(edt, smooth_bins) if smooth_bins else edt
    peaks = peak_local_max(edt, min_distance=max(1, int(round(seed_min_dist_nm / bin_nm))), labels=occ,
                           exclude_border=False)
    if len(peaks) < 2:
        return np.ones(m, int)
    if max_pieces is not None and len(peaks) > max_pieces:
        peaks = peaks[np.argsort(edt[tuple(peaks.T)])[::-1][:max_pieces]]
    markers = np.zeros(occ.shape, np.int32)
    for i, pk in enumerate(peaks, 1):
        markers[tuple(pk)] = i
    sub = watershed(-edt, markers=markers, mask=occ)[tuple(idx.T)]
    unseeded = sub == 0
    if unseeded.all():
        return np.ones(m, int)
    if unseeded.any():
        seeded = np.flatnonzero(~unseeded)
        sub[unseeded] = sub[seeded[cKDTree(P[seeded]).query(P[unseeded])[1]]]
    remap = {c: i + 1 for i, c in enumerate(sorted(set(sub.tolist())))}
    return np.array([remap[c] for c in sub])


def split_giants(points, agglomerate, min_qt: int = MIN_QT, split_min_qt: int = SPLIT_MIN_QT, **kw) -> np.ndarray:
    """Agglomerate labels after splitting every agglomerate of >= split_min_qt cages at its necks
    (split_cluster_watershed; positions unwrapped). Pieces with fewer than min_qt cages are not agglomerated (0).
    The result is renumbered by size (1 = largest)."""
    P = _as_points(points)
    agg = np.asarray(agglomerate).astype(int).copy()
    ids, sizes = np.unique(agg[agg > 0], return_counts=True)
    nxt = int(agg.max()) + 1 if len(agg) else 1
    for g in ids[sizes >= split_min_qt]:
        members = np.flatnonzero(agg == g)
        piece = split_cluster_watershed(P[members], **kw)
        for k in range(2, int(piece.max()) + 1):
            agg[members[piece == k]] = nxt
            nxt += 1
    counts = np.bincount(agg)
    agg[(agg > 0) & (counts[agg] < min_qt)] = 0
    out = np.zeros_like(agg)
    sel = agg > 0
    if sel.any():
        out[sel] = _number_by_size(np.unique(agg[sel], return_inverse=True)[1])
    return out
