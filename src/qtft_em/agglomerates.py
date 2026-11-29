"""Agglomerates from cage centres: linked groups, the same rule for experiment and simulation.

Two cages are linked if their centres are at most `link_nm` apart; linked groups are the connected components of
these links (transitive). A component with at least `min_qt` cages is an **agglomerate**; the other cages are
*not agglomerated* (a component of one cage is *isolated*). Defaults: 75 nm, 5 Qt, in every mode.

Positions are in nm, axes (z, y, x). In a periodic box (simulation) the links use the minimum image (`box` = box
lengths, positions in [0, L)); `unwrap_groups` then puts every component together across the periodic faces and
flags components that wrap around the box (percolating). `touches_border` flags components that reach the border
of a finite imaged volume.

Pure functions: arrays in, arrays / tables out. No file I/O, no matplotlib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

LINK_NM = 75.0          # centre-to-centre linking distance (nm)
MIN_QT = 5              # cages per agglomerate (at least)
AXES = ("z", "y", "x")  # axis order of the position arrays
UNWRAP_TOL_NM = 1e-6


# ------------------------------------------------------------------------------------------------ helpers
def _as_points(points) -> np.ndarray:
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"positions must have shape (n, 3), got {P.shape}")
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
    pairs = link_pairs(P, link_nm, box)
    comp = _number_by_size(_components(len(P), pairs))
    size = np.bincount(comp)[comp] if len(comp) else np.empty(0, int)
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
