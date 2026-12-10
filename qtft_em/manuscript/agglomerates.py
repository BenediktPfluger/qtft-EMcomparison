"""Agglomerates as the manuscript defines them, for its FIB-SEM figures (the comparison reports keep linked groups).

DBSCAN of the Qt centres; clusters below the minimum size are dropped. The volume of an agglomerate is the convex hull
of the 8 nm blocks its particles occupy (experiment: the segmented label volume; simulation: spheres put on the same
grid). Arrays in, arrays out; positions z, y, x in nm.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def dbscan_labels(points, eps_nm: float, min_samples: int) -> np.ndarray:
    """Agglomerate of every point: 1..n, 0 = in none. Clusters of fewer than min_samples points are dropped (a border
    point shared by two clusters counts for one only, so a cluster can end up smaller)."""
    from sklearn.cluster import DBSCAN
    points = np.asarray(points, float)
    if not len(points):
        return np.zeros(0, int)
    labels = DBSCAN(eps=eps_nm, min_samples=min_samples).fit(points).labels_
    sizes = np.bincount(labels[labels >= 0], minlength=1)
    keep = np.flatnonzero(sizes >= min_samples)
    new = np.zeros(len(sizes) + 1, int)                  # last entry: label -1
    new[keep] = np.arange(1, len(keep) + 1)
    return new[labels]


def sphere_volume(points, radius_nm: float, size_zyx, voxel_nm: float, downsample: int):
    """Label volume of spheres as the manuscript prepares it from a segmentation: (count, number), blocks of
    downsample³ voxels; count = voxels of the block inside a sphere (at most downsample³), number = row + 1 of the
    sphere (the last one drawn where spheres touch)."""
    step = voxel_nm * downsample
    shape = np.ceil(np.asarray(size_zyx, float) / step - 1e-9).astype(int)
    count, number = np.zeros(shape, np.uint8), np.zeros(shape, np.uint16)
    if len(points) >= 2 ** 16:
        raise ValueError("more than 65535 particles in the label volume")
    m = int(np.ceil(radius_nm / step)) + 1
    grid = np.mgrid[-m:m + 1, -m:m + 1, -m:m + 1].reshape(3, -1).T
    sub = np.array([[i, j, k] for i in range(downsample) for j in range(downsample) for k in range(downsample)])
    centre = (sub + 0.5) * voxel_nm
    for n, p in enumerate(np.asarray(points, float), start=1):
        block = np.floor(p / step).astype(int) + grid
        block = block[((block >= 0) & (block < shape)).all(1)]
        d2 = ((block[:, None, :] * step + centre[None] - p) ** 2).sum(-1)
        inside = (d2 <= radius_nm ** 2).sum(1)
        block, inside = block[inside > 0], inside[inside > 0]
        at = tuple(block.T)
        count[at] = np.minimum(count[at].astype(int) + inside, downsample ** 3)
        number[at] = n
    return count, number


def hull_volumes(number, labels, block_nm: float) -> dict[int, float]:
    """Convex-hull volume (µm³) of the occupied blocks of every agglomerate, {label: volume}."""
    blocks = np.argwhere(number > 0)
    group = np.asarray(labels)[number[tuple(blocks.T)].astype(int) - 1]
    order = np.argsort(group, kind="stable")
    group, blocks = group[order], blocks[order]
    out = {}
    for k in range(1, int(np.max(labels, initial=0)) + 1):
        lo, hi = np.searchsorted(group, [k, k + 1])
        cube = blocks[lo:hi]
        # only the outermost blocks of every row along x can lie on the hull
        row, first = np.unique(cube[:, :2], axis=0, return_inverse=True)
        first = first.ravel()
        xmin, xmax = np.full(len(row), np.iinfo(int).max), np.full(len(row), -1)
        np.minimum.at(xmin, first, cube[:, 2])
        np.maximum.at(xmax, first, cube[:, 2])
        ends = np.vstack([np.c_[row, xmin], np.c_[row, xmax]])
        out[k] = float(ConvexHull((ends[:, None] + CORNERS[None]).reshape(-1, 3) * block_nm / 1000).volume)
    return out
