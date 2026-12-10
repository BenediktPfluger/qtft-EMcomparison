"""Qt particles of the FIB-SEM volumes as the manuscript counts them, for its figures (the comparison reports keep
the segmentation of segmentation.py). Arrays in, arrays out; label volumes (z, y, x), positions in voxels.

`table`: one row per particle (z_vox, y_vox, x_vox, voxels). `ids`: label volume, row + 1 of the particle, 0 = none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

COLUMNS = ["z_vox", "y_vox", "x_vox", "voxels"]
DECIMALS = 3                         # of the positions (voxels)


def _check_count(n: int) -> None:
    if n >= 2 ** 16:
        raise ValueError("more than 65535 particles in the label volume")


def particles_from_labels(labels, min_voxels: int, remove_on_faces: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Instance labels (one id per particle): every id of at least min_voxels, in the order of the ids; with
    remove_on_faces none that has a voxel on a face of the volume. Returns (table, ids)."""
    labels = np.asarray(labels)
    at = np.nonzero(labels)
    values = labels[at].astype(np.int64)
    sizes = np.bincount(values, minlength=1)
    keep = sizes >= max(1, min_voxels)
    if remove_on_faces:
        for face in (labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1]):
            keep[np.unique(face)] = False
    keep[0] = False
    kept = np.flatnonzero(keep)
    _check_count(len(kept))
    centre = [np.bincount(values, k, len(sizes))[kept] / sizes[kept] for k in at]
    table = pd.DataFrame(dict(zip(COLUMNS, [*centre, sizes[kept]]))).round(DECIMALS)
    new = np.zeros(len(sizes), np.uint16)
    new[kept] = np.arange(1, len(kept) + 1)
    ids = np.zeros(labels.shape, np.uint16)
    ids[at] = new[values]
    return table, ids


def particles_from_mask(mask, min_voxels: int, split_above_voxels: int, peak_min_distance: int,
                        smoothing_sigma: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Binary mask: connected components (6-neighbourhood) of at least min_voxels; one above split_above_voxels is
    split by a watershed from the maxima of its smoothed distance transform, parts below min_voxels dropped.
    Returns (table, ids)."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    mask = np.asarray(mask) > 0
    components = np.zeros(mask.shape, np.int32)
    ndi.label(mask, output=components)                                  # default structure: 6-neighbourhood
    ids = np.zeros(mask.shape, np.uint16)
    rows = []
    for k, box in enumerate(ndi.find_objects(components), start=1):
        blob = components[box] == k
        size = int(blob.sum())
        if size < min_voxels:
            continue
        parts = [np.argwhere(blob)]
        if size > split_above_voxels:
            padded = np.pad(blob, 1)
            depth = ndi.gaussian_filter(ndi.distance_transform_edt(padded), smoothing_sigma)
            peaks = peak_local_max(depth, min_distance=peak_min_distance, labels=padded.astype(np.int32),
                                   exclude_border=False)
            if len(peaks) > 1:
                seeds = np.zeros(padded.shape, int)
                seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
                basins = watershed(-depth, seeds, mask=padded)[1:-1, 1:-1, 1:-1]
                parts = [np.argwhere(basins == j) for j in range(1, len(peaks) + 1)]
        start = np.array([b.start for b in box])
        for voxels in parts:
            if len(voxels) < min_voxels:
                continue
            rows.append((*(voxels.mean(0) + start), len(voxels)))
            _check_count(len(rows))
            ids[tuple((voxels + start).T)] = len(rows)
    return pd.DataFrame(rows, columns=COLUMNS).round(DECIMALS), ids


def reduce_labels(ids, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Label volume in blocks of factor³ voxels (padded with 0 at the far faces): (count, number), count = particle
    voxels of the block, number = the highest particle number in it."""
    ids = np.asarray(ids)
    counts, numbers = [], []
    for z in range(0, ids.shape[0], factor):                            # one layer of blocks at a time (memory)
        a = ids[z:z + factor]
        a = np.pad(a, [(0, factor - len(a)), *((0, -n % factor) for n in a.shape[1:])])
        a = a.reshape(factor, a.shape[1] // factor, factor, a.shape[2] // factor, factor)
        counts.append((a > 0).sum(axis=(0, 2, 4)).astype(np.uint8))
        numbers.append(a.max(axis=(0, 2, 4)))
    return np.stack(counts), np.stack(numbers)
