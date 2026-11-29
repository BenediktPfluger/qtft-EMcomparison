"""Cage segmentation: from a 3D mask to one object per Qt cage and its centroid table.

- HEK FIB-SEM: a binary mask → 3D connected components (6-neighbourhood) → speckles removed → touching cages
  split (only oversized blobs, erosion-core watershed) → label volume and cage table. Ported from the HEK pipeline
  (notebook 01_fibsem_segment_encapsulins) without changing what it computes.
- Neuronal FIB-SEM: the r9 instance mask is already one id per cage → cage table directly.

Voxel index i sits at i × voxel size (nm), axes (z, y, x). No matplotlib, no file I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure, segmentation
from skimage.feature import peak_local_max

VOXEL_NM = (4.0, 4.0, 4.0)     # (z, y, x)
MIN_VOXELS = 100               # objects smaller than this are speckles (a 42 nm shell is ~600 voxels)
FLAG_FACTOR = 1.7              # a blob larger than this × the single-cage volume is split
CORE_FRAC = 0.6                # erosion core at this fraction of the expected cage radius


SLAB = 16                      # z slices per block in whole-volume counting and relabelling (memory)


def bincount_volume(vol, minlength: int = 0) -> np.ndarray:
    """np.bincount of a label volume, slab by slab (a whole-volume bincount copies it to int64)."""
    counts = np.zeros(max(minlength, int(vol.max()) + 1), np.int64)
    for z0 in range(0, vol.shape[0], SLAB):
        c = np.bincount(vol[z0:z0 + SLAB].ravel())
        counts[:len(c)] += c
    return counts


def apply_lut(lut, vol) -> np.ndarray:
    """lut[vol], slab by slab (whole-volume fancy indexing copies the index to int64)."""
    out = np.empty(vol.shape, lut.dtype)
    for z0 in range(0, vol.shape[0], SLAB):
        out[z0:z0 + SLAB] = lut[vol[z0:z0 + SLAB]]
    return out


def label_mask(mask, min_voxels: int = MIN_VOXELS) -> np.ndarray:
    """Binary mask → uint16 labels 1..n: 3D connected components (6-neighbourhood), objects of fewer than
    min_voxels voxels removed, numbered in raster order (as skimage.measure.label + remove_small_objects +
    relabel_sequential; int32 working array to keep the memory small)."""
    lab = np.empty(mask.shape, np.int32)
    n = ndi.label(np.asarray(mask, bool), structure=ndi.generate_binary_structure(3, 1), output=lab)
    sizes = bincount_volume(lab, n + 1)
    keep = sizes >= min_voxels
    keep[0] = False
    if keep.sum() >= 2**16:
        raise ValueError(f"{keep.sum()} objects do not fit in uint16")
    lut = np.zeros(n + 1, np.uint16)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return apply_lut(lut, lab)


def split_touching(labels, ref_volume: float, voxel_size=VOXEL_NM, flag_factor: float = FLAG_FACTOR,
                   core_frac: float = CORE_FRAC) -> tuple[np.ndarray, int]:
    """Split only oversized labels (> flag_factor × ref_volume voxels) by an erosion-core watershed inside their
    bounding box: the distance transform thresholded at core_frac × the expected sphere radius leaves one core per
    sphere; the cores seed a watershed. Fallback: peak_local_max seeds; if that fails too, the blob stays.
    Returns (labels renumbered 1..n as uint16, number of blobs split)."""
    labels = labels.copy()
    r_vox = (3 * ref_volume / (4 * np.pi)) ** (1 / 3)
    sizes = bincount_volume(labels)
    flagged = [lab for lab in range(1, len(sizes)) if sizes[lab] > flag_factor * ref_volume]
    objects = ndi.find_objects(labels)
    next_id = int(labels.max()) + 1
    n_split = 0
    for lab in flagged:
        sl = objects[lab - 1]
        if sl is None:
            continue
        submask = labels[sl] == lab
        edt = ndi.distance_transform_edt(submask, sampling=voxel_size)
        cores = edt > core_frac * r_vox * min(voxel_size)
        core_lbl = measure.label(cores)
        if core_lbl.max() < 2:
            md = max(1, int(round(0.8 * r_vox)))
            pk = peak_local_max(edt, min_distance=md, labels=submask, exclude_border=False)
            if len(pk) < 2:
                continue
            core_lbl = np.zeros(edt.shape, np.int32)
            for i, p in enumerate(pk, 1):
                core_lbl[tuple(p)] = i
        ws = segmentation.watershed(-edt, markers=core_lbl, mask=submask)
        first = True
        for k in range(1, int(ws.max()) + 1):
            piece = ws == k
            if not piece.any():
                continue
            if first:
                labels[sl][piece] = lab
                first = False
            else:
                labels[sl][piece] = next_id
                next_id += 1
        n_split += 1
    return relabel_sequential_u16(labels), n_split


def relabel_sequential_u16(labels) -> np.ndarray:
    """Renumber the labels present to 1..n in increasing order of their old id (as
    skimage.segmentation.relabel_sequential), as uint16 through a lookup table (no 64-bit volume)."""
    present = bincount_volume(labels) > 0
    present[0] = False
    if present.sum() >= 2**16:
        raise ValueError(f"{present.sum()} objects do not fit in uint16")
    lut = np.zeros(len(present), np.uint16)
    lut[present] = np.arange(1, present.sum() + 1)
    return apply_lut(lut, labels)


def cage_table(labels, voxel_size=VOXEL_NM) -> pd.DataFrame:
    """One row per label: centroid (voxel and nm), voxels, volume (nm³) and equivalent diameter (nm)."""
    props = measure.regionprops_table(labels, properties=("label", "centroid", "area", "equivalent_diameter_area"))
    df = pd.DataFrame(props).rename(columns={"centroid-0": "z_vox", "centroid-1": "y_vox", "centroid-2": "x_vox",
                                             "area": "n_voxels", "equivalent_diameter_area": "equiv_diam_vox"})
    for i, a in enumerate("zyx"):
        df[f"{a}_nm"] = df[f"{a}_vox"] * voxel_size[i]
    df["volume_nm3"] = df["n_voxels"] * float(np.prod(voxel_size))
    df["equiv_diam_nm"] = df.pop("equiv_diam_vox") * voxel_size[0]
    df["n_voxels"] = df["n_voxels"].astype(int)
    return df


def group_voxels(cage_labels, cage_ids, group_of_cage, groups_wanted, voxel_size=VOXEL_NM,
                 subsample: int = 3) -> tuple[dict[int, np.ndarray], dict[int, bool]]:
    """Occupied voxels of agglomerates in the segmentation, and whether each agglomerate touches the volume border.

    The cage label volume is recoloured by agglomerate (cage_ids[i] → group_of_cage[i], 0 = none); for every group
    its voxels inside its bounding box are taken in raster order and thinned to every `subsample`-th (positions in
    nm, voxel index × voxel size). `groups_wanted` = groups whose voxels are needed; the border flag is computed
    for every group (its voxels reach a face of the volume).
    """
    lut = np.zeros(int(cage_labels.max()) + 1, np.uint32 if max(group_of_cage, default=0) >= 2**16 else np.uint16)
    lut[np.asarray(cage_ids, int)] = np.asarray(group_of_cage)
    vol = apply_lut(lut, cage_labels)
    boxes = ndi.find_objects(vol)
    vsize = np.asarray(voxel_size, float)
    wanted = set(int(g) for g in groups_wanted)
    voxels, border = {}, {}
    for g, sl in enumerate(boxes, 1):
        if sl is None:
            continue
        border[g] = any(s.start == 0 or s.stop == n for s, n in zip(sl, vol.shape))
        if g in wanted:
            local = np.argwhere(vol[sl] == g)[::subsample]
            voxels[g] = (local + np.array([s.start for s in sl])) * vsize
    return voxels, border


def segment_binary_mask(mask, voxel_size=VOXEL_NM, min_voxels: int = MIN_VOXELS, flag_factor: float = FLAG_FACTOR,
                        core_frac: float = CORE_FRAC) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Binary cage mask → (cage labels, cage table, info). The single-cage volume is the median object size."""
    labels = label_mask(mask, min_voxels)
    n_objects = int(labels.max())
    sizes = bincount_volume(labels)[1:]
    sizes = sizes[sizes > 0]
    ref_volume = float(np.median(sizes))
    labels, n_split = split_touching(labels, ref_volume, voxel_size, flag_factor, core_frac)
    info = {"n_objects_before_split": n_objects, "single_cage_volume_vox": ref_volume,
            "single_cage_volume_nm3": ref_volume * float(np.prod(voxel_size)), "n_blobs_split": n_split,
            "n_cages": int(labels.max())}
    return labels, cage_table(labels, voxel_size), info
