import numpy as np
from skimage import measure, segmentation as skseg

from qtft_em import segmentation as seg


def ball(shape, centre, r):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (z - centre[0])**2 + (y - centre[1])**2 + (x - centre[2])**2 <= r**2


def test_label_mask_matches_skimage():
    """6-connected components, objects with fewer than min_voxels voxels removed (objects of exactly min_voxels
    stay, as in the legacy pipeline; skimage >= 0.26 remove_small_objects would also drop those), raster order."""
    rng = np.random.default_rng(0)
    mask = rng.random((20, 30, 40)) > 0.7
    ours = seg.label_mask(mask, min_voxels=3)
    ref = measure.label(mask, connectivity=1)
    sizes = np.bincount(ref.ravel())
    ref[sizes[ref] < 3] = 0
    ref, _, _ = skseg.relabel_sequential(ref)
    assert ours.dtype == np.uint16 and np.array_equal(ours, ref)
    assert (np.bincount(ours.ravel())[1:] == 3).any()          # objects of exactly min_voxels are kept


def test_relabel_and_volume_helpers():
    vol = np.array([[[0, 5, 5], [9, 0, 2]]], np.uint16)
    assert np.array_equal(seg.relabel_sequential_u16(vol), [[[0, 2, 2], [3, 0, 1]]])
    assert seg.bincount_volume(vol).tolist() == [2, 0, 1, 0, 0, 2, 0, 0, 0, 1]


def test_segment_splits_touching_cages_and_removes_speckles():
    shape = (40, 40, 90)
    mask = np.zeros(shape, bool)
    for cx in (15, 75):                                  # two single cages
        mask |= ball(shape, (20, 20, cx), 6)
    mask |= ball(shape, (20, 20, 37), 6) | ball(shape, (20, 20, 49), 6)   # two touching cages
    mask[2, 2, 2] = True                                 # speckle
    labels, table, info = seg.segment_binary_mask(mask, min_voxels=20)
    assert info["n_objects_before_split"] == 3 and info["n_blobs_split"] == 1 and info["n_cages"] == 4
    assert sorted(np.round(table["x_vox"]).astype(int)) == [15, 37, 49, 75]
    assert np.allclose(table["x_nm"], table["x_vox"] * 4.0)
    assert table["volume_nm3"].between(0.7 * 4 / 3 * np.pi * 6**3 * 64, 1.3 * 4 / 3 * np.pi * 6**3 * 64).all()


def test_group_voxels_and_border():
    lab = np.zeros((10, 10, 10), np.uint16)
    lab[0:2, 4:6, 4:6] = 1          # touches z = 0
    lab[5:7, 4:6, 4:6] = 2
    lab[5:7, 7:9, 4:6] = 3
    vox, border = seg.group_voxels(lab, [1, 2, 3], [1, 2, 2], [2], subsample=1)
    assert border == {1: True, 2: False}
    assert set(vox) == {2} and len(vox[2]) == 16 and np.allclose(vox[2] % 4.0, 0)
