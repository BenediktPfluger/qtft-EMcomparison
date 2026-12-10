"""FIB-SEM inputs of the manuscript figures, made from the raw data of this repository (data/<folder>/raw/).

`load_cell` gives one dataset in the form the figures use: the Qt particles (particles.py), their label volume in
8 nm blocks and the grey values of the box faces. The first call makes them (a minute per dataset) and keeps them in
data/manuscript/cache/<dataset>/ with source.json: settings and checksums of the raw files. They are made again when
a raw file or a setting has changed.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .. import DATA_DIR, provenance
from ..modes.hek_fibsem import HekSettings
from ..modes.neuron_fibsem import NeuronSettings
from .particles import particles_from_labels, particles_from_mask, reduce_labels

VOXEL_NM = 4.0
DOWNSAMPLE = 2                       # voxels per block of the label volume
FACE_STEP = 4                        # every 4th pixel of a box face is kept
VERSION = 1                          # of the files in the cache: raise it when the code that makes them changes


@dataclass(frozen=True)
class Source:
    """Raw files of a dataset in data/<folder>/raw/ and how its particles are found."""
    folder: str
    mask_file: str
    image_file: str
    binary: bool                     # binary mask (particles_from_mask), else instance labels (particles_from_labels)
    particles: dict = field(default_factory=dict)


SOURCES = {
    # uncurated model segmentation: particles cut by a face are removed, as in the curated glutamate mask
    "baseline": Source("neuron_baseline", "baseline_v5d_instances_r9_20261203.tif",
                       "baseline_data_corrected_v5d_registered_zflat_deskewed_cropped_destriped_zspacing_20261203.tif",
                       False, {"min_voxels": 200, "remove_on_faces": True}),
    "glutamate": Source("neuron_fibsem", NeuronSettings().mask_file, NeuronSettings().raw_file,
                        False, {"min_voxels": 200, "remove_on_faces": False}),
    "hek": Source("hek_fibsem", HekSettings().mask_file, HekSettings().raw_file,
                  True, {"min_voxels": 200, "split_above_voxels": 1900, "peak_min_distance": 7,
                         "smoothing_sigma": 1.0}),
}
# The manuscript draws the neurons with z upward (floor = first slice) and the HEK cell with z downward (floor = last
# slice). Here z is always upward; the HEK volume is turned over, which gives the same picture.
Z_DOWN = {"hek"}


@dataclass
class Cell:
    """One FIB-SEM dataset, z upward."""
    name: str
    points: np.ndarray           # (n, 3) particle centres z, y, x (nm)
    radius_nm: np.ndarray        # equivalent radius of every particle
    count: np.ndarray            # label volume (z, y, x): mask voxels per block
    number: np.ndarray           # row + 1 of the particle in the block, 0 = none
    volume_voxels_zyx: list
    voxel_nm: float
    downsample: int
    faces: dict                  # {"floor", "back", "left"}: grey-value images
    source: dict                 # settings and raw files (source.json)

    @property
    def size_zyx(self) -> np.ndarray:
        """Size of the imaged volume (nm)."""
        return np.asarray(self.volume_voxels_zyx, float) * self.voxel_nm

    @property
    def block_nm(self) -> float:
        return float(self.voxel_nm * self.downsample)


def cache_dir(name: str, data_dir: str | Path | None = None) -> Path:
    return (Path(data_dir) if data_dir is not None else DATA_DIR) / "manuscript" / "cache" / name


def _raw_files(name: str, data_dir: Path) -> tuple[Path, Path]:
    src = SOURCES[name]
    files = tuple(data_dir / src.folder / "raw" / f for f in (src.mask_file, src.image_file))
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"raw data of {name} missing (docs/datasets.md): {', '.join(missing)}")
    return files


def _settings(name: str) -> dict:
    return {"version": VERSION, "voxel_nm": VOXEL_NM, "downsample": DOWNSAMPLE, "face_step": FACE_STEP,
            "z_turned_over": name in Z_DOWN, "binary_mask": SOURCES[name].binary, "particles": SOURCES[name].particles}


def _state(files) -> dict:
    """What tells that a raw file is unchanged, without reading it."""
    return {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in files}


def _faces(image_file: Path, shape: tuple, floor_slice: int) -> dict:
    """The faces of the image stack that the figures show (every FACE_STEP-th pixel)."""
    try:
        a = tifffile.memmap(image_file, mode="r")
    except ValueError:                                                  # compressed: read it whole
        a = tifffile.imread(image_file)
    if a.shape != shape or a.dtype != np.uint8:
        raise ValueError(f"{image_file.name}: {a.shape} {a.dtype}, but the mask has {shape} (8-bit image expected)")
    s = slice(None, None, FACE_STEP)
    return {"floor": np.array(a[floor_slice][s, s]), "back": np.array(a[:, -1, :][s, s]),
            "left": np.array(a[:, :, 0][s, s])}


def build_cell(name: str, data_dir: str | Path | None = None) -> Path:
    """Make the inputs of one dataset from its raw data; returns the cache folder (replaced once complete)."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    mask_file, image_file = files = _raw_files(name, data_dir)
    src, out = SOURCES[name], cache_dir(name, data_dir)
    source = {"settings": _settings(name), "state": _state(files),
              "inputs": [provenance.file_record(f, data_dir) for f in files]}
    mask = tifffile.imread(mask_file)
    shape = mask.shape
    faces = _faces(image_file, shape, -1 if name in Z_DOWN else 0)
    table, ids = (particles_from_mask if src.binary else particles_from_labels)(mask, **src.particles)
    del mask
    count, number = reduce_labels(ids, DOWNSAMPLE)
    new = out.with_name(out.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    table.to_csv(new / "particles.csv", index=False)
    np.savez_compressed(new / "volume.npz", count=count, number=number, shape=np.array(shape), **faces)
    (new / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    new.rename(out)
    return out


def _up_to_date(name: str, data_dir: Path, files) -> bool:
    f = cache_dir(name, data_dir) / "source.json"
    if not f.exists():
        return False
    saved = json.loads(f.read_text())
    return saved["settings"] == _settings(name) and saved["state"] == _state(files)


def load_cell(name: str, data_dir: str | Path | None = None) -> Cell:
    """One of SOURCES; made from the raw data first where needed."""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    if not _up_to_date(name, data_dir, _raw_files(name, data_dir)):
        print(f"preparing the {name} FIB-SEM data for the manuscript figures")
        build_cell(name, data_dir)
    d = cache_dir(name, data_dir)
    t = pd.read_csv(d / "particles.csv")
    points = t[["z_vox", "y_vox", "x_vox"]].to_numpy(float) * VOXEL_NM
    radius = np.cbrt(3 * t["voxels"].to_numpy(float) / (4 * np.pi)) * VOXEL_NM
    with np.load(d / "volume.npz") as z:
        count, number, voxels = z["count"], z["number"], z["shape"].tolist()
        faces = {k: z[k] for k in ("floor", "back", "left")}
    if name in Z_DOWN:
        points[:, 0] = voxels[0] * VOXEL_NM - points[:, 0]
        count, number = count[::-1], number[::-1]
        faces |= {k: faces[k][::-1] for k in ("back", "left")}
    source = json.loads((d / "source.json").read_text())
    return Cell(name, points, radius, count, number, voxels, VOXEL_NM, DOWNSAMPLE, faces,
                {k: source[k] for k in ("settings", "inputs")})
