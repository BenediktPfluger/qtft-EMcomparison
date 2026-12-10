"""FIB-SEM inputs of the manuscript figures: copied once from a local clone of the manuscript repository.

The manuscript's FIB-SEM figures hold small prepared inputs in git: the curated particles, their label volume at 8 nm
and the grey-value images of the box faces. `import_em_inputs` copies them to data/manuscript/raw/<dataset>/ (not in
git), checks every file against the checksum in the figure's manifest.json and records the commit. The clone is only
read. `load_cell` gives one dataset in the form the figures use.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DATA_DIR
from ..provenance import git_commit

RAW_DIR = DATA_DIR / "manuscript" / "raw"
SOURCES = {"baseline": "Figure_FIB-SEM_neuron_baseline", "glutamate": "Figure_FIB-SEM_neuron_glutamate",
           "hek": "Figure_FIB-SEM_HEK"}
# The manuscript draws the neurons with z upward (floor = first slice) and the HEK cell with z downward (floor = last
# slice). Here z is always upward; the HEK volume is turned over, which gives the same picture.
Z_DOWN = {"hek"}
# the manuscript's own agglomerate tables: only to check that its numbers are reproduced (tests)
AGGLOMERATES = {"baseline": "outputs/agglomerates.csv", "glutamate": "outputs/agglomerates_glutamate.csv",
                "hek": "outputs/agglomerates.csv"}
CONFIG = "02_code/config.json"


def _files(name: str) -> list[str]:
    floor = "face_z_last.png" if name in Z_DOWN else "face_z_first.png"
    return ["inputs/particles.csv", "inputs/particle_volume.npz", CONFIG, AGGLOMERATES[name],
            *(f"inputs/prepared_panels/{f}" for f in (floor, "face_y_last.png", "face_x_first.png"))]


def import_em_inputs(clone: str | Path = "~/CLEM-GECI-manuscript", out_dir: str | Path | None = None) -> Path:
    """Copy the FIB-SEM inputs from a clone of the manuscript repository; returns the folder. Everything is checked
    before anything is written; a file that differs from its figure's manifest stops the import (ValueError)."""
    clone = Path(clone).expanduser()
    out = Path(out_dir) if out_dir is not None else RAW_DIR
    copies, record = [], {"manuscript_commit": git_commit(clone), "files": {}}
    for name, figure in SOURCES.items():
        src = clone / "figures" / figure
        known = json.loads((src / "manifest.json").read_text())["files_in_git"]
        for rel in _files(name):
            sha = hashlib.sha256((src / rel).read_bytes()).hexdigest()
            if rel in known and known[rel]["sha256"] != sha:
                raise ValueError(f"{figure}/{rel} differs from the checksum in its manifest.json")
            if rel not in known:
                raise ValueError(f"{figure}/{rel} is not listed in its manifest.json")
            copies.append((src / rel, out / name / Path(rel).name))
            record["files"][f"{name}/{Path(rel).name}"] = {"source": f"figures/{figure}/{rel}", "sha256": sha}
    for src, dst in copies:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    (out / "source.json").write_text(json.dumps(record, indent=2) + "\n")
    return out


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

    @property
    def size_zyx(self) -> np.ndarray:
        """Size of the imaged volume (nm)."""
        return np.asarray(self.volume_voxels_zyx, float) * self.voxel_nm

    @property
    def block_nm(self) -> float:
        return float(self.voxel_nm * self.downsample)


def load_cell(name: str, raw_dir: str | Path | None = None) -> Cell:
    """One of SOURCES from the imported inputs."""
    from matplotlib.image import imread
    d = (Path(raw_dir) if raw_dir is not None else RAW_DIR) / name
    if not (d / "particles.csv").exists():
        raise FileNotFoundError(f"no manuscript inputs in {d}: run qtft_em.manuscript.import_em_inputs() first")
    cfg = json.loads((d / "config.json").read_text())
    voxel = float(cfg["voxel_nm"])
    t = pd.read_csv(d / "particles.csv")
    points = t[["z_vox", "y_vox", "x_vox"]].to_numpy(float) * voxel
    radius = np.cbrt(3 * t["voxels"].to_numpy(float) / (4 * np.pi)) * voxel
    with np.load(d / "particle_volume.npz") as z:
        count, number = z["count"], z["number"]
    if number.max() > len(t):
        raise ValueError(f"{d}: the label volume has more particles than particles.csv")

    def face(file):
        a = imread(d / file)
        a = a[..., 0] if a.ndim == 3 else a
        return (np.round(a * 255) if a.dtype.kind == "f" else a).astype(np.uint8)

    down = name in Z_DOWN
    faces = {"floor": face("face_z_last.png" if down else "face_z_first.png"), "back": face("face_y_last.png"),
             "left": face("face_x_first.png")}
    if down:
        points[:, 0] = cfg["volume_voxels_zyx"][0] * voxel - points[:, 0]
        count, number = count[::-1], number[::-1]
        faces |= {k: faces[k][::-1] for k in ("back", "left")}
    return Cell(name, points, radius, count, number, list(cfg["volume_voxels_zyx"]), voxel,
                int(cfg["volume_downsample"]), faces)
