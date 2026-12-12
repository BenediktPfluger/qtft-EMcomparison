"""Copy a manuscript figure of a run into the manuscript repository: figures/<figure>/.

    to_manuscript_repo(figure_folder, repo, replace=False)

The FIB-SEM figures do not bring their own wall images of panel c (inputs/face_*.png): the experiment figures of the
repository already hold the same faces of the same image stacks (FACE_SOURCES). The copy names them in
inputs/faces.json, which panels.face_file reads, and its manifest lists them under depends_on_figures. Each one is
checked against the figure's own image first (same size and orientation, grey values within MAX_GREY_DIFF on average).

Fields of an existing manifest that only the repository knows (KEEP: Drive folder and files, raw-data declaration)
and the README section "Data on Google Drive" are kept when the figure is replaced.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from matplotlib.image import imread

FACE_SOURCES = {"baseline": "Figure_FIB-SEM_neuron_baseline", "glutamate": "Figure_FIB-SEM_neuron_glutamate"}
FACE_FILES = {"floor": "face_z_first.png", "back": "face_y_last.png", "left": "face_x_first.png"}
FACE_DIR = "inputs/prepared_panels"
MAX_GREY_DIFF = 1.0                    # mean absolute difference of two face images (0–255)
KEEP = ("build_modes", "drive_folder_path", "drive_folder_id", "drive_data_root_variable",
        "vendor_acquisition_files", "files_on_drive_only")
DRIVE_SECTION = "## Data on Google Drive"
GIT_ONLY = "`inputs/` holds everything that is drawn;"


def _grey(path: Path) -> np.ndarray:
    a = imread(path)
    a = a[..., 0] if a.ndim == 3 else a
    return np.round(a * 255).astype(int) if a.dtype.kind == "f" else a.astype(int)


def _sha(path: Path) -> dict:
    b = path.read_bytes()
    return {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}


def shared_faces(figure_folder: Path, repo: Path) -> dict:
    """{dataset: {wall: path relative to the figure folder}} for every face image of the figure; raises if the
    repository's image differs from the figure's own."""
    faces = {}
    for own in sorted((figure_folder / "inputs").glob("face_*.png")):
        _, name, wall = own.stem.split("_")
        if name not in FACE_SOURCES:
            raise ValueError(f"{own.name}: no figure in the repository has the faces of {name}")
        other = repo / "figures" / FACE_SOURCES[name] / FACE_DIR / FACE_FILES[wall]
        if not other.is_file():
            raise FileNotFoundError(other)
        a, b = _grey(own), _grey(other)
        if a.shape != b.shape:
            raise ValueError(f"{own.name}: {a.shape}, but {other.relative_to(repo)} has {b.shape}")
        diff = float(np.abs(a - b).mean())
        if diff > MAX_GREY_DIFF:
            raise ValueError(f"{own.name} differs from {other.relative_to(repo)} (mean grey difference {diff:.2f})")
        faces.setdefault(name, {})[wall] = f"../{FACE_SOURCES[name]}/{FACE_DIR}/{FACE_FILES[wall]}"
    return faces


def to_manuscript_repo(figure_folder, repo, replace: bool = False) -> Path:
    """Copy <run>/manuscript_figures/<figure>/ to <repo>/figures/<figure>/ (see the module docstring); returns it."""
    src, repo = Path(figure_folder), Path(repo)
    if not (repo / "figures").is_dir() or not (src / "manifest.json").is_file():
        raise ValueError(f"expected a figure folder and the manuscript repository: {src}, {repo}")
    dst = repo / "figures" / src.name
    faces = shared_faces(src, repo)
    old_manifest, old_drive = {}, ""
    if dst.exists():
        if not replace:
            raise FileExistsError(f"{dst} exists (replace=True to replace it)")
        old_manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
        readme = (dst / "README.md").read_text(encoding="utf-8")
        old_drive = readme[readme.index(DRIVE_SECTION):] if DRIVE_SECTION in readme else ""
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("face_*.png", "provenance", "__pycache__"))

    if faces:
        (dst / "inputs" / "faces.json").write_text(json.dumps(faces, indent=2) + "\n", encoding="utf-8")
        readme = (dst / "README.md").read_text(encoding="utf-8")
        readme = readme.replace(GIT_ONLY, "`inputs/` holds everything that is drawn except the wall images of panel c, "
                                "which `inputs/faces.json` takes from the FIB-SEM figures of this repository;")
        (dst / "README.md").write_text(readme.rstrip("\n") + ("\n\n" + old_drive if old_drive else "\n"),
                                       encoding="utf-8")
    elif old_drive:
        readme = (dst / "README.md").read_text(encoding="utf-8")
        (dst / "README.md").write_text(readme.rstrip("\n") + "\n\n" + old_drive, encoding="utf-8")

    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    for key in KEEP:
        if key in old_manifest:
            manifest[key] = old_manifest[key]
    if faces:
        manifest["depends_on_figures"] = {
            FACE_SOURCES[name]: {
                "relative_path": f"../{FACE_SOURCES[name]}",
                "reads": {f"{FACE_DIR}/{FACE_FILES[w]}": _sha(dst / rel) for w, rel in walls.items()},
                "note": "read only: wall images of panel c (inputs/faces.json); checked against this figure's own "
                        "faces of the same image stack before they replaced them"}
            for name, walls in faces.items()}
    files = {}
    for rel in manifest["files_in_git"]:
        if (dst / rel).is_file():
            files[rel] = _sha(dst / rel)
    if faces:
        files["inputs/faces.json"] = _sha(dst / "inputs" / "faces.json")
    manifest["files_in_git"] = dict(sorted(files.items()))
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dst
