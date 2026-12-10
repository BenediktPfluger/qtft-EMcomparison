"""The manuscript figures of a run: prepared inputs, the drawing script next to them, and the drawn figure.

A figure folder is complete in itself and in the format of the manuscript repository: inputs/ (prepare.py), 02_code/
(copied from figure_code/), outputs/ and the README, legend and manifest (folder_files.py); `python
02_code/render.py` draws it again anywhere, without this package.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from ..figures import spheres
from .folder_files import write_folder_files
from .prepare import ManuscriptSettings, prepare

CODE = Path(__file__).resolve().parent / "figure_code"
SCRIPTS = {"hek_fibsem": "render_fibsem.py", "neuron_fibsem": "render_fibsem.py", "neuron_sem": "render_sem.py"}


def write_code(folder: Path, mode: str) -> Path:
    """Copy the drawing script of a figure to <folder>/02_code/ (replaced); returns render.py."""
    code = folder / "02_code"
    shutil.rmtree(code, ignore_errors=True)
    code.mkdir(parents=True)
    shutil.copyfile(CODE / SCRIPTS[mode], code / "render.py")
    for f in (CODE / "panels.py", CODE / "render_volume.py", Path(spheres.__file__)):
        shutil.copyfile(f, code / f.name)
    return code / "render.py"


def draw(folder: Path, mode: str) -> list[Path]:
    """Draw a prepared figure with its own script; returns the files in outputs/ (the old ones stay if it fails)."""
    script = write_code(folder, mode)
    outputs, old = folder / "outputs", folder / "outputs.old"
    if outputs.exists():                                # kept until the new figure is drawn
        shutil.rmtree(old, ignore_errors=True)
        outputs.rename(old)
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    if run.returncode:
        if old.exists():
            shutil.rmtree(outputs, ignore_errors=True)
            old.rename(outputs)
        raise RuntimeError(f"{script} failed:\n{run.stdout}{run.stderr}")
    shutil.rmtree(old, ignore_errors=True)
    write_folder_files(folder, mode)
    return sorted((folder / "outputs").iterdir())


def manuscript_figures(run_dir, figures=None, settings: ManuscriptSettings = ManuscriptSettings(),
                       data_dir=None) -> dict:
    """Prepare and draw the manuscript figures of a run (figures: keys of FIGURES, None = all the run allows).
    Returns {key: figure folder}."""
    out = {}
    for mode, inputs in prepare(run_dir, figures, settings, data_dir).items():
        out[mode] = inputs.parent
        draw(inputs.parent, mode)
    return out
