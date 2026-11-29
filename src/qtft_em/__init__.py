"""qtft_em: comparison of qtft LAMMPS simulations with HEK FIB-SEM, neuronal FIB-SEM and neuronal SEM data.

The package reads the export files of a qtft run (it never imports qtft) and the experimental data in data/.
"""

from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

from .compare import compare, compare_runs, modes_for  # noqa: E402

__all__ = ["__version__", "REPO_ROOT", "DATA_DIR", "compare", "compare_runs", "modes_for"]
