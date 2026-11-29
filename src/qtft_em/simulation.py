"""Read the EM export of a qtft run (qtft.em_export_run: <run>/em_export/qt_positions.csv + metadata.json).

This package never imports qtft; the export files are the interface. Positions are converted to the axis order of
this package, (z, y, x).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPORT_DIR = "em_export"
CSV_NAME = "qt_positions.csv"
JSON_NAME = "metadata.json"
REQUIRED_COLUMNS = ("replica", "particle_id", "x_nm", "y_nm", "z_nm", "x_unwrapped_nm", "y_unwrapped_nm",
                    "z_unwrapped_nm", "radius_nm", "cluster", "percolating")
REQUIRED_META = ("run_name", "replicas", "step", "time_s", "frame", "periodic", "boundary", "box_size_xyz_nm",
                 "qt_radius_nm", "parameters")


@dataclass
class SimRun:
    """One exported simulation run (all replicas pooled)."""
    run_dir: Path
    table: pd.DataFrame            # qt_positions.csv
    meta: dict                     # metadata.json

    @property
    def name(self) -> str:
        return self.meta["run_name"]

    @property
    def replicas(self) -> list[str]:
        return list(self.meta["replicas"])

    @property
    def periodic(self) -> bool:
        return bool(self.meta["periodic"])

    @property
    def box_zyx(self) -> np.ndarray:
        """Box lengths (nm) in (z, y, x) order."""
        return np.asarray(self.meta["box_size_xyz_nm"], float)[::-1].copy()

    @property
    def radius_nm(self) -> float:
        return float(self.meta["qt_radius_nm"])

    @property
    def params(self) -> dict:
        return self.meta["parameters"]

    def positions(self, replica: str | None = None, unwrapped: bool = False) -> np.ndarray:
        """(n, 3) Qt centres in (z, y, x) order: in the box (default) or unwrapped along the bonds."""
        t = self.table if replica is None else self.table[self.table["replica"] == replica]
        cols = ["z_unwrapped_nm", "y_unwrapped_nm", "x_unwrapped_nm"] if unwrapped else ["z_nm", "y_nm", "x_nm"]
        return t[cols].to_numpy(float)


def export_dir(run_dir: str | Path) -> Path:
    return Path(run_dir).expanduser() / EXPORT_DIR


def read_run(run_dir: str | Path) -> SimRun:
    """Read the pooled EM export of a run; fails if it is missing or not from qtft.em_export_run."""
    d = export_dir(run_dir)
    csv, js = d / CSV_NAME, d / JSON_NAME
    if not csv.exists() or not js.exists():
        raise FileNotFoundError(f"no EM export in {d}: run qtft.em_export_run(run_dir) first")
    meta = json.loads(js.read_text())
    table = pd.read_csv(csv, keep_default_na=False)
    missing = [k for k in REQUIRED_META if k not in meta] + [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise KeyError(f"{d}: missing {missing} - not an export of qtft.em_export_run; export the run again")
    table["percolating"] = table["percolating"].astype(str).str.lower().isin(("true", "1"))
    return SimRun(Path(run_dir).expanduser(), table, meta)
