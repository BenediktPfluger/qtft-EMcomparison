"""Prepared inputs of the manuscript figures of one run.

    prepare(run_dir) → <run>/manuscript_figures/<figure>/inputs/    (FIGURES)

Everything is computed here, so that the script that draws a figure only plots these files and needs neither this
package nor the run. Needed in the run: em_export/ (qtft.em_export_run) and manuscript_figures/simulation_data/
(qtft.manuscript_export); for the FIB-SEM figures also the raw data in data/ (em_inputs.py), for the SEM figure the
reference of neuron_sem.

FIB-SEM figures: experiment and simulation through the same steps. The simulation is seen through a window of the
experiment's size (volumes.py; neuron: particles touching a face removed, as in its segmentation). Agglomerates:
DBSCAN as in the manuscript (agglomerates.py), in every panel. SEM figure: the virtual sections and the 2D rule of the
neuron_sem comparison.

Positions: columns x_nm, y_nm, z_nm; label volumes (z, y, x). prepared.json in every inputs folder records the run,
the settings, the frames and the sources.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics_3d as m3
from ..agglomerates import linked_groups, touches_border
from ..compare import modes_for
from ..modes.fibsem import FibsemSettings, analyse
from ..modes.hek_fibsem import HekSettings
from ..modes.neuron_fibsem import NeuronSettings
from ..provenance import file_record, git_commit
from ..simulation import EXPORT_DIR, SimRun, read_run
from ..volumes import cut_window, random_offset, window_size
from . import em_inputs
from .agglomerates import dbscan_labels, hull_volumes, sphere_volume

OUT_SUBDIR = "manuscript_figures"
SIM_DATA = "simulation_data"
SIM_FILES = ("snapshots.csv", "coordination.csv", "calcium.csv", "metadata.json")
SIM = "simulation"
CUTOUT_NM = 1500.0             # edge of the cut-out shown in the snapshots
CUTOUT_STEP_NM = 250.0         # grid of the positions tried for it
FIGURES = {"hek_fibsem": "Figure_LAMMPS-Simulation_HEK-FIB-SEM",
           "neuron_fibsem": "Figure_LAMMPS-Simulation_Neuron-FIB-SEM",
           "neuron_sem": "Figure_LAMMPS-Simulation_Neuron-SEM"}
SIZE_CLASSES = {"neuron_fibsem": [(5, 10), (11, 20), (21, 50), (51, None)],
                "hek_fibsem": [(5, 50), (51, 200), (201, 1000), (1001, None)]}
EM_DATASETS = {"neuron_fibsem": ("baseline", "glutamate"), "hek_fibsem": ("hek",)}   # the last one is compared
MODE_SETTINGS = {"neuron_fibsem": NeuronSettings, "hek_fibsem": HekSettings}


@dataclass(frozen=True)
class ManuscriptSettings:
    """Settings of the manuscript figures."""
    eps_nm: float = 75.0                         # DBSCAN, as in the manuscript
    min_samples: int = 5
    seed: int = 0                                # position of the virtual FIB-SEM volume
    equal_sizes_neuron: tuple = (12, 24, 40)     # Qt of the agglomerates shown side by side
    equal_sizes_hek: tuple = (20, 45, 90)


# ------------------------------------------------------------------------------------------------ one dataset (3D)
@dataclass
class Sample:
    """One imaged or simulated volume: particles with their agglomerates, label volume."""
    replica: str
    points: np.ndarray          # (n, 3) z, y, x (nm)
    labels: np.ndarray          # agglomerate 1..n, 0 = none
    radius_nm: np.ndarray       # per particle
    size_zyx: np.ndarray
    volume_voxels_zyx: list
    count: np.ndarray
    number: np.ndarray
    hull_um3: dict              # {agglomerate: convex-hull volume}
    offset_zyx: list | None = None

    @property
    def volume_um3(self) -> float:
        return float(np.prod(self.size_zyx)) / 1e9


def em_sample(cell: em_inputs.Cell, s: ManuscriptSettings) -> Sample:
    labels = dbscan_labels(cell.points, s.eps_nm, s.min_samples)
    return Sample("", cell.points, labels, cell.radius_nm, cell.size_zyx, cell.volume_voxels_zyx, cell.count,
                  cell.number, hull_volumes(cell.number, labels, cell.block_nm))


def simulation_samples(sim: SimRun, cell: em_inputs.Cell, edge_removed: bool, s: ManuscriptSettings) -> list[Sample]:
    """Every replica through a window of the experiment's size (the windows of modes.fibsem.process_run)."""
    box, r = sim.box_zyx, sim.radius_nm
    # whole voxels, so that the window and its label volume have one size
    voxels = np.floor(window_size(cell.size_zyx, box) / cell.voxel_nm + 1e-9).astype(int)
    size = voxels * cell.voxel_nm
    out = []
    for k, rep in enumerate(sim.replicas):
        off = random_offset(box, size, np.random.default_rng([s.seed, k]), sim.periodic)
        _, P = cut_window(sim.positions(rep), box, size, off, sim.periodic)
        if edge_removed:
            P = P[((P >= r) & (P <= size - r)).all(1)]
        labels = dbscan_labels(P, s.eps_nm, s.min_samples)
        count, number = sphere_volume(P, r, size, cell.voxel_nm, cell.downsample)
        out.append(Sample(rep, P, labels, np.full(len(P), r), size, voxels.tolist(), count, number,
                          hull_volumes(number, labels, cell.block_nm), off.tolist()))
    return out


def _pooled(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Points, labels (numbered on from sample to sample), replica and radius of all particles, and the offsets."""
    offsets, n = [], 0
    for x in samples:
        offsets.append(n)
        n += int(x.labels.max(initial=0))
    labels = np.concatenate([np.where(x.labels > 0, x.labels + o, 0) for x, o in zip(samples, offsets)])
    return (np.vstack([x.points for x in samples]), labels,
            np.concatenate([np.full(len(x.points), x.replica) for x in samples]),
            np.concatenate([x.radius_nm for x in samples]), offsets)


def analyse_samples(samples: list[Sample], border_nm: float | None, settings: FibsemSettings) -> dict:
    """modes.fibsem.analyse of a dataset. border_nm: agglomerates with a centre this close to a face of the volume are
    marked as cut (only used to choose the agglomerates shown side by side)."""
    P, labels, replica, radius, offsets = _pooled(samples)
    border = {}
    for x, o in zip(samples, offsets):
        hit = touches_border(x.points, x.labels, np.zeros(3), x.size_zyx, margin_nm=border_nm)
        border |= {int(a) + o: bool(v) for a, v in hit.items()}
    by_replica = bool(samples[0].replica)
    return analyse(P, labels, unit=replica if by_replica else None,
                   units=[x.replica for x in samples] if by_replica else None, border=border,
                   particle_radius_nm=float(np.median(radius)), settings=settings)


# ------------------------------------------------------------------------------------------------ 3D tables
def _finite(v):
    return float(v) if v is not None and np.isfinite(v) else None


def size_shares(points, labels, classes, link_nm: float) -> list[tuple[str, int]]:
    """Qt per class: alone (no other Qt within link_nm), in a small linked group outside the agglomerates (the Qt
    with label 0 linked within link_nm among themselves; a sparse chain of 5 or more without any DBSCAN core point
    counts here too, it is no agglomerate), and in agglomerates of every size class."""
    labels = np.asarray(labels)
    agg_size = np.bincount(labels, minlength=1)[labels] * (labels > 0)
    free = np.zeros(len(labels), int)
    out = labels == 0
    if out.any():
        free[out] = linked_groups(np.asarray(points, float)[out], link_nm, min_qt=1)["component_size"].to_numpy()
    rows = [("1", int((free == 1).sum())), ("2–4", int((free >= 2).sum()))]
    for lo, hi in classes:
        inside = (agg_size >= lo) & (agg_size <= (hi or np.inf))
        rows.append((f"{lo}+" if hi is None else f"{lo}–{hi}", int(inside.sum())))
    return rows


def fibsem_tables(samples: dict[str, list[Sample]], results: dict[str, dict], classes,
                 link_nm: float) -> tuple[dict, dict]:
    """The tables of panels d–g, i and j and the numbers per dataset."""
    T = {k: [] for k in ("particles", "agglomerates", "nearest_neighbour", "pair_correlation", "group_sizes",
                         "densities")}
    numbers = {}
    for name, parts in samples.items():
        res = results.get(name)
        offsets = _pooled(parts)[4]
        for x, o in zip(parts, offsets):
            key = dict(dataset=name, replica=x.replica)
            nn = m3.nearest_neighbour(x.points)
            sizes = np.bincount(x.labels, minlength=1)
            T["particles"].append(pd.DataFrame({**key, "x_nm": x.points[:, 2], "y_nm": x.points[:, 1],
                                                "z_nm": x.points[:, 0], "radius_nm": x.radius_nm,
                                                "agglomerate": x.labels}).round({c: 2 for c in (
                                                    "x_nm", "y_nm", "z_nm", "radius_nm")}))
            T["nearest_neighbour"].append(pd.DataFrame({**key, "nn_nm": np.round(nn, 3)}))
            T["group_sizes"].append(pd.DataFrame([
                {**key, "group_size": c, "n_qt": n, "percent": 100 * n / max(1, len(x.points))}
                for c, n in size_shares(x.points, x.labels, classes, link_nm)]))
            n_agg = int(x.labels.max(initial=0))
            T["densities"].append(pd.DataFrame([{
                **key, "volume_um3": x.volume_um3, "n_qt": len(x.points), "n_agglomerates": n_agg,
                "qt_per_um3": len(x.points) / x.volume_um3, "agglomerates_per_um3": n_agg / x.volume_um3,
                "fraction_in_agglomerates": float((x.labels > 0).mean()) if len(x.labels) else np.nan}]))
            rg = (res["table"]["Rg_nm"].reindex(range(1 + o, n_agg + 1 + o)).to_numpy() if res is not None
                  else np.full(n_agg, np.nan))
            T["agglomerates"].append(pd.DataFrame({
                **key, "agglomerate": np.arange(1, n_agg + 1), "n_qt": sizes[1:n_agg + 1], "rg_nm": rg,
                "hull_volume_um3": [x.hull_um3[a] for a in range(1, n_agg + 1)]}))
        nn = np.concatenate([m3.nearest_neighbour(x.points) for x in parts])
        hull = np.concatenate([list(x.hull_um3.values()) for x in parts])
        num = {"nn_median_nm": _finite(np.median(nn)) if len(nn) else None,
               "hull_median_um3": _finite(np.median(hull)) if len(hull) else None, "n_agglomerates": len(hull)}
        if res is not None:
            t = res["table"].dropna(subset=["Rg_nm"])
            big = t[t["n_qt"] >= m3.DF_MIN_N]
            Df = _finite(res["Df"]) if len(big) >= 2 else None
            num |= {"gr_peak_nm": _finite(res["gr_peak_nm"]), "D_f": Df, "D_f_err": _finite(res["Df_err"]),
                    "D_f_min_qt": m3.DF_MIN_N, "D_f_n_agglomerates": len(big),
                    "D_f_per_replica": {u: _finite(v) for u, v in res["Df_unit"].items()}}
            if Df is not None:                   # the fit line: log N = c0 + D_f log R_g through the mean
                num |= {"D_f_log_intercept": float(np.log(big["n_qt"]).mean() - Df * np.log(big["Rg_nm"]).mean()),
                        "D_f_rg_range_nm": [float(big["Rg_nm"].min()), float(big["Rg_nm"].max())]}
            curves = {"": res["gr"], **res.get("gr_unit", {})}
            for rep, g in curves.items():
                T["pair_correlation"].append(pd.DataFrame({"dataset": name, "replica": rep, "r_nm": res["gr_r_nm"],
                                                           "g": g}))
        numbers[name] = num
    return {k: pd.concat(v, ignore_index=True) for k, v in T.items() if v}, numbers


def equal_size_table(em: str, samples: dict, results: dict, sizes) -> pd.DataFrame:
    """Agglomerates of about the same size side by side: for every size the closest one of the experiment
    (figures.closeups.pick) and the simulated one closest to that; turned to their principal axes (longest axis along
    x). One row per particle."""
    from ..figures.closeups import _turned, pick
    data = {name: _pooled(samples[name]) for name in (em, SIM)}
    used, rows = {em: [], SIM: []}, []
    for target in sizes:
        wanted = target
        for name in (em, SIM):
            table = results[name]["table"]
            lab = pick(table, wanted, used[name])
            if lab is None:
                break
            used[name].append(lab)
            P, labels, _, radius, _ = data[name]
            m = labels == lab
            wanted = int(m.sum())
            Q = _turned(P[m][:, ::-1])
            rows.append(pd.DataFrame({"dataset": name, "target_qt": target, "n_qt": wanted,
                                      "cut_by_border": bool(table.loc[lab, "touches_border"]), "x_nm": Q[:, 0],
                                      "y_nm": Q[:, 1], "z_nm": Q[:, 2], "radius_nm": radius[m]}).round(2))
    if not rows:
        return pd.DataFrame(columns=["dataset", "target_qt", "n_qt", "cut_by_border", "x_nm", "y_nm", "z_nm",
                                     "radius_nm"])
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------------------------ simulation data
def read_sim_data(run_dir: Path, sim: SimRun) -> dict:
    """simulation_data/ of qtft.manuscript_export, checked against the EM export (same run and frame)."""
    d = run_dir / OUT_SUBDIR / SIM_DATA
    missing = [f for f in SIM_FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"{d}: {', '.join(missing)} missing - run qtft.manuscript_export(run_dir) first")
    meta = json.loads((d / "metadata.json").read_text())
    a = (meta["run_name"], meta["coordination"]["step"], list(meta["replicas"]))
    b = (sim.name, sim.meta["step"], sim.replicas)
    if a != b:
        raise ValueError(f"simulation_data and em_export are not of the same run and frame: {a} and {b} - export "
                         "both again")
    tables = {f.removesuffix(".csv"): pd.read_csv(d / f, keep_default_na=False)
              for f in SIM_FILES if f.endswith(".csv")}
    return {"meta": meta, **tables}


def snapshot_cutout(snap: pd.DataFrame, box, periodic: bool, edge: float = CUTOUT_NM) -> tuple[pd.DataFrame, list]:
    """The cube of the snapshots shown in the figure: the one whose number of Qt is closest to the average over the
    box in every snapshot (positions on a grid; the first of equal ones). Positions relative to its corner; returns
    (particles with their centre in the cube, edges of the cube)."""
    box = np.asarray(box, float)
    size = np.minimum(edge, box)
    last = box if periodic else box - size + 1e-9
    starts = [np.arange(0, max(l, 1e-9), CUTOUT_STEP_NM) if b > e else np.array([0.0])
              for l, b, e in zip(last, box, size)]
    xyz = ["x_nm", "y_nm", "z_nm"]
    frames = [g.loc[g["species"] == "Qt", xyz].to_numpy(float) for _, g in snap.groupby("step")]
    share = float(np.prod(size / box))

    def inside(P, o):
        rel = np.mod(P - o, box) if periodic else P - o
        return rel, ((rel >= 0) & (rel < size)).all(1)

    best, best_off = None, np.inf
    for o in np.stack(np.meshgrid(*starts, indexing="ij"), -1).reshape(-1, 3):
        off = sum(abs(inside(P, o)[1].sum() - share * len(P)) for P in frames)
        if off < best_off:
            best, best_off = o, off
    rel, ok = inside(snap[xyz].to_numpy(float), best)
    out = snap[ok].copy()
    out[xyz] = np.round(rel[ok], 3)
    return out.reset_index(drop=True), size.tolist()


def bound_shares(coordination: pd.DataFrame) -> pd.DataFrame:
    """Bound particles per number of bonds, with their percentage per replica and species. Every replica has a row for
    every number of bonds that occurs in any of them (0 particles where it has none), so that a mean over the replicas
    counts them all; a replica without bound particles of a species has no rows for it."""
    parts = []
    for species, c in coordination[coordination["n_bonds"] > 0].groupby("species", sort=False):
        n = c.pivot_table(index="replica", columns="n_bonds", values="n_particles", aggfunc="sum", fill_value=0)
        n = n[n.sum(axis=1) > 0]
        long = n.reset_index().melt(id_vars="replica", value_name="n_particles")
        long.insert(1, "species", species)
        long["percent_of_bound"] = 100 * long["n_particles"] / long["replica"].map(n.sum(axis=1))
        parts.append(long.sort_values(["replica", "n_bonds"]))
    if not parts:
        return pd.DataFrame(columns=["replica", "species", "n_bonds", "n_particles", "percent_of_bound"])
    return pd.concat(parts, ignore_index=True)


def shared_inputs(data: dict) -> tuple[dict, dict]:
    """Inputs of the panels every figure has (model, snapshots, coordination): tables and the model values."""
    meta = data["meta"]
    snap, cube = snapshot_cutout(data["snapshots"], meta["box_size_xyz_nm"], meta["periodic"])
    model = {**meta["model"], "box_nm": meta["box_size_xyz_nm"], "snapshot_cube_nm": cube,
             "snapshot_times_s": meta["snapshots"]["times_s"],
             "time_s": meta["coordination"]["time_s"], "replicas": meta["replicas"]}
    return {"snapshots": snap, "coordination": bound_shares(data["coordination"]), "calcium": data["calcium"]}, model


# ------------------------------------------------------------------------------------------------ writing
def _write(out: Path, tables: dict, jsons: dict) -> None:
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    for name, d in jsons.items():
        (out / f"{name}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _record(run_dir: Path, sim: SimRun, mode: str, s: ManuscriptSettings, qtft: dict, **extra) -> dict:
    return {"figure": FIGURES[mode], "run_name": sim.name, "replicas": sim.replicas, "frame": sim.meta["frame"],
            "step": sim.meta["step"], "time_s": sim.meta["time_s"], "settings": asdict(s),
            "qtft_em_commit": git_commit(), "qtft_commits": qtft,
            "run_files": [file_record(run_dir / EXPORT_DIR / f, run_dir) for f in ("qt_positions.csv",
                                                                                  "metadata.json")]
            + [file_record(run_dir / OUT_SUBDIR / SIM_DATA / f, run_dir) for f in SIM_FILES], **extra}


def _fibsem(mode: str, sim: SimRun, s: ManuscriptSettings, out: Path, data_dir) -> tuple[dict, dict, dict]:
    """FIB-SEM figure: label volumes and faces written to out; returns (tables, jsons, record)."""
    from matplotlib.image import imsave
    ms = MODE_SETTINGS[mode]()
    cells = {n: em_inputs.load_cell(n, data_dir) for n in EM_DATASETS[mode]}
    em = EM_DATASETS[mode][-1]
    samples = {n: [em_sample(c, s)] for n, c in cells.items()}
    samples[SIM] = simulation_samples(sim, cells[em], ms.edge_removed, s)
    margin = ms.edge_margin_nm if ms.edge_removed else sim.radius_nm
    results = {n: analyse_samples(samples[n], margin, ms.fibsem) for n in (em, SIM)}
    tables, numbers = fibsem_tables(samples, results, SIZE_CLASSES[mode], s.eps_nm)
    sizes = s.equal_sizes_hek if mode == "hek_fibsem" else s.equal_sizes_neuron
    tables["equal_size"] = equal_size_table(em, samples, results, sizes)
    boxes = {}
    for n, parts in samples.items():
        x, cell = parts[0], cells.get(n, cells[em])
        np.savez_compressed(out / f"volume_{n}.npz", count=x.count, number=x.number)
        faces = cells[n].faces if n in cells else {}
        for f, a in faces.items():
            imsave(out / f"face_{n}_{f}.png", a, cmap="gray", vmin=0, vmax=255)
        boxes[n] = {"replica": x.replica, "n_particles": len(x.points), "volume_voxels_zyx": x.volume_voxels_zyx,
                    "voxel_nm": cell.voxel_nm, "downsample": cell.downsample, "faces": sorted(faces),
                    "z_from_last_slice": n in em_inputs.Z_DOWN, "window_offset_zyx_nm": x.offset_zyx}
    record = {"em": {n: c.source for n, c in cells.items()}, "compared_dataset": em,
              "edge_removed": ms.edge_removed}
    return tables, {"numbers": numbers, "boxes": boxes}, record


def prepare(run_dir, figures=None, settings: ManuscriptSettings = ManuscriptSettings(), data_dir=None) -> dict:
    """Prepare the inputs of the manuscript figures of a run. figures: keys of FIGURES (None: all the run allows; the
    SEM figure needs a periodic box larger than the SEM field of view). Returns {key: inputs folder}; an existing
    inputs folder is replaced once the new one is complete."""
    run_dir = Path(run_dir).expanduser().resolve()
    sim = read_run(run_dir)
    allowed, why_not = modes_for(run_dir)
    if figures is None:
        figures = [f for f in FIGURES if f in allowed]
        for f in FIGURES:
            if f not in figures:
                print(f"{FIGURES[f]} left out: {why_not.get(f, 'not possible for this run')}")
    for f in figures:
        if f not in FIGURES:
            raise ValueError(f"unknown figure {f!r}: use {', '.join(FIGURES)}")
        if f not in allowed:
            raise ValueError(f"{FIGURES[f]} is not possible for this run: {why_not.get(f)}")
    data = read_sim_data(run_dir, sim)
    tables, model = shared_inputs(data)
    qtft = data["meta"].get("qtft_commits")
    done = {}
    for mode in figures:
        folder = run_dir / OUT_SUBDIR / FIGURES[mode]
        new = folder / "inputs.new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        try:
            if mode == "neuron_sem":
                from .prepare_sem import sem_inputs
                own, jsons, record = sem_inputs(sim, new)
            else:
                own, jsons, record = _fibsem(mode, sim, settings, new, data_dir)
            _write(new, {**tables, **own},
                   {**jsons, "model": model, "prepared": _record(run_dir, sim, mode, settings, qtft, **record)})
            shutil.rmtree(folder / "inputs", ignore_errors=True)
            new.rename(folder / "inputs")
        finally:
            shutil.rmtree(new, ignore_errors=True)
        done[mode] = folder / "inputs"
    return done
