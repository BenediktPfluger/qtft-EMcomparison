"""HEK FIB-SEM: reference built from the binary cage mask of one HEK293T cell.

    mask (data/hek_fibsem/raw/) → cages (segmentation, cached in data/hek_fibsem/segmentation/)
    → agglomerates (linked groups 75 nm, ≥ 5 Qt; giants ≥ 2800 Qt split at their necks)
    → FIB-SEM analysis → data/hek_fibsem/reference/<version>/

The segmentation is reused while its inputs (md5) and settings are unchanged. Writes files; no matplotlib.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .. import DATA_DIR
from .. import metrics_3d as m3
from .. import provenance, segmentation
from ..agglomerates import LINK_NM, MIN_QT, SPLIT_MIN_QT, linked_groups, split_giants
from ..datasets import datasets
from ..simulation import CSV_NAME, export_dir, read_run
from .fibsem import AgglomerateRule, FibsemSettings, analyse, load_result, process_run, save_result, write_figures

MODE = "hek_fibsem"
MODE_DIR = DATA_DIR / MODE
RAW_DIR = MODE_DIR / "raw"
SEG_DIR = MODE_DIR / "segmentation"
REF_DIR = MODE_DIR / "reference"
MEDIA_DIR = MODE_DIR / "media"


@dataclass(frozen=True)
class HekSettings:
    """Inputs and settings of the HEK reference."""
    mask_file: str = "Binary_Masks_FIB-SEM_HEK_AggSen_v2.tif"
    raw_file: str = "FIB-SEM_HEK_AggSen.tif"                 # viewer and video only
    mask_version: str = "v2"
    voxel_nm: tuple = segmentation.VOXEL_NM
    min_voxels: int = segmentation.MIN_VOXELS
    flag_factor: float = segmentation.FLAG_FACTOR
    core_frac: float = segmentation.CORE_FRAC
    link_nm: float = LINK_NM
    min_qt: int = MIN_QT
    split_min_qt: int | None = SPLIT_MIN_QT                 # giant split (None = off)
    fibsem: FibsemSettings = field(default_factory=FibsemSettings)

    @property
    def version(self) -> str:
        """Folder name of the reference: mask version and agglomerate rule."""
        split = f"_split{self.split_min_qt}" if self.split_min_qt else ""
        return f"mask-{self.mask_version}_link{self.link_nm:g}nm-min{self.min_qt}{split}"

    def segmentation_settings(self) -> dict:
        return {k: getattr(self, k) for k in ("mask_file", "voxel_nm", "min_voxels", "flag_factor", "core_frac")}

    def as_dict(self) -> dict:
        d = asdict(self)
        d["version"] = self.version
        return d


# ------------------------------------------------------------------------------------------------ segmentation
def segment(settings: HekSettings = HekSettings(), force: bool = False) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Cage labels and cage table, from the cache in segmentation/ if inputs and settings are unchanged."""
    mask_path = RAW_DIR / settings.mask_file
    labels_path, table_path, info_path = (SEG_DIR / "cage_labels.tif", SEG_DIR / "cages.csv",
                                          SEG_DIR / "segmentation.json")
    record = provenance.file_record(mask_path, MODE_DIR)
    seg_settings = json.loads(json.dumps(settings.segmentation_settings()))
    if not force and info_path.exists() and labels_path.exists() and table_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("input") == record and info.get("settings") == seg_settings:
            return tifffile.imread(labels_path), pd.read_csv(table_path), info
    mask = tifffile.imread(mask_path)
    labels, table, stats = segmentation.segment_binary_mask(mask, settings.voxel_nm, settings.min_voxels,
                                                            settings.flag_factor, settings.core_frac)
    del mask
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(labels_path, labels, compression="zlib")
    table.to_csv(table_path, index=False)
    info = {"input": record, "settings": seg_settings, "result": stats, "shape_zyx": list(labels.shape),
            "qtft_em_commit": provenance.git_commit()}
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    return labels, table, info


# ------------------------------------------------------------------------------------------------ reference
def build_reference(settings: HekSettings = HekSettings(), force_segmentation: bool = False,
                    figures: bool = True) -> Path:
    """Build the HEK reference and write it to reference/<version>/ (tables, curves, manifest; figures and
    report.pdf if figures). Returns the folder."""
    labels, cages, seg_info = segment(settings, force_segmentation)
    P = cages[["z_nm", "y_nm", "x_nm"]].to_numpy()
    groups = linked_groups(P, settings.link_nm, settings.min_qt)
    if settings.split_min_qt:
        groups["agglomerate"] = split_giants(P, groups["agglomerate"], settings.min_qt, settings.split_min_qt)
        groups["agglomerated"] = groups["agglomerate"] > 0
    cages = pd.concat([cages, groups], axis=1)
    agg = cages["agglomerate"].to_numpy()
    fs = settings.fibsem
    sizes = pd.Series(agg[agg > 0]).value_counts()
    voxels, border = segmentation.group_voxels(labels, cages["label"], agg, sizes.index[sizes >= fs.shape_min],
                                               settings.voxel_nm, fs.voxel_subsample)
    shape_zyx = labels.shape
    del labels
    res = analyse(P, agg, voxels=voxels, border=border, settings=fs)
    res["nn_all"] = m3.nearest_neighbour(P)
    summary = m3.agglomeration_summary(groups)
    summary["volume_zyx_nm"] = [n * v for n, v in zip(shape_zyx, settings.voxel_nm)]
    res["key_values"] = {**summary, "nn_all_median_nm": float(np.median(res["nn_all"])), **res["key_values"]}

    out = REF_DIR / settings.version
    save_result(res, out)
    cages.to_csv(out / "cages.csv", index=False)
    man = provenance.manifest(
        inputs=[seg_info["input"]], settings=settings.as_dict(), mode=MODE, version=settings.version,
        segmentation=seg_info["result"], volume_shape_zyx=list(shape_zyx))
    provenance.write_manifest(out / "manifest.json", man)
    if figures:
        reference_figures(out)
    return out


def reference_figures(ref_dir) -> Path:
    """Figures and report.pdf of a reference (the experiment alone)."""
    ref_dir = Path(ref_dir)
    man = provenance.read_manifest(ref_dir / "manifest.json")
    notes = [f"Reference {man['version']} ({MODE}), built {man['created']}, qtft_em {man['qtft_em_commit']}.",
             f"Input: {man['inputs'][0]['path']} (md5 {man['inputs'][0]['md5']}).",
             "Agglomerates: linked groups, centres <= 75 nm apart, >= 5 Qt"
             + (f"; agglomerates of >= {man['settings']['split_min_qt']} Qt split at their necks."
                if man["settings"].get("split_min_qt") else ".")]
    return write_figures(datasets(("HEK FIB-SEM", load_result(ref_dir))), ref_dir, "HEK FIB-SEM reference", notes)


def reference_dir(version: str | None = None) -> Path:
    """Folder of a reference version (default: the version of the default settings)."""
    return REF_DIR / (version or HekSettings().version)


def volumes(version: str | None = None, agglomerates: bool = True) -> dict:
    """Volumes for the viewer and the video: raw (memory-mapped), cage labels and, if asked, agglomerate labels
    (cages recoloured by their agglomerate in the reference; 0 = not agglomerated)."""
    settings = HekSettings()
    out = {"raw": tifffile.memmap(RAW_DIR / settings.raw_file),
           "cages": tifffile.imread(SEG_DIR / "cage_labels.tif")}
    if agglomerates:
        cages = pd.read_csv(reference_dir(version) / "cages.csv")
        lut = np.zeros(int(out["cages"].max()) + 1, np.uint16)
        lut[cages["label"].to_numpy()] = cages["agglomerate"].to_numpy()
        out["agglomerates"] = segmentation.apply_lut(lut, out["cages"])
    return out


# ------------------------------------------------------------------------------------------------ comparison
def settings_of(version: str | None = None) -> HekSettings:
    """The settings a reference version was built with (from its manifest)."""
    d = dict(provenance.read_manifest(reference_dir(version) / "manifest.json")["settings"])
    fs = FibsemSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.pop("fibsem").items()})
    d.pop("version", None)
    d["voxel_nm"] = tuple(d["voxel_nm"])
    return HekSettings(**d, fibsem=fs)


def short_label(run_name: str) -> str:
    """Legend label of a run: the parts before the rate constants (Qt…_Ft…_L…), plus the bond model if anchored."""
    parts = run_name.split("_")
    head = [x for x in parts[:3] if x[:2] in ("Qt", "Ft") or x[:1] == "L"]
    return "_".join(head + [x for x in parts if x.startswith("anch")]) or run_name


def unique_labels(labels) -> list[str]:
    """Labels used more than once get (1), (2), ..."""
    labels = list(labels)
    out = []
    for i, lab in enumerate(labels):
        n = labels.count(lab)
        out.append(f"{lab} ({labels[:i + 1].count(lab)})" if n > 1 else lab)
    return out


def compare_runs(run_dirs, out_dir, labels=None, version: str | None = None, variant: str = "volume",
                 seed: int = 0, title: str | None = None) -> Path:
    """Compare one or several simulation runs with the HEK reference; returns out_dir.

    Every run is read from its EM export (qtft.em_export_run), processed like the experiment with the reference's
    settings (process_run: virtual FIB-SEM volume of the experiment's size by default) and written to
    out_dir/runs/<run name>/; the figures of the experiment and all runs go to out_dir/figures/ and report.pdf;
    comparison.json records the reference version, the runs and their exports (md5), the settings and the commit.
    """
    ref = reference_dir(version)
    settings = settings_of(version)
    man = provenance.read_manifest(ref / "manifest.json")
    exp = load_result(ref)
    vol = exp["key_values"]["volume_zyx_nm"]
    rule = AgglomerateRule(settings.link_nm, settings.min_qt, settings.split_min_qt)
    out = Path(out_dir)
    sims, runs = [], []
    for rd in run_dirs:
        sim = read_run(rd)
        res = process_run(sim, vol, rule, settings.fibsem, variant, seed)
        save_result(res, out / "runs" / sim.name)
        sims.append(res)
        runs.append({"run_name": sim.name, "run_dir": str(Path(rd).expanduser()), "step": sim.meta["step"],
                     "time_s": sim.meta["time_s"], "n_replicas": len(sim.replicas),
                     "export": provenance.file_record(export_dir(rd) / CSV_NAME)})
    labels = unique_labels(labels or [short_label(r["run_name"]) for r in runs])
    for r, lab in zip(runs, labels):
        r["label"] = lab
    record = provenance.manifest(
        inputs=[r["export"] for r in runs], settings=settings.as_dict(), mode=MODE, reference_version=man["version"],
        reference_inputs=man["inputs"], reference_commit=man["qtft_em_commit"], variant=variant, seed=seed, runs=runs)
    provenance.write_manifest(out / "comparison.json", record)
    notes = [f"Reference {man['version']} ({MODE}); simulation variant '{variant}' (seed {seed}).",
             "Runs: " + "; ".join(f"{r['label']} = {r['run_name']} (t = {r['time_s']:g} s, "
                                   f"{r['n_replicas']} replica{'s' if r['n_replicas'] > 1 else ''})" for r in runs),
             "Simulation processed like the experiment: virtual FIB-SEM volume of the experiment's size (at most the "
             "box), linked groups 75 nm, >= 5 Qt, giant split." if variant == "volume" else
             "Simulation: whole periodic box, linked groups 75 nm, >= 5 Qt, giant split; percolating groups excluded."]
    ds = datasets(("HEK FIB-SEM", exp), list(zip(labels, sims)))
    write_figures(ds, out, title or "HEK FIB-SEM vs simulation", notes)
    return out
