"""What both FIB-SEM modes (hek_fibsem, neuron_fibsem) share: settings, reference building, figures, volumes for the
viewer and the video, and the comparison of simulation runs with the reference.

A mode subclasses FibsemMode and provides its segmentation (`segment`: cage label volume, cage table, inputs) and,
optionally, a cage selection (`select`, e.g. a P(correct) filter). Everything after that is the same:

    cages → agglomerates (linked groups, giant split) → FIB-SEM analysis → data/<mode>/reference/<version>/

Writes files; no matplotlib (figures through modes.fibsem.write_figures).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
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


@dataclass(frozen=True)
class FibsemModeSettings:
    """Settings shared by the FIB-SEM modes (a mode adds its inputs)."""
    voxel_nm: tuple = segmentation.VOXEL_NM
    link_nm: float = LINK_NM
    min_qt: int = MIN_QT
    split_min_qt: int | None = SPLIT_MIN_QT                 # giant split (None = off)
    fibsem: FibsemSettings = field(default_factory=FibsemSettings)

    @property
    def rule(self) -> AgglomerateRule:
        return AgglomerateRule(self.link_nm, self.min_qt, self.split_min_qt)

    @property
    def rule_tag(self) -> str:
        """Agglomerate rule in a folder name, e.g. link75nm-min5_split2800."""
        split = f"_split{self.split_min_qt}" if self.split_min_qt else ""
        return f"link{self.link_nm:g}nm-min{self.min_qt}{split}"

    @property
    def version(self) -> str:
        raise NotImplementedError

    def as_dict(self) -> dict:
        d = asdict(self)
        d["version"] = self.version
        return d

    @classmethod
    def from_dict(cls, d: dict):
        """Settings from a manifest (lists back to tuples; unknown keys such as `version` ignored)."""
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in names and k != "fibsem"}
        kw["voxel_nm"] = tuple(kw.get("voxel_nm", segmentation.VOXEL_NM))
        fs = FibsemSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["fibsem"].items()})
        return cls(**kw, fibsem=fs)


def short_label(run_name: str) -> str:
    """Legend label of a run: the parts before the rate constants (Qt…_Ft…_L…), plus the bond model if anchored."""
    parts = run_name.split("_")
    head = [x for x in parts[:3] if x[:2] in ("Qt", "Ft") or x[:1] == "L"]
    return "_".join(head + [x for x in parts if x.startswith("anch")]) or run_name


def unique_labels(labels) -> list[str]:
    """Labels used more than once get (1), (2), ..."""
    labels = list(labels)
    return [f"{lab} ({labels[:i + 1].count(lab)})" if labels.count(lab) > 1 else lab for i, lab in enumerate(labels)]


class FibsemMode:
    """One FIB-SEM dataset: its folders, segmentation and everything built on it."""
    name = ""                       # mode = folder in data/
    label = ""                      # dataset name in figures and reports
    settings_cls = FibsemModeSettings

    def __init__(self):
        self.mode_dir = DATA_DIR / self.name
        self.raw_dir = self.mode_dir / "raw"
        self.seg_dir = self.mode_dir / "segmentation"
        self.ref_dir = self.mode_dir / "reference"
        self.media_dir = self.mode_dir / "media"

    # ---------------------------------------------------------------- provided by a mode
    def segment(self, settings, force: bool = False) -> tuple[np.ndarray, pd.DataFrame, dict]:
        """(cage label volume, cage table with label and z/y/x_nm, info with `inputs` (file records) and
        `result` (counts))."""
        raise NotImplementedError

    def labels_path(self, settings) -> Path:
        """The cage label volume on disk (viewer and video)."""
        raise NotImplementedError

    def raw_path(self, settings) -> Path:
        """The EM image shown in the viewer and the video."""
        raise NotImplementedError

    def select(self, cages: pd.DataFrame, settings) -> np.ndarray:
        """Cages that enter the analysis (default: all)."""
        return np.ones(len(cages), bool)

    def notes(self, man: dict) -> list[str]:
        """Mode-specific lines for the report cover."""
        return []

    # ---------------------------------------------------------------- reference
    def reference_dir(self, version: str | None = None) -> Path:
        """Folder of a reference version (default: the version of the default settings)."""
        return self.ref_dir / (version or self.settings_cls().version)

    def settings_of(self, version: str | None = None):
        """The settings a reference version was built with (from its manifest)."""
        man = provenance.read_manifest(self.reference_dir(version) / "manifest.json")
        return self.settings_cls.from_dict(man["settings"])

    def build_reference(self, settings=None, force_segmentation: bool = False, figures: bool = True) -> Path:
        """Build the reference and write it to reference/<version>/ (tables, curves, manifest; figures and
        report.pdf if figures). Returns the folder."""
        settings = settings or self.settings_cls()
        labels, cages, seg_info = self.segment(settings, force_segmentation)
        cages = cages.copy()
        cages["included"] = self.select(cages, settings)
        inc = cages[cages["included"]].reset_index(drop=True)
        P = inc[["z_nm", "y_nm", "x_nm"]].to_numpy()
        groups = linked_groups(P, settings.link_nm, settings.min_qt)
        if settings.split_min_qt:
            groups["agglomerate"] = split_giants(P, groups["agglomerate"], settings.min_qt, settings.split_min_qt)
            groups["agglomerated"] = groups["agglomerate"] > 0
        inc = pd.concat([inc, groups], axis=1)
        agg = inc["agglomerate"].to_numpy()
        fs = settings.fibsem
        sizes = pd.Series(agg[agg > 0]).value_counts()
        voxels, border = segmentation.group_voxels(labels, inc["label"], agg, sizes.index[sizes >= fs.shape_min],
                                                   settings.voxel_nm, fs.voxel_subsample)
        shape_zyx = labels.shape
        del labels
        res = analyse(P, agg, voxels=voxels, border=border, settings=fs)
        res["nn_all"] = m3.nearest_neighbour(P)
        summary = m3.agglomeration_summary(groups)
        summary["volume_zyx_nm"] = [n * v for n, v in zip(shape_zyx, settings.voxel_nm)]
        summary["n_cages_segmented"] = int(len(cages))
        res["key_values"] = {**summary, "nn_all_median_nm": float(np.median(res["nn_all"])) if len(P) else None,
                             **res["key_values"]}

        out = self.reference_dir(settings.version)
        save_result(res, out)
        all_cages = cages.merge(inc[["label", *groups.columns]], on="label", how="left")
        all_cages.to_csv(out / "cages.csv", index=False)
        man = provenance.manifest(inputs=seg_info["inputs"], settings=settings.as_dict(), mode=self.name,
                                  version=settings.version, segmentation=seg_info["result"],
                                  volume_shape_zyx=list(shape_zyx))
        provenance.write_manifest(out / "manifest.json", man)
        if figures:
            self.reference_figures(out)
        return out

    def reference_figures(self, ref_dir) -> Path:
        """Figures and report.pdf of a reference (the experiment alone)."""
        ref_dir = Path(ref_dir)
        man = provenance.read_manifest(ref_dir / "manifest.json")
        s = man["settings"]
        notes = [f"Reference {man['version']} ({self.name}), built {man['created']}, qtft_em {man['qtft_em_commit']}.",
                 *[f"Input: {i['path']} (md5 {i['md5']})." for i in man["inputs"]],
                 *self.notes(man),
                 f"Agglomerates: linked groups, centres <= {s['link_nm']:g} nm apart, >= {s['min_qt']} Qt"
                 + (f"; agglomerates of >= {s['split_min_qt']} Qt split at their necks." if s.get("split_min_qt")
                    else ".")]
        return write_figures(datasets((self.label, load_result(ref_dir))), ref_dir, f"{self.label} reference", notes)

    # ---------------------------------------------------------------- viewer and video
    def volumes(self, version: str | None = None, agglomerates: bool = True, excluded: bool = False) -> dict:
        """Volumes for the viewer and the video: raw image (memory-mapped), cage labels of the cages in the
        analysis and, if asked, their agglomerates (0 = not agglomerated) and the cages left out by the selection."""
        settings = self.settings_of(version) if (self.reference_dir(version) / "manifest.json").exists() \
            else self.settings_cls()
        labels = tifffile.imread(self.labels_path(settings))
        cages = pd.read_csv(self.reference_dir(version) / "cages.csv")
        inc = cages["included"].astype(bool).to_numpy()
        ids = cages["label"].to_numpy()

        def recolour(values):
            lut = np.zeros(int(labels.max()) + 1, np.uint16)
            lut[ids] = values
            return segmentation.apply_lut(lut, labels)

        out = {"raw": tifffile.memmap(self.raw_path(settings))}
        out["cages"] = recolour(np.where(inc, ids, 0)) if not inc.all() else labels
        if agglomerates:
            out["agglomerates"] = recolour(np.where(inc, cages["agglomerate"].fillna(0).to_numpy(int), 0))
        if excluded:
            out["excluded"] = recolour(np.where(inc, 0, ids))
        return out

    # ---------------------------------------------------------------- comparison with simulations
    def compare_runs(self, run_dirs, out_dir, labels=None, version: str | None = None, variant: str = "volume",
                     seed: int = 0, title: str | None = None, return_datasets: bool = False):
        """Compare one or several simulation runs with the reference; returns out_dir.

        Every run is read from its EM export (qtft.em_export_run), processed like the experiment with the
        reference's settings (process_run: virtual FIB-SEM volume of the experiment's size by default) and written
        to out_dir/runs/<run name>/; the figures of the experiment and all runs go to out_dir/figures/ and
        report.pdf; comparison.json records the reference version, the runs and their exports (md5), the settings
        and the commit. return_datasets: return (out_dir, datasets) for the summary across modes."""
        ref = self.reference_dir(version)
        settings = self.settings_of(version)
        man = provenance.read_manifest(ref / "manifest.json")
        exp = load_result(ref)
        vol = exp["key_values"]["volume_zyx_nm"]
        out = Path(out_dir)
        sims, runs = [], []
        for rd in run_dirs:
            sim = read_run(rd)
            res = process_run(sim, vol, settings.rule, settings.fibsem, variant, seed)
            save_result(res, out / "runs" / sim.name)
            sims.append(res)
            runs.append({"run_name": sim.name, "run_dir": str(Path(rd).expanduser()), "step": sim.meta["step"],
                         "time_s": sim.meta["time_s"], "n_replicas": len(sim.replicas),
                         "export": provenance.file_record(export_dir(rd) / CSV_NAME)})
        labels = unique_labels(labels or [short_label(r["run_name"]) for r in runs])
        for r, lab in zip(runs, labels):
            r["label"] = lab
        record = provenance.manifest(
            inputs=[r["export"] for r in runs], settings=settings.as_dict(), mode=self.name,
            reference_version=man["version"], reference_inputs=man["inputs"], reference_commit=man["qtft_em_commit"],
            variant=variant, seed=seed, runs=runs)
        provenance.write_manifest(out / "comparison.json", record)
        notes = [f"Reference {man['version']} ({self.name}); simulation variant '{variant}' (seed {seed}).",
                 "Runs: " + "; ".join(f"{r['label']} = {r['run_name']} (t = {r['time_s']:g} s, "
                                       f"{r['n_replicas']} replica{'s' if r['n_replicas'] > 1 else ''})" for r in runs),
                 "Simulation processed like the experiment: virtual FIB-SEM volume of the experiment's size (at most "
                 "the box), linked groups 75 nm, >= 5 Qt, giant split." if variant == "volume" else
                 "Simulation: whole periodic box, linked groups 75 nm, >= 5 Qt, giant split; percolating groups "
                 "excluded."]
        ds = datasets((self.label, exp), list(zip(labels, sims)))
        write_figures(ds, out, title or f"{self.label} vs simulation", notes)
        return (out, ds) if return_datasets else out
