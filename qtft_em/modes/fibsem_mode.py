"""What both FIB-SEM modes (hek_fibsem, neuron_fibsem) share: settings, reference building, figures, volumes for the
viewer and the video, and the comparison of simulation runs with the reference.

A mode subclasses FibsemMode and provides its segmentation (`segment`: cage label volume, cage table, inputs) and,
optionally, a cage selection (`select`, e.g. a P(correct) filter). Everything after that is the same:

    cages → agglomerates (linked groups, giant split) → FIB-SEM analysis → data/<mode>/reference/<version>/

Edge-removed segmentations (`edge_removed`: every cage touching a face of the volume deleted, as in the curated
neuronal mask): an agglomerate counts as at the border if a cage centre lies within `edge_margin_nm` (Qt radius +
link distance) of a face, where a cut agglomerate's last cage ends up; the simulation's virtual volumes drop their
cages touching a face the same way (fibsem.process_run).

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
from ..agglomerates import LINK_NM, MIN_QT, SPLIT_MIN_QT, linked_groups, split_giants, touches_border
from ..datasets import datasets
from ..simulation import read_run
from .. import runs as rr
from .fibsem import FibsemSettings, analyse, load_result, process_run, save_result, write_figures


QT_RADIUS_NM = 27.5         # Qt radius in the edge margin (simulation; segmented neuronal cages: 27 nm equivalent)


@dataclass(frozen=True)
class FibsemModeSettings:
    """Settings shared by the FIB-SEM modes (a mode adds its inputs)."""
    voxel_nm: tuple = segmentation.VOXEL_NM
    link_nm: float = LINK_NM
    min_qt: int = MIN_QT
    split_min_qt: int | None = SPLIT_MIN_QT                 # giant split (None = off)
    edge_removed: bool = False                              # cages touching a face deleted in the segmentation
    fibsem: FibsemSettings = field(default_factory=FibsemSettings)

    @property
    def edge_margin_nm(self) -> float:
        """Border margin of edge-removed segmentations: a cage centre this close to a face marks its agglomerate
        as cut (the removed cage's centre lies within one radius of the face, its neighbour within one link)."""
        return QT_RADIUS_NM + self.link_nm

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
        report_<mode>.pdf if figures). Returns the folder."""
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
        if settings.edge_removed:            # no cage reaches a face: flag by the centres near a face instead
            volume_nm = np.multiply(shape_zyx, settings.voxel_nm)
            border = touches_border(P, agg, np.zeros(3), volume_nm, settings.edge_margin_nm).to_dict()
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
                                  volume_shape_zyx=list(shape_zyx),
                                  labels_file=str(self.labels_path(settings).relative_to(self.mode_dir)))
        provenance.write_manifest(out / "manifest.json", man)
        if figures:
            self.reference_figures(out)
        return out

    def reference_figures(self, ref_dir) -> Path:
        """Figures and report_<mode>.pdf of a reference (the experiment alone)."""
        ref_dir = Path(ref_dir)
        man = provenance.read_manifest(ref_dir / "manifest.json")
        s = man["settings"]
        notes = [f"Reference {man['version']} ({self.name}), built {man['created']}, qtft_em {man['qtft_em_commit']}.",
                 *[f"Input: {i['path']} (md5 {i['md5']})." for i in man["inputs"]],
                 *self.notes(man),
                 f"Agglomerates: linked groups, centres <= {s['link_nm']:g} nm apart, >= {s['min_qt']} Qt"
                 + (f"; agglomerates of >= {s['split_min_qt']} Qt split at their necks." if s.get("split_min_qt")
                    else "."),
                 *self._edge_note(s)]
        scenes = [self._em_scene(ref_dir)]
        return write_figures(datasets((self.label, load_result(ref_dir))), ref_dir, f"{self.label} reference",
                             self.name, notes, extra_pages=[lambda: self._cube_page(scenes, s)])

    def _em_scene(self, ref_dir):
        from ..figures.view3d import em_scene
        kv = load_result(ref_dir)["key_values"]
        return em_scene(pd.read_csv(Path(ref_dir) / "cages.csv"), kv["volume_zyx_nm"], self.label)

    def _cube_page(self, scenes, s, window: bool = False):
        from ..figures.view3d import SIM_TEXT, caption, cube_page
        n = len(scenes)
        radius = "EM: equivalent radius of the segmented cage" + ("; simulation: Qt radius" if n > 1 else "")
        sim = (SIM_TEXT + ("; dashed red: its virtual FIB-SEM volume, the box shifted periodically so that it lies in "
                           "the centre." if window else ".")) if n > 1 else ""
        cap = caption(radius, s["link_nm"], s["min_qt"], n, sim)
        return cube_page(scenes, f"{self.label}: 3D view" + (" and simulation" if len(scenes) > 1 else ""), cap)

    def _edge_note(self, s: dict) -> list[str]:
        if not s.get("edge_removed"):
            return []
        margin = self.settings_cls.from_dict(s).edge_margin_nm
        return [f"Cages touching a face of the volume removed in the segmentation; agglomerates with a cage centre "
                f"within {margin:g} nm of a face count as at the border."]

    # ---------------------------------------------------------------- viewer and video
    def volumes(self, version: str | None = None, agglomerates: bool = True, excluded: bool = False) -> dict:
        """Volumes for the viewer and the video: raw image (memory-mapped), cage labels of the cages in the
        analysis and, if asked, their agglomerates (0 = not agglomerated) and the cages left out by the selection."""
        man = provenance.read_manifest(self.reference_dir(version) / "manifest.json")
        settings = self.settings_cls.from_dict(man["settings"])
        labels = tifffile.imread(self.mode_dir / man["labels_file"])     # the segmentation of this reference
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
                     seed: int = 0, title: str | None = None, return_datasets: bool = False, colors=None):
        """Compare one or several simulation runs with the reference; returns out_dir.

        Every run is read from its EM export (qtft.em_export_run), processed like the experiment with the
        reference's settings (process_run: virtual FIB-SEM volume of the experiment's size by default) and written
        to out_dir/runs/<run name>/; the figures of the experiment and all runs go to out_dir/figures/ and
        report_<mode>.pdf; comparison.json records the reference version, the runs and their exports (md5), the settings
        and the commit. labels / colors: one per run (default: runs.labels_and_colors). return_datasets: return
        (out_dir, datasets) for the summary across modes."""
        ref = self.reference_dir(version)
        settings = self.settings_of(version)
        man = provenance.read_manifest(ref / "manifest.json")
        exp = load_result(ref)
        vol = exp["key_values"]["volume_zyx_nm"]
        out = Path(out_dir)
        labels, colors = rr.labels_and_colors(run_dirs, labels, colors)
        from ..figures.view3d import sim_scene
        sims, runs, scenes, methods = [], [], [self._em_scene(ref)], []
        for rd, lab, col in zip(run_dirs, labels, colors):
            sim = read_run(rd)
            res = process_run(sim, vol, settings, variant, seed)
            save_result(res, out / "runs" / sim.name)
            sims.append(res)
            methods.append(dict(label=lab, color=col, res=res, sim=sim, radius_nm=sim.radius_nm))
            runs.append(rr.run_record(rd, sim, lab))
            info = res["key_values"]["simulation"]
            win = ((info["windows"][sim.replicas[0]]["offset_zyx_nm"], info["volume_zyx_nm"]) if variant == "volume"
                   else None)
            scenes.append(sim_scene(sim, lab, settings.link_nm, settings.min_qt, win))
        rr.write_comparison(out, self.name, man, settings.as_dict(), runs, variant=variant, seed=seed)
        notes = [f"Reference {man['version']} ({self.name}); simulation variant '{variant}' (seed {seed}).",
                 rr.runs_line(runs),
                 "Simulation processed like the experiment: virtual FIB-SEM volume of the experiment's size (at most "
                 "the box), linked groups 75 nm, >= 5 Qt, giant split"
                 + ("; Qt touching a face of the volume removed, as in the segmentation." if settings.edge_removed
                    else ".") if variant == "volume" else
                 "Simulation: whole periodic box, linked groups 75 nm, >= 5 Qt, giant split; percolating groups "
                 "excluded."]
        ds = datasets((self.label, exp), list(zip(labels, sims)), colors)
        page = lambda: self._cube_page(scenes, settings.as_dict(), window=variant == "volume")  # noqa: E731
        close = lambda: self._closeup_page(ref, exp, settings, methods)                      # noqa: E731
        write_figures(ds, out, title or f"{self.label} vs simulation", self.name, notes, extra_pages=[page, close])
        if methods:
            self._write_methods(out, ref, man, settings, exp, methods)
        return (out, ds) if return_datasets else out

    def _closeup_page(self, ref, exp, settings, runs):
        """Agglomerates of about the same size, the EM and every run side by side (figures.closeups)."""
        from ..figures.closeups import closeup_page
        c = pd.read_csv(ref / "cages.csv")
        c = c[c["included"].astype(bool)]
        em = dict(label=self.label, color="black", points=c[["z_nm", "y_nm", "x_nm"]].to_numpy(),
                  labels=c["agglomerate"].fillna(0).to_numpy(int), radius_nm=c["equiv_diam_nm"].to_numpy() / 2,
                  table=exp["table"])
        sims = [dict(label=r["label"], color=r["color"], points=r["res"]["points"], labels=r["res"]["labels"],
                     radius_nm=r["radius_nm"], table=r["res"]["table"]) for r in runs]
        return closeup_page([em, *sims], settings.link_nm, f"{self.label}: agglomerates of about the same size")

    def _write_methods(self, out, ref, man, settings, exp, methods):
        """methods_<mode>.pdf (figures.fibsem_methods): the segmentation once, then linking, edges, virtual volumes
        and statistics of every run. F01 is left out if the raw or the label image is missing."""
        from ..figures.fibsem_methods import em_slice, write_methods
        cages = pd.read_csv(ref / "cages.csv")
        voxel = float(np.mean(np.atleast_1d(settings.voxel_nm)))
        raw, lab = self.raw_path(settings), self.mode_dir / man["labels_file"]
        sl = em_slice(raw, lab, cages, voxel) if raw.exists() and lab.exists() else None
        em = dict(label=self.label, cages=cages, slice=sl, voxel_nm=voxel,
                  volume_zyx_nm=exp["key_values"]["volume_zyx_nm"],
                  table=exp["table"], key_values=exp["key_values"], res=exp, link_nm=settings.link_nm,
                  min_qt=settings.min_qt, split_min_qt=settings.split_min_qt, edge_removed=settings.edge_removed,
                  edge_margin_nm=settings.edge_margin_nm, min_voxels=getattr(settings, "min_voxels", None),
                  sim_radius_nm=methods[0]["radius_nm"], raw_name=raw.name, labels_name=lab.name)
        write_methods(out / f"methods_{self.name}.pdf", em, methods, png_dir=out / "methods_pages")
