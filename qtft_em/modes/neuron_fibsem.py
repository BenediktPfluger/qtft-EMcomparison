"""Neuronal FIB-SEM: reference built from the instance segmentation of one glutamate-stimulated neuron.

    instance mask (one id per cage, data/neuron_fibsem/raw/) → cage table (cached in segmentation/<mask>/)
    → selection (objects of >= min_voxels; for r9 optionally by P(correct)) → agglomerates (linked groups 75 nm,
    ≥ 5 Qt; giant split) → FIB-SEM analysis → reference/<version>/

Default: the curated mask of 29.11.2026, with every cage touching a face of the volume removed (`edge_removed`: the
border flag and the simulation's virtual volumes follow it, see fibsem_mode.py). The earlier model-round-9 mask
(not curated) stays available as R9, with P(correct) from its object probability table (`id_in_standard_file` = id
in the r9 mask; the curated mask has other ids, so no P filter there). The organelle mask (nucleus, mitochondria) is
not used yet. Reference building, figures, volumes and the comparison with simulations are those of fibsem_mode.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .. import provenance, segmentation
from .fibsem_mode import FibsemMode, FibsemModeSettings

P_VARIANTS = (None, 0.5, 0.8)        # r9: all cages, P(correct) >= 0.5, >= 0.8


@dataclass(frozen=True)
class NeuronSettings(FibsemModeSettings):
    """Inputs and settings of the neuronal reference (default: the curated, edge-removed mask)."""
    mask_file: str = "glutamate_EMcapsulin_instance_segmentation_curated_20261129_edge-removed.tif"
    prob_file: str | None = None                     # object probability table (r9 only)
    mask_version: str = "curated1129"
    p_min: float | None = None                       # keep cages with P(correct) >= p_min (None = all; needs prob_file)
    min_voxels: int = segmentation.MIN_VOXELS        # smaller objects are speckles (curation leftovers)
    edge_removed: bool = True
    raw_file: str = "glutamate_data_corrected_wholepixel_normalised_20261122.tif"   # frame of the masks
    raw_original_file: str = "FIB-SEM_neurons_glutamate_raw_imaging_data.tif"     # viewing only

    def __post_init__(self):
        if self.p_min is not None and not self.prob_file:
            raise ValueError("p_min needs a probability table (prob_file)")

    @property
    def version(self) -> str:
        """Folder name: mask version, P filter (with a probability table) and agglomerate rule, e.g.
        curated1129_link75nm-min5_split2800 or r9-p0.5_link75nm-min5_split2800."""
        if not self.prob_file:
            return f"{self.mask_version}_{self.rule_tag}"
        sel = "all" if self.p_min is None else f"p{self.p_min:g}"
        return f"{self.mask_version}-{sel}_{self.rule_tag}"


R9 = NeuronSettings(mask_file="glutamate_EMcapsulin_instance_segmentation_model_r9_fullsize_20261123.tif",
                    prob_file="glutamate_EMcapsulin_object_probability_r9_20261124.csv", mask_version="r9",
                    edge_removed=False)       # model round 9, not curated; replace(R9, p_min=0.5) for a P filter


class NeuronMode(FibsemMode):
    name = "neuron_fibsem"
    label = "neuron FIB-SEM"
    settings_cls = NeuronSettings

    def labels_path(self, settings) -> Path:
        return self.raw_dir / settings.mask_file

    def raw_path(self, settings) -> Path:
        return self.raw_dir / settings.raw_file

    def seg_folder(self, settings) -> Path:
        """Cache folder of the cage table of this mask (version and md5 of the mask file)."""
        return self.seg_dir / f"{settings.mask_version}_{provenance.md5(self.labels_path(settings))[:8]}"

    def segment(self, settings: NeuronSettings = NeuronSettings(), force: bool = False):
        """Instance mask and cage table (with P(correct) for r9), the table from the cache if the inputs are
        unchanged."""
        mask_path = self.labels_path(settings)
        inputs = [provenance.file_record(mask_path, self.mode_dir)]
        if settings.prob_file:
            inputs.append(provenance.file_record(self.raw_dir / settings.prob_file, self.mode_dir))
        folder = self.seg_folder(settings)
        table_path, info_path = folder / "cages.csv", folder / "segmentation.json"
        seg_settings = {"mask_file": settings.mask_file, "prob_file": settings.prob_file,
                        "voxel_nm": list(settings.voxel_nm)}
        labels = tifffile.imread(mask_path)
        if not force and info_path.exists() and table_path.exists():
            info = json.loads(info_path.read_text())
            if info.get("inputs") == inputs and info.get("settings") == seg_settings:
                return labels, pd.read_csv(table_path), info
        table = segmentation.cage_table(labels, settings.voxel_nm)
        if settings.prob_file:
            prob = pd.read_csv(self.raw_dir / settings.prob_file)
            prob = prob.rename(columns={"id_in_standard_file": "label"})[["label", "p_correct", "main_reason"]]
            table = table.merge(prob, on="label", how="left", validate="one_to_one")
            if table["p_correct"].isna().any():
                raise ValueError(f"{int(table['p_correct'].isna().sum())} cages of the mask have no P(correct)")
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path, index=False)
        info = {"inputs": inputs, "settings": seg_settings, "shape_zyx": list(labels.shape),
                "result": {"n_cages": int(len(table))}, "qtft_em_commit": provenance.git_commit()}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
        return labels, table, info

    def select(self, cages: pd.DataFrame, settings: NeuronSettings) -> np.ndarray:
        keep = cages["n_voxels"].to_numpy() >= settings.min_voxels
        if settings.p_min is not None:
            keep &= cages["p_correct"].to_numpy() >= settings.p_min
        return keep

    def notes(self, man: dict) -> list[str]:
        s = man["settings"]
        what = "curated" if not s.get("prob_file") else "not curated"
        sel = f"objects of >= {s['min_voxels']} voxels" + ("" if s.get("p_min") is None
                                                           else f" with P(correct) >= {s['p_min']:g}")
        return [f"Cages: {sel} (mask {s['mask_version']}, {what})."]


NEURON = NeuronMode()
MODE = NEURON.name
MODE_DIR, RAW_DIR, SEG_DIR, REF_DIR, MEDIA_DIR = (NEURON.mode_dir, NEURON.raw_dir, NEURON.seg_dir, NEURON.ref_dir,
                                                  NEURON.media_dir)
segment = NEURON.segment
build_reference = NEURON.build_reference
reference_figures = NEURON.reference_figures
reference_dir = NEURON.reference_dir
settings_of = NEURON.settings_of
volumes = NEURON.volumes
compare_runs = NEURON.compare_runs
