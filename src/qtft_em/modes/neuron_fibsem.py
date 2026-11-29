"""Neuronal FIB-SEM: reference built from the instance segmentation of one glutamate-stimulated neuron.

    r9 instance mask (one id per cage, data/neuron_fibsem/raw/) → cage table (cached in segmentation/)
    → selection by P(correct) of the object probability table (all / ≥ 0.5 / ≥ 0.8)
    → agglomerates (linked groups 75 nm, ≥ 5 Qt; giant split) → FIB-SEM analysis → reference/<version>/

The r9 mask (model round 9, not curated) is already one id per cage; P(correct) comes from the object probability
table (`id_in_standard_file` = id in the mask). A curated mask will replace r9: a new `mask_file` and
`mask_version` give a new reference version. The organelle mask (nucleus, mitochondria) is not used yet.
Reference building, figures, volumes and the comparison with simulations are those of fibsem_mode.py.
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

P_VARIANTS = (None, 0.5, 0.8)        # all cages, P(correct) >= 0.5, >= 0.8


@dataclass(frozen=True)
class NeuronSettings(FibsemModeSettings):
    """Inputs and settings of the neuronal reference."""
    mask_file: str = "glutamate_EMcapsulin_instance_segmentation_model_r9_fullsize_20261123.tif"
    prob_file: str | None = "glutamate_EMcapsulin_object_probability_r9_20261124.csv"
    mask_version: str = "r9"
    p_min: float | None = None                       # keep cages with P(correct) >= p_min (None = all)
    raw_file: str = "glutamate_data_corrected_wholepixel_normalised_20261122.tif"   # frame of the masks
    raw_original_file: str = "FIB-SEM_neurons_glutamate_raw_imaging_data.tif"     # viewing only

    @property
    def version(self) -> str:
        """Folder name: mask version, P filter and agglomerate rule, e.g. r9-p0.5_link75nm-min5_split2800."""
        sel = "all" if self.p_min is None else f"p{self.p_min:g}"
        return f"{self.mask_version}-{sel}_{self.rule_tag}"


class NeuronMode(FibsemMode):
    name = "neuron_fibsem"
    label = "neuron FIB-SEM"
    settings_cls = NeuronSettings

    def labels_path(self, settings) -> Path:
        return self.raw_dir / settings.mask_file

    def raw_path(self, settings) -> Path:
        return self.raw_dir / settings.raw_file

    def segment(self, settings: NeuronSettings = NeuronSettings(), force: bool = False):
        """Instance mask and cage table (with P(correct)), the table from the cache if the inputs are unchanged."""
        mask_path = self.labels_path(settings)
        inputs = [provenance.file_record(mask_path, self.mode_dir)]
        if settings.prob_file:
            inputs.append(provenance.file_record(self.raw_dir / settings.prob_file, self.mode_dir))
        table_path, info_path = self.seg_dir / "cages.csv", self.seg_dir / "segmentation.json"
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
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path, index=False)
        info = {"inputs": inputs, "settings": seg_settings, "shape_zyx": list(labels.shape),
                "result": {"n_cages": int(len(table))}, "qtft_em_commit": provenance.git_commit()}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
        return labels, table, info

    def select(self, cages: pd.DataFrame, settings: NeuronSettings) -> np.ndarray:
        if settings.p_min is None:
            return np.ones(len(cages), bool)
        return cages["p_correct"].to_numpy() >= settings.p_min

    def notes(self, man: dict) -> list[str]:
        p = man["settings"].get("p_min")
        return [f"Cages: {'all of the mask' if p is None else f'P(correct) >= {p:g}'} "
                f"(mask {man['settings']['mask_version']}, not curated)." if man["settings"]["mask_version"] == "r9"
                else f"Cages: {'all of the mask' if p is None else f'P(correct) >= {p:g}'} "
                     f"(mask {man['settings']['mask_version']})."]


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
