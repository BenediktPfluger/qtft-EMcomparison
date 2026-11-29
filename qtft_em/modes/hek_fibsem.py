"""HEK FIB-SEM: reference built from the binary cage mask of one HEK293T cell.

    mask (data/hek_fibsem/raw/) → cages (segmentation, cached in data/hek_fibsem/segmentation/<mask>/)
    → agglomerates (linked groups 75 nm, ≥ 5 Qt; giants ≥ 2800 Qt split at their necks)
    → FIB-SEM analysis → data/hek_fibsem/reference/<version>/

The segmentation of every mask has its own cache folder, segmentation/mask-<version>_<first 8 md5 digits>/, reused while
the segmentation settings are unchanged; a reference records its folder, so viewer and video always show the
segmentation the reference was built from. Reference building, figures, volumes
and the comparison with simulations are shared with the neuronal FIB-SEM mode (fibsem_mode.py); the module
functions below are those of HEK. Writes files; no matplotlib.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import tifffile

from .. import provenance, segmentation
from .fibsem_mode import FibsemMode, FibsemModeSettings


@dataclass(frozen=True)
class HekSettings(FibsemModeSettings):
    """Inputs and settings of the HEK reference."""
    mask_file: str = "Binary_Masks_FIB-SEM_HEK_AggSen_v2.tif"
    raw_file: str = "FIB-SEM_HEK_AggSen.tif"                 # viewer and video only
    mask_version: str = "v2"
    min_voxels: int = segmentation.MIN_VOXELS
    flag_factor: float = segmentation.FLAG_FACTOR
    core_frac: float = segmentation.CORE_FRAC

    @property
    def version(self) -> str:
        """Folder name of the reference: mask version and agglomerate rule."""
        return f"mask-{self.mask_version}_{self.rule_tag}"

    def segmentation_settings(self) -> dict:
        return {k: getattr(self, k) for k in ("mask_file", "voxel_nm", "min_voxels", "flag_factor", "core_frac")}


class HekMode(FibsemMode):
    name = "hek_fibsem"
    label = "HEK FIB-SEM"
    settings_cls = HekSettings

    def seg_folder(self, settings) -> Path:
        """Cache folder of the segmentation of this mask (version and md5 of the mask file)."""
        return self.seg_dir / f"mask-{settings.mask_version}_{provenance.md5(self.raw_dir / settings.mask_file)[:8]}"

    def labels_path(self, settings) -> Path:
        return self.seg_folder(settings) / "cage_labels.tif"

    def raw_path(self, settings) -> Path:
        return self.raw_dir / settings.raw_file

    def segment(self, settings: HekSettings = HekSettings(), force: bool = False):
        """Cage labels and cage table, from the cache in segmentation/ if input and settings are unchanged."""
        mask_path = self.raw_dir / settings.mask_file
        folder = self.seg_folder(settings)
        labels_path, table_path, info_path = (folder / "cage_labels.tif", folder / "cages.csv",
                                              folder / "segmentation.json")
        record = provenance.file_record(mask_path, self.mode_dir)
        seg_settings = json.loads(json.dumps(settings.segmentation_settings()))
        if not force and info_path.exists() and labels_path.exists() and table_path.exists():
            info = json.loads(info_path.read_text())
            if info.get("inputs") == [record] and info.get("settings") == seg_settings:
                return tifffile.imread(labels_path), pd.read_csv(table_path), info
        mask = tifffile.imread(mask_path)
        labels, table, stats = segmentation.segment_binary_mask(mask, settings.voxel_nm, settings.min_voxels,
                                                                settings.flag_factor, settings.core_frac)
        del mask
        folder.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(labels_path, labels, compression="zlib")
        table.to_csv(table_path, index=False)
        info = {"inputs": [record], "settings": seg_settings, "result": stats, "shape_zyx": list(labels.shape),
                "qtft_em_commit": provenance.git_commit()}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
        return labels, table, info


HEK = HekMode()
MODE = HEK.name
MODE_DIR, RAW_DIR, SEG_DIR, REF_DIR, MEDIA_DIR = HEK.mode_dir, HEK.raw_dir, HEK.seg_dir, HEK.ref_dir, HEK.media_dir
segment = HEK.segment
build_reference = HEK.build_reference
reference_figures = HEK.reference_figures
reference_dir = HEK.reference_dir
settings_of = HEK.settings_of
volumes = HEK.volumes
compare_runs = HEK.compare_runs
