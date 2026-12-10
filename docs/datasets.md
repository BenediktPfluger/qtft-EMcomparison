# Datasets

The experimental files are not in git. They live in `data/<mode>/raw/` of a local copy.

## `hek_fibsem`: 3D FIB-SEM of a HEK293T cell

4 nm isotropic voxels, axes z, y, x.

| File | Use |
|---|---|
| `FIB-SEM_HEK_AggSen.tif` | raw EM image (viewer, video, manuscript figures) |
| `Binary_Masks_FIB-SEM_HEK_AggSen_v2.tif` | binary mask of the Qt cages (current version; v1 is outdated and not used) |

## `neuron_fibsem`: 3D FIB-SEM of a glutamate-stimulated neuron

Fixed 30 s after glutamate stimulation. 751 × 954 × 1675 voxels (z, y, x), 4 nm isotropic, one common frame for
all volumes.

| File | Use |
|---|---|
| `glutamate_EMcapsulin_instance_segmentation_curated_20261129_edge-removed.tif` | **curated** instance mask of the Qt cages (default; 989 objects, ids up to 1347, renumbered against r9; every cage touching a face of the volume removed) |
| `glutamate_EMcapsulin_instance_segmentation_model_r9_fullsize_20261123.tif` | instance mask of the Qt cages (model round 9, ids 1–1336, cytoplasm only, not curated) |
| `glutamate_EMcapsulin_object_probability_r9_20261124.csv` | P(correct) per object; `id_in_standard_file` = id in the r9 mask |
| `glutamate_organelle_masks_nucleus_mitochondria_fullsize_20261123.tif` | nucleus and mitochondria (not used yet) |
| `glutamate_data_corrected_wholepixel_normalised_20261122.tif` | registration-corrected image, the frame of all masks (viewer, video, manuscript figures) |
| `FIB-SEM_neurons_glutamate_raw_imaging_data.tif` | raw image (viewing only) |

References (`notebooks/02_neuron_fibsem.ipynb`): the curated mask, `curated1129_link75nm-min5_split2800` (default;
985 cages: the 4 objects of 3–9 voxels, curation leftovers, are left out by the 100-voxel speckle threshold). Against
r9, the curation removed 370 cages: the 95 touching a face of the volume (edge removal) and 275 others, mostly of low
P(correct) ("not spherical", "too small"); 966 curated cages coincide with an r9 cage, 23 are new or redrawn, 12
consist of several pieces (one cage each). Because the edge cages are removed, an agglomerate counts as at the border
if a cage centre lies within 102.5 nm (Qt radius + link distance) of a face; on r9 with its edge cages removed by hand,
this margin catches every agglomerate that lost a cage. The simulation's virtual volumes remove their Qt touching a
face the same way (`processing_and_metrics.md`).

The earlier r9 mask (`neuron_fibsem.R9`) in three variants of the object probability
table, `r9-all_…` (1336 cages), `r9-p0.5_…` (P(correct) ≥ 0.5: 1020 cages) and `r9-p0.8_…` (≥ 0.8: 820 cages). The
mask centroids equal the positions of the probability table (to 0.05 voxel). Check against the curation handover
(all r9 cages, DBSCAN 75 nm, min 5): nearest neighbour median 58.7 nm, 57 % in 43 agglomerates (largest 53), 26.5 %
without another cage within 75 nm, all reproduced.

A new mask is a new `mask_file` and `mask_version`, i.e. a new reference version; old versions stay.

## `neuron_baseline`: 3D FIB-SEM of an unstimulated neuron

Only in the manuscript figures. 668 × 498 × 2350 voxels (z, y, x), 4 nm isotropic.

| File | Use |
|---|---|
| `baseline_v5d_instances_r9_20261203.tif` | instance mask of the Qt cages (model round 9, **not curated**) |
| `baseline_data_corrected_v5d_registered_zflat_deskewed_cropped_destriped_zspacing_20261203.tif` | corrected image, the frame of the mask |
| `baseline_EMcapsulin_object_probability_r9_recentred_v5d_20261203.csv` | shape score per object (not used yet) |

## `neuron_sem`: 2D SEM of glutamate-stimulated neurons

Ultrathin sections (about 70 nm), about 4 nm pixels. The raw images and curated outlines stay on Google Drive; the
field-of-view selection is made on Colab (`notebooks/03a_neuron_sem_select_fovs_COLAB.ipynb`) and its output is
copied to `data/neuron_sem/colab_selection/<selection>/`.

| Selection | Content |
|---|---|
| `sel_Glutamate_R3_min1cluster_link75nm-min5` | Glutamate, imaging round 3 (blind), FOVs with ≥ 1 agglomerate (linked groups, 75 nm, ≥ 5 Qt) |

Example page of the SEM report: the raw image and the curated outline file of one field of view
(`neuron_sem.EXAMPLE_KEY`, by default F06, `EM2026-209_Cell04_08`), copied from the Drive folder
`Data44_MouseNeurons_Ftn_AgglomerationSensor_SEM` directly into `data/neuron_sem/raw/` (no sub-folders):

| File in `raw/` | From (Drive) | Use |
|---|---|---|
| `EM2026-209_Cell04_08.tif` | `Raw Data - all rounds/EM2026-209_Glutamate/Cell104/blind/site_cell0413/FOV/` | raw SEM image |
| `EM2026-209_Cell04_08.json` | `curation_output_blind/predictions_curated/EM2026-209/` | curated Qt outlines (checked against the curated table: ids, area and centroid within 1 px) |

Another example: copy its two files (paths in `01_images/page_index_<condition>.csv` of the selection) into `raw/`
and set `EXAMPLE_KEY`.
