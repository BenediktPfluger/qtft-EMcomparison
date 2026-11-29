# Datasets

The experimental files are not in git. They live in `data/<mode>/raw/` of a local copy.

## `hek_fibsem`: 3D FIB-SEM of a HEK293T cell

4 nm isotropic voxels, axes z, y, x.

| File | Use |
|---|---|
| `FIB-SEM_HEK_AggSen.tif` | raw EM image (viewer and video only) |
| `Binary_Masks_FIB-SEM_HEK_AggSen_v2.tif` | binary mask of the Qt cages (current version; v1 is outdated and not used) |

## `neuron_fibsem`: 3D FIB-SEM of a glutamate-stimulated neuron

Fixed 30 s after glutamate stimulation. 751 × 954 × 1675 voxels (z, y, x), 4 nm isotropic, one common frame for
all volumes.

| File | Use |
|---|---|
| `glutamate_EMcapsulin_instance_segmentation_model_r9_fullsize_20261123.tif` | instance mask of the Qt cages (model round 9, ids 1–1336, cytoplasm only, not curated) |
| `glutamate_EMcapsulin_object_probability_r9_20261124.csv` | P(correct) per object; `id_in_standard_file` = id in the r9 mask |
| `glutamate_organelle_masks_nucleus_mitochondria_fullsize_20261123.tif` | nucleus and mitochondria (not used yet) |
| `glutamate_data_corrected_wholepixel_normalised_20261122.tif` | registration-corrected image, the frame of all masks (viewer and video) |
| `FIB-SEM_neurons_glutamate_raw_imaging_data.tif` | raw image (viewing only) |

A curated cage mask will replace the r9 mask; it becomes a new reference version.

## `neuron_sem`: 2D SEM of glutamate-stimulated neurons

Ultrathin sections (about 70 nm), about 4 nm pixels. The raw images and curated outlines stay on Google Drive; the
field-of-view selection is made on Colab (`notebooks/03a_neuron_sem_select_fovs_COLAB.ipynb`) and its output is
copied to `data/neuron_sem/colab_selection/<selection>/`.

| Selection | Content |
|---|---|
| `sel_Glutamate_R3_min1cluster_link75nm-min5` | Glutamate, imaging round 3 (blind), FOVs with ≥ 1 agglomerate (linked groups, 75 nm, ≥ 5 Qt) |
