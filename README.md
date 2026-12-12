# qtft-EMcomparison

Compares coarse-grained LAMMPS simulations of Qt encapsulin and ferritin agglomeration
([qtft-lammps](https://github.com/BenediktPfluger/qtft-lammps)) with electron microscopy data:

| Mode | Data |
|---|---|
| `hek_fibsem` | 3D FIB-SEM of a HEK293T cell |
| `neuron_fibsem` | 3D FIB-SEM of a glutamate-stimulated neuron |
| `neuron_sem` | 2D SEM of ultrathin sections of glutamate-stimulated neurons |

The experimental data are processed once into versioned references; a simulation run is then processed in exactly
the same way and compared with every reference. The package reads the export files of a qtft run
and never imports qtft.

## Notebooks

| Notebook | Content |
|---|---|
| `01_hek_fibsem.ipynb` | HEK FIB-SEM reference; napari viewer (raw / segmentation) and z video |
| `02_neuron_fibsem.ipynb` | neuronal FIB-SEM reference from the curated mask (optionally the earlier r9 mask with P(correct) variants); viewer and video |
| `03a_neuron_sem_select_fovs_COLAB.ipynb` | SEM field-of-view selection, on Google Colab (images and outlines on Google Drive) |
| `03b_neuron_sem_reference.ipynb` | neuronal SEM reference from that selection |
| `04_compare_runs.ipynb` | comparison of one or several runs with all EM references, with a summary (the same as `05_em_comparison.ipynb` in qtft-lammps) |

## Layout

| Folder | Content |
|---|---|
| `qtft_em/` | the Python package `qtft_em` |
| `notebooks/` | one notebook per mode (references, viewer, video) and the comparison of runs (`04`) |
| `data/<mode>/raw/` | experimental input data (not in git) |
| `data/neuron_sem/colab_selection/<selection>/` | the SEM field-of-view selection made on Colab (`03a`; not in git) |
| `data/<mode>/reference/<version>/` | the reference of one data version: tables, figures, report (not in git) |
| `data/manuscript/cache/` | FIB-SEM inputs of the manuscript figures, made from the raw data (not in git) |
| `docs/` | datasets, processing and metrics, figures, repository structure |
| `tests/` | tests (`pytest -q`; `-m "not slow"` without the experimental data) |

## Use

```python
from qtft_em import compare, compare_runs
compare(run_dir)                              # one run: <run>/em_comparison/ (all EM datasets)
compare_runs([run_a, run_b], out_dir)         # several runs in the same plots
compare(run_dir, seed=1)                      # the virtual sample cut elsewhere (variant="box": whole box in FIB-SEM)
```

`qtft_em.manuscript.manuscript_figures(run_dir)` draws the manuscript figures of a run
(`<run>/manuscript_figures/`, `docs/repo_structure.md`); `qtft_em.manuscript.to_manuscript_repo(folder, repo)` copies
one into the manuscript repository.

The run needs its EM export (`qtft.em_export_run(run_dir)` in qtft-lammps); the references are built once with the
notebooks `01`, `02`, `03b`. Comparing runs needs only the references (`data/<mode>/reference/`) and the SEM selection
(`data/neuron_sem/colab_selection/`), about 45 MB; the raw data only for building references, viewer, video
and the manuscript figures.

## Install

Into the conda env of qtft-lammps (`lammps`), editable, once:

```bash
conda activate lammps
pip install -e ~/qtft-EMcomparison[viewer,test]
```
