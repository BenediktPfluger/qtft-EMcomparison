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

Status: under construction. Working: the HEK and neuronal FIB-SEM references (`notebooks/01_hek_fibsem.ipynb`,
`02_neuron_fibsem.ipynb`) and the comparison of qtft runs with them (`hek_fibsem.compare_runs`,
`neuron_fibsem.compare_runs`); the neuronal SEM reference (`03b_neuron_sem_reference.ipynb`, from the selection of the
Colab notebook `03a`) and the comparison of runs with it in virtual sections (`neuron_sem.compare_runs`); `compare` / `compare_runs`
for all modes of a run with a summary (`04_compare_runs.ipynb`).

## Layout

| Folder | Content |
|---|---|
| `qtft_em/` | the Python package `qtft_em` |
| `notebooks/` | one notebook per mode (references, viewer, video) and the comparison of runs; `01`, `02`, `03a` (Colab), `03b` so far |
| `data/<mode>/raw/` | experimental input data (not in git) |
| `data/<mode>/reference/<version>/` | the reference of one data version: tables, figures, report (not in git) |
| `docs/` | installation, datasets, processing and metrics, figures, repository structure |
| `tests/` | tests (`pytest -q`; `-m "not slow"` without the experimental data) |

## Use

```python
from qtft_em import compare, compare_runs
compare(run_dir)                              # one run: <run>/em_comparison/ (all EM datasets)
compare_runs([run_a, run_b], out_dir)         # several runs in the same plots
compare(run_dir, seed=1)                      # the virtual sample cut elsewhere (variant="box": whole box in FIB-SEM)
```

The run needs its EM export (`qtft.em_export_run(run_dir)` in qtft-lammps); the references are built once with the
notebooks `01`, `02`, `03b`.

## Install

Into the conda env of qtft-lammps (`lammps`), editable, once:

```bash
conda activate lammps
pip install -e ~/qtft-EMcomparison[viewer,test]
```
