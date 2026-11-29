# qtft-EMcomparison

Compares coarse-grained LAMMPS simulations of Qt encapsulin and ferritin agglomeration
([qtft-lammps](https://github.com/BenediktPfluger/qtft-lammps)) with electron microscopy data:

| Mode | Data |
|---|---|
| `hek_fibsem` | 3D FIB-SEM of a HEK293T cell |
| `neuron_fibsem` | 3D FIB-SEM of a glutamate-stimulated neuron |
| `neuron_sem` | 2D SEM of ultrathin sections of glutamate-stimulated neurons |

The experimental data are processed once into versioned references; a simulation run is then processed in exactly
the same way and compared with every reference it is meant for. The package reads the export files of a qtft run
and never imports qtft.

Status: under construction. Working: the HEK and neuronal FIB-SEM references (`notebooks/01_hek_fibsem.ipynb`,
`02_neuron_fibsem.ipynb`) and the comparison of qtft runs with them (`hek_fibsem.compare_runs`,
`neuron_fibsem.compare_runs`); the neuronal SEM reference (`03b_neuron_sem_reference.ipynb`, from the selection of the
Colab notebook `03a`) and the comparison of runs with it in virtual sections (`neuron_sem.compare_runs`).

## Layout

| Folder | Content |
|---|---|
| `src/qtft_em/` | the Python package `qtft_em` |
| `notebooks/` | one notebook per mode (references, viewer, video) and the comparison of runs; `01`, `02`, `03a` (Colab), `03b` so far |
| `data/<mode>/raw/` | experimental input data (not in git) |
| `data/<mode>/reference/<version>/` | the reference of one data version: tables, figures, report (not in git) |
| `docs/` | installation, datasets, processing and metrics, figures, repository structure |
| `tests/` | tests (`pytest -q`; `-m "not slow"` without the experimental data) |

## Install

Into the conda env of qtft-lammps (`lammps`), editable, once:

```bash
conda activate lammps
pip install -e ~/qtft-EMcomparison[viewer,test]
```
