# Repository structure

```
qtft-EMcomparison/
├── src/qtft_em/
│   ├── agglomerates.py        linked groups (75 nm, ≥ 5 Qt), giant split, periodic links, unwrapping, border flags
│   ├── segmentation.py        mask → cages (HEK split of touching cages), cage table, voxels per agglomerate
│   ├── simulation.py          read the qtft EM export of a run (SimRun)
│   ├── volumes.py             virtual FIB-SEM volumes: windows of the experiment's size in the simulation box
│   ├── metrics_3d.py          3D metrics (sizes, NN, gyration, packing, D_f, g(r), within-radius curves)
│   ├── statistics.py          bootstrap over agglomerates or replicas, replica spread
│   ├── provenance.py          md5, git commit, manifest.json
│   ├── datasets.py            Dataset (label, result, experiment / simulation, colour)
│   ├── style.py               Nature figure style, panels, saving
│   ├── report.py              panels to files, report.pdf
│   ├── viewer.py              napari 2D viewer, raw / segmentation toggle (extra [viewer])
│   ├── video.py               mp4: raw on top, segmentation below, through z
│   ├── figures/fibsem.py      the FIB-SEM figure set and the key values of the report cover
│   └── modes/
│       ├── fibsem.py          FIB-SEM analysis (both FIB-SEM modes), a simulation run processed like it, save / load, figures
│       ├── fibsem_mode.py     what both FIB-SEM modes share: settings, build_reference, reference_figures, volumes
│       │                      for viewer and video, compare_runs (1…n runs against a reference)
│       ├── hek_fibsem.py      HEK: settings, segmentation of the binary mask (cached)
│       └── neuron_fibsem.py   neuron: settings, r9 instance mask + P(correct), P filter
├── notebooks/
│   ├── 01_hek_fibsem.ipynb    HEK reference, figures and report, napari viewer, video
│   └── 02_neuron_fibsem.ipynb neuron references (all, P ≥ 0.5, P ≥ 0.8), handover check, napari viewer, video
├── data/                      experimental data and references (see below)
├── legacy/                    old pipelines with their data and results (local only)
├── docs/                      install, datasets, processing and metrics, figures, this file
└── tests/                     pytest; `-m "not slow"` without the legacy data
```

## Files of a mode (`data/<mode>/`)

| Path | Content | Written by | In git |
|---|---|---|---|
| `raw/` | experimental input data | copied by hand | no |
| `segmentation/cage_labels.tif` | uint16 cage label volume (HEK; the neuron uses its r9 mask) | `hek_fibsem.segment()` | no |
| `segmentation/cages.csv` | one row per cage: label, centroid (voxel, nm), voxels, volume, equivalent diameter (neuron: + `p_correct`, `main_reason`) | `segment()` of the mode | no |
| `segmentation/segmentation.json` | inputs (path, size, md5), settings, counts, commit; the cache is reused while inputs and settings match | `segment()` of the mode | no |
| `reference/<version>/manifest.json` | inputs with md5, all settings, segmentation counts, volume shape, date, commit | `build_reference()` | no |
| `reference/<version>/cages.csv` | cage table + `included` (selection, e.g. P filter) and, for included cages, `component`, `component_size`, `agglomerate`, `agglomerated`, `isolated` | `build_reference()` | no |
| `reference/<version>/agglomerates.csv` | one row per agglomerate: size, centre, extent, NN, R_g, κ², axis ratios, eigenvalues (centres and voxels), packing, `touches_border` | `build_reference()` | no |
| `reference/<version>/size_distribution.csv` | agglomerates per size | `build_reference()` | no |
| `reference/<version>/fractal_dimensions.csv` | D_f, d_n, d_m with errors, error method, fit window | `build_reference()` | no |
| `reference/<version>/key_values.json` | headline numbers | `build_reference()` | no |
| `reference/<version>/curves/*.csv` | NN distances (all Qt, inside agglomerates), g(r), neighbours and volume within radius with local slope and fit window | `build_reference()` | no |
| `reference/<version>/figures/<name>/` | every figure as a 45 × 40 mm panel (PDF, SVG, PNG) | `reference_figures()` | no |
| `reference/<version>/report.pdf` | cover with key values, all figures with captions | `reference_figures()` | no |
| `reference/<version>/report_pages/` | the report pages as PNG (quick look) | `reference_figures()` | no |
| `media/*.mp4` | raw / segmentation videos | notebook, `video.raw_vs_segmentation()` | no |

Reference version names: HEK `mask-<mask version>_link<link distance>nm-min<min Qt>[_split<split size>]`; neuron
`<mask version>-<all | p<P min>>_link…` (e.g. `r9-p0.5_link75nm-min5_split2800`).

The references (`reference/`) are not in git for now: they contain data derived from unpublished experiments (cage positions, agglomerates, figures). They are rebuilt by the notebooks.

## Comparison of runs (`hek_fibsem.compare_runs`, `neuron_fibsem.compare_runs(run_dirs, out_dir, version=…)`)

| Path in `out_dir` | Content |
|---|---|
| `comparison.json` | reference version, its inputs (md5) and commit; every run (name, folder, frame step and time, replicas, export md5, legend label); settings; variant and seed; date and qtft_em commit |
| `runs/<run name>/` | the processed run, the same files as a reference (`agglomerates.csv`, `size_distribution.csv`, `fractal_dimensions.csv`, `key_values.json` with a `simulation` entry: variant, frame, box, window size and position per replica, densities; `curves/`) |
| `figures/<name>/` | every figure with the experiment and all runs (45 × 40 mm panels); `figures/legend/` the run legend (several runs) |
| `report.pdf` | cover with the key values of the experiment and every run, all figures with captions |
| `report_pages/` | the report pages as PNG |

Legend labels: the start of the run name (`Qt15_Ft60_L5000`, plus `anch5nm`); labels used twice get (1), (2).
