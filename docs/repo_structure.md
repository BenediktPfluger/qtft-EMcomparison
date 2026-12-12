# Repository structure

```
qtft-EMcomparison/
├── qtft_em/
│   ├── agglomerates.py        linked groups (75 nm, ≥ 5 Qt), giant split, periodic links, unwrapping, border flags
│   ├── segmentation.py        mask → cages (HEK split of touching cages), cage table, voxels per agglomerate
│   ├── simulation.py          read the qtft EM export of a run (SimRun)
│   ├── volumes.py             virtual FIB-SEM volumes: windows of the experiment's size in the simulation box
│   ├── metrics_3d.py          3D metrics (sizes, NN, gyration, packing, D_f, g(r), within-radius curves)
│   ├── metrics_2d.py          2D SEM metrics per FOV and agglomerate, random reference (from 02a)
│   ├── sectioning.py          virtual SEM sections of a simulated box (from 03a)
│   ├── fits.py                trend fits: power laws (R_g = a N^ν, packing), size tail τ (ML), automatic fit windows
│   ├── statistics.py          all errors and tests: bootstrap over agglomerates, replicas, cells or blocks, replica
│   │                          spread, median intervals, comparisons (02a, 04a)
│   ├── provenance.py          md5, git commit, manifest.json
│   ├── datasets.py            Dataset (label, result, experiment / simulation, colour)
│   ├── style.py               Nature figure style, panels, saving
│   ├── report.py              panels to files, report_<mode>.pdf (cover, extra pages, panels)
│   ├── compare.py             compare(run) / compare_runs(runs): all modes of a run, summary across modes
│   ├── runs.py                runs of a comparison: labels and colours (once for all modes), records, comparison.json
│   ├── viewer.py              napari 2D viewer, raw / segmentation toggle (extra [viewer])
│   ├── video.py               mp4: raw on top, segmentation below, through z
│   ├── figures/fibsem.py      the FIB-SEM figure set and the key values of the report cover
│   ├── figures/sem.py         the SEM figure set (from 04a) and the key values of its report cover
│   ├── figures/__init__.py    peak labels of the distance plots
│   ├── figures/view3d.py      3D page: EM volume and simulation boxes, Qt as spheres coloured by agglomerate
│   ├── figures/spheres.py     shaded spheres as an image (numpy renderer, orthographic view) for 3D page and close-ups
│   ├── figures/closeups.py    FIB-SEM comparison page: agglomerates of about the same size, EM and every run side by side
│   ├── figures/sem_example.py SEM example page: raw SEM image, curated outlines, virtual fields of view
│   ├── figures/fibsem_methods.py FIB-SEM methods report (F01–F05): segmentation, linking, edges, virtual volumes, fits
│   ├── figures/sem_methods.py SEM methods report (S01–S07 of 03a): worked sections, gallery, per-axis spread, 2D vs 3D
│   ├── manuscript/            manuscript figures of a run (one per EM dataset)
│   │   ├── em_inputs.py       FIB-SEM inputs, made from the raw data and kept in data/manuscript/cache/
│   │   ├── particles.py       the manuscript's Qt particles, from instance labels or a binary mask
│   │   ├── agglomerates.py    the manuscript's agglomerates (DBSCAN) and their convex-hull volumes
│   │   ├── prepare.py         prepare(run): everything the figures plot, as small files
│   │   ├── prepare_sem.py     the same for the SEM figure
│   │   ├── figure.py          manuscript_figures(run): prepare, copy the drawing code next to the inputs, draw
│   │   ├── folder_files.py    README, draft legend, manifest and the other files of a manuscript figure folder
│   │   ├── repo.py            to_manuscript_repo(folder, repo): copy a figure into the manuscript repository
│   │   └── figure_code/       the drawing code, copied into every figure: render_fibsem.py, render_sem.py
│   │                          (layout, → render.py), panels.py (style, panels), render_volume.py (ray-cast boxes)
│   └── modes/
│       ├── fibsem.py          FIB-SEM analysis (both FIB-SEM modes), a simulation run processed like it, save / load, figures
│       ├── fibsem_mode.py     what both FIB-SEM modes share: settings, build_reference, reference_figures, volumes
│       │                      for viewer and video, compare_runs (1…n runs against a reference)
│       ├── hek_fibsem.py      HEK: settings, segmentation of the binary mask (cached)
│       ├── neuron_fibsem.py   neuron: settings (curated mask, edge-removed; r9 + P(correct) filter), speckles
│       └── neuron_sem.py      SEM reference from a FOV selection of 03a (former 02a), reference report, runs cut
│                              into virtual sections, comparison table, compare_runs (former 04a)
├── notebooks/
│   ├── 01_hek_fibsem.ipynb    HEK reference, figures and report, napari viewer, video
│   ├── 02_neuron_fibsem.ipynb neuron references (all, P ≥ 0.5, P ≥ 0.8), handover check, napari viewer, video
│   ├── 03a_neuron_sem_select_fovs_COLAB.ipynb  former 01a, unchanged, runs on Colab only (FOV selection, overview PDFs)
│   ├── 03b_neuron_sem_reference.ipynb          SEM reference from the selection (former 02a)
│   └── 04_compare_runs.ipynb  compare runs with all their EM references
├── data/                      experimental data and references (see below)
├── legacy/                    old pipelines with their data and results (local only)
├── docs/                      datasets, processing and metrics, figures, this file (installation: README)
└── tests/                     pytest; `-m "not slow"` without the legacy data
```

## Files of a mode (`data/<mode>/`)

| Path | Content | Written by | In git |
|---|---|---|---|
| `raw/` | experimental input data | copied by hand | no |
| `segmentation/mask-<version>_<md5>/cage_labels.tif` | uint16 cage label volume of one mask (HEK; one folder per mask version and first 8 md5 digits of the mask file; the neuron uses its instance mask in `raw/`) | `hek_fibsem.segment()` | no |
| `segmentation/<mask folder>/cages.csv` | one row per cage: label, centroid (voxel, nm), voxels, volume, equivalent diameter (neuron: + `p_correct`, `main_reason`) | `segment()` of the mode | no |
| `segmentation/<mask folder>/segmentation.json` | inputs (path, size, md5), settings, counts, commit; the cache is reused while inputs and settings match | `segment()` of the mode | no |
| `reference/<version>/manifest.json` | inputs with md5, all settings, segmentation counts, volume shape, date, commit | `build_reference()` | no |
| `reference/<version>/cages.csv` | cage table + `included` (selection: speckles, P filter) and, for included cages, `component`, `component_size`, `agglomerate`, `agglomerated`, `isolated` | `build_reference()` | no |
| `reference/<version>/agglomerates.csv` | one row per agglomerate: size, centre, extent, NN, R_g, κ², axis ratios, eigenvalues (centres and voxels), packing, `touches_border` | `build_reference()` | no |
| `reference/<version>/size_distribution.csv` | agglomerates per size | `build_reference()` | no |
| `reference/<version>/fractal_dimensions.csv` | D_f, ν, τ (with k_min), β, d_n, d_m with errors or 95 % intervals, error method, fit window and how it was chosen (`auto`, `none`: no scaling range, `fixed`) | `build_reference()` | no |
| `reference/<version>/key_values.json` | headline numbers | `build_reference()` | no |
| `reference/<version>/curves/*.csv` | NN distances (all Qt, inside agglomerates), g(r), neighbours and volume within radius with local slope and fit window | `build_reference()` | no |
| `reference/<version>/figures/<name>/` | every figure as a 45 × 40 mm panel (PDF, SVG, PNG) | `reference_figures()` | no |
| `reference/<version>/report_<mode>.pdf` | cover with key values, 3D view of the imaged volume, all figures with captions | `reference_figures()` | no |
| `reference/<version>/report_pages/` | the report pages as PNG (quick look) | `reference_figures()` | no |
| `media/*.mp4` | raw / segmentation videos | notebook, `video.raw_vs_segmentation()` | no |

The `manifest.json` of a FIB-SEM reference also records `labels_file`, the cage label volume it was built from
(viewer and video use it).

Neuron segmentation folders: `segmentation/<mask version>_<md5>/` (e.g. `curated1129_…`, `r9_…`).
Reference version names: HEK `mask-<mask version>_link<link distance>nm-min<min Qt>[_split<split size>]`; neuron
`<mask version>_link…` (e.g. `curated1129_link75nm-min5_split2800`), with a probability table
`<mask version>-<all | p<P min>>_link…` (e.g. `r9-p0.5_link75nm-min5_split2800`).

The references (`reference/`) are not in git for now: they contain data derived from unpublished experiments (cage positions, agglomerates, figures). They are rebuilt by the notebooks.

## Comparison of runs (`hek_fibsem.compare_runs`, `neuron_fibsem.compare_runs(run_dirs, out_dir, version=…)`)

| Path in `out_dir` | Content |
|---|---|
| `comparison.json` | reference version, its inputs (md5) and commit; every run (name, folder, qtft commit, frame step and time, replicas, export md5, legend label); settings; variant and seed; date and qtft_em commit |
| `runs/<run name>/` | the processed run, the same files as a reference (`agglomerates.csv`, `size_distribution.csv`, `fractal_dimensions.csv`, `key_values.json` with a `simulation` entry: variant, frame, box, window size and position per replica, densities; `curves/`) |
| `figures/<name>/` | every figure with the experiment and all runs (45 × 40 mm panels); `figures/legend/` the run legend (several runs) |
| `report_<mode>.pdf` | cover with the key values of the experiment and every run, 3D view (EM volume and the box of every run), agglomerates of about the same size side by side, all figures with captions |
| `report_pages/` | the report pages as PNG |
| `methods_<mode>.pdf`, `methods_pages/` | the methods report (`figures/fibsem_methods.py`): F01 segmentation (one slice of the FIB-SEM with the cage outlines, cage sizes), then per run F02 linking rule, F03 edges, F04 virtual volumes and densities per replica, F05 per-replica values and fit windows |

Legend labels: "simulation" with one run, else the start of the run name (`Qt15_Ft60_L5000`, plus `anch5nm`); labels
used twice get (1), (2).

## Neuronal SEM (`data/neuron_sem/`)

| Path | Content | Written by | In git |
|---|---|---|---|
| `colab_selection/<selection>/` | output of `03a` on Colab, copied from Drive: `selection/` (`selection.json`, `fov_table.csv`, `particles_with_clusters.csv`, overlap partners), overview PDFs, checks | `03a` (Colab) | no |
| `cache/fov_metrics_<hash>.pkl` | per-FOV metrics with the random reference, reused while selection and settings are unchanged | `neuron_sem.fov_metric_cache()` | no |
| `reference/<version>/fov_metrics.csv` | one row per FOV: counts, agglomerates, densities, random expectation, size classes (agglomerates `clusters_*`, Qt per linked-group size `qt_in_1`, `qt_in_2_4`, `qt_in_5_10`, `qt_in_11_20`, `qt_in_21plus`), overlap | `neuron_sem.build_reference()` | no |
| `reference/<version>/cell_metrics.csv` | one row per cell and round: all per-cell measures | `neuron_sem.build_reference()` | no |
| `reference/<version>/cluster_metrics.csv` | one row per agglomerate: size, R_g, max diameter, elongation, area fraction, density, coordination, NN inside, border, used for shape | `neuron_sem.build_reference()` | no |
| `reference/<version>/particle_metrics.csv` | one row per Qt of the selection: position, diameter, NN, agglomerate | `neuron_sem.build_reference()` | no |
| `reference/<version>/summary.csv` | median per measure, condition and round with 95 % interval | `neuron_sem.build_reference()` | no |
| `reference/<version>/fractal_dimension.csv` | size–R_g fit per round and condition: D = 1/ν, ν, intervals | `neuron_sem.build_reference()` | no |
| `reference/<version>/curves/` | `fov_arrays.npz` (per-FOV NN histograms, g(r), sweeps, observed and random), per-cell NN cumulative, g(r), linking sweep (CSV) | `neuron_sem.build_reference()` | no |
| `reference/<version>/key_values.json`, `manifest.json` | numbers of the fields and cells, and every measure as `<measure>_median_over_cells` with `_ci_lo_over_cells` / `_ci_hi_over_cells` (median over cells, 95 % interval from resampling cells; the comparison table holds medians over FOVs, Qt or agglomerates, the cover of a report says which); inputs (md5), settings incl. the minimum distance, the selection record, commit | `neuron_sem.build_reference()` | no |
| `reference/<version>/figures/`, `report_neuron_sem.pdf`, `report_pages/` | the SEM figure set of the reference alone | `neuron_sem.reference_figures()` | no |

Version name: `<selection without sel_>_cells-min<n>_edge-<excluded|included>`.

### SEM comparison (`neuron_sem.compare_runs(run_dirs, out_dir)`)

| Path in `out_dir` | Content |
|---|---|
| `comparison.json` | reference version, inputs and commit; every run with its qtft commit and sections (pixel size, merge distance, shape diameter, number of virtual FOVs, passing the filter), resampling unit of its intervals (`unit_kind`: `replica` from 5 replicas on, else `block`; `n_units`), export md5 and label; settings; date and commit |
| `comparison_table.csv` | the comparison table of every run (column `run`): SEM median and 95 % interval (FOVs and cells), simulation median and interval, difference, KS D, Wasserstein |
| `methods_neuron_sem.pdf`, `methods_pages/` | the methods report: how every run is cut into sections (S01–S07 of 03a) |
| `runs/<run name>/` | `fov_metrics.csv` (every virtual FOV, with the `qt_in_*` columns), `detections.csv`, `qt_in_fovs.csv` (every Qt with its true 3D cluster), `cluster_metrics.csv`, `comparison_table.csv` |
| `figures/<name>/`, `report_neuron_sem.pdf`, `report_pages/` | the SEM figure set with the reference and all runs, after the cover a 3D view of every run's box and the example page; run legend in `figures/legend/` |

## Manuscript figures (`manuscript.manuscript_figures(run_dir)` → `<run>/manuscript_figures/`)

Needs `em_export/` (`qtft.em_export_run`) and `manuscript_figures/simulation_data/` (`qtft.manuscript_export`) of the
run, for the FIB-SEM figures the raw data (`data/<folder>/raw/`, `datasets.md`), for the SEM figure its reference. The
FIB-SEM inputs are made from the raw data at the first use (`data/manuscript/cache/<dataset>/`, not in git) and again when
a raw file changes. Figures: `Figure_LAMMPS-Simulation_HEK-FIB-SEM/`, `Figure_LAMMPS-Simulation_Neuron-FIB-SEM/` and, for a periodic box larger
than the SEM field of view, `Figure_LAMMPS-Simulation_Neuron-SEM/`; each has `inputs/` (table below), `02_code/`
(`python 02_code/render.py` draws the figure again; needs numpy, scipy, pandas, matplotlib and Arial, neither this
package nor the run) and `outputs/` (`<figure>_final_figure.pdf`, `.svg` and `.png`, 180 × 170 mm;
`<figure>_numbers_for_legend.txt`). The other files are those of a figure folder of the manuscript repository
(`folder_files.py`): `README.md` with the draft legend, `LEGEND.md`, `STATUS.md`, `AGENTS.md`, `BUILD_MODES.json`,
`TESTED_ENVIRONMENT.json`, `manifest.json` (checksums). A folder is written again every time. Copy it into the
manuscript repository with `to_manuscript_repo(folder, repo, replace=False)`: it leaves out the `face_*.png` of the
FIB-SEM figures and names in `inputs/faces.json` the same faces of the experiment figures there
(`Figure_FIB-SEM_neuron_baseline`, `_glutamate`, `inputs/prepared_panels/`; checked: same size and orientation, mean
grey difference at most 1), lists them under `depends_on_figures` and keeps the Drive fields of an existing manifest
and its README section "Data on Google Drive".

Unlike the comparison reports, the two FIB-SEM figures use the manuscript's agglomerates (DBSCAN, 75 nm, at least 5 Qt,
no giant split) and its segmentation in every panel; the SEM figure uses the rule of the SEM comparison.

| File in `inputs/` | Content |
|---|---|
| `prepared.json` | run, frame, settings, sources and checksums, commits (this package, qtft) |
| `model.json`, `calcium.csv` | values of the model panel (from the run), calcium and loading over time |
| `snapshots.csv` | all particles of a 1.5 µm cube at the snapshot times, the cube closest to the average Qt number |
| `coordination.csv` | bound particles per number of bonds, with percent per replica and species |
| `densities.csv`, `nearest_neighbour.csv`, `pair_correlation.csv`, `group_sizes.csv`, `agglomerates.csv` | the statistics panels, per dataset (and replica); `agglomerates.csv`: size, R_g, hull volume (FIB-SEM) or hull area (SEM) |
| `numbers.json` | medians, peaks, fits and counts per dataset |
| `particles.csv`, `volume_<dataset>.npz`, `face_<dataset>_*.png`, `boxes.json` | FIB-SEM: particles, 8 nm label volumes (simulation: spheres on the same grid), EM faces of the boxes, z upward; `volume_simulation.npz` is the first replica |
| `equal_size.csv` | FIB-SEM: agglomerates of about the same size, experiment and simulation |
| `profiles.csv` | SEM: histogram of the Qt profile diameters |
| `sem_field.png`, `sem_outlines.csv`, `sem_field.json` | SEM: the example field of view and its Qt outlines |
| `section_qt.csv`, `section_image.csv`, `section.json` | SEM: the simulation box with the section that is cut, and its virtual image |

## Comparison across modes (`compare(run_dir)` → `<run>/em_comparison/`; `compare_runs(run_dirs, out_dir)`)

| Path | Content |
|---|---|
| `<mode>/` | the comparison of that mode (`hek_fibsem/`, `neuron_fibsem/`, `neuron_sem/`; files as above) |
| `summary.csv` | key numbers of every mode: one row per mode and measure, the experiment and every run |
| `summary.pdf`, `summary_pages/` | cover with these numbers, then per mode: share of Qt in agglomerates, nearest neighbours, R_g against agglomerate size (FIB-SEM: logarithmic size axis; SEM: linear axes) |
| `comparison.json` | modes requested and used per run, modes left out with the reason (`left_out`), references used, variant and seed, runs and their qtft commits (`qtft_commits`), date, commit |
