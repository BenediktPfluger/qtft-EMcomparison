# Figures

Every figure is a panel function `f(ax, datasets)`: it draws one axes from a list of datasets (the experiment and
0…n simulation runs; `qtft_em.datasets`). The same function draws the reference alone, one run or several runs in
one plot. Colours: the experiment black, the runs in the Okabe–Ito colours, in order (blue #0072B2, vermillion,
bluish green, reddish purple, orange, sky blue, yellow; distinct from black also in small dots and safe for
colour-blind readers).

Each figure is written as a 45 × 40 mm publication panel (`figures/<name>/<name>.pdf/.svg/.png`) and all of them
together into `report_<mode>.pdf` (e.g. `report_neuron_sem.pdf`, so the reports of the modes can be told apart side by
side): cover with the key values per dataset, then the extra pages below, then 3 × 3 panels per page with captions.

Legend labels: with one run "simulation"; with several runs the start of each run name (`Qt15_Ft60_L5000`, plus
`anch5nm`; labels used twice get (1), (2)). The report cover names every run in full.

Peaks: in the nearest-neighbour histograms and the pair correlations, "r = … nm" is written beside the peak of every
dataset (bin centre of the highest bin; maximum of g(r)), in its colour, without a line; with several datasets the
leftmost label goes left of its peak, the others right of theirs (`qtft_em.figures.peak_labels`).

Methods report of the SEM comparison, `methods_neuron_sem.pdf` (page PNGs in `methods_pages/`), per run the method
figures of the old notebook 03a (`figures/sem_methods.py`): S01–S03 one worked section per axis (side view of the box
with the section and the field of view, true-scale close-up with the counted Qt filled and the Qt outside the section
or only touching it open), S04 a gallery of virtual fields of view, S05 distributions over the fields per section
axis, S06 2D agglomerates against the true 3D clusters, S07 the detection rule (depth of the counted centres, profile
diameters).

Methods report of the FIB-SEM comparisons, `methods_hek_fibsem.pdf` / `methods_neuron_fibsem.pdf` (page PNGs in
`methods_pages/`, `figures/fibsem_methods.py`), written with every comparison, not with a reference alone:

| Page | Content |
|---|---|
| F01 segmentation (once) | the slice of the FIB-SEM with the most cage centres (≥ 120 nm from a face), cropped to 2 × 3 µm where they are densest, raw and with the cage outlines (colour = agglomerate, grey = none, white = left out); equivalent diameters of all cages with the size cut, the simulated Qt (55 nm) and the Qt shell (42 nm); voxels per cage. Only that slice of the raw and label image is read. Left out if either image is missing |
| F02 linking rule (per run) | a 300 nm slab of the EM volume and of the run's virtual volume (first replica), each where it holds the most agglomerated Qt (≥ 120 nm from the faces), at the same scale: every Qt a disc of its radius coloured by agglomerate, links ≤ 75 nm drawn |
| F03 edges (per run) | share of the agglomerates (and of their Qt) at the border, EM against every replica; their size inside and at the border; table per replica with the Qt removed at the faces (edge-removed segmentation). Variant `box`: no edges |
| F04 virtual volumes (per run) | the window of every replica in its periodic box (three projections); table per replica: offset, Qt analysed, removed at faces, Qt/µm³ in the volume (the Qt analysed, after the removal at the faces, counted like the EM, whose segmentation has no cages touching a face) and in the box, against the EM (included cages / imaged volume) |
| F05 statistics and fits (per run) | per replica, pooled and EM: share of Qt in agglomerates, median nearest Qt, D_f, d_n, d_m; the D_f fit (≥ 10 Qt) and ⟨N(R)⟩ with the fit window shaded; which units are resampled |

Extra pages (after the cover):

| Page | Reports | Content |
|---|---|---|
| 3D view (`figures/view3d.py`) | both FIB-SEM modes (reference and comparison), SEM comparison | the whole EM volume (FIB-SEM) and the whole box of the first replica of every run, every Qt a shaded sphere at its centre (EM: equivalent radius of the segmented cage, simulation: Qt radius), coloured by agglomerate, grey = none; all panels at one scale; rendered as an image (`figures/spheres.py`: orthographic, back to front, Lambert shading with a highlight, farther spheres slightly darker). FIB-SEM comparisons outline the virtual FIB-SEM volume (dashed red) and show the periodic box shifted so that it lies in the centre |
| Agglomerates of about the same size (`figures/closeups.py`) | both FIB-SEM comparisons, the page after the 3D view | three rows from the EM (its median agglomerate, about twice that, the 90th percentile of the Qt per agglomerate), one column per dataset: the agglomerate closest in Qt count, preferring one not cut by the border (a cut one only when none away from it lies within a factor 1.5, then marked; simulation: from all replicas); shaded spheres (EM in slate grey, runs in their colours) with the links ≤ 75 nm; title: Qt, neighbours per Qt (other Qt within 75 nm), R_g; turned to the principal axes, seen from 30° above, one scale per row |
| example (`figures/sem_example.py`) | SEM comparison | as page C01 of 04a: the SEM field of view `neuron_sem.EXAMPLE_KEY`, raw and with its curated Qt outlines (colour = agglomerate); per run the virtual field of view with the largest agglomerate among those passing the SEM filter, as Qt profiles of the section and as outlines on grey noise. Needs the raw image and outline file directly in `data/neuron_sem/raw/` (`datasets.md`); without them the page is left out and the cover says so |

## FIB-SEM figure set (`qtft_em.figures.fibsem.FIGURES`), the same for both FIB-SEM modes

| Name | Content |
|---|---|
| `agglomeration` | share of all Qt in linked groups per size class (agglomerates = ≥ 5 Qt): neuron_fibsem 1 (isolated), 2–4, 5–10, 11–20, 21–50 and > 50 Qt; hek_fibsem, where most Qt sit in large agglomerates, 1, 2–4, 5–50, 51–200, 201–1000 and > 1000 Qt (`MODE_SIZE_CLASSES`, set per mode by `figures(mode)`) |
| `size_distribution` | fraction of agglomerates with ≥ k Qt (step line, log-log, as the SEM), dashed: power-law tail fit with τ and its 95 % interval |
| `nn_all` | nearest Qt of every Qt |
| `nn_inside` | nearest Qt in the same agglomerate (agglomerates ≥ 6 Qt), peak line |
| `rg_vs_n` | radius of gyration against Qt per agglomerate, **logarithmic Qt axis, linear R_g axis**; dashed: R_g = a N^ν (N ≥ 10) with ν and its 95 % interval |
| `rg_vs_n_fractal` | Qt per agglomerate against R_g (log-log) with D_f = 1/ν |
| `kappa2` | shape anisotropy κ² (agglomerates ≥ 10 Qt) |
| `axis_ratios` | c/a against b/a (agglomerates ≥ 10 Qt) |
| `packing` | packing fraction against size (agglomerates ≥ 10 Qt); dashed: c N^β with β, its 95 % interval and 1 − 3/D_f for comparison |
| `pair_correlation` | g(r) inside agglomerates |
| `neighbours_within_radius`, `neighbours_local_slope` | ⟨N(R)⟩ with the d_n fit over each dataset's automatic window ("no scaling range" without one), and its local slope with the window as a bar at d_n |
| `volume_within_radius`, `volume_local_slope` | ⟨M(R)⟩ with the d_m fit, and its local slope |

## Adding a figure

Write `p_<name>(ax, ds)` in the figure module of the mode and add one line `(name, title, caption, function)` to
its `FIGURES` list. Reports and panel exports pick it up; the data it needs must be in the result dict (and in
`save_result` / `load_result` if it is read back from a reference).

## SEM figure set (`qtft_em.figures.sem.FIGURES`), mode neuron_sem

The figures of notebook 04a (C02–C10), every panel on its own; the reference alone or with any number of runs.
Strip panels show SEM per FOV and per cell, then every run per virtual FOV; curves are pooled over cells (SEM) or replicas
(simulation; blocks of sections with fewer than 5 replicas) with a 95 % band; dashed curves: the random placement.

| Name | Content |
|---|---|
| `qt_density`, `agglomerate_density` | Qt and agglomerates per µm² (strips) |
| `fraction_in_agglomerates`, `excess_over_random`, `fraction_nn_within_link` | clustering (strips) |
| `nn_distribution`, `nn_cumulative` | nearest-neighbour distances, pooled and cumulative |
| `pair_correlation` | g(r) in the image plane |
| `linking_sweep` | fraction in agglomerates against the linking distance |
| `agglomerate_sizes` | agglomerate sizes, complementary cumulative; dashed: power-law tail fit with τ |
| `size_classes` | share of the counted Qt in linked groups (2D, in the image plane) of 1, 2–4, 5–10, 11–20 and > 20 Qt, pooled over the FOVs, 95 % interval from resampling cells (SEM) or blocks of sections (simulation) |
| `shape_rg`, `shape_max_diameter`, `shape_elongation`, `shape_area_fraction`, `shape_coordination`, `shape_nn_inside` | shapes of agglomerates not at the border (cumulative) |
| `size_vs_rg_fit` | Qt per agglomerate against R_g, log-log, with D = 1/ν |
| `rg_vs_size` | R_g against Qt per agglomerate, **linear axes**; dashed: R_g = a n^ν with ν |
| `area_fraction_vs_size` | Qt area fraction against Qt per agglomerate (not at the border); dashed: c n^β with β and 1 − 2/D |
| `profile_diameters` | Qt profile diameters: SEM outlines; simulation: the widest cut inside the section of the counted Qt (the diameter, or 40 nm up to it for a centre outside) |
