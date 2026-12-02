# Processing and metrics

Experiment and simulation go through the same functions. Positions are cage centres in nm, axes (z, y, x).

## Agglomerates (`qtft_em.agglomerates`)

| Term | Definition |
|---|---|
| link | two cages whose centres are at most 75 nm apart (`LINK_NM`); minimum image in a periodic simulation box |
| linked group | connected component of the links (transitive) |
| agglomerate | linked group with at least 5 cages (`MIN_QT`), numbered by size (1 = largest) |
| not agglomerated | a cage in a linked group of fewer than 5 cages |
| isolated | a cage without any other cage within 75 nm |
| small group | a cage in a linked group of 2–4 cages |

| giant split | an agglomerate of ≥ 2800 Qt (`SPLIT_MIN_QT`) is cut at its thin necks (below); pieces with fewer than 5 Qt count as not agglomerated |

The same rule in every mode and for experiment and simulation.

**Giant split** (`split_giants`): large aggregates are often joined into one linked group by single bridges of
cages. Every agglomerate of at least 2800 Qt is binned into an occupancy grid of 80 nm, dilated by one bin; the
distance transform (Gaussian-smoothed, 2 bins) is flooded by a watershed from its peaks at least 300 nm apart (at
most the 4 strongest). An agglomerate without two separated density lobes stays whole. Settings of the HEK
pipeline (notebook 02). HEK: the 75 nm rule links one agglomerate of 7696 Qt; split: 2896 + 2312 + 1744 + 744.

| Function | Does |
|---|---|
| `split_giants(points, agglomerate, min_qt, split_min_qt)` | agglomerate labels after the giant split, renumbered by size |
| `linked_groups(points, link_nm, min_qt, box)` | one row per cage: `component`, `component_size`, `agglomerate` (0 = none), `agglomerated`, `isolated` |
| `unwrap_groups(points, labels, box)` | puts every group together across periodic faces (minimum image along a spanning tree of its links); `spans` = axes along which a group wraps around the box (percolating, no defined shape) |
| `touches_border(points, labels, lower, upper, margin_nm)` | groups with a centre within `margin_nm` of a face of a finite volume |

## 3D metrics (`qtft_em.metrics_3d`)

Ported from the HEK pipeline (notebook 06) without changing what they compute.

| Metric | Definition | Agglomerates used |
|---|---|---|
| share agglomerated / isolated / in small groups | fraction of all cages | all cages |
| size distribution | number of agglomerates with exactly n cages; tail fit P(k) ∝ k^−τ for k ≥ k_min (τ by maximum likelihood, k_min the size with the smallest KS distance between data and fit, Clauset, Shalizi and Newman 2009; ≥ 10 agglomerates in the tail, spanning ≥ 3× in size) | all agglomerates |
| nearest neighbour (all cages) | distance to the nearest other cage | all cages |
| nearest neighbour inside | distance to the nearest cage of the same agglomerate | n ≥ 6 |
| radius of gyration R_g | √(mean squared distance of the centres from their centroid) = √(λ1 + λ2 + λ3) | n ≥ 2 |
| κ², b/a, c/a | from the eigenvalues λ1 ≥ λ2 ≥ λ3 of the gyration tensor S = (1/N) Σ (r_i − r̄)(r_i − r̄)ᵀ; κ² = 1 − 3(λ1λ2 + λ2λ3 + λ1λ3)/(λ1 + λ2 + λ3)², b/a = √(λ2/λ1), c/a = √(λ3/λ1) | n ≥ 10 |
| packing fraction | Σ 4/3 π r³ / convex hull around the particles (points on every particle surface, 64 directions); trend φ = c N^β (OLS of log φ on log N); a fractal of dimension D_f has β = 1 − 3/D_f | n ≥ 10 |
| ν, D_f | R_g = a N^ν, OLS of log R_g on log N over the agglomerates (N is exact, the scatter is in R_g; fitting log N on log R_g instead biases D_f low), D_f = 1/ν | n ≥ 10 |
| g(r) | pair density inside agglomerates relative to N(N − 1)/V_hull (hull of the centres), observed and expected pairs summed over agglomerates | n ≥ 10 |
| neighbours within radius ⟨N(R)⟩ | mean number of other centres within R of a centre; slope in log-log = d_n | n ≥ 10 |
| volume within radius ⟨M(R)⟩ | mean occupied volume (segmented voxels; simulated spheres rasterised on the same 4 nm grid) within R of a centre; slope = d_m | n ≥ 10 |

The within-radius curves use log-spaced radii (`radius_grid`). Their slopes are fitted over a window chosen for
each dataset (`fits.plateau_window`, settings `window_*`): between 2 × its nearest-neighbour peak in agglomerates
(past the first neighbour shell) and 2 × the median R_g of the large agglomerates (before the curve saturates), the
widest stretch spanning at least a factor 1.7 in R whose local slope stays within ±0.25 of its median. The
requirement is a span, not a number of points: a finer grid adds points, but no range of scales. Without such a
stretch the agglomerates are too small for a scaling range, and d_n, d_m are not given (NaN, window "none"); ν
from R_g against N, which uses the size spread between agglomerates, is then the dimension measure. A fixed window
can still be given (`nr_fit`, `mr_fit`, datapoint indices). `slope_vs_start` and `window_systematic` show how much
the slope depends on the start of the window. Measured on the references: HEK 139–297 nm (d_n 2.46) and 139–331 nm
(d_m 2.45); the neuron agglomerates (median R_g of the large ones 86 nm) have no such stretch, nor have
simulations with similar agglomerates.

## Errors (`qtft_em.statistics`)

| Unit | Used for |
|---|---|
| agglomerate | one imaged FIB-SEM volume: cluster bootstrap of d_n, d_m, ν, τ, β (95 % intervals); OLS slope SE of D_f |
| replica | a simulation run: whole replicas resampled (the agglomerates of one box are not independent); mean ± SD over replicas |

## Segmentation (`qtft_em.segmentation`)

HEK FIB-SEM: binary cage mask (4 nm voxels) → 3D connected components (6-neighbourhood) → objects with fewer than
100 voxels removed (speckles; objects of exactly 100 stay) → touching cages split: blobs larger than 1.7 × the
median object volume are cut by an erosion-core watershed in their bounding box (distance transform thresholded
at 0.6 × the expected cage radius, one core per cage; fallback: peak_local_max seeds; else the blob stays) → cage
table (centroid in voxels and nm, voxels, volume, equivalent diameter). Ported from the HEK pipeline (notebook 01);
it reproduces its label volume voxel for voxel.

Neuronal FIB-SEM: the instance mask (curated by default, or r9) is already one id per cage; the cage table comes
from its regions (centroid, voxels, volume). Objects of fewer than 100 voxels are speckles and left out. With r9, the
table gets P(correct) and the main reason from the object probability table (`id_in_standard_file` = mask id), and a
reference uses all cages or only those with P(correct) ≥ `p_min` (0.5, 0.8). Left-out objects are marked
`included = False` in `cages.csv` and are not part of any metric or voxel.

Agglomerates touching the border of the imaged volume are flagged (`touches_border`); their size and shape are lower
bounds. Normally their voxels reach a face. In an edge-removed segmentation (`edge_removed`, the curated neuronal
mask: every cage touching a face deleted) no cage reaches a face; there an agglomerate is at the border if a cage
centre lies within `edge_margin_nm` = Qt radius + link distance = 102.5 nm of a face, where the last cage of a cut
agglomerate ends up. The flag is reported (`n_agglomerates_touches_border`), not used to leave agglomerates out.

## FIB-SEM analysis (`qtft_em.modes.fibsem.analyse`)

The phases of the HEK notebook 06 for one dataset: per-agglomerate table, nearest neighbours, gyration tensor of
the centres and of the occupied voxels (segmentation, or 55 nm spheres rasterised on the same 4 nm grid for a
simulation; every 3rd voxel), packing fraction, D_f, g(r), neighbours and volume within radius with their fits and
errors. With the legacy cluster labels, the legacy grid and the legacy fit windows it reproduces the legacy key
values and per-cluster tables of both the FIB-SEM data and the simulation exactly, except D_f, which is fitted the
other way round (`tests/test_fibsem_mode.py::test_reproduce_legacy_hek`).

The radius grid of the within-radius curves is fixed (42–5000 nm, 45 points; the legacy grid depended on the
datasets compared). The legacy fit windows were datapoints 11–26 for d_n and 5–26 for d_m.

## Simulation (`qtft_em.simulation`, `qtft_em.volumes`, `modes.fibsem.process_run`)

Input: the EM export of a qtft run (`qtft.em_export_run`: `<run>/em_export/qt_positions.csv`, `metadata.json`);
this package never imports qtft. Each run is processed with the settings of the reference it is compared with
(read from the reference's `manifest.json`), so experiment and simulation always use the same rule and metrics.

| Variant | Processing |
|---|---|
| `volume` (default) | every replica seen through one **virtual FIB-SEM volume**: a window of the experiment's size (z, y, x), at most the box length per axis (no periodic copies), at a random position (seed; anywhere in a periodic box, inside the box with walls). Cages by their centre, positions in the window frame. Linked groups (75 nm, ≥ 5 Qt) and giant split as for the experiment; an agglomerate whose cage sphere (simulation radius) reaches a window face is `touches_border`, like a segmented cage reaching the face of the imaged volume. Against an edge-removed reference, the Qt whose sphere reaches a window face are first removed (as the curation did; counted per window as `n_qt_removed_at_faces`) and the border flag uses the same 102.5 nm centre margin as the experiment. Nearest neighbours inside the window |
| `box` | the whole box: links and nearest neighbours across the periodic faces (minimum image), agglomerates put together across them; agglomerates wrapping around the box (percolating) are left out of the geometry. No border |

Both: the replicas are the bootstrap units (one replica → errors NaN); the voxel-based metrics use spheres of the
simulation's Qt radius on the same 4 nm grid. Example: HEK volume 2.0 × 3.1 × 8.8 µm, box 5 µm → window
2.0 × 3.1 × 5.0 µm.

The true bond clusters of the export are not used for the comparison (they are kept in the export for checks).

## 2D SEM (`qtft_em.metrics_2d`, `modes.neuron_sem`)

Ported from notebook 02a (and its module semmetrics.py) without changing what they compute; the settings are one
`SemSettings` object, random numbers come from generators passed in. The 2D agglomerates use the same linked-groups
core as 3D (`agglomerates.component_labels`; equally large agglomerates numbered by their first Qt); the intervals and
tests are in `statistics.py`.

| Step | Definition |
|---|---|
| FOV | analysed frame 1024 × 725 px (above the data bar) at the image's pixel size |
| overlaps | where FOVs of one overview overlap, the shared area is counted only in the first-acquired FOV (rectangles from the selection); Qt by centre, agglomerates by centroid; FOVs linked by overlaps form an overlap group with one frame, its agglomerates are found once on all its counted Qt (incl. partner FOVs outside the selection) and counted in the FOV holding most of their Qt |
| agglomerates | linked groups, centres ≤ 75 nm apart, ≥ 5 Qt (the rule of the selection); border: a Qt centre within 75 nm of the outer border of the overlap group's area; border agglomerates are counted but not used for shape measures |
| random reference | per FOV, 20 placements of the same number of Qt in the whole frame (minimum centre distance = 1st percentile of the observed nearest-neighbour distances, 30.6 nm), counted with the same window; seeded by the image key |
| per FOV | Qt and agglomerates per µm², share of Qt in agglomerates (and for the random reference), share with a neighbour ≤ 75 nm, size classes (agglomerates per class; Qt per linked-group size 1, 2–4, 5–10, 11–20, > 20, groups found on all Qt of the image, for overlapping FOVs on the counted Qt of the overlap group), NN histogram, g(r) with translation edge correction, linking-distance sweep 40–120 nm |
| per cell | sums over the cell's FOVs (cells with ≥ `min_fovs_per_cell` FOVs), then ratios; excess share = observed − random |
| per agglomerate | R_g, max diameter, elongation, hull area grown by the mean Qt radius, Qt area fraction, coordination (neighbours ≤ 75 nm), NN inside |
| summary | median over cells with a 95 % interval (cells resampled, 10 000 times); size–R_g fit D = 1/ν from R_g = a n^ν (log R_g on log n) on agglomerates not at the border, interval from resampling cells; size tail τ and area-fraction trend β as for FIB-SEM (figures) |

Reproduction of the R3 reference (`tests/test_metrics_2d.py::test_reproduce_legacy_02a`): FOV, cell, particle and
summary tables and the per-FOV metrics with their random reference are identical to 02a; agglomerates identical as a
set (the numbering of equally large agglomerates in one overlap group depends on the pandas version); D = 1.562 equal,
its interval differs in the third digit (02a drew it from the random stream of its figures).

## Virtual SEM sections (`qtft_em.sectioning`, `modes.neuron_sem.process_run`)

Ported from notebook 03a without changing what it computes. A run (periodic box, EM export) is cut into sections and
every section treated like one SEM image, with the settings of the SEM reference:

| Step | Definition |
|---|---|
| sections | 70 nm thick, parallel to the box faces (x, y, z), laid end to end; every Qt has the run's diameter (2 × export radius) |
| counting rule | a Qt counts if its widest cut inside the section is at least `min_profile_nm` = 40 nm (the SEM shows hardly any outlines below it: 2.9 % under 40 nm, p5 42.3 nm), i.e. its centre lies up to √(R² − 20²) outside the section: 17.4 nm for a 53 nm Qt, a cap of 9.1 nm inside, a counted layer of 105 nm and about 50 % more Qt per µm² than "centre inside". `SectionSettings.legacy()` is the rule of 03a (55 nm, centre inside) |
| profile | widest cut of the Qt inside the section: the full diameter for a centre inside the section (about two thirds of the counted Qt), 40 nm up to the diameter for a centre outside |
| field of view | one per section, exactly the SEM frame (1024 × 725 px at the median SEM pixel size, 4088 × 2894 nm), at a random position in the periodic section plane; the box must be larger than the frame |
| detections | projected Qt closer than the minimum distance of the SEM random reference (30.6 nm) are one detection at their mean position |
| metrics | those of the SEM (metrics_2d), whole frame counted; shape measures with the profiles scaled to the median diameter of the SEM outlines (50.6 nm) |
| FOV filter | the filter of the SEM selection (e.g. ≥ 1 agglomerate per FOV) |
| unit | for the 95 % intervals: the replicas (independent samples, like the SEM cells; all sections of a replica on all three axes form one unit) when at least 5 replicas have FOVs passing the filter (`min_cells_for_stats`); otherwise blocks of 8 consecutive sections (560 nm) of the one sample, whose intervals are too narrow because the blocks are not independent. The run records `unit_kind` and `n_units` (comparison.json, cover, table note) |

Comparison (`neuron_sem.comparison_table`, from 04a): per measure the SEM median with a 95 % interval (cells
resampled), the simulation median (replicas resampled, or blocks with fewer than 5 replicas), the difference, and the
distance between the distributions (Kolmogorov–Smirnov D, Wasserstein); no p-values (the number of virtual FOVs is
arbitrary). KS D is computed on values rounded to 1e-9, so equal values computed in another order count as ties.

Reproduction of the old Qt15 comparison (`tests/test_sectioning.py::test_reproduce_legacy_03a_04a`): the 03a tables
(213 sections, 2596 detections, 215 agglomerates) and per-FOV metrics, and the 04a comparison table (15 measures × 15
numbers) are identical. Not ported: the example page C01 of 04a (it needs a raw SEM image from Drive) and the 2D-vs-3D
tables of 03a.

## Which modes a run is compared with (`qtft_em.compare.modes_for`)

Every run is compared with every EM dataset, whatever cell and calcium protocol it models: a run models
agglomeration, and seeing it against every experiment shows which one a parameter set resembles (the reports name the
run's protocol). The only condition is technical: `neuron_sem` cuts virtual sections through a periodic box that must
be larger than the SEM field of view (4.1 µm); in a smaller or walled box it is left out, with the reason in
`comparison.json` (`left_out`).

`compare(run, modes=[...])` restricts the comparison to some modes (a mode left out for a run gives a warning). Default
references: HEK `mask-v2_link75nm-min5_split2800`, neuron FIB-SEM `curated1129_link75nm-min5_split2800`, SEM
`Glutamate_R3_min1cluster_link75nm-min5_cells-min1_edge-excluded`; others with `references={mode: version}`.
`variant` (`"volume"`, default, or `"box"`, see above; FIB-SEM only) and `seed` (default 0: where the virtual sample is
cut, i.e. the FIB-SEM windows and the SEM fields of view) go to every mode; the bootstrap seeds stay fixed.
