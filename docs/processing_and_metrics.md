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
| size distribution | number of agglomerates with exactly n cages | all agglomerates |
| nearest neighbour (all cages) | distance to the nearest other cage | all cages |
| nearest neighbour inside | distance to the nearest cage of the same agglomerate | n ≥ 6 |
| radius of gyration R_g | √(mean squared distance of the centres from their centroid) = √(λ1 + λ2 + λ3) | n ≥ 2 |
| κ², b/a, c/a | from the eigenvalues λ1 ≥ λ2 ≥ λ3 of the gyration tensor S = (1/N) Σ (r_i − r̄)(r_i − r̄)ᵀ; κ² = 1 − 3(λ1λ2 + λ2λ3 + λ1λ3)/(λ1 + λ2 + λ3)², b/a = √(λ2/λ1), c/a = √(λ3/λ1) | n ≥ 10 |
| packing fraction | Σ 4/3 π r³ / convex hull around the particles (points on every particle surface, 64 directions) | n ≥ 10 |
| D_f | slope of log N against log R_g over the agglomerates (OLS) | n ≥ 10 |
| g(r) | pair density inside agglomerates relative to N(N − 1)/V_hull (hull of the centres), observed and expected pairs summed over agglomerates | n ≥ 10 |
| neighbours within radius ⟨N(R)⟩ | mean number of other centres within R of a centre; slope in log-log = d_n | n ≥ 10 |
| volume within radius ⟨M(R)⟩ | mean occupied volume (segmented voxels; simulated spheres rasterised on the same 4 nm grid) within R of a centre; slope = d_m | n ≥ 10 |

The within-radius curves use log-spaced radii (`radius_grid`); their slopes are fitted over a window of datapoint
indices (`fit_window`; the windows are not fixed yet). `slope_vs_start` and `window_systematic` show how much the
slope depends on the window.

## Errors (`qtft_em.statistics`)

| Unit | Used for |
|---|---|
| agglomerate | one imaged FIB-SEM volume: cluster bootstrap of d_n, d_m; OLS slope SE of D_f |
| replica | a simulation run: whole replicas resampled (the agglomerates of one box are not independent); mean ± SD over replicas |

## Segmentation (`qtft_em.segmentation`)

HEK FIB-SEM: binary cage mask (4 nm voxels) → 3D connected components (6-neighbourhood) → objects with fewer than
100 voxels removed (speckles; objects of exactly 100 stay) → touching cages split: blobs larger than 1.7 × the
median object volume are cut by an erosion-core watershed in their bounding box (distance transform thresholded
at 0.6 × the expected cage radius, one core per cage; fallback: peak_local_max seeds; else the blob stays) → cage
table (centroid in voxels and nm, voxels, volume, equivalent diameter). Ported from the HEK pipeline (notebook 01);
it reproduces its label volume voxel for voxel.

Neuronal FIB-SEM: the r9 instance mask is already one id per cage; the cage table comes from its regions (centroid,
voxels, volume) and gets P(correct) and the main reason from the object probability table (`id_in_standard_file` =
mask id). A reference uses all cages or only those with P(correct) ≥ `p_min` (0.5, 0.8); left-out cages are marked
`included = False` in `cages.csv` and are not part of any metric or voxel.

Agglomerates touching the border of the imaged volume (their voxels reach a face) are flagged
(`touches_border`); their size and shape are lower bounds.

## FIB-SEM analysis (`qtft_em.modes.fibsem.analyse`)

The phases of the HEK notebook 06 for one dataset: per-agglomerate table, nearest neighbours, gyration tensor of
the centres and of the occupied voxels (segmentation, or 55 nm spheres rasterised on the same 4 nm grid for a
simulation; every 3rd voxel), packing fraction, D_f, g(r), neighbours and volume within radius with their fits and
errors. With the legacy cluster labels it reproduces the legacy key values and per-cluster tables of both the
FIB-SEM data and the simulation exactly (`tests/test_fibsem_mode.py::test_reproduce_legacy_hek`).

The radius grid of the within-radius curves is fixed (42–5000 nm, 45 points; the legacy grid depended on the
datasets compared). The fit windows (datapoints 11–26 for d_n, 5–26 for d_m) are the legacy ones and still open.

## Simulation (`qtft_em.simulation`, `qtft_em.volumes`, `modes.fibsem.process_run`)

Input: the EM export of a qtft run (`qtft.em_export_run`: `<run>/em_export/qt_positions.csv`, `metadata.json`);
this package never imports qtft. Each run is processed with the settings of the reference it is compared with
(read from the reference's `manifest.json`), so experiment and simulation always use the same rule and metrics.

| Variant | Processing |
|---|---|
| `volume` (default) | every replica seen through one **virtual FIB-SEM volume**: a window of the experiment's size (z, y, x), at most the box length per axis (no periodic copies), at a random position (seed; anywhere in a periodic box, inside the box with walls). Cages by their centre, positions in the window frame. Linked groups (75 nm, ≥ 5 Qt) and giant split as for the experiment; an agglomerate whose cage sphere (simulation radius) reaches a window face is `touches_border`, like a segmented cage reaching the face of the imaged volume. Nearest neighbours inside the window |
| `box` | the whole box: links and nearest neighbours across the periodic faces (minimum image), agglomerates put together across them; agglomerates wrapping around the box (percolating) are left out of the geometry. No border |

Both: the replicas are the bootstrap units (one replica → errors NaN); the voxel-based metrics use spheres of the
simulation's Qt radius on the same 4 nm grid. Example: HEK volume 2.0 × 3.1 × 8.8 µm, box 5 µm → window
2.0 × 3.1 × 5.0 µm.

The true bond clusters of the export are not used for the comparison (they are kept in the export for checks).
