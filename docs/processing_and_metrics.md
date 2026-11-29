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

The same rule in every mode and for experiment and simulation.

| Function | Does |
|---|---|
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
