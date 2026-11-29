# Figures

Every figure is a panel function `f(ax, datasets)`: it draws one axes from a list of datasets (the experiment and
0…n simulation runs; `qtft_em.datasets`). The same function draws the reference alone, one run or several runs in
one plot. Colours: the experiment black, the runs in the qtft run colours, in order.

Each figure is written as a 45 × 40 mm publication panel (`figures/<name>/<name>.pdf/.svg/.png`) and all of them
together into `report.pdf` (cover with the key values per dataset, then 3 × 3 panels per page with captions).

## FIB-SEM figure set (`qtft_em.figures.fibsem.FIGURES`), the same for both FIB-SEM modes

| Name | Content |
|---|---|
| `agglomeration` | share of Qt in agglomerates (≥ 5), in linked groups of 2–4, isolated |
| `size_distribution` | fraction of agglomerates per size (log-log) |
| `nn_all` | nearest Qt of every Qt |
| `nn_inside` | nearest Qt in the same agglomerate (agglomerates ≥ 6 Qt), peak line |
| `rg_vs_n` | radius of gyration against Qt per agglomerate, **linear axes** |
| `rg_vs_n_fractal` | Qt per agglomerate against R_g (log-log) with the D_f fit |
| `kappa2` | shape anisotropy κ² (agglomerates ≥ 10 Qt) |
| `axis_ratios` | c/a against b/a (agglomerates ≥ 10 Qt) |
| `packing` | packing fraction against size (agglomerates ≥ 10 Qt) |
| `pair_correlation` | g(r) inside agglomerates |
| `neighbours_within_radius`, `neighbours_local_slope` | ⟨N(R)⟩ with the d_n fit, and its local slope |
| `volume_within_radius`, `volume_local_slope` | ⟨M(R)⟩ with the d_m fit, and its local slope |

## Adding a figure

Write `p_<name>(ax, ds)` in the figure module of the mode and add one line `(name, title, caption, function)` to
its `FIGURES` list. Reports and panel exports pick it up; the data it needs must be in the result dict (and in
`save_result` / `load_result` if it is read back from a reference).
