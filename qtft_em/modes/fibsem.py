"""FIB-SEM analysis, shared by hek_fibsem and neuron_fibsem: the same steps for the experiment and a simulation.

`analyse()` takes cage positions (nm, unwrapped), an agglomerate label per cage and, optionally, the bootstrap
unit of every cage (the replica of a simulation), the occupied voxels per agglomerate and border flags. It returns
all tables and curves of the analysis (ported from the HEK pipeline, notebook 06, phases 0–5, without changing what
they compute). No file I/O, no matplotlib.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics_3d as m3
from ..statistics import bootstrap_fit_units, bootstrap_slope_se, per_unit, spread


@dataclass(frozen=True)
class FibsemSettings:
    """Settings of the FIB-SEM analysis (the defaults of the HEK pipeline)."""
    nn_min: int = m3.NN_MIN                 # agglomerates with >= nn_min cages: NN inside
    shape_min: int = m3.SHAPE_MIN           # gyration-tensor shape
    large_min: int = m3.LARGE_MIN           # packing, g(r), within-radius curves
    df_min_n: int = m3.DF_MIN_N             # D_f fit
    packing_diam_nm: float = 55.0           # nominal sphere diameter of the packing fraction (both datasets)
    voxel_nm: float = 4.0                   # voxel size (segmentation and rasterised spheres)
    voxel_subsample: int = 3                # every n-th occupied voxel (mass tensor, volume within radius)
    nn_bin_nm: float = 2.0                  # NN histogram and peak
    nn_max_nm: float = 100.0
    gr_bin_nm: float = 4.0                  # g(r)
    gr_max_nm: float = 250.0
    r_min_nm: float = 42.0                  # within-radius curves: log-spaced R grid
    r_max_nm: float = 5000.0                # fixed grid (the legacy grid depended on the datasets compared)
    n_r: int = 45
    nr_fit: tuple = (11, 26)                # fit windows (datapoint indices, inclusive) - to be decided
    mr_fit: tuple = (5, 26)
    window_jitter: int = 3
    n_bootstrap: int = 500
    boot_seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def R(self) -> np.ndarray:
        return m3.radius_grid(self.r_min_nm, self.r_max_nm, self.n_r)

    @property
    def gr_edges(self) -> np.ndarray:
        return np.arange(0, self.gr_max_nm + self.gr_bin_nm, self.gr_bin_nm)

    @property
    def nn_bins(self) -> np.ndarray:
        return np.arange(0, self.nn_max_nm + self.nn_bin_nm / 2, self.nn_bin_nm)


def _peak(values, bins) -> float:
    """Centre of the most populated histogram bin (NaN without data)."""
    if not len(values):
        return np.nan
    counts, edges = np.histogram(values, bins=bins)
    k = counts.argmax()
    return float(0.5 * (edges[k] + edges[k + 1])) if counts.any() else np.nan


def _gr_peak(gr, edges, bin_nm) -> float:
    return float(edges[:-1][np.nanargmax(gr)] + bin_nm / 2) if np.isfinite(gr).any() else np.nan


def analyse(points, labels, *, unit=None, units=None, voxels: dict | None = None, border: dict | None = None,
            excluded=(), particle_radius_nm: float | None = None, R=None,
            settings: FibsemSettings = FibsemSettings()) -> dict:
    """Full FIB-SEM analysis of one dataset.

    points: (n, 3) cage centres in nm, unwrapped (every agglomerate in one piece).
    labels: agglomerate per cage (0 = not agglomerated); every label > 0 is analysed as a group.
    unit: bootstrap unit per cage (e.g. replica names); None = one imaged volume (agglomerate bootstrap).
    units: all units in order (also those without agglomerates); default: the units present.
    voxels: occupied voxels (nm, already thinned by settings.voxel_subsample) per agglomerate; None = rasterise
        spheres of particle_radius_nm (simulation).
    border: {label: touches the volume border}; excluded: labels left out of the geometry (percolating).
    R: radius grid of the within-radius curves (default: settings.R).
    """
    s = settings
    P = np.asarray(points, float)
    lab = np.asarray(labels)
    groups = m3.groups_of(P, lab)
    ids = list(groups)
    sizes = {g: len(groups[g]) for g in ids}
    exset = set(int(g) for g in excluded)
    gids = [g for g in ids if g not in exset]
    R = s.R if R is None else np.asarray(R, float)

    # bootstrap unit of every agglomerate
    by_replica = unit is not None
    if by_replica:
        unit = np.asarray(unit)
        unit_of = {g: unit[lab == g][0] for g in ids}
        units = list(units) if units is not None else list(pd.unique(unit))
    else:
        unit_of = {g: g for g in ids}
        units = list(ids)

    # phases 0-2a: per-agglomerate table (size, centre, extent, NN inside, Rg, gyration tensor)
    table = m3.agglomerate_table({g: groups[g] for g in gids}, s.nn_min, s.shape_min).reindex(ids)
    table["n_qt"] = [sizes[g] for g in ids]
    for i, a in enumerate("zyx"):
        table[f"center_{a}_nm"] = [groups[g][:, i].mean() for g in ids]
        table[f"extent_{a}_nm"] = [np.ptp(groups[g][:, i]) for g in ids]
    if by_replica:
        table["replica"] = [unit_of[g] for g in ids]
    table["excluded_geometry"] = [g in exset for g in ids]
    if border is not None:
        table["touches_border"] = [bool(border.get(g, False)) for g in ids]
    size_dist = m3.size_distribution([sizes[g] for g in ids])

    nn_inside = m3.nn_within({g: groups[g] for g in gids}, s.nn_min)
    nn_pooled = np.concatenate(list(nn_inside.values())) if nn_inside else np.array([])

    # voxels: segmentation (experiment) or spheres rasterised per agglomerate (simulation)
    if voxels is None:
        if particle_radius_nm is None:
            raise ValueError("without voxels the particle radius is needed to rasterise the spheres")
        voxels = {g: m3.sphere_union_voxels(groups[g], particle_radius_nm, s.voxel_nm)[::s.voxel_subsample]
                  * s.voxel_nm for g in gids if sizes[g] >= s.shape_min}

    # phase 2b: voxel-mass gyration tensor
    mass_cols = ["kappa2_mass", "axis_ba_mass", "axis_ca_mass", "lambda1_mass_nm2", "lambda2_mass_nm2",
                 "lambda3_mass_nm2"]
    for c in mass_cols:
        table[c] = np.nan
    for g in gids:
        X = voxels.get(g)
        if X is None or len(X) < 3:
            continue
        _, k2, ba, ca, lam = m3.gyration(X)
        table.loc[g, mass_cols] = [k2, ba, ca, *lam]

    # phase 3: packing fraction (nominal spheres), hull of the centres for g(r)
    hull = {}
    for c in ("hull_volume_nm3", "envelope_hull_volume_nm3", "packing_fraction"):
        table[c] = np.nan
    for g in gids:
        if sizes[g] < s.large_min:
            continue
        v_c, v_env, phi = m3.packing_fraction(groups[g], s.packing_diam_nm / 2)
        if np.isfinite(v_c):
            hull[g] = v_c
            table.loc[g, ["hull_volume_nm3", "envelope_hull_volume_nm3", "packing_fraction"]] = [v_c, v_env, phi]

    # phase 4: Rg vs N
    rg = table.loc[gids].dropna(subset=["Rg_nm"])
    rg = rg[rg["Rg_nm"] > 0]
    rg_fit = rg[rg["n_qt"] >= s.df_min_n]
    Df, c0, Df_se = m3.fit_rg(rg_fit["n_qt"], rg_fit["Rg_nm"])
    Df_unit = {}
    if by_replica:
        Df_err = bootstrap_fit_units(rg_fit["n_qt"], rg_fit["Rg_nm"], [unit_of[g] for g in rg_fit.index], units,
                                     s.n_bootstrap, s.boot_seed)
        for u in units:
            sub = rg_fit.loc[np.array([unit_of[g] == u for g in rg_fit.index], bool)]
            Df_unit[u] = m3.fit_rg(sub["n_qt"], sub["Rg_nm"])[0]
    else:
        Df_err = Df_se

    # phase 5: homogeneity on large agglomerates
    large = [g for g in gids if sizes[g] >= s.large_min and g in hull]
    exts = [float(np.linalg.norm(groups[g].max(0) - groups[g].min(0))) for g in large]
    res = dict(table=table, size_distribution=size_dist, nn_pooled=nn_pooled, nn_inside=nn_inside, sizes=sizes,
               large=large, excluded=sorted(exset), by_replica=by_replica, unit_of=unit_of, units=units,
               rg=rg, rg_fit=rg_fit, Df=Df, c0=c0, Df_err=Df_err, Df_err_ols=Df_se, Df_unit=Df_unit,
               median_extent_nm=float(np.median(exts)) if exts else 0.0, max_extent_nm=max(exts) if exts else 0.0,
               R=R, settings=s.as_dict())
    edges = s.gr_edges
    mid, gr, obs, exp, gr_ids = m3.pair_correlation({g: groups[g] for g in large}, hull, edges)
    res["gr_r_nm"], res["gr"] = mid, gr
    if by_replica:
        res["gr_unit"] = {}
        for u in units:
            rows = [k for k, g in enumerate(gr_ids) if unit_of[g] == u]
            o, e = obs[rows].sum(0), exp[rows].sum(0)
            res["gr_unit"][u] = np.divide(o, e, out=np.full(len(mid), np.nan), where=e > 0)

    lg = {g: groups[g] for g in large}
    if large:
        prof, w, pid = m3.neighbours_within_radius(lg, R)
        _within(res, "neighbours", prof, w, pid, R, s.nr_fit, s)
    vol_per_voxel = s.voxel_nm**3 * s.voxel_subsample
    prof, w, pid = m3.volume_within_radius(lg, voxels, R, vol_per_voxel)
    if len(pid) and (prof.sum(0) > 0).sum() >= 2:
        _within(res, "volume", prof, w, pid, R, s.mr_fit, s)

    res["nn_peak_nm"] = _peak(nn_pooled, s.nn_bins)
    res["gr_peak_nm"] = _gr_peak(gr, edges, s.gr_bin_nm)
    if by_replica:
        res["spread"] = {
            "Df": spread(Df_unit.values()),
            "dn": spread(res.get("neighbours", {}).get("slope_unit", {}).values()),
            "dm": spread(res.get("volume", {}).get("slope_unit", {}).values()),
            "nn_peak_nm": spread([_peak(np.concatenate([nn_inside[g] for g in nn_inside if unit_of[g] == u])
                                        if any(unit_of[g] == u for g in nn_inside) else [], s.nn_bins)
                                  for u in units]),
            "gr_peak_nm": spread([_gr_peak(v, edges, s.gr_bin_nm) for v in res["gr_unit"].values()]),
        }
    res["fractal"] = fractal_table(res)
    res["key_values"] = key_values(res)
    return res


def _within(res, key, profiles, weights, ids, R, window, s: FibsemSettings) -> None:
    """Pooled within-radius curve, its fitted slope, bootstrap error, window diagnostic, per-unit slopes."""
    C = profiles.sum(0) / weights.sum()
    mask, i0, i1 = m3.fit_window(len(R), window)
    out = {"curve": C, "local_slope": m3.local_slope(C, R), "fit_mask": mask, "i0": i0, "i1": i1,
           "slope": m3.loglog_slope(np.log(R), np.where(mask, C, np.nan)), "n_agglomerates": len(ids)}
    if res["by_replica"]:
        Pu, Wu = per_unit(profiles, weights, ids, res["unit_of"], res["units"])
        out["err_boot"] = bootstrap_slope_se(Pu, Wu, R, mask, s.n_bootstrap, s.boot_seed)
        out["slope_unit"] = {u: (m3.loglog_slope(np.log(R), np.where(mask, Pu[k] / Wu[k], np.nan)) if Wu[k] > 0
                                 else np.nan) for k, u in enumerate(res["units"])}
    else:
        out["err_boot"] = bootstrap_slope_se(profiles, weights, R, mask, s.n_bootstrap, s.boot_seed)
    starts = np.arange(0, max(1, i1 - m3.MIN_FIT_LEN + 2))
    sv = m3.slope_vs_start(C, R, i1, starts)
    out.update(starts=starts, slope_vs_start=sv, err_window=m3.window_systematic(starts, sv, i0, s.window_jitter))
    res[key] = out


def fractal_table(res) -> pd.DataFrame:
    """One row per dimension (D_f, d_n, d_m) with errors, error method, replica spread and fit window."""
    rep = res["by_replica"]
    sp = res.get("spread", {})
    nan3 = (np.nan,) * 3
    rows = [dict(quantity="D_f", method="Rg vs N ensemble (OLS)", value=res["Df"], err_stat=res["Df_err"],
                 err_method="replica bootstrap" if rep else "OLS slope SE", err_ols=res["Df_err_ols"],
                 err_window=np.nan, n_agglomerates=len(res["rg_fit"]),
                 replica_mean=sp.get("Df", nan3)[0], replica_sd=sp.get("Df", nan3)[1],
                 n_replicas_used=sp.get("Df", nan3)[2])]
    R = res["R"]
    for sym, key, k2, method in (("d_n", "neighbours", "dn", "neighbours within radius N(R)"),
                                 ("d_m", "volume", "dm", "volume within radius M(R)")):
        c = res.get(key)
        if c is None:
            continue
        sp_k = sp.get(k2, nan3)
        rows.append(dict(quantity=sym, method=method, value=c["slope"], err_stat=c["err_boot"],
                         err_method="replica bootstrap" if rep else "agglomerate bootstrap", err_ols=np.nan,
                         err_window=c["err_window"], n_agglomerates=c["n_agglomerates"],
                         replica_mean=sp_k[0], replica_sd=sp_k[1], n_replicas_used=sp_k[2],
                         fit_i0=c["i0"], fit_i1=c["i1"], fit_R0_nm=R[c["i0"]], fit_R1_nm=R[c["i1"]]))
    return pd.DataFrame(rows)


def _num(v):
    v = float(v)
    return None if not np.isfinite(v) else v


def key_values(res) -> dict:
    """Headline numbers of one dataset."""
    t, s = res["table"], res["settings"]
    nn = res["nn_pooled"]
    shape = t.dropna(subset=["kappa2"])
    gids = [g for g in t.index if g not in set(res["excluded"])]
    kv = {
        "n_qt_in_agglomerates": int(sum(res["sizes"].values())), "n_agglomerates": int(len(t)),
        "n_agglomerates_nn": int(sum(res["sizes"][g] >= s["nn_min"] for g in gids)),
        "n_agglomerates_shape": int(len(shape)), "n_agglomerates_large": int(len(res["large"])),
        "nn_peak_nm": _num(res["nn_peak_nm"]), "nn_median_nm": _num(np.median(nn)) if len(nn) else None,
        "nn_mean_nm": _num(np.mean(nn)) if len(nn) else None, "gr_peak_nm": _num(res["gr_peak_nm"]),
        "median_kappa2": _num(shape["kappa2"].median()) if len(shape) else None,
        "median_axis_ba": _num(shape["axis_ba"].median()) if len(shape) else None,
        "median_axis_ca": _num(shape["axis_ca"].median()) if len(shape) else None,
        "median_large_extent_nm": _num(res["median_extent_nm"]),
        "Df": _num(res["Df"]), "Df_err_stat": _num(res["Df_err"]),
    }
    for key, k2 in (("neighbours", "dn"), ("volume", "dm")):
        c = res.get(key)
        if c is not None:
            kv[k2] = _num(c["slope"])
            kv[f"{k2}_err_stat"] = _num(c["err_boot"])
            kv[f"{k2}_err_window"] = _num(c["err_window"])
            kv[f"{k2}_fit_R_nm"] = [_num(res["R"][c["i0"]]), _num(res["R"][c["i1"]])]
    if "touches_border" in t.columns:
        kv["n_agglomerates_touches_border"] = int(t["touches_border"].sum())
    for q, (mean, sd, k) in res.get("spread", {}).items():
        kv[f"{q}_replica_mean"], kv[f"{q}_replica_sd"], kv[f"{q}_n_replicas_used"] = _num(mean), _num(sd), int(k)
    return kv


# ------------------------------------------------------------------------------------------------ saving
CURVES = ("neighbours", "volume")


def save_result(res: dict, out_dir) -> None:
    """Write the tables and curves of an analysis to out_dir (CSV / JSON), enough to draw every figure again
    and to compare without recomputing: agglomerates.csv, size_distribution.csv, fractal_dimensions.csv,
    key_values.json, curves/*.csv."""
    out = Path(out_dir)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    res["table"].to_csv(out / "agglomerates.csv")
    res["size_distribution"].to_csv(out / "size_distribution.csv", index=False)
    res["fractal"].to_csv(out / "fractal_dimensions.csv", index=False)
    (out / "key_values.json").write_text(json.dumps(res["key_values"], indent=2) + "\n")
    pd.DataFrame({"distance_nm": res["nn_pooled"]}).to_csv(out / "curves" / "nn_inside_agglomerates.csv", index=False)
    if "nn_all" in res:
        pd.DataFrame({"distance_nm": res["nn_all"]}).to_csv(out / "curves" / "nn_all_cages.csv", index=False)
    gr = pd.DataFrame({"r_nm": res["gr_r_nm"], "g": res["gr"]})
    for u, v in (res.get("gr_unit") or {}).items():
        gr[f"g_{u}"] = v
    gr.to_csv(out / "curves" / "pair_correlation.csv", index=False)
    for key in CURVES:
        c = res.get(key)
        if c is None:
            continue
        pd.DataFrame({"R_nm": res["R"], "value": c["curve"], "local_slope": c["local_slope"],
                      "in_fit": c["fit_mask"]}).to_csv(out / "curves" / f"{key}_within_radius.csv", index=False)


def load_result(out_dir) -> dict:
    """Read what save_result wrote, as a result dict for the figures and the comparison."""
    out = Path(out_dir)
    res = {"table": pd.read_csv(out / "agglomerates.csv", index_col=0),
           "size_distribution": pd.read_csv(out / "size_distribution.csv"),
           "fractal": pd.read_csv(out / "fractal_dimensions.csv"),
           "key_values": json.loads((out / "key_values.json").read_text()),
           "nn_pooled": pd.read_csv(out / "curves" / "nn_inside_agglomerates.csv")["distance_nm"].to_numpy()}
    if (out / "curves" / "nn_all_cages.csv").exists():
        res["nn_all"] = pd.read_csv(out / "curves" / "nn_all_cages.csv")["distance_nm"].to_numpy()
    gr = pd.read_csv(out / "curves" / "pair_correlation.csv")
    res["gr_r_nm"], res["gr"] = gr["r_nm"].to_numpy(), gr["g"].to_numpy()
    for key in CURVES:
        f = out / "curves" / f"{key}_within_radius.csv"
        if f.exists():
            c = pd.read_csv(f)
            res["R"] = c["R_nm"].to_numpy()
            fr = res["fractal"].set_index("quantity")
            sym = "d_n" if key == "neighbours" else "d_m"
            res[key] = {"curve": c["value"].to_numpy(), "local_slope": c["local_slope"].to_numpy(),
                        "fit_mask": c["in_fit"].to_numpy(bool), "slope": float(fr.loc[sym, "value"]),
                        "err_boot": float(fr.loc[sym, "err_stat"])}
    return res


# ------------------------------------------------------------------------------------------------ figures
def write_figures(ds, out_dir, title: str, mode: str, notes=(), png_pages: bool = True, extra_pages=()):
    """The FIB-SEM figure set for datasets ds (experiment and 0…n runs): every panel in out_dir/figures/ and
    out_dir/report_<mode>.pdf (page PNGs in out_dir/report_pages/ if png_pages; extra_pages after the cover).
    Returns the report path."""
    from ..figures.fibsem import KEY_ROWS, figures
    from ..report import make_report, report_name, save_panels
    out = Path(out_dir)
    figs = figures(mode)
    save_panels(figs, ds, out / "figures")
    return make_report(out / report_name(mode), title, notes, figs, ds, KEY_ROWS,
                       png_dir=out / "report_pages" if png_pages else None, extra_pages=extra_pages)


# ------------------------------------------------------------------------------------------------ simulation
VARIANTS = ("volume", "box")      # virtual FIB-SEM volume of the experiment's size (default) | whole periodic box


def process_run(sim, experiment_zyx_nm, rule, variant: str = "volume", seed: int = 0) -> dict:
    """A simulation run processed like the FIB-SEM experiment; returns the result of analyse() plus the summary.

    variant "volume": every replica is seen through one window of the experiment's size (at most the box length per
    axis) at a random position (seed); cages by their centre; agglomerates cut by the window, flagged
    `touches_border` when a cage sphere reaches a face (as segmented cages reaching the volume face). With
    rule.edge_removed (edge-removed segmentation) the Qt whose sphere reaches a face are removed first, and an
    agglomerate is at the border if a centre lies within rule.edge_margin_nm of a face (as in the experiment).
    variant "box": the whole box; links and nearest neighbours across the periodic faces, agglomerates put together
    across them; agglomerates wrapping around the box (percolating) are left out of the geometry.
    Both: linked groups (rule.link_nm, rule.min_qt), giant split (rule.split_min_qt), replicas as bootstrap units,
    spheres of the simulation's Qt radius for the voxel-based metrics. rule: the settings of the reference
    (fibsem_mode.FibsemModeSettings: link_nm, min_qt, split_min_qt and the analysis settings `fibsem`).
    """
    settings = rule.fibsem
    from ..agglomerates import linked_groups, split_giants, touches_border, unwrap_groups
    from ..volumes import cut_window, random_offset, window_size
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    box = sim.box_zyx
    size = window_size(experiment_zyx_nm, box)
    r = sim.radius_nm
    pos, lab, unit, groups, nn_all, border, excluded, windows = [], [], [], [], [], {}, [], {}
    per_replica, example = {}, None
    next_label = 0
    for k, rep in enumerate(sim.replicas):
        P = sim.positions(rep)
        if variant == "volume":
            off = random_offset(box, size, np.random.default_rng([seed, k]), sim.periodic)
            _, P = cut_window(P, box, size, off, sim.periodic)
            windows[rep] = {"offset_zyx_nm": off.tolist(), "n_qt": int(len(P))}
            if rule.edge_removed:                            # as the segmentation: Qt touching a face removed
                inside = ((P >= r) & (P <= size - r)).all(1)
                P = P[inside]
                windows[rep] |= {"n_qt_removed_at_faces": int((~inside).sum()), "n_qt": int(len(P))}
            g = linked_groups(P, rule.link_nm, rule.min_qt)
            agg = g["agglomerate"].to_numpy()
            if rule.split_min_qt:
                agg = split_giants(P, agg, rule.min_qt, rule.split_min_qt)
            hit = touches_border(P, agg, np.zeros(3), size,
                                 margin_nm=rule.edge_margin_nm if rule.edge_removed else r)
            nn_all.append(m3.nearest_neighbour(P))
            perc = []
        else:
            L = box if sim.periodic else None
            g = linked_groups(P, rule.link_nm, rule.min_qt, box=L)
            agg = g["agglomerate"].to_numpy()
            P, spans = unwrap_groups(P, agg, L, rule.link_nm) if L is not None else (P, pd.Series(dtype=object))
            perc = [int(a) for a, s in spans.items() if s]
            if rule.split_min_qt:                             # split the others; percolating ones keep a label
                is_perc = np.isin(agg, perc)
                split = split_giants(P, np.where(is_perc, 0, agg), rule.min_qt, rule.split_min_qt)
                top = int(split.max()) if len(split) else 0
                new = {a: top + i + 1 for i, a in enumerate(perc)}
                agg = np.where(is_perc, [new.get(int(a), 0) for a in agg], split)
                perc = list(new.values())
            hit = pd.Series(dtype=bool)
            nn_all.append(m3.nearest_neighbour(sim.positions(rep), box=L))
        per_replica[rep] = {"n_qt": int(len(P)), "n_qt_in_agglomerates": int((agg > 0).sum()),
                            "nn_all_median_nm": float(np.median(nn_all[-1])) if len(nn_all[-1]) else None}
        if example is None:                     # the first replica as processed, for the methods report
            example = {"replica": rep, "points": P if variant == "volume" else np.mod(P, box), "agglomerate": agg,
                       "volume_zyx_nm": size if variant == "volume" else box}
        glob = np.where(agg > 0, agg + next_label, 0)             # run-wide labels (replicas one after another)
        g["agglomerate"] = glob
        g["agglomerated"] = glob > 0
        groups.append(g)
        border.update({int(a) + next_label: bool(v) for a, v in hit.items()})
        excluded += [a + next_label for a in perc]
        next_label += int(agg.max()) if len(agg) else 0
        pos.append(P)
        lab.append(glob)
        unit.append(np.full(len(P), rep))
    P, lab, unit = np.vstack(pos), np.concatenate(lab), np.concatenate(unit)
    res = analyse(P, lab, unit=unit, units=sim.replicas, border=border if variant == "volume" else None,
                  excluded=excluded, particle_radius_nm=r, settings=settings)
    res["nn_all"] = np.concatenate(nn_all)
    res["per_replica"], res["example"] = per_replica, example     # in memory only (methods report), not saved
    res["points"], res["labels"] = P, lab                         # in memory only (agglomerate close-ups)
    summary = m3.agglomeration_summary(pd.concat(groups, ignore_index=True))
    p = sim.params
    info = {"run_name": sim.name, "variant": variant, "seed": seed, "frame": sim.meta["frame"],
            "time_s": sim.meta["time_s"], "n_replicas": len(sim.replicas), "boundary": sim.meta["boundary"],
            "box_zyx_nm": box.tolist(), "qt_per_um3": p.get("qt_per_um3"), "ft_per_um3": p.get("ft_per_um3"),
            "qt_radius_nm": r}
    if variant == "volume":
        info |= {"volume_zyx_nm": size.tolist(), "windows": windows}
    res["key_values"] = {**summary, "nn_all_median_nm": float(np.median(res["nn_all"])) if len(res["nn_all"])
                         else None, **res["key_values"], "simulation": info}
    return res
