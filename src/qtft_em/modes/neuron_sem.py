"""Neuronal 2D SEM: reference built from one FOV selection of notebook 03a (Colab; formerly 01a).

    data/neuron_sem/colab_selection/<selection>/selection/ (fov_table, particles_with_clusters, overlap partners)
    → checks (clusters and ownership as in 01a) → per-FOV metrics with random reference (cached)
    → agglomerates across overlapping FOVs counted once (overlap groups) → agglomerate shapes
    → per-cell values and curves → data/neuron_sem/reference/<version>/

Ported from notebook 02a (SEM neurons: Qt and cluster metrics) without changing what it computes; the metric
functions are in metrics_2d.py. Not ported: the subsets within a selection and the figures of 02a (conditions
against Baseline); the SEM figures are those of the comparison with simulations. Writes files; no matplotlib.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .. import DATA_DIR, provenance
from .. import metrics_2d as m2

MODE = "neuron_sem"
MODE_DIR = DATA_DIR / MODE
SEL_ROOT = MODE_DIR / "colab_selection"
REF_DIR = MODE_DIR / "reference"
CACHE_DIR = MODE_DIR / "cache"
CONDITION_ORDER = ["Baseline", "LED", "Glutamate"]
REFERENCE_CONDITION = "Baseline"
PRIMARY_METRICS = ["frac_in_clusters", "clusters_per_um2"]
SELECTION_FILES = ("selection.json", "fov_table.csv", "particles_with_clusters.csv", "overlap_partner_fovs.csv",
                   "overlap_partner_particles.csv")


@dataclass(frozen=True)
class NeuronSemSettings:
    """Inputs and settings of the SEM reference."""
    selection: str = "sel_Glutamate_R3_min1cluster_link75nm-min5"
    sem: m2.SemSettings = field(default_factory=m2.SemSettings)

    @property
    def version(self) -> str:
        s = self.sem
        return (f"{self.selection.removeprefix('sel_')}_cells-min{s.min_fovs_per_cell}_"
                f"edge-{'excluded' if s.exclude_edge_clusters else 'included'}")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["version"] = self.version
        return d

    @classmethod
    def from_dict(cls, d: dict):
        sem = {k: (tuple(tuple(x) for x in v) if k == "size_classes" else tuple(v) if isinstance(v, list) else v)
               for k, v in d["sem"].items()}
        return cls(selection=d["selection"], sem=m2.SemSettings(**sem))


def selection_dir(selection: str) -> Path:
    return SEL_ROOT / selection / "selection"


def reference_dir(version: str | None = None) -> Path:
    return REF_DIR / (version or NeuronSemSettings().version)


def settings_of(version: str | None = None) -> NeuronSemSettings:
    man = provenance.read_manifest(reference_dir(version) / "manifest.json")
    return NeuronSemSettings.from_dict(man["settings"])


# ------------------------------------------------------------------------------------------------ helpers
def _owned_px(X, Y, rects):
    """01a rule (pixel positions, rectangles in pixels); points within 1e-6 px of a rectangle edge are undecided."""
    m = np.ones(len(X), bool)
    edge = np.full(len(X), np.inf)
    for u0, v0, u1, v1, *_ in rects:
        inside = (X >= u0) & (X < u1) & (Y >= v0) & (Y < v1)
        m &= ~inside
        dx = np.minimum(np.abs(X - u0), np.abs(X - u1))
        dy = np.minimum(np.abs(Y - v0), np.abs(Y - v1))
        near = ((dx < 1e-6) & (Y >= v0 - 1e-6) & (Y <= v1 + 1e-6)) | ((dy < 1e-6) & (X >= u0 - 1e-6) & (X <= u1 + 1e-6))
        edge = np.where(near, 0.0, edge)
    return m, edge == 0


def _read_opt(d: Path, name: str) -> pd.DataFrame:
    f = d / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def load_selection(selection: str, s: m2.SemSettings):
    """Selection tables of 03a/01a with all checks of 02a. Returns (SEL, FOV, PART, windows)."""
    d = selection_dir(selection)
    SEL = json.loads((d / "selection.json").read_text())
    FOV = pd.read_csv(d / "fov_table.csv")
    PART = pd.read_csv(d / "particles_with_clusters.csv")
    if SEL["cluster_method"] != "components" or float(SEL["cluster_link_nm"]) != s.link_nm \
            or int(SEL["cluster_min_qt"]) != s.min_qt:
        raise ValueError(f"selection clusters ({SEL['cluster_method']}, {SEL['cluster_link_nm']} nm, "
                         f">= {SEL['cluster_min_qt']}) differ from the settings ({s.link_nm} nm, >= {s.min_qt})")
    if int(SEL["data_bar_row"]) != s.data_bar_row or int(SEL.get("image_width_px", 1024)) != s.image_width_px:
        raise ValueError("frame size of the selection differs from the settings")
    checks = [
        (len(FOV) == SEL["n_fovs_selected"] and len(PART) == SEL["n_qt_rows"], "selection tables differ from selection.json"),
        (not FOV.key.duplicated().any(), "duplicate FOV keys"),
        (not PART.duplicated(["Image origin", "Object ID"]).any(), "duplicate particles"),
        (set(PART["Image origin"]) <= set(FOV.key), "particles of unknown images"),
        (set(FOV.label) <= set(CONDITION_ORDER), f"unexpected condition labels {set(FOV.label)}"),
        (not PART.get("in_data_bar", pd.Series(False)).any(), "data-bar particles present"),
        ((PART["Y Position"] < s.data_bar_row).all() and (PART["X Position"] <= s.image_width_px).all(),
         "particle outside the frame"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(msg)
    PART["owned"] = PART.owned.astype(bool)
    cnt = PART.groupby("Image origin").owned.sum().reindex(FOV.key).fillna(0).astype(int).to_numpy()
    if not (cnt == FOV.n_qt.to_numpy()).all():
        raise ValueError("Qt counts differ between the FOV and the particle table")

    PART["diam_nm"] = 2 * np.sqrt(PART.Area * PART.Pixel_Size_nm ** 2 / np.pi)
    PART["nn_nm"] = np.nan          # nearest neighbour among ALL Qt of the image (also those counted elsewhere)
    mismatch = []
    for k, g in PART.groupby("Image origin"):
        xy = g[["x_nm", "y_nm"]].to_numpy()
        if len(g) > 1:
            PART.loc[g.index, "nn_nm"] = cKDTree(xy).query(xy, k=2)[0][:, 1]
        pr, dd = m2.link_pairs(xy, s.link_nm)
        if m2.partition(m2.groups_from_pairs(len(xy), pr, dd, s.link_nm, s.min_qt)) != m2.partition(g.cluster):
            mismatch.append(k)
    if mismatch:
        raise ValueError(f"agglomerates differ from the selection notebook in {len(mismatch)} images: {mismatch[:3]}")

    FOV["cell_id"] = FOV.neuron_id + "|" + FOV["round"]
    FOV["W_nm"] = s.image_width_px * FOV.px_nm
    FOV["H_nm"] = s.data_bar_row * FOV.px_nm
    win = {r.key: m2.Window(r.W_nm, r.H_nm, r.px_nm, json.loads(r.foreign_rects)) for r in FOV.itertuples()}
    FOV["area_um2"] = FOV.key.map(lambda k: win[k].area / 1e6)
    if not np.allclose(FOV.area_um2, FOV.owned_area_um2, rtol=1e-3):
        raise ValueError("owned area differs from the selection notebook")
    rects = dict(zip(FOV.key, FOV.foreign_rects.map(json.loads)))
    for k, g in PART.groupby("Image origin"):
        mine, on_edge = _owned_px(g["X Position"].to_numpy(float), g["Y Position"].to_numpy(float), rects[k])
        if ((mine != g.owned.to_numpy()) & ~on_edge).any():
            raise ValueError(f"Qt ownership in {k} differs from the FOV rectangles: run the selection notebook again")
    return SEL, FOV, PART, win


def overlap_groups(selection: str, FOV, PART, s: m2.SemSettings):
    """Agglomerates of the overlap groups (FOVs linked by removed overlaps share one frame): found once on the
    counted Qt of the group (incl. partner FOVs outside the selection) and counted in the FOV holding most of their Qt
    (tie: earlier FOV). Checked against the selection notebook. Returns per-FOV counts, sizes, sweeps and the list
    of agglomerates (members, counting FOV, border flag)."""
    d = selection_dir(selection)
    PF, PP = _read_opt(d, "overlap_partner_fovs.csv"), _read_opt(d, "overlap_partner_particles.csv")
    cols = ["key", "overlap_group", "group_x0_nm", "group_y0_nm", "px_nm", "acq_rank"]
    GF = pd.concat([FOV[cols]] + ([PF[cols]] if len(PF) else []), ignore_index=True).set_index("key")
    GP = pd.concat([PART[PART.owned]] + ([PP] if len(PP) else []), ignore_index=True)
    GP["diam_nm"] = 2 * np.sqrt(GP.Area * GP.Pixel_Size_nm ** 2 / np.pi)
    gx = GP["Image origin"].map(GF.group_x0_nm) + GP.x_nm
    gy = GP["Image origin"].map(GF.group_y0_nm) + GP.y_nm
    if not (np.allclose(gx, GP.x_group_nm, atol=1e-6) and np.allclose(gy, GP.y_group_nm, atol=1e-6)):
        raise ValueError("group frame differs from the selection notebook")
    sweep = s.sweep
    n_cl, n_in, sizes = {}, {}, {}
    sw = {k: np.zeros(len(sweep), int) for k in FOV.key}
    merged, bad = [], []
    for gid, gp in GP.groupby("overlap_group"):
        xy = gp[["x_group_nm", "y_group_nm"]].to_numpy()
        n = len(xy)
        pr, dd = m2.link_pairs(xy, max(sweep.max(), s.link_nm))
        lab = m2.groups_from_pairs(n, pr, dd, s.link_nm, s.min_qt)
        if m2.partition(lab) != m2.partition(gp.cluster_merged.to_numpy()):
            bad.append(gid)
        keys = gp["Image origin"].to_numpy()
        g_rows = GF[GF.overlap_group == gid]
        frames = [(x0, y0, x0 + s.image_width_px * px, y0 + s.data_bar_row * px)
                  for x0, y0, px in zip(g_rows.group_x0_nm, g_rows.group_y0_nm, g_rows.px_nm)]
        for c in range(lab.max() + 1 if (lab >= 0).any() else 0):
            m = lab == c
            cnt = pd.Series(keys[m]).value_counts()
            owner = min(cnt[cnt == cnt.max()].index, key=lambda k: GF.at[k, "acq_rank"])
            if (gp.cluster_counted_in.to_numpy()[m] != owner).any():
                bad.append(gid)
            merged.append(dict(group=gid, label=c, key=owner, xy=xy[m], diam=gp.diam_nm.to_numpy()[m],
                               touches_edge=bool(m2.near_outer_border(xy[m], frames, s.edge).any())))
            if owner in sw:
                n_cl[owner] = n_cl.get(owner, 0) + 1
                sizes.setdefault(owner, []).append(int(m.sum()))
        for k in set(keys) & set(sw):
            n_in[k] = int(((lab >= 0) & (keys == k)).sum())
            sw[k] = np.array([int(((m2.groups_from_pairs(n, pr, dd, L, s.min_qt) >= 0) & (keys == k)).sum())
                              for L in sweep])
    if bad:
        raise ValueError(f"agglomerates of overlap groups differ from the selection notebook: {sorted(set(bad))[:5]}")
    return n_cl, n_in, sizes, sw, merged


def fov_metric_cache(selection: str, FOV, PART, win, s: m2.SemSettings, overwrite: bool = False) -> dict:
    """Per-FOV metrics (observed + random reference), cached in data/neuron_sem/cache/ by selection and settings."""
    key = hashlib.md5(json.dumps(dict(v=1, sel=selection, keys=sorted(FOV.key), n=len(PART),
                                      own=hashlib.md5("".join(FOV.foreign_rects).encode()).hexdigest(),
                                      s=s.as_dict()), default=str).encode()).hexdigest()[:10]
    f = CACHE_DIR / f"fov_metrics_{key}.pkl"
    if f.exists() and not overwrite:
        return pickle.loads(f.read_bytes())
    by_img = dict(tuple(PART.groupby("Image origin")))
    FM = {}
    for r in FOV.itertuples():
        g = by_img.get(r.key)
        xy = g[["x_nm", "y_nm"]].to_numpy() if g is not None else np.zeros((0, 2))
        own = g.owned.to_numpy() if g is not None else np.zeros(0, bool)
        FM[r.key] = m2.fov_metrics(r.key, xy, win[r.key], r.W_nm, r.H_nm, s, own=own)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(FM))
    return FM


def cell_table(F, PART, CL, s: m2.SemSettings):
    """Per (round, cell): ratios of sums over the cell's FOVs in that round (cells with >= min_fovs_per_cell FOVs)."""
    nf = F.groupby("cell_id").key.transform("size")
    F = F[nf >= s.min_fovs_per_cell]
    g = F.groupby("cell_id")
    C = pd.DataFrame(dict(
        round=g["round"].first(), condition=g.label.first(), neuron_id=g.neuron_id.first(),
        n_fov=g.size(), n_qt=g.n_qt.sum(), area_um2=g.area_um2.sum(),
        n_clusters=g.n_clusters.sum(), n_in_clusters=g.n_in_clusters.sum(),
        rnd_n_clusters=g.rnd_n_clusters.sum(), rnd_n_in_clusters=g.rnd_n_in_clusters.sum(),
        nn_le_link=g.nn_le_link.sum(), rnd_nn_le_link=g.rnd_nn_le_link.sum(),
        fovs_with_cluster=g.n_clusters.apply(lambda v: int((v > 0).sum())),
        **{c: g[c].sum() for c in s.size_class_names}))
    C["qt_per_um2"] = C.n_qt / C.area_um2
    C["frac_in_clusters"] = C.n_in_clusters / C.n_qt
    C["frac_in_clusters_random"] = C.rnd_n_in_clusters / C.n_qt
    C["excess_frac_in_clusters"] = C.frac_in_clusters - C.frac_in_clusters_random
    C["clusters_per_um2"] = C.n_clusters / C.area_um2
    C["clusters_per_um2_random"] = C.rnd_n_clusters / C.area_um2
    C["frac_nn_le_link"] = C.nn_le_link / C.n_qt
    C["frac_nn_le_link_random"] = C.rnd_nn_le_link / C.n_qt
    C["responder"] = C.n_clusters > 0
    C["share_fovs_with_cluster"] = C.fovs_with_cluster / C.n_fov
    d = PART[PART["Image origin"].isin(F.key) & PART.owned].merge(F[["key", "cell_id"]], left_on="Image origin",
                                                                  right_on="key")
    C["median_diam_nm"] = d.groupby("cell_id").diam_nm.median()
    cl = CL[CL.cell_id.isin(C.index)]
    C["median_cluster_size"] = cl.groupby("cell_id").n_qt.median()
    cs = cl[cl.used_for_shape].groupby("cell_id")
    C["n_clusters_for_shape"] = cs.size()
    C["median_cluster_rg_nm"] = cs.rg_nm.median()
    C["median_cluster_area_fraction"] = cs.qt_area_fraction.median()
    C["median_cluster_coordination"] = cs.coordination.median()
    C["n_clusters_for_shape"] = C.n_clusters_for_shape.fillna(0).astype(int)
    C["condition"] = pd.Categorical(C.condition, CONDITION_ORDER)
    return F, C.reset_index()


def cell_curves(F, C, FM) -> dict:
    """Per cell: cumulative NN distribution, g(r) numerator / denominator, linking-sweep fractions (observed and
    random)."""
    out = {}
    for cid, g in F[F.cell_id.isin(C.cell_id)].groupby("cell_id"):
        ms = [FM[k] for k in g.key]
        n = sum(m["obs"]["n"] for m in ms)
        nn = sum(m["obs"]["nn_hist"] for m in ms)
        nnr = sum(m["rnd_nn_hist"] for m in ms)
        n_nn = sum(m["obs"]["n"] for m in ms if m["obs"]["n_all"] > 1)
        out[cid] = dict(
            nn_cum=np.cumsum(nn) / n_nn if n_nn else np.full(len(nn), np.nan),
            nn_cum_rnd=np.cumsum(nnr) / n_nn if n_nn else np.full(len(nn), np.nan),
            gr_num=sum(m["obs"]["gr_num"] for m in ms), gr_den=sum(m["obs"]["gr_den"] for m in ms),
            sweep=sum(m["obs"]["sweep_in"] for m in ms) / n, sweep_rnd=sum(m["rnd_sweep_in"] for m in ms) / n)
    return out


def stat_metrics(s: m2.SemSettings) -> list[str]:
    return ["frac_in_clusters", "clusters_per_um2", "excess_frac_in_clusters", "qt_per_um2", "frac_nn_le_link",
            "median_diam_nm", "share_fovs_with_cluster", "median_cluster_size", "median_cluster_rg_nm",
            "median_cluster_area_fraction", "median_cluster_coordination"] + s.size_class_names


def statistics(C, s: m2.SemSettings):
    """Median per condition and round with a 95 % interval (cells resampled; responders: Wilson), and comparisons
    with Baseline where a round has both (02a)."""
    summ, comp = [], []
    rounds = list(dict.fromkeys(C["round"]))
    conds = [c for c in CONDITION_ORDER if c in set(C.condition.astype(str))]
    for rd in rounds:
        Cr = C[C["round"] == rd]
        for met in stat_metrics(s) + ["responder"]:
            for cond in conds:
                v = Cr.loc[Cr.condition == cond, met].astype(float).to_numpy()
                if met == "responder":
                    lo, hi = m2.wilson(int(v.sum()), len(v))
                    est = v.mean() if len(v) else np.nan
                else:
                    lo, hi = m2.boot_median_ci(v, s, m2.rng_for(s.seed, rd, met, cond))
                    est = np.median(v) if len(v) else np.nan
                summ.append(dict(round=rd, metric=met, condition=cond, n_cells=len(v), estimate=est, ci_lo=lo,
                                 ci_hi=hi, estimate_type="share of cells" if met == "responder" else "median"))
            ref = Cr.loc[Cr.condition == REFERENCE_CONDITION, met].astype(float).to_numpy()
            for cond in [c for c in conds if c != REFERENCE_CONDITION]:
                arm = Cr.loc[Cr.condition == cond, met].astype(float).to_numpy()
                if len(ref) and len(arm):
                    comp.append(dict(round=rd, metric=met, condition=cond, reference=REFERENCE_CONDITION,
                                     **m2.compare(arm, ref, s, m2.rng_for(s.seed, rd, met, cond, REFERENCE_CONDITION))))
    S = pd.DataFrame(summ)
    K = pd.DataFrame(comp, columns=["round", "metric", "condition", "reference", "n_arm", "n_ref", "median_diff", "auc",
                                    "diff_lo", "diff_hi", "auc_lo", "auc_hi", "p"])
    K["p_holm_round"] = np.nan
    for rd in rounds:
        m = (K["round"] == rd) & K.metric.isin(PRIMARY_METRICS)
        K.loc[m, "p_holm_round"] = m2.holm(K.loc[m, "p"])
    return S, K


# ------------------------------------------------------------------------------------------------ reference
def build_reference(settings: NeuronSemSettings = NeuronSemSettings(), overwrite_cache: bool = False) -> Path:
    """Build the SEM reference from a selection and write it to reference/<version>/. Returns the folder."""
    t0 = time.time()
    s0 = settings.sem
    SEL, FOV, PART, win = load_selection(settings.selection, s0)
    nn_owned = PART.loc[PART.owned, "nn_nm"].dropna().to_numpy()
    d_min = m2.d_min_from_nn(nn_owned, s0.min_dist_percentile) if s0.d_min_nm is None else s0.d_min_nm
    s = m2.SemSettings(**{**s0.as_dict(), "d_min_nm": d_min})
    n_cl, n_in, gsizes, gsweep, merged = overlap_groups(settings.selection, FOV, PART, s)
    FM = fov_metric_cache(settings.selection, FOV, PART, win, s, overwrite_cache)
    for k, m in FM.items():                     # agglomerates of the data: from the overlap groups (counted once)
        o = m["obs"]
        o["n_clusters"], o["n_in_clusters"] = n_cl.get(k, 0), n_in.get(k, 0)
        o["sizes"], o["sweep_in"] = np.array(gsizes.get(k, []), int), gsweep[k]
    rows = []
    for r in FOV.itertuples():
        m = FM[r.key]
        o = m["obs"]
        rows.append(dict(key=r.key, n_clusters=o["n_clusters"], n_in_clusters=o["n_in_clusters"],
                         rnd_n_clusters=m["rnd_n_clusters"], rnd_n_in_clusters=m["rnd_n_in_clusters"],
                         nn_le_link=o["nn_le_link"], rnd_nn_le_link=m["rnd_nn_le_link"],
                         **dict(zip(s.size_class_names, m2.size_class_counts(o["sizes"], s)))))
    rows = pd.DataFrame(rows)
    chk = FOV[["key", "n_clusters", "n_qt_clustered"]].merge(rows[["key", "n_clusters", "n_in_clusters"]], on="key",
                                                              suffixes=("_sel", ""))
    if not ((chk.n_clusters_sel == chk.n_clusters).all() and (chk.n_qt_clustered == chk.n_in_clusters).all()):
        raise ValueError("counted agglomerates differ from the selection notebook")
    FOV = FOV.drop(columns=["n_clusters", "n_qt_clustered"]).merge(rows, on="key")
    FOV["qt_per_um2"] = FOV.n_qt / FOV.area_um2
    FOV["clusters_per_um2"] = FOV.n_clusters / FOV.area_um2
    FOV["frac_in_clusters"] = FOV.n_in_clusters / FOV.n_qt

    frow = FOV.set_index("key")
    crow = []
    for m in merged:
        if m["key"] not in frow.index:
            continue                                # counted in an overlapping FOV outside the selection
        r = frow.loc[m["key"]]
        shape = m2.cluster_shape(m["xy"], m["diam"], link=s.link_nm)
        shape["touches_edge"] = m["touches_edge"]
        shape["centroid_x_nm"] -= r.group_x0_nm
        shape["centroid_y_nm"] -= r.group_y0_nm
        crow.append(dict(key=m["key"], cell_id=r.cell_id, neuron_id=r.neuron_id, round=r["round"], condition=r.label,
                         overlap_group=m["group"], cluster=m["label"], **shape))
    CL = pd.DataFrame(crow, columns=["key", "cell_id", "neuron_id", "round", "condition", "overlap_group", "cluster",
                                     "n_qt", "rg_nm", "max_diameter_nm", "elongation", "hull_area_um2",
                                     "qt_area_fraction", "qt_per_um2_inside", "coordination", "intra_nn_nm",
                                     "mean_qt_diam_nm", "centroid_x_nm", "centroid_y_nm", "touches_edge"])
    CL["used_for_shape"] = ~CL.touches_edge if s.exclude_edge_clusters else True
    F_cells, C = cell_table(FOV, PART, CL, s)
    curves = cell_curves(F_cells, C, FM)
    S, K = statistics(C, s)
    fits = []
    fit_cl = CL[CL.used_for_shape & CL.cell_id.isin(C.cell_id)]           # as 02a: not touching the border
    for (rd, cond), d in fit_cl.groupby(["round", "condition"]):
        fit = m2.fractal_fit(d, s, m2.rng_for(s.seed, "fractal", rd, cond))
        fits.append(dict(round=rd, condition=cond, **fit))

    out = reference_dir(settings.version)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    FOV.to_csv(out / "fov_metrics.csv", index=False)
    C.to_csv(out / "cell_metrics.csv", index=False)
    PART.merge(FOV[["key", "cell_id", "label"]], left_on="Image origin", right_on="key")[
        ["Image origin", "Object ID", "cell_id", "round", "label", "X Position", "Y Position", "x_nm", "y_nm", "Area",
         "diam_nm", "nn_nm", "cluster", "owned", "overlap_group", "cluster_merged", "cluster_counted_in",
         "cluster_counted_here"]].to_csv(out / "particle_metrics.csv", index=False)
    CL.merge(C[["cell_id"]].assign(cell_analysed=True), on="cell_id", how="left") \
        .fillna({"cell_analysed": False}).to_csv(out / "cluster_metrics.csv", index=False)
    S.to_csv(out / "summary.csv", index=False)
    if len(K):
        K.to_csv(out / "comparisons_vs_baseline.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fractal_dimension.csv", index=False)
    _write_curves(out / "curves", s, FOV, FM, curves)
    key_values = {"n_fovs": int(len(FOV)), "n_cells_analysed": int(len(C)), "n_qt": int(FOV.n_qt.sum()),
                  "n_clusters": int(FOV.n_clusters.sum()), "d_min_nm": d_min,
                  **{f"{r.metric}_median": r.estimate for r in S.itertuples() if r.metric != "responder"}}
    (out / "key_values.json").write_text(json.dumps(key_values, indent=2, default=float) + "\n")
    inputs = [provenance.file_record(selection_dir(settings.selection) / f, MODE_DIR) for f in SELECTION_FILES
              if (selection_dir(settings.selection) / f).exists()]
    st = NeuronSemSettings(settings.selection, s)
    man = provenance.manifest(inputs=inputs, settings=st.as_dict(), mode=MODE, version=settings.version,
                              selection=SEL, seconds=round(time.time() - t0, 1))
    provenance.write_manifest(out / "manifest.json", man)
    return out


def _write_curves(d: Path, s: m2.SemSettings, FOV, FM, curves) -> None:
    """Per-FOV arrays (fov_arrays.npz) and per-cell curves (CSV) for the figures and the comparison."""
    keys = list(FOV.key)
    arr = {"keys": np.array(keys), "nn_edges_nm": s.nn_edges, "gr_r_nm": s.gr_r, "sweep_nm": s.sweep}
    for name, get in (("n", lambda m: m["obs"]["n"]), ("n_all", lambda m: m["obs"]["n_all"]),
                      ("nn_hist", lambda m: m["obs"]["nn_hist"]), ("rnd_nn_hist", lambda m: m["rnd_nn_hist"]),
                      ("gr_num", lambda m: m["obs"]["gr_num"]), ("gr_den", lambda m: m["obs"]["gr_den"]),
                      ("rnd_gr_num", lambda m: m["rnd_gr_num"]), ("sweep_in", lambda m: m["obs"]["sweep_in"]),
                      ("rnd_sweep_in", lambda m: m["rnd_sweep_in"])):
        arr[name] = np.array([get(FM[k]) for k in keys])
    np.savez_compressed(d / "fov_arrays.npz", **arr)
    cells = list(curves)
    nn = pd.DataFrame({"nn_nm": s.nn_edges[1:]})
    gr = pd.DataFrame({"r_nm": s.gr_r})
    sw = pd.DataFrame({"link_nm": s.sweep})
    for c in cells:
        v = curves[c]
        nn[f"{c}"], nn[f"{c} random"] = v["nn_cum"], v["nn_cum_rnd"]
        gr[f"{c}"] = v["gr_num"] / v["gr_den"] if v["gr_den"] else np.nan
        sw[f"{c}"], sw[f"{c} random"] = v["sweep"], v["sweep_rnd"]
    nn.to_csv(d / "cells_nn_cumulative.csv", index=False)
    gr.to_csv(d / "cells_pair_correlation.csv", index=False)
    sw.to_csv(d / "cells_linking_sweep.csv", index=False)
