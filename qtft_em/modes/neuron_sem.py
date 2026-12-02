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

import copy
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
from .. import statistics as st

MODE = "neuron_sem"
MODE_DIR = DATA_DIR / MODE
SEL_ROOT = MODE_DIR / "colab_selection"
RAW_DIR = MODE_DIR / "raw"                 # raw SEM images and outline files copied from Drive (example page only)
EXAMPLE_KEY = "EM2026-209-3/EM2026-209_Cell104_08.tif"     # the SEM FOV of the example page (as old page C01)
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
    n_cl, n_in, sizes, qt_cls = {}, {}, {}, {}
    sw = {k: np.zeros(len(sweep), int) for k in FOV.key}
    merged, bad = [], []
    for gid, gp in GP.groupby("overlap_group"):
        xy = gp[["x_group_nm", "y_group_nm"]].to_numpy()
        n = len(xy)
        pr, dd = m2.link_pairs(xy, max(sweep.max(), s.link_nm))
        lab = m2.groups_from_pairs(n, pr, dd, s.link_nm, s.min_qt)
        if m2.partition(lab) != m2.partition(gp.cluster_merged.to_numpy()):
            bad.append(gid)
        gsize = m2.component_labels(n, pr, dd, s.link_nm)[1]        # linked group of every counted Qt (any size)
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
            qt_cls[k] = m2.qt_class_counts(gsize[keys == k])
            sw[k] = np.array([int(((m2.groups_from_pairs(n, pr, dd, L, s.min_qt) >= 0) & (keys == k)).sum())
                              for L in sweep])
    if bad:
        raise ValueError(f"agglomerates of overlap groups differ from the selection notebook: {sorted(set(bad))[:5]}")
    return n_cl, n_in, sizes, sw, merged, qt_cls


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
        **{c: g[c].sum() for c in s.size_class_names + [c for c in m2.QT_CLASS_NAMES if c in F]}))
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
                    lo, hi = st.wilson(int(v.sum()), len(v))
                    est = v.mean() if len(v) else np.nan
                else:
                    lo, hi = st.boot_median_ci(v, s, st.rng_for(s.seed, rd, met, cond))
                    est = np.median(v) if len(v) else np.nan
                summ.append(dict(round=rd, metric=met, condition=cond, n_cells=len(v), estimate=est, ci_lo=lo,
                                 ci_hi=hi, estimate_type="share of cells" if met == "responder" else "median"))
            ref = Cr.loc[Cr.condition == REFERENCE_CONDITION, met].astype(float).to_numpy()
            for cond in [c for c in conds if c != REFERENCE_CONDITION]:
                arm = Cr.loc[Cr.condition == cond, met].astype(float).to_numpy()
                if len(ref) and len(arm):
                    comp.append(dict(round=rd, metric=met, condition=cond, reference=REFERENCE_CONDITION,
                                     **st.compare(arm, ref, s, st.rng_for(s.seed, rd, met, cond, REFERENCE_CONDITION))))
    S = pd.DataFrame(summ)
    K = pd.DataFrame(comp, columns=["round", "metric", "condition", "reference", "n_arm", "n_ref", "median_diff", "auc",
                                    "diff_lo", "diff_hi", "auc_lo", "auc_hi", "p"])
    K["p_holm_round"] = np.nan
    for rd in rounds:
        m = (K["round"] == rd) & K.metric.isin(PRIMARY_METRICS)
        K.loc[m, "p_holm_round"] = st.holm(K.loc[m, "p"])
    return S, K


# ------------------------------------------------------------------------------------------------ reference
def build_reference(settings: NeuronSemSettings = NeuronSemSettings(), overwrite_cache: bool = False,
                    figures: bool = True) -> Path:
    """Build the SEM reference from a selection and write it to reference/<version>/ (tables, curves, manifest;
    figures and report_neuron_sem.pdf if figures). Returns the folder."""
    t0 = time.time()
    s0 = settings.sem
    SEL, FOV, PART, win = load_selection(settings.selection, s0)
    nn_owned = PART.loc[PART.owned, "nn_nm"].dropna().to_numpy()
    d_min = m2.d_min_from_nn(nn_owned, s0.min_dist_percentile) if s0.d_min_nm is None else s0.d_min_nm
    s = m2.SemSettings(**{**s0.as_dict(), "d_min_nm": d_min})
    n_cl, n_in, gsizes, gsweep, merged, qt_cls = overlap_groups(settings.selection, FOV, PART, s)
    FM = fov_metric_cache(settings.selection, FOV, PART, win, s, overwrite_cache)
    FM_image = copy.deepcopy(FM)                # per image, before the overlap-group counts (curves as 04a)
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
                         **dict(zip(s.size_class_names, m2.size_class_counts(o["sizes"], s))),
                         **dict(zip(m2.QT_CLASS_NAMES, qt_cls.get(r.key, [0] * len(m2.QT_CLASS_NAMES))))))
    rows = pd.DataFrame(rows)
    chk = FOV[["key", "n_clusters", "n_qt_clustered"]].merge(rows[["key", "n_clusters", "n_in_clusters"]], on="key",
                                                              suffixes=("_sel", ""))
    if not ((chk.n_clusters_sel == chk.n_clusters).all() and (chk.n_qt_clustered == chk.n_in_clusters).all()):
        raise ValueError("counted agglomerates differ from the selection notebook")
    FOV = FOV.drop(columns=["n_clusters", "n_qt_clustered"]).merge(rows, on="key")
    if not (FOV[m2.QT_CLASS_NAMES].sum(axis=1) == FOV.n_qt).all():
        raise ValueError("Qt per group-size class do not add up to the counted Qt")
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
        fit = m2.fractal_fit(d, s, st.rng_for(s.seed, "fractal", rd, cond))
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
    _write_curves(out / "curves", s, FOV, FM_image, gsweep, curves)
    key_values = {"n_fovs": int(len(FOV)), "n_cells_analysed": int(len(C)), "n_qt": int(FOV.n_qt.sum()),
                  "n_clusters": int(FOV.n_clusters.sum()), "d_min_nm": d_min,
                  **{f"{r.metric}_{k}_over_cells": v for r in S.itertuples() if r.metric != "responder"
                     for k, v in (("median", r.estimate), ("ci_lo", r.ci_lo), ("ci_hi", r.ci_hi))}}
    (out / "key_values.json").write_text(json.dumps(key_values, indent=2, default=float) + "\n")
    inputs = [provenance.file_record(selection_dir(settings.selection) / f, MODE_DIR) for f in SELECTION_FILES
              if (selection_dir(settings.selection) / f).exists()]
    used = NeuronSemSettings(settings.selection, s)                 # incl. the minimum distance of this selection
    man = provenance.manifest(inputs=inputs, settings=used.as_dict(), mode=MODE, version=settings.version,
                              selection=SEL, seconds=round(time.time() - t0, 1))
    provenance.write_manifest(out / "manifest.json", man)
    if figures:
        reference_figures(settings.version)
    return out


def _write_curves(d: Path, s: m2.SemSettings, FOV, FM, group_sweep, curves) -> None:
    """Per-FOV arrays (fov_arrays.npz: the metrics of each image, as the per-FOV cache, plus the linking sweep of the
    overlap groups) and per-cell curves (CSV) for the figures and the comparison."""
    keys = list(FOV.key)
    arr = {"keys": np.array(keys), "nn_edges_nm": s.nn_edges, "gr_r_nm": s.gr_r, "sweep_nm": s.sweep}
    for name, get in (("n", lambda m: m["obs"]["n"]), ("n_all", lambda m: m["obs"]["n_all"]),
                      ("nn_hist", lambda m: m["obs"]["nn_hist"]), ("rnd_nn_hist", lambda m: m["rnd_nn_hist"]),
                      ("gr_num", lambda m: m["obs"]["gr_num"]), ("gr_den", lambda m: m["obs"]["gr_den"]),
                      ("rnd_gr_num", lambda m: m["rnd_gr_num"]), ("sweep_in", lambda m: m["obs"]["sweep_in"]),
                      ("rnd_sweep_in", lambda m: m["rnd_sweep_in"])):
        arr[name] = np.array([get(FM[k]) for k in keys])
    arr["sweep_in_groups"] = np.array([group_sweep[k] for k in keys])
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


# ------------------------------------------------------------------------------------------------ comparison
TABLE_FOV_METRICS = ["qt_per_um2", "clusters_per_um2", "frac_in_clusters", "excess_frac_in_clusters", "frac_nn_le_link"]
TABLE_CLUSTER_METRICS = [("n_qt", "all"), ("rg_nm", "shape"), ("max_diameter_nm", "shape"), ("elongation", "shape"),
                         ("qt_area_fraction", "shape"), ("coordination", "shape"), ("intra_nn_nm", "shape")]
ARRAYS = ("n", "n_all", "nn_hist", "rnd_nn_hist", "gr_num", "gr_den", "rnd_gr_num", "sweep_in", "rnd_sweep_in")


def _add_fov_ratios(F):
    with np.errstate(invalid="ignore", divide="ignore"):
        F["frac_in_clusters"] = F.n_in_clusters / F.n_qt
        F["frac_in_clusters_random"] = F.rnd_n_in_clusters / F.n_qt
        F["frac_nn_le_link"] = F.nn_le_link / F.n_qt
    F["excess_frac_in_clusters"] = F.frac_in_clusters - F.frac_in_clusters_random
    F["qt_per_um2"] = F.n_qt / F.area_um2
    F["clusters_per_um2"] = F.n_clusters / F.area_um2
    return F


def load_reference_dataset(version: str | None = None) -> dict:
    """The SEM reference as a dataset for the figures and the comparison (as 04a reads 02a): FOVs and agglomerates
    of the analysed cells (unit = cell), counted Qt, per-cell values, per-FOV arrays of each image."""
    ref = reference_dir(version)
    ref_settings = settings_of(version)
    C = pd.read_csv(ref / "cell_metrics.csv")
    F = pd.read_csv(ref / "fov_metrics.csv")
    F = _add_fov_ratios(F[F.cell_id.isin(C.cell_id)].copy())
    F["unit"] = F.cell_id
    CL = pd.read_csv(ref / "cluster_metrics.csv")
    CL = CL[CL.cell_analysed.astype(bool)].copy()
    CL["unit"] = CL.cell_id
    P = pd.read_csv(ref / "particle_metrics.csv")
    P = P[P["Image origin"].isin(F.key) & P.owned.astype(bool)].merge(F[["key", "unit"]], left_on="Image origin",
                                                                      right_on="key")
    arr = np.load(ref / "curves" / "fov_arrays.npz")
    pos = {k: i for i, k in enumerate(arr["keys"])}
    rows = [pos[k] for k in F.key]
    fov_arrays = {n: arr[n][rows] for n in ARRAYS}
    sel = json.loads((selection_dir(ref_settings.selection) / "selection.json").read_text())
    return dict(kind="sem", F=F.reset_index(drop=True), C=C, CL=CL, Q=P[["unit", "nn_nm", "diam_nm"]], arrays=fov_arrays,
                settings=ref_settings, selection=sel, label=f"SEM {', '.join(sel['conditions'])} {', '.join(sel['rounds'])}")


def process_run(sim, version: str | None = None, section_settings=None) -> dict:
    """A simulation run cut into virtual SEM sections and analysed like the SEM reference (its settings, minimum
    distance, pixel size, Qt outline diameter and FOV filter). Returns the run as a dataset (FOVs passing the SEM
    selection filter, unit = block of sections) plus all tables."""
    from .. import sectioning as sc
    if not sim.periodic:
        raise NotImplementedError("virtual sections need a periodic box")
    ss = (section_settings or sc.SectionSettings()).resolved(2 * sim.radius_nm)
    ref_settings = settings_of(version)
    s = ref_settings.sem
    ref = reference_dir(version)
    F_SEM = pd.read_csv(ref / "fov_metrics.csv")
    P = pd.read_csv(ref / "particle_metrics.csv")
    sel = json.loads((selection_dir(ref_settings.selection) / "selection.json").read_text())
    px = float(F_SEM.px_nm.median()) if ss.px == "median" else float(ss.px)
    W, H = s.image_width_px * px, s.data_bar_row * px
    merge = s.d_min_nm if ss.merge == "d_min" else (None if ss.merge is None else float(ss.merge))
    shape_d = (float(np.median(P.loc[P.owned.astype(bool), "diam_nm"])) if ss.shape_diameter == "sem_median"
               else None if ss.shape_diameter in (None, "profile") else float(ss.shape_diameter))
    SEC, DET, QT = sc.sections(sim.table, sim.meta["box_size_xyz_nm"], W, H, px, merge, ss)
    FOV, DET, QT, CL, FM = sc.section_metrics(SEC, DET, QT, W, H, px, s, ss, shape_d,
                                              int(sel.get("min_clusters_per_fov") or 0),
                                              int(sel.get("min_qt_per_fov") or 0))
    F = _add_fov_ratios(FOV[FOV.passes_selection_filter].copy()).reset_index(drop=True)
    unit_kind = resampling_unit(F.replica.nunique(), s)
    F["unit"] = F[unit_kind]
    CLs = CL[CL.key.isin(F.key)].copy()
    CLs["unit"] = CLs[unit_kind]
    Q = DET[DET["Image origin"].isin(F.key)].rename(columns={"Image origin": "key"}).merge(F[["key", "unit"]], on="key")
    arrays = {n: np.array([(FM[k]["obs"][n] if n in FM[k]["obs"] else FM[k][n]) for k in F.key]) for n in ARRAYS}
    info = dict(run_name=sim.name, time_s=sim.meta["time_s"], n_replicas=len(sim.replicas), px_nm=px, merge_nm=merge,
                shape_diameter_nm=shape_d, n_sections=int(len(FOV)), n_fovs_pass_filter=int(len(F)),
                unit_kind=unit_kind, n_units=int(F.unit.nunique()), min_replicas=int(s.min_cells_for_stats),
                sections=ss.as_dict(), qt_per_um3=sim.params.get("qt_per_um3"),
                effective_thickness_nm=ss.effective_thickness)
    return dict(kind="sim", F=F, C=None, CL=CLs, Q=Q[["unit", "nn_nm", "diam_nm"]], arrays=arrays, settings=ref_settings, ss=ss,
                info=info, tables=dict(fov_metrics=FOV, detections=DET, qt_in_fovs=QT, cluster_metrics=CL))


def resampling_unit(n_replicas: int, s) -> str:
    """Resampling unit of a simulation for the 95 % intervals: its replicas (independent samples, as the SEM cells)
    when there are at least s.min_cells_for_stats of them with FOVs passing the filter, else blocks of
    consecutive sections of its one sample (intervals then too narrow: the blocks are not independent)."""
    return "replica" if n_replicas >= s.min_cells_for_stats else "block"


def unit_text(info: dict) -> str:
    """How a run's intervals were resampled, for notes and tables."""
    if info.get("unit_kind") == "replica":
        return f"{info['n_units']} replicas resampled"
    return (f"blocks of {info['sections']['block_sections']} sections resampled (fewer than {info['min_replicas']} "
            "replicas: blocks of one simulated sample, intervals too narrow)")


def _dist(a, b):
    from scipy.stats import ks_2samp, wasserstein_distance
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return dict(ks_D=np.nan, wasserstein=np.nan)
    # KS D: equal values computed in another order (e.g. 16/7 as a mean) differ in the last bit and would not count as
    # ties; rounded to 1e-9, far below any real difference of these measures
    return dict(ks_D=ks_2samp(np.round(a, 9), np.round(b, 9)).statistic, wasserstein=wasserstein_distance(a, b))


def size_rg_fits(exp: dict, run: dict) -> tuple[dict, dict]:
    """Size-R_g fits of the agglomerates not at the border, SEM then simulation from one random stream (as 04a);
    every run gets its own stream, so a run's result does not depend on the other runs."""
    s = exp["settings"].sem
    rng = np.random.default_rng(s.seed)
    sh = lambda d: d["CL"][d["CL"].used_for_shape.astype(bool)]
    return m2.fractal_fit(sh(exp), s, rng, unit="unit"), m2.fractal_fit(sh(run), s, rng, unit="unit")


def comparison_table(exp: dict, run: dict) -> pd.DataFrame:
    """Every measure: SEM median with 95 % interval (cells resampled), simulation median (replicas resampled, or
    blocks of sections with fewer than 5 replicas),
    difference and distance between the distributions (KS D, Wasserstein); no p-values (04a)."""
    s = exp["settings"].sem
    F_SEM, F_SIM, C = exp["F"], run["F"], exp["C"]
    rows = []
    for col in TABLE_FOV_METRICS:
        s_lo, s_hi = st.unit_ci(F_SEM[col], F_SEM.unit, s)
        c_lo, c_hi = st.boot_median_ci(C[col], s, st.rng_for(s.seed, "04a", col))
        m_lo, m_hi = st.unit_ci(F_SIM[col], F_SIM.unit, s)
        rows.append(dict(level="FOV", metric=col, sem_n=len(F_SEM), sem_median=F_SEM[col].median(), sem_ci_lo=s_lo,
                         sem_ci_hi=s_hi, sem_cells_n=len(C), sem_cells_median=C[col].median(), sem_cells_ci_lo=c_lo,
                         sem_cells_ci_hi=c_hi, sim_n=len(F_SIM), sim_median=F_SIM[col].median(), sim_ci_lo=m_lo,
                         sim_ci_hi=m_hi, diff_sim_minus_sem=F_SIM[col].median() - F_SEM[col].median(),
                         **_dist(F_SEM[col], F_SIM[col])))
    sh = lambda d: d["CL"][d["CL"].used_for_shape.astype(bool)]
    for col, sub in TABLE_CLUSTER_METRICS:
        a, b = (exp["CL"], run["CL"]) if sub == "all" else (sh(exp), sh(run))
        va, vb = a[col].replace(np.inf, np.nan), b[col].replace(np.inf, np.nan)
        s_lo, s_hi = st.unit_ci(va, a.unit, s)
        m_lo, m_hi = st.unit_ci(vb, b.unit, s)
        rows.append(dict(level="cluster" if sub == "all" else "cluster (shape)", metric=col, sem_n=len(a),
                         sem_median=va.median(), sem_ci_lo=s_lo, sem_ci_hi=s_hi, sim_n=len(b), sim_median=vb.median(),
                         sim_ci_lo=m_lo, sim_ci_hi=m_hi, diff_sim_minus_sem=vb.median() - va.median(), **_dist(va, vb)))
    for col in ("nn_nm", "diam_nm"):
        a, b = exp["Q"][col], run["Q"][col]
        s_lo, s_hi = st.unit_ci(a, exp["Q"].unit, s)
        m_lo, m_hi = st.unit_ci(b, run["Q"].unit, s)
        rows.append(dict(level="Qt", metric=col, sem_n=int(a.notna().sum()), sem_median=a.median(), sem_ci_lo=s_lo,
                         sem_ci_hi=s_hi, sim_n=int(b.notna().sum()), sim_median=b.median(), sim_ci_lo=m_lo,
                         sim_ci_hi=m_hi, diff_sim_minus_sem=b.median() - a.median(), **_dist(a, b)))
    fs, fm = size_rg_fits(exp, run)
    rows.append(dict(level="fit", metric="size-Rg slope D", sem_n=int(fs["n_clusters"]), sem_median=fs["df"],
                     sem_ci_lo=fs["df_lo"], sem_ci_hi=fs["df_hi"], sim_n=int(fm["n_clusters"]), sim_median=fm["df"],
                     sim_ci_lo=fm["df_lo"], sim_ci_hi=fm["df_hi"], diff_sim_minus_sem=fm["df"] - fs["df"]))
    T = pd.DataFrame(rows)
    T["note"] = (f"SEM CI: cells resampled; sim CI: {unit_text(run['info'])}; KS D / Wasserstein: distance between "
                 "the two distributions; no p-values (number of virtual FOVs arbitrary)")
    return T


def key_values_of(table: pd.DataFrame, side: str) -> dict:
    """Medians of the comparison table as key values of one side ('sem' or 'sim'), keyed '<level>|<metric>'."""
    return {f"{r.level}|{r.metric}": getattr(r, f"{side}_median") for r in table.itertuples()}


def compare_runs(run_dirs, out_dir, labels=None, version: str | None = None, section_settings=None,
                 title: str | None = None, return_datasets: bool = False, colors=None):
    """Compare one or several simulation runs with the SEM reference; returns out_dir.

    Every run is cut into virtual sections and analysed like the SEM (process_run); its tables go to
    out_dir/runs/<run name>/, one comparison table per run to out_dir/comparison_table.csv, the SEM figure set with
    the reference and all runs to out_dir/figures/ and report_neuron_sem.pdf; comparison.json records the reference
    version and its inputs, the runs and their exports (md5), the settings and the commit. labels / colors: one per
    run (default: runs.labels_and_colors). return_datasets: return (out_dir, datasets) for the summary across modes."""
    from .. import runs as rr
    from ..datasets import datasets
    from ..figures.sem import FIGURES, key_rows
    from ..report import make_report, report_name, save_panels
    from ..simulation import read_run
    ref = reference_dir(version)
    man = provenance.read_manifest(ref / "manifest.json")
    exp = load_reference_dataset(version)
    out = Path(out_dir)
    labels, colors = rr.labels_and_colors(run_dirs, labels, colors)
    from ..figures.view3d import sim_scene
    sims, runs, tables, scenes, methods = [], [], [], [], []
    for rd, lab in zip(run_dirs, labels):
        sim = read_run(rd)
        scenes.append(sim_scene(sim, lab, exp["settings"].sem.link_nm, exp["settings"].sem.min_qt))
        res = process_run(sim, version, section_settings)
        d = out / "runs" / sim.name
        d.mkdir(parents=True, exist_ok=True)
        for name, t in res["tables"].items():
            t.to_csv(d / f"{name}.csv", index=False)
        res["table"] = comparison_table(exp, res)
        res["table"].to_csv(d / "comparison_table.csv", index=False)
        res["key_values"] = key_values_of(res["table"], "sim")
        tables.append(res["table"].assign(run=lab, run_name=sim.name))
        methods.append(dict(label=lab, sim=sim, tables=res["tables"], shape_diameter_nm=res["info"]["shape_diameter_nm"],
                            ss=res["ss"]))
        sims.append(res)
        runs.append(rr.run_record(rd, sim, lab, **res["info"]))
    exp["key_values"] = key_values_of(tables[0], "sem") if tables else {}
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out / "comparison_table.csv", index=False)
    rr.write_comparison(out, MODE, man, exp["settings"].as_dict(), runs)
    sel = exp["selection"]
    notes = [f"Reference {man['version']} ({MODE}): {exp['label']}, {len(exp['F'])} FOVs of {exp['F'].unit.nunique()} "
             f"cells; FOV filter {'; '.join(sel['filters']) or 'none'}.",
             rr.runs_line(runs, lambda r: f", {r['n_fovs_pass_filter']} of {r['n_sections']} virtual FOVs pass the "
                                          "filter"),
             "Virtual sections 70 nm (x, y, z), one SEM-sized FOV each; projected Qt closer than the minimum distance "
             "merged; the same metrics, random reference and FOV filter as the SEM.",
             "95 % intervals: SEM cells resampled; simulation " + "; ".join(
                 f"{lab}: {unit_text(r['info'])}" for lab, r in zip(labels, sims)) + "."]
    ds = datasets((exp["label"], exp), list(zip(labels, sims)), colors)
    save_panels(FIGURES, ds, out / "figures")
    has_example = _example_files(exp)[0].exists() and _example_files(exp)[1].exists()
    if not has_example:
        notes.append(f"Example page left out: the raw SEM image and outline file of {EXAMPLE_KEY} are not in "
                     f"{RAW_DIR.relative_to(MODE_DIR.parent.parent)}/ (copy them from Google Drive, docs/datasets.md).")
    make_report(out / report_name(MODE), title or "neuronal SEM vs simulation", notes, FIGURES, ds, key_rows(exp),
                png_dir=out / "report_pages",
                extra_pages=[lambda: _cube_page(scenes, exp["settings"].sem),
                             lambda: _example_page(exp, sims, labels) if has_example else None])
    if methods:                                 # how the runs were cut into sections (figures S01–S07 of 03a)
        from .. import sectioning as sc
        from ..figures.sem_methods import write_methods
        info = sims[0]["info"]
        s = exp["settings"].sem
        write_methods(out / f"methods_{MODE}.pdf", methods, section_settings or sc.SectionSettings(),
                      s.image_width_px * info["px_nm"], s.data_bar_row * info["px_nm"], png_dir=out / "methods_pages")
    return (out, ds) if return_datasets else out


def _example_files(exp, key: str = EXAMPLE_KEY):
    """Raw SEM image and outline file of the example FOV (below RAW_DIR)."""
    from ..figures import sem_example as se
    fov = pd.read_csv(SEL_ROOT / exp["settings"].selection / "selection" / "fov_table.csv").set_index("key").loc[key]
    return se.example_files(RAW_DIR, fov)


def _example_page(exp, sims, labels, key: str = EXAMPLE_KEY):
    """The example page (figures.sem_example) or None if the raw SEM files of the example are missing."""
    from ..figures import sem_example as se
    sel = SEL_ROOT / exp["settings"].selection / "selection"
    fov = pd.read_csv(sel / "fov_table.csv").set_index("key").loc[key]
    raw, outl = se.example_files(RAW_DIR, fov)
    if not (raw.exists() and outl.exists()):
        return None
    part = pd.read_csv(sel / "particles_with_clusters.csv")
    part = part[part["Image origin"] == key]
    sem = dict(img=se.read_image(raw), px_nm=float(fov["px_nm"]), particles=part,
               outlines=se.read_outlines(outl, part), title=f"SEM {fov['fov_no']} ({fov['original_name']})")
    virt = []
    for lab, res in zip(labels, sims):
        t = res["tables"]
        k = se.pick_virtual_fov(t["fov_metrics"], t["cluster_metrics"])
        if k is None:
            continue
        f = t["fov_metrics"].set_index("key").loc[k]
        virt.append(dict(det=t["detections"][t["detections"]["Image origin"] == k], W_nm=float(f["W_nm"]),
                         H_nm=float(f["H_nm"]), title=f"{lab} {k.removeprefix('sim|')}"))
    n_cl = int(part.loc[part["cluster_merged"] >= 0, "cluster_merged"].nunique())
    cap = (f"Top: SEM field of view {fov['fov_no']} ({fov['original_name']}, key {key}; {len(part)} Qt, {n_cl} "
           f"agglomerate(s)), raw and with the curated Qt outlines; colour = agglomerate (linked groups, 75 nm, ≥ 5 "
           f"Qt), white = not in one. Below, per run: the virtual field of view (passing the SEM selection filter) "
           f"with the largest agglomerate: the Qt profiles of the 70 nm section (projected Qt closer than the minimum "
           f"distance merged), and their outlines coloured alike on a grey noise background (no SEM contrast "
           f"simulated). Key = replica | section axis | section number.")
    return se.example_page(sem, virt, cap)


def _cube_page(scenes, s):
    """The simulation boxes in 3D (the SEM has no 3D view); the virtual sections cut them along x, y and z."""
    from ..figures.view3d import SIM_TEXT, caption, cube_page
    cap = caption("Qt radius", s.link_nm, s.min_qt, len(scenes),
                  SIM_TEXT + ". The virtual 70 nm sections are cut through every replica's box along x, y and z.")
    return cube_page(scenes, "Simulation: 3D view", cap)


def dataset_key_values(d: dict) -> dict:
    """Medians of one dataset (as the comparison table): FOV measures, agglomerate sizes and shapes, Qt measures and
    the size-R_g slope D (fit with a fresh random stream: equal to the SEM side of the comparison table)."""
    s = d["settings"].sem
    sh = d["CL"][d["CL"].used_for_shape.astype(bool)]
    kv = {f"FOV|{c}": float(d["F"][c].median()) for c in TABLE_FOV_METRICS}
    for col, sub in TABLE_CLUSTER_METRICS:
        v = (d["CL"] if sub == "all" else sh)[col].replace(np.inf, np.nan)
        kv[f"{'cluster' if sub == 'all' else 'cluster (shape)'}|{col}"] = float(v.median())
    kv |= {f"Qt|{c}": float(d["Q"][c].median()) for c in ("nn_nm", "diam_nm")}
    kv["fit|size-Rg slope D"] = m2.fractal_fit(sh, s, np.random.default_rng(s.seed), unit="unit")["df"]
    return kv


def reference_figures(version: str | None = None) -> Path:
    """The SEM figure set and report_neuron_sem.pdf of the reference alone, in reference/<version>/."""
    from ..datasets import datasets
    from ..figures.sem import FIGURES, key_rows
    from ..report import make_report, report_name, save_panels
    ref = reference_dir(version)
    man = provenance.read_manifest(ref / "manifest.json")
    exp = load_reference_dataset(version)
    exp["key_values"] = dataset_key_values(exp)
    sel = exp["selection"]
    notes = [f"Reference {man['version']} ({MODE}), built {man['created']}, qtft_em {man['qtft_em_commit']}.",
             f"Selection {man['settings']['selection']}: {exp['label']}, {len(exp['F'])} FOVs of "
             f"{exp['F'].unit.nunique()} cells; FOV filter {'; '.join(sel['filters']) or 'none'}.",
             "Agglomerates: linked groups, centres <= 75 nm apart, >= 5 Qt; overlapping FOVs counted once.",
             "95 % intervals: cells resampled."]
    ds = datasets((exp["label"], exp))
    save_panels(FIGURES, ds, ref / "figures")
    return make_report(ref / report_name(MODE), "neuronal SEM reference", notes, FIGURES, ds, key_rows(exp),
                       png_dir=ref / "report_pages")
