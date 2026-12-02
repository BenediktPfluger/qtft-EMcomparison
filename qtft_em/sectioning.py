"""Virtual SEM sections of a simulated box: every section is treated like one SEM image.

Ported from the SEM pipeline (notebook 03a, virtual sections) without changing what it computes:

1. Sections parallel to the box faces (x, y, z), `section_nm` thick, laid end to end (a series of physically separate
   sections). Every Qt has the run's diameter. Its profile diameter is the widest cut of the sphere inside the
   section; a Qt counts if that profile is at least `min_profile_nm` (40 nm: the SEM shows hardly any outlines below
   it), i.e. its centre lies inside the section widened by √(R² − (min_profile_nm / 2)²) on each side
   (min_profile_nm = the diameter: centre inside, the rule of 03a, `SectionSettings.legacy()`). Its image position
   is its centre.
2. One field of view per section of exactly the SEM frame (1024 × 725 px at the SEM pixel size), at a random position
   in the periodic section plane.
3. Projected Qt closer than `merge_nm` are one detection (the segmentation cannot separate them), at their mean
   position, with the largest profile of its Qt.
4. The 2D metrics of the SEM reference (metrics_2d: the same functions and settings, the same random reference) on
   every virtual FOV; agglomerate shapes with the Qt diameter of the SEM outlines.

Units of resampling: the replicas, or with fewer than 5 replicas blocks of `block_sections` consecutive sections
(neuron_sem.resampling_unit). Positions in nm. No file I/O, no matplotlib.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import metrics_2d as m2

PLANE = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}     # in-plane image axes (u = image x, v = image y)
IDX = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class SectionSettings:
    """Settings of the virtual sections (defaults of notebook 03a)."""
    section_nm: float = 70.0              # section thickness
    qt_diameter_nm: float | None = None   # Qt diameter in the simulation; None: 2 x the run's export radius
    min_profile_nm: float = 40.0          # a Qt counts if its cut inside the section is at least this wide
                                          # (= the diameter: centre inside, the rule of 03a)
    axes: tuple = ("x", "y", "z")         # section normals
    block_sections: int = 8               # consecutive sections per resampling block (8 x 70 nm = 560 nm)
    seed: int = 0                         # window positions
    merge: str | float | None = "d_min"   # projected Qt closer than this are one detection; "d_min" = minimum distance
                                          # of the SEM random reference
    shape_diameter: str | float | None = "sem_median"   # Qt diameter of the shape measures: SEM outline median
    px: str | float = "median"            # pixel size of the virtual FOV: median of the SEM FOVs

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def legacy(cls, **kw) -> "SectionSettings":
        """The rule of notebook 03a: 55 nm Qt counted with the centre inside the section, profile = the diameter."""
        return cls(**{"qt_diameter_nm": 55.0, "min_profile_nm": 55.0, **kw})

    def resolved(self, qt_diameter_nm: float) -> "SectionSettings":
        """These settings with the run's Qt diameter, unless one is set."""
        return self if self.qt_diameter_nm is not None else replace(self, qt_diameter_nm=float(qt_diameter_nm))

    @property
    def reach(self) -> float:
        """A centre may lie this far outside the section (R − min_cap)."""
        R = self.qt_diameter_nm / 2
        return float(np.sqrt(max(R ** 2 - (self.min_profile_nm / 2) ** 2, 0.0)))

    @property
    def effective_thickness(self) -> float:
        return self.section_nm + 2 * self.reach


def cut_section(P, L, axis, k, u0, v0, W_nm, H_nm, ss: SectionSettings):
    """Qt of one section and its FOV window. P: (n, 3) centres (x, y, z) in [0, L) (periodic). Section k along `axis`
    covers [k T, (k+1) T); a Qt counts if its centre lies in [k T − reach, (k+1) T + reach] (periodic). Window
    [u0, u0 + W) × [v0, v0 + H) in the plane, wrapped. Returns indices, window coordinates (nm), depth of the centre
    below the section's lower face, profile diameter (widest cut inside the section), and the mask of Qt in the
    whole section plane."""
    T, R, reach = ss.section_nm, ss.qt_diameter_nm / 2, ss.reach
    a, (pu, pv) = IDX[axis], (IDX[PLANE[axis][0]], IDX[PLANE[axis][1]])
    La, Lu, Lv = L[a], L[pu], L[pv]
    rel = np.mod(P[:, a] - k * T, La)
    if reach > 0:
        rel = np.where(rel > La - reach, rel - La, rel)             # just below the lower face (periodic)
    in_sec = (rel >= -reach) & (rel <= T + reach)
    uu = np.mod(P[:, pu] - u0, Lu)
    vv = np.mod(P[:, pv] - v0, Lv)
    in_win = in_sec & (uu < W_nm) & (vv < H_nm)
    idx = np.flatnonzero(in_win)
    s = np.maximum(0.0, np.maximum(-rel[idx], rel[idx] - T))         # centre distance from the section (0 inside)
    prof = 2 * np.sqrt(np.maximum(R ** 2 - s ** 2, 0.0))
    return idx, np.c_[uu[idx], vv[idx]], rel[idx], prof, in_sec


def merge_detections(xy, merge_nm):
    """Projected Qt closer than merge_nm form one detection (connected groups) at their mean position. Returns the
    detection index of every Qt (0..n_det-1, in order of first Qt) and the detection positions."""
    n = len(xy)
    if merge_nm is None or n < 2:
        return np.arange(n), xy.copy()
    pr = cKDTree(xy).query_pairs(merge_nm, output_type="ndarray")
    pr = pr[np.hypot(*(xy[pr[:, 0]] - xy[pr[:, 1]]).T) < merge_nm] if len(pr) else pr
    if not len(pr):
        return np.arange(n), xy.copy()
    _, grp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    _, grp = np.unique(grp, return_inverse=True)
    pos = np.zeros((grp.max() + 1, 2))
    np.add.at(pos, grp, xy)
    return grp, pos / np.bincount(grp)[:, None]


def sections(table: pd.DataFrame, box_xyz, W_nm, H_nm, px_nm, merge_nm, ss: SectionSettings):
    """Cut every replica of an export (columns replica, particle_id, x/y/z_nm in the box, cluster, cluster_size_qt)
    into sections with one window each. Returns (SEC: one row per section, DET: one row per detection in the SEM
    column names, QT: one row per Qt in a window)."""
    box = np.asarray(box_xyz, float)
    if max(W_nm, H_nm) > box.min():
        raise ValueError(f"the virtual FOV ({W_nm:.0f} x {H_nm:.0f} nm) is larger than the box ({box.min():.0f} nm)")
    if ss.qt_diameter_nm is None:
        raise ValueError("SectionSettings.qt_diameter_nm not set: use ss.resolved(run diameter)")
    if not 0 < ss.min_profile_nm <= ss.qt_diameter_nm:
        raise ValueError("min_profile_nm must lie between 0 and the Qt diameter")
    n_sec = {a: int(box[IDX[a]] // ss.section_nm) for a in ss.axes}
    replicas = sorted(table.replica.unique())
    qt_rows, det_rows, sec_rows = [], [], []
    for rep in replicas:
        S_rep = table[table.replica == rep].reset_index(drop=True)
        P = S_rep[["x_nm", "y_nm", "z_nm"]].to_numpy(float)
        for ai, axis in enumerate(ss.axes):
            for k in range(n_sec[axis]):
                rng = np.random.default_rng([ss.seed, replicas.index(rep), ai, k])
                u0, v0 = rng.uniform(0, box[IDX[PLANE[axis][0]]]), rng.uniform(0, box[IDX[PLANE[axis][1]]])
                key = f"sim|{rep}|{axis}|{k:03d}"
                idx, uv, depth, prof, in_sec = cut_section(P, box, axis, k, u0, v0, W_nm, H_nm, ss)
                grp, det = merge_detections(uv, merge_nm)
                qt_rows.append(pd.DataFrame(dict(
                    key=key, particle_id=S_rep.particle_id.to_numpy()[idx], u_nm=uv[:, 0], v_nm=uv[:, 1],
                    depth_nm=depth, profile_nm=prof, detection=grp, cluster_3d=S_rep.cluster.to_numpy()[idx],
                    cluster_3d_size_qt=S_rep.cluster_size_qt.to_numpy()[idx])))
                nq = np.bincount(grp, minlength=len(det)) if len(grp) else np.zeros(0, int)
                pmax = np.zeros(len(det))
                if len(grp):
                    np.maximum.at(pmax, grp, prof)
                det_rows.append(pd.DataFrame({"Image origin": key, "Object ID": np.arange(1, len(det) + 1),
                                              "x_nm": det[:, 0], "y_nm": det[:, 1], "X Position": det[:, 0] / px_nm,
                                              "Y Position": det[:, 1] / px_nm, "diam_nm": pmax, "n_qt_merged": nq}))
                sec_rows.append(dict(key=key, replica=rep, axis=axis, section=k, z0_nm=k * ss.section_nm, u0_nm=u0,
                                     v0_nm=v0, block=f"{rep}|{axis}|{k // ss.block_sections:02d}",
                                     n_qt_in_section_plane=int(in_sec.sum()), n_qt_in_window=len(idx),
                                     n_detections=len(det), n_merged=int(len(idx) - len(det))))
    SEC = pd.DataFrame(sec_rows)
    area_plane = {a: box[IDX[PLANE[a][0]]] * box[IDX[PLANE[a][1]]] / 1e6 for a in ss.axes}
    SEC["qt_per_um2_plane"] = SEC.n_qt_in_section_plane / SEC.axis.map(area_plane)
    return SEC, pd.concat(det_rows, ignore_index=True), pd.concat(qt_rows, ignore_index=True)


def section_metrics(SEC, DET, QT, W_nm, H_nm, px_nm, s: m2.SemSettings, ss: SectionSettings, shape_d,
                    min_clusters_per_fov: int = 0, min_qt_per_fov: int = 0, FM: dict | None = None):
    """The SEM metrics of every virtual FOV (whole frame counted, no overlaps). Returns (FOV table, DET with 2D
    agglomerate and nearest neighbour, QT with its 2D agglomerate, CL agglomerate shapes, FM per-FOV metrics).
    FM: per-FOV metrics computed before (cache), else computed here."""
    win = m2.Window(W_nm, H_nm, px_nm)
    by_key = dict(tuple(DET.groupby("Image origin")))
    if FM is None:
        FM = {}
        for key in SEC.key:
            g = by_key.get(key)
            xy = g[["x_nm", "y_nm"]].to_numpy() if g is not None else np.zeros((0, 2))
            FM[key] = m2.fov_metrics(key, xy, win, W_nm, H_nm, s)
    rows = []
    for r in SEC.itertuples():
        m = FM[r.key]
        o = m["obs"]
        g = by_key.get(r.key)
        gs = m2.group_size_per_point(g[["x_nm", "y_nm"]].to_numpy(), s.link_nm) if g is not None else []
        rows.append(dict(key=r.key, n_qt=o["n"], n_clusters=o["n_clusters"], n_in_clusters=o["n_in_clusters"],
                         rnd_n_clusters=m["rnd_n_clusters"], rnd_n_in_clusters=m["rnd_n_in_clusters"],
                         nn_le_link=o["nn_le_link"], rnd_nn_le_link=m["rnd_nn_le_link"],
                         **dict(zip(s.size_class_names, m2.size_class_counts(o["sizes"], s))),
                         **dict(zip(m2.QT_CLASS_NAMES, m2.qt_class_counts(gs)))))
    FOV = SEC.merge(pd.DataFrame(rows), on="key")
    FOV["area_um2"] = win.area / 1e6
    FOV["W_nm"], FOV["H_nm"], FOV["px_nm"] = W_nm, H_nm, px_nm
    FOV["qt_per_um2"] = FOV.n_qt / FOV.area_um2
    FOV["clusters_per_um2"] = FOV.n_clusters / FOV.area_um2
    with np.errstate(invalid="ignore", divide="ignore"):
        FOV["frac_in_clusters"] = FOV.n_in_clusters / FOV.n_qt
        FOV["frac_in_clusters_random"] = FOV.rnd_n_in_clusters / FOV.n_qt
        FOV["frac_nn_le_link"] = FOV.nn_le_link / FOV.n_qt
    FOV["excess_frac_in_clusters"] = FOV.frac_in_clusters - FOV.frac_in_clusters_random
    FOV["passes_selection_filter"] = (FOV.n_clusters >= min_clusters_per_fov) & (FOV.n_qt >= min_qt_per_fov)

    DET = DET.copy()
    DET["cluster"] = -1
    DET["nn_nm"] = np.nan
    for key, g in DET.groupby("Image origin"):
        DET.loc[g.index, "cluster"] = FM[key]["obs"]["labels"]
        if len(g) > 1:
            xy = g[["x_nm", "y_nm"]].to_numpy()
            DET.loc[g.index, "nn_nm"] = cKDTree(xy).query(xy, k=2)[0][:, 1]
    QT = QT.merge(DET[["Image origin", "Object ID", "cluster"]].assign(detection=DET["Object ID"] - 1)
                  .rename(columns={"Image origin": "key", "cluster": "cluster_2d"}).drop(columns="Object ID"),
                  on=["key", "detection"], how="left")
    DET["diam_shape_nm"] = DET.diam_nm * (shape_d / ss.qt_diameter_nm) if shape_d else DET.diam_nm
    crow = []
    sec = SEC.set_index("key")
    for key, g in DET.groupby("Image origin"):
        xy = g[["x_nm", "y_nm"]].to_numpy()
        lab, shapes = m2.clusters_of_points(xy, g.diam_shape_nm.to_numpy(), W_nm, H_nm, s)
        if not (lab == g.cluster.to_numpy()).all():
            raise RuntimeError(f"{key}: agglomerate labels differ between point_metrics and clusters_of_points")
        r = sec.loc[key]
        for sh in shapes:
            crow.append(dict(key=key, replica=r.replica, axis=r.axis, section=r.section, block=r.block, **sh))
    CL = pd.DataFrame(crow, columns=["key", "replica", "axis", "section", "block", "cluster", "n_qt", "rg_nm",
                                     "max_diameter_nm", "elongation", "hull_area_um2", "qt_area_fraction",
                                     "qt_per_um2_inside", "coordination", "intra_nn_nm", "mean_qt_diam_nm",
                                     "centroid_x_nm", "centroid_y_nm", "touches_edge"])
    CL["used_for_shape"] = ~CL.touches_edge.astype(bool)
    CL = CL.merge(FOV[["key", "passes_selection_filter"]], on="key")
    return FOV, DET, QT, CL, FM
