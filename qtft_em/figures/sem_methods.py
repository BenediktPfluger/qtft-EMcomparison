"""Methods report of the SEM comparison (the method figures of the old notebook 03a, S01–S07): how a run is cut into
virtual sections and what the sections show. One PDF per comparison (methods_neuron_sem.pdf), pages per run:

    S01–S03  one worked section per axis: side view of the whole box with the section, close-up at true scale with
             the counted Qt (centre inside the section) and the Qt the section only touches
    S04      gallery of virtual fields of view, as the SEM overlays
    S05      distributions over the virtual fields of view, per section axis
    S06      2D agglomerates of the sections against the true 3D clusters of the simulation
    S07      detection rule: depth of the counted centres in the section, profile diameters
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle

from ..sectioning import IDX, PLANE
from ..style import MM, style
from .sem_example import COLOURS, _scale_bar

A4 = (210 * MM, 297 * MM)
COUNTED = "#D55E00"                     # Qt counted in the section
GREY = "0.72"
N_GALLERY = 6
CLOSE_NM = 1200.0                       # width of the true-scale close-up (the stretch with the most counted Qt)


def _cap(fig, text, y):
    fig.text(0.07, y, text, fontsize=6, va="top", wrap=True)


def _section_of_axis(F, axis, replica):
    """The worked example of an axis (as 03a): a section with ≥ 1 agglomerate whose Qt count is closest to the median
    of that axis' sections."""
    s = F[(F.replica == replica) & (F.axis == axis)]
    c = s[s.n_clusters > 0] if (s.n_clusters > 0).any() else s
    return c.iloc[(c.n_qt - c.n_qt.median()).abs().argsort().iloc[0]]


def page_worked_sections(run, label, ss, W_nm, H_nm):
    """S01–S03: one worked section per axis."""
    F, QT = run["tables"]["fov_metrics"], run["tables"]["qt_in_fovs"]
    sim = run["sim"]
    rep = sim.replicas[0]
    tab = sim.table[sim.table.replica == rep]
    P = tab[["x_nm", "y_nm", "z_nm"]].to_numpy(float)
    L = np.asarray(sim.meta["box_size_xyz_nm"], float)
    T, R = ss.section_nm, ss.qt_diameter_nm / 2
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.975, f"S01–S03  Worked sections, one per axis ({label}, {rep})", fontsize=9, weight="bold",
             va="top")
    for i, axis in enumerate(ss.axes):
        ex = _section_of_axis(F, axis, rep)
        a, pu, pv = IDX[axis], IDX[PLANE[axis][0]], IDX[PLANE[axis][1]]
        z0, u0, v0 = float(ex.z0_nm), float(ex.u0_nm), float(ex.v0_nm)
        counted_ids = set(QT.loc[QT.key == ex.key, "particle_id"])
        cnt = tab.particle_id.isin(counted_ids).to_numpy()
        top = 0.94 - i * 0.305
        # a: side view of the whole box (u against the section axis)
        ax = fig.add_axes((0.07, top - 0.17, 0.36, 0.17))
        ax.scatter(P[~cnt, pu] / 1000, P[~cnt, a] / 1000, s=0.4, c=GREY, lw=0)
        ax.scatter(P[cnt, pu] / 1000, P[cnt, a] / 1000, s=1.5, c=COUNTED, lw=0)
        ax.axhspan(z0 / 1000, (z0 + T) / 1000, color=COUNTED, alpha=0.25, lw=0)
        for lo, hi in ([(u0, u0 + W_nm)] if u0 + W_nm <= L[pu] else [(u0, L[pu]), (0, u0 + W_nm - L[pu])]):
            ax.plot([lo / 1000, hi / 1000], [1.03 * L[a] / 1000] * 2, color="k", lw=2, solid_capstyle="butt",
                    clip_on=False)
        ax.set_xlim(0, L[pu] / 1000)
        ax.set_ylim(0, L[a] / 1000)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{PLANE[axis][0]} (µm)")
        ax.set_ylabel(f"{axis} (µm)")
        ax.set_title(f"\n{'abc'[i]}  section normal to {axis}, no. {int(ex.section)}: {axis} = {z0:.0f}–{z0 + T:.0f} nm",
                     loc="left", fontsize=6, weight="bold")
        # b: close-up at true scale: the window column (inside the window along v), Qt as spheres at their depth
        ax2 = fig.add_axes((0.50, top - 0.17, 0.45, 0.17))
        uu = np.mod(P[:, pu] - u0, L[pu])
        vv = np.mod(P[:, pv] - v0, L[pv])
        rel = np.mod(P[:, a] - z0 + L[a] / 2, L[a]) - L[a] / 2          # depth relative to the lower face
        col = (uu < W_nm) & (vv < H_nm) & (np.abs(rel - T / 2) < T / 2 + 4 * R)
        uc = uu[col & cnt]                                          # stretch with the most counted Qt
        c0 = (max(range(0, int(W_nm - CLOSE_NM) + 1, 50), key=lambda c: int(((uc >= c) & (uc < c + CLOSE_NM)).sum()))
              if len(uc) and W_nm > CLOSE_NM else 0)
        col &= (uu >= c0 - 2 * R) & (uu <= c0 + CLOSE_NM + 2 * R)
        circ = [Circle((u, r), R) for u, r in zip(uu[col], rel[col])]
        ax2.add_collection(PatchCollection(circ, facecolor=np.where(cnt[col], COUNTED, "none"),
                                           edgecolor=np.where(cnt[col], COUNTED, "0.45"), linewidth=0.3))
        ax2.axhspan(0, T, color=COUNTED, alpha=0.15, lw=0)
        ax2.set_xlim(c0, c0 + min(CLOSE_NM, W_nm))
        ax2.set_ylim(-4 * R, T + 4 * R)
        ax2.set_aspect("equal")
        ax2.set_xlabel(f"{PLANE[axis][0]} in the window (nm)")
        ax2.set_ylabel("depth (nm)")
        inside = col & (uu >= c0) & (uu <= c0 + CLOSE_NM)
        ax2.set_title(f"close-up of {CLOSE_NM / 1000:g} µm: {int(cnt[inside].sum())} counted, "
                      f"{int((~cnt[inside]).sum())} outside the section or only touching it", loc="left", fontsize=6)
    _cap(fig, f"Left: the whole periodic box seen along the section plane ({rep}): all Qt (grey), the Qt counted in "
              f"this section's field of view (orange), the {T:g} nm section (orange band) and the extent of the field "
              f"of view along the horizontal axis (black bar above; two bars if it wraps around the box). Right: close-up at "
              f"true scale of the {CLOSE_NM / 1000:g} µm of the window column with the most counted Qt: every Qt as a {2 * R:g} nm circle at its true depth; filled orange = "
              f"counted (its cut inside the section at least {ss.min_profile_nm:g} nm wide), open = "
              f"outside or only touching the section. The counted layer is {ss.effective_thickness:g} nm thick, not "
              f"{T + 2 * R:g} nm (section + Qt diameter, which would count every Qt the section touches).", 0.055)
    return fig


def _draw_fov(ax, det, W_nm, H_nm, title):
    ax.add_patch(plt.Rectangle((0, 0), W_nm, H_nm, color="0.15"))
    cols = ["#ffffff" if c < 0 else COLOURS[int(c) % len(COLOURS)] for c in det["cluster"]]
    ax.add_collection(PatchCollection([Circle((x, y), d / 2) for x, y, d in zip(det.x_nm, det.y_nm, det.diam_nm)],
                                      facecolor="none", edgecolor=cols, linewidth=0.5))
    ax.set_xlim(0, W_nm)
    ax.set_ylim(H_nm, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=5.5, loc="left")
    _scale_bar(ax, W_nm, H_nm)


def page_gallery(run, label, W_nm, H_nm):
    """S04: virtual fields of view chosen evenly along their Qt count (those passing the SEM filter)."""
    F, DET = run["tables"]["fov_metrics"], run["tables"]["detections"]
    G = F[F.passes_selection_filter.astype(bool)]
    G = G if len(G) >= N_GALLERY else F
    pick = G.sort_values("n_qt").iloc[np.linspace(0, len(G) - 1, min(N_GALLERY, len(G))).round().astype(int)]
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.975, f"S04  Gallery of virtual fields of view ({label})", fontsize=9, weight="bold", va="top")
    for i, r in enumerate(pick.itertuples()):
        row, c = divmod(i, 2)
        ax = fig.add_axes((0.07 + c * 0.45, 0.80 - row * 0.235, 0.42, 0.20))
        _draw_fov(ax, DET[DET["Image origin"] == r.key], W_nm, H_nm,
                  f"{r.key.removeprefix('sim|')}: {r.n_qt} Qt, {r.n_clusters} agglomerate(s)")
    _cap(fig, f"Virtual fields of view ({W_nm:.0f} × {H_nm:.0f} nm, the SEM frame), drawn like the SEM overlays: "
              "detections as circles of their profile diameter, colour = 2D agglomerate (linked groups, 75 nm, ≥ 5 Qt), "
              "white = not in one. Chosen evenly along the Qt count of the fields passing the SEM selection filter. "
              "Key = replica | section axis | section number.", 0.08)
    return fig


def page_distributions(run, label, ss):
    """S05: distributions over the virtual FOVs per section axis."""
    F, DET = run["tables"]["fov_metrics"], run["tables"]["detections"]
    ok = F.passes_selection_filter.astype(bool)
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.975, f"S05  Distributions over the virtual fields of view, per axis ({label})", fontsize=9,
             weight="bold", va="top")
    axis_col = dict(zip(ss.axes, ["#0072B2", "#D55E00", "#009E73"]))
    cols = [("qt_per_um2", "Qt per µm²"), ("frac_in_clusters", "fraction of Qt in agglomerates"),
            ("clusters_per_um2", "agglomerates per µm²")]
    for i, (c, xl) in enumerate(cols):
        ax = fig.add_axes((0.09 + (i % 2) * 0.47, 0.72 - (i // 2) * 0.30, 0.38, 0.20))
        for axis, colr in axis_col.items():
            v = F.loc[(F.axis == axis) & ok, c].dropna()
            va = F.loc[F.axis == axis, c].dropna()
            if len(va):
                bins = np.histogram_bin_edges(F[c].dropna(), 20)
                ax.hist(va, bins, histtype="step", color=colr, ls="--", lw=0.5)
                ax.hist(v, bins, histtype="step", color=colr, lw=0.9, label=f"normal to {axis}: median {v.median():.3g}")
        ax.set_xlabel(xl)
        ax.set_ylabel("virtual fields")
        ax.legend(fontsize=5, frameon=False)
    ax = fig.add_axes((0.56, 0.42, 0.38, 0.20))
    ax_of = F.set_index("key").axis
    keep = DET["Image origin"].map(F.set_index("key").passes_selection_filter).astype(bool)
    for axis, colr in axis_col.items():
        nn = np.sort(DET.loc[keep & (DET["Image origin"].map(ax_of) == axis), "nn_nm"].dropna())
        if len(nn):
            ax.step(nn, np.arange(1, len(nn) + 1) / len(nn), color=colr, lw=0.8, where="post", label=f"normal to {axis}")
    ax.axvline(75, color="0.5", ls=":", lw=0.5)
    ax.set_xlim(0, 250)
    ax.set_xlabel("nearest-neighbour distance (nm)")
    ax.set_ylabel("cumulative fraction")
    ax.legend(fontsize=5, frameon=False, loc="lower right")
    _cap(fig, f"Per section axis (colour): solid = fields of view passing the SEM selection filter ({int(ok.sum())} of "
              f"{len(F)}), dashed = all; legend: median of the passing fields. Bottom right: cumulative nearest-neighbour "
              "distances of the detections of the passing fields, per axis; dotted: linking distance 75 nm. All "
              "sections come from one simulated box: differences between the axes show anisotropy of the box, the "
              "spread shows the variation between sections of one sample, not between cells.", 0.36)
    return fig


def page_2d_vs_3d_and_detection(run, label, ss):
    """S06 (2D agglomerates against true 3D clusters) and S07 (detection rule)."""
    QT, DET, F = run["tables"]["qt_in_fovs"], run["tables"]["detections"], run["tables"]["fov_metrics"]
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.975, f"S06–S07  2D agglomerates vs 3D clusters; detection rule ({label})", fontsize=9,
             weight="bold", va="top")
    q2 = QT[QT.cluster_2d >= 0]
    n3 = q2.groupby(["key", "cluster_2d"]).cluster_3d.nunique()
    ax = fig.add_axes((0.08, 0.72, 0.25, 0.19))
    ax.hist(n3, np.arange(0.5, max(n3.max() if len(n3) else 1, 4) + 1.5), color="0.3")
    ax.set_xlabel("3D clusters in one 2D agglomerate")
    ax.set_ylabel("2D agglomerates")
    big = QT.groupby(["key", "cluster_3d"]).filter(lambda g: len(g) >= 5)
    n2 = big.groupby(["key", "cluster_3d"]).cluster_2d.apply(lambda c: int(np.unique(c[c >= 0]).size))
    ax = fig.add_axes((0.40, 0.72, 0.25, 0.19))
    ax.hist(n2, np.arange(-0.5, max(n2.max() if len(n2) else 1, 3) + 1.5), color="0.3")
    ax.set_xlabel("2D agglomerates of one 3D cluster")
    ax.set_ylabel("3D clusters (≥ 5 Qt in the field)")
    ax = fig.add_axes((0.72, 0.72, 0.23, 0.19))
    g = q2.groupby(["key", "cluster_2d"]).agg(n2d=("particle_id", "size"), n3d=("cluster_3d_size_qt", "max"))
    ax.scatter(g.n3d, g.n2d, s=2, c="#0072B2", lw=0)
    lim = [1, max(g.n3d.max(), g.n2d.max(), 10) * 1.3] if len(g) else [1, 10]
    ax.plot(lim, lim, ":", color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Qt of its 3D cluster (whole box)")
    ax.set_ylabel("Qt of the 2D agglomerate")
    _cap(fig, "S06. 2D agglomerates of the sections against the true 3D clusters of the simulation (connected "
              "components of the bond graph incl. ferritin), all virtual fields of view. Left: number of different 3D "
              "clusters whose Qt form one 2D agglomerate (> 1 = merged by projection or linking). Middle: number of 2D "
              "agglomerates a 3D cluster with ≥ 5 Qt in the field falls into (> 1 = split by the cut; 0 = none of its "
              "Qt form a 2D agglomerate). Right: Qt of a 2D agglomerate against the Qt of its largest 3D cluster in "
              "the whole box; dotted: equal.", 0.66)
    T, reach = ss.section_nm, ss.reach
    ax = fig.add_axes((0.08, 0.30, 0.38, 0.20))
    ax.hist(QT.depth_nm, np.arange(-reach - 5, T + reach + 6, 5), color=COUNTED)
    ax.axvspan(0, T, color=COUNTED, alpha=0.12, lw=0)
    ax.set_xlabel("depth of the counted centre in the section (nm)")
    ax.set_ylabel("Qt")
    ax = fig.add_axes((0.56, 0.30, 0.38, 0.20))
    ax.hist(DET.diam_nm, np.arange(0, ss.qt_diameter_nm + 3, 2.5), color="0.3")
    ax.set_xlabel("profile diameter of the detections (nm)")
    ax.set_ylabel("detections")
    sd = run.get("shape_diameter_nm")
    _cap(fig, f"S07. Detection rule. Left: position of the counted Qt centres across the {T:g} nm section (0–{T:g} nm "
              f"= inside); a Qt counts if its cut is at least {ss.min_profile_nm:g} nm wide, so a centre may lie up "
              f"to {reach:.1f} nm outside. "
              f"Right: profile diameter of the detections (widest cut inside the section of the Qt, "
              f"{ss.qt_diameter_nm:g} nm; a centre inside the section gives the full diameter, one outside a smaller "
              "cap; merged detections: the largest of their Qt)." + (f" The agglomerate shape measures use these profiles scaled to the median diameter of "
                              f"the curated SEM outlines ({sd:.1f} nm)." if sd else ""), 0.24)
    return fig


def write_methods(path, runs, ss, W_nm, H_nm, png_dir=None) -> Path:
    """methods_neuron_sem.pdf: the method pages of every run. runs: [dict(label, sim, tables, shape_diameter_nm)]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    with style(), PdfPages(path) as pdf:
        for run in runs:
            rs = run.get("ss", ss)                                   # the run's settings (its Qt diameter)
            for make in (lambda: page_worked_sections(run, run["label"], rs, W_nm, H_nm),
                         lambda: page_gallery(run, run["label"], W_nm, H_nm),
                         lambda: page_distributions(run, run["label"], rs),
                         lambda: page_2d_vs_3d_and_detection(run, run["label"], rs)):
                fig = make()
                pdf.savefig(fig)
                k += 1
                if png_dir is not None:
                    Path(png_dir).mkdir(parents=True, exist_ok=True)
                    fig.savefig(Path(png_dir) / f"page_{k:02d}.png", dpi=110)
                plt.close(fig)
    return path
