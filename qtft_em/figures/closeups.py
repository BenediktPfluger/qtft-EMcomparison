"""Agglomerate close-ups for the FIB-SEM reports: agglomerates of about the same size side by side, the EM and every
run, as shaded spheres (spheres.py) with their links.

Three sizes are taken from the EM: its median agglomerate, about twice that and a large one (90th percentile of the
Qt per agglomerate). For each size and dataset the agglomerate closest in Qt count is shown, preferring one that is
not cut by the volume border. Every agglomerate is turned to its principal axes (longest axis horizontal) and seen
from 30° above its plane, at one scale per row (the same for all datasets of a row).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from ..style import MM
from . import spheres

A4 = (210 * MM, 297 * MM)
EM_SPHERES = "#6b7b8c"                    # the EM spheres (its legend colour, black, would shade to nothing)
VIEW = spheres.View(60, -90)              # after the turn to the principal axes: 30° from the smallest axis
RENDER_DPI = 400


def targets(em_table: pd.DataFrame) -> list[int]:
    """Qt counts of the rows: the EM's median agglomerate, about twice that, and the 90th percentile (distinct)."""
    n = em_table.loc[~em_table.get("excluded_geometry", pd.Series(False, em_table.index)).astype(bool), "n_qt"]
    med = float(np.median(n))
    out = []
    for t in (med, 2 * med, float(np.percentile(n, 90))):
        t = int(round(t))
        if t not in out:
            out.append(t)
    return out


BORDER_TOLERANCE = 1.5                    # an agglomerate cut by the border is taken only if one away from it is
                                          # off by more than this factor and the cut one is closer


def pick(table: pd.DataFrame, target: int, used=()) -> int | None:
    """Label of the agglomerate closest to `target` Qt (relative difference), not one of `used`, not left out of the
    geometry (percolating); one not cut by the border unless none of those lies within BORDER_TOLERANCE of the
    target and a cut one is closer."""
    t = table[~table.index.isin(list(used))]
    if "excluded_geometry" in t.columns:
        t = t[~t["excluded_geometry"].astype(bool)]
    if not len(t):
        return None
    off = np.log(t["n_qt"] / target).abs()
    best = off.idxmin()
    if "touches_border" in t.columns:
        inside = ~t["touches_border"].fillna(False).astype(bool)
        if inside.any() and (off[inside].min() <= np.log(BORDER_TOLERANCE) or off[inside].min() <= off[best]):
            best = off[inside].idxmin()
    return int(best)


def metrics(P: np.ndarray, link_nm: float) -> dict:
    """Qt, mean number of other Qt within link_nm (the links drawn) and radius of gyration of the centres."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(P).query_pairs(link_nm, output_type="ndarray") if len(P) > 1 else np.zeros((0, 2), int)
    rg = float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()))
    return dict(n=len(P), neighbours=2 * len(pairs) / max(1, len(P)), rg=rg, pairs=pairs)


def _turned(P: np.ndarray) -> np.ndarray:
    """Centres around the centroid in the frame of the principal axes (largest first), as x y z."""
    Q = P - P.mean(0)
    w, v = np.linalg.eigh(np.cov(Q.T) if len(Q) > 1 else np.eye(3))
    return Q @ v[:, ::-1]


def _cells(datasets: list[dict], sizes: list[int], link_nm: float):
    """For every size and dataset: (label, points zyx nm, radius per point, metrics) or None."""
    out = []
    used = {k: set() for k in range(len(datasets))}
    for target in sizes:
        row = []
        for k, d in enumerate(datasets):
            lab = pick(d["table"], target, used[k])
            if lab is None:
                row.append(None)
                continue
            used[k].add(lab)
            m = np.asarray(d["labels"]) == lab
            P = np.asarray(d["points"], float)[m]
            r = np.broadcast_to(np.asarray(d["radius_nm"], float), (len(d["labels"]),))[m]
            flag = d["table"].loc[lab].get("touches_border", False)
            cut = bool(flag) if pd.notna(flag) else False
            row.append(dict(label=lab, points=P, radius=r, cut=cut, **metrics(P, link_nm)))
        out.append(row)
    return out


def closeup_page(datasets: list[dict], link_nm: float, title: str):
    """A4 page: one column per dataset (dict label, color, points zyx nm, labels, radius_nm, table), one row per size
    (targets of the first dataset, the EM). None if the EM has no agglomerate."""
    em = datasets[0]
    if not len(em["table"]):
        return None
    sizes = targets(em["table"])
    cells = _cells(datasets, sizes, link_nm)
    ncol, nrow = len(datasets), len(sizes)
    fig = plt.figure(figsize=A4)
    fig.text(0.06, 0.97, title, fontsize=9, weight="bold", va="top")
    top, bottom, left, width = 0.92, 0.12, 0.04, 0.92
    w, h = width / ncol, (top - bottom) / nrow
    cell_in = np.array([w * A4[0], (h - 0.035) * A4[1]]) * 0.88
    for k, d in enumerate(datasets):
        fig.text(left + (k + 0.5) * w, top + 0.01, d["label"], fontsize=7, ha="center", va="bottom",
                 color="black" if k == 0 else d["color"], weight="bold")
    for i, (target, row) in enumerate(zip(sizes, cells)):
        y0 = top - (i + 1) * h
        ext = [np.ptp(VIEW.plane(_turned(c["points"][:, ::-1])), axis=0) + 2 * c["radius"].max()
               for c in row if c is not None]
        nm_per_inch = max(1.0, max((e / cell_in).max() for e in ext)) if ext else 1.0   # one scale per row
        fig.text(left, y0 + h - 0.004, ("median agglomerate", "about twice the median", "large agglomerate (90th "
                                        "percentile)")[i] + f" of the EM: ≈ {target} Qt", fontsize=6.5, va="top",
                 style="italic")
        for k, (d, c) in enumerate(zip(datasets, row)):
            ax = fig.add_axes((left + k * w, y0, w, h - 0.035))
            ax.set_axis_off()
            win_w, win_h = w * A4[0] * nm_per_inch, (h - 0.035) * A4[1] * nm_per_inch
            ax.set_xlim(-win_w / 2, win_w / 2)
            ax.set_ylim(-win_h / 2, win_h / 2)
            if c is None:
                ax.text(0, 0, "no agglomerate", ha="center", va="center", fontsize=6, color="0.4")
                continue
            T = _turned(c["points"][:, ::-1])
            uv = VIEW.plane(T)
            uv -= (uv.min(0) + uv.max(0)) / 2
            if len(c["pairs"]):
                ax.add_collection(LineCollection([uv[list(p)] for p in c["pairs"]], colors="0.35", linewidths=0.5,
                                                 zorder=1))
            colour = EM_SPHERES if k == 0 else d["color"]
            spheres.draw(ax, uv, c["radius"], [colour] * len(uv), VIEW.depth(T), RENDER_DPI / nm_per_inch)
            ax.set_title(f"{c['n']} Qt, {c['neighbours']:.1f} neighbours per Qt, $R_\\mathrm{{g}}$ {c['rg']:.0f} nm"
                         + (" (cut by the border)" if c["cut"] else ""),
                         fontsize=6, color="black" if k == 0 else d["color"], pad=1)
    fig.text(0.06, bottom - 0.01,
             f"Agglomerates of about the same size side by side: for each size (from the EM: its median agglomerate, "
             f"about twice that and the 90th percentile of the Qt per agglomerate) the agglomerate of every dataset "
             f"closest in Qt count, preferring one not cut by the volume border (a cut one only when none away from "
             f"it lies within a factor {BORDER_TOLERANCE:g} of the size, then marked; simulation: from all "
             f"replicas). "
             f"Every Qt a shaded sphere (EM: equivalent radius of the segmented cage; simulation: Qt radius); lines: "
             f"centres ≤ {link_nm:g} nm apart (the linking rule), visible between the spheres. Neighbours per Qt: mean "
             f"number of other Qt of the agglomerate within {link_nm:g} nm; $R_\\mathrm{{g}}$: radius of gyration of "
             f"the centres. Every agglomerate turned to its principal axes (longest horizontal) and seen from 30° "
             f"above its plane; one scale per row.", fontsize=6, va="top", wrap=True)
    return fig
