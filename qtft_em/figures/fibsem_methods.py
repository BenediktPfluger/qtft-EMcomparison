"""Methods report of the FIB-SEM comparisons (methods_<mode>.pdf, hek_fibsem and neuron_fibsem): how the experiment is
segmented and how every run is treated like it. One PDF per comparison; F01 once, F02–F05 per run:

    F01  segmentation: one slice of the FIB-SEM with the cage outlines, the cage sizes and the size cut
    F02  linking rule: a thin slab of the EM volume and of the run's virtual volume, agglomerates and their links
    F03  edges: agglomerates at the border of the volume, EM against every replica
    F04  virtual volumes: where each replica's window lies in its box, Qt counts and densities against the EM
    F05  statistics and fits: per-replica values against the EM, the D_f and d_n fits with their windows

Only drawing: the data come from the reference (cages.csv, its result) and from process_run of every run (its
result, per_replica and example). One slice of the raw image and of the label image is read, never the whole stack.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

from ..style import MM, style
from .view3d import PALETTE

A4 = (210 * MM, 297 * MM)
EM_COLOUR = "black"
EXCLUDED = "white"                       # cages left out of the analysis (outline)
NOT_AGG = (0.75, 0.75, 0.75)
CROP_NM = (2000.0, 3000.0)               # F01 crop (y, x)
SLAB_NM = 300.0                          # F02 slab thickness
FACE_NM = 120.0                          # F01 slice and F02 slab kept this far from the volume faces
QT_SHELL_NM = 42.0


# ------------------------------------------------------------------------------------------------ helpers
def _title(fig, text):
    fig.text(0.07, 0.975, text, fontsize=9, weight="bold", va="top")


def _cap(fig, text, y):
    fig.text(0.07, y, text, fontsize=6, va="top", wrap=True)


def _agg_colours(agg):
    """Colour per Qt: each agglomerate its palette colour (by label), others light grey."""
    agg = np.asarray(agg, int)
    out = np.tile(NOT_AGG, (len(agg), 1))
    for i, a in enumerate(sorted(set(agg[agg > 0]))):
        out[agg == a] = to_rgb(PALETTE[i % len(PALETTE)])
    return out


def _um(v):
    return f"{v / 1000:.2f}"


# ------------------------------------------------------------------------------------------------ F01 segmentation
def em_slice(raw_path, labels_path, cages, voxel_nm, crop_nm=CROP_NM) -> dict:
    """The slice with the most included cage centres nearby (±7 slices, at least FACE_NM from a face) and in it the
    crop (crop_nm) with the most of them; reads only that page of the raw and the label image."""
    inc = cages[cages["included"].astype(bool)]
    zc = np.round(inc["z_vox"].to_numpy()).astype(int)
    with tifffile.TiffFile(labels_path) as t:
        nz = len(t.pages)
    tri = 8.0 - np.abs(np.arange(-7, 8))                       # triangular: the peak lies on its densest slice
    counts = np.convolve(np.bincount(zc, minlength=nz)[:nz], tri, mode="same")
    m = min(int(FACE_NM / voxel_nm), (nz - 1) // 2)
    z = int(m + np.argmax(counts[m:nz - m]))
    with tifffile.TiffFile(labels_path) as t:
        lab = t.pages[z].asarray()
    with tifffile.TiffFile(raw_path) as t:
        raw = t.pages[z].asarray()
    H, W = lab.shape
    h, w = min(int(crop_nm[0] / voxel_nm), H), min(int(crop_nm[1] / voxel_nm), W)
    near = inc[np.abs(inc["z_vox"] - z) <= 7]
    yy, xx = near["y_vox"].to_numpy(), near["x_vox"].to_numpy()
    best, y0, x0 = -1, 0, 0
    for y in range(0, H - h + 1, max(1, h // 8)):
        for x in range(0, W - w + 1, max(1, w // 8)):
            n = int(((yy >= y) & (yy < y + h) & (xx >= x) & (xx < x + w)).sum())
            if n > best:
                best, y0, x0 = n, y, x
    return dict(z=z, y0=y0, x0=x0, raw=raw[y0:y0 + h, x0:x0 + w], labels=lab[y0:y0 + h, x0:x0 + w])


def _outline_rgba(labels, colour_of):
    """RGBA image of the label boundaries, each label in colour_of[label] (labels without a colour not drawn)."""
    from skimage.segmentation import find_boundaries
    b = find_boundaries(labels, mode="inner") & (labels > 0)
    img = np.zeros(labels.shape + (4,))
    for lab_id in np.unique(labels[b]):
        c = colour_of.get(int(lab_id))
        if c is not None:
            img[b & (labels == lab_id)] = (*to_rgb(c), 1.0)
    return img


def page_segmentation(em: dict):
    """F01: raw slice, the same with the cage outlines (colour = agglomerate, white = left out) and the
    equivalent diameters of all cages."""
    sl, cages, v = em["slice"], em["cages"], em["voxel_nm"]
    inc = cages["included"].astype(bool)
    cols = _agg_colours(cages["agglomerate"].fillna(0).to_numpy(int))
    colour_of = {int(l): (tuple(c) if i else EXCLUDED) for l, c, i in zip(cages["label"], cols, inc)}
    h, w = sl["raw"].shape
    ext = (0, w * v, h * v, 0)
    fig = plt.figure(figsize=A4)
    _title(fig, f"F01  Segmentation ({em['label']})")
    for k, (txt, outl) in enumerate((("raw", False), ("cage outlines", True))):
        ax = fig.add_axes((0.07, 0.70 - k * 0.27, 0.86, 0.25))
        ax.imshow(sl["raw"], cmap="gray", extent=ext, interpolation="nearest")
        if outl:
            ax.imshow(_outline_rgba(sl["labels"], colour_of), extent=ext, interpolation="nearest")
        ax.plot([0.03 * w * v, 0.03 * w * v + 500], [0.94 * h * v] * 2, color="white", lw=1.5)
        ax.text(0.03 * w * v + 250, 0.91 * h * v, "500 nm", color="white", fontsize=5, ha="center", va="bottom")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"slice z = {sl['z']} ({sl['z'] * v / 1000:.2f} µm), crop x {_um(sl['x0'] * v)}–"
                     f"{_um((sl['x0'] + w) * v)} µm, y {_um(sl['y0'] * v)}–{_um((sl['y0'] + h) * v)} µm: {txt}",
                     fontsize=6, loc="left")
    ax = fig.add_axes((0.12, 0.25, 0.36, 0.14))
    bins = np.arange(0, 132, 3.0)
    d = cages["equiv_diam_nm"]
    ax.hist(d[inc], bins=bins, histtype="step", color=EM_COLOUR, lw=0.8, label=f"in the analysis ({int(inc.sum())})")
    if (~inc).any():
        ax.hist(d[~inc], bins=bins, histtype="step", color="#56B4E9", lw=0.8, label=f"left out ({int((~inc).sum())})")
    ax.axvline(2 * em["sim_radius_nm"], color="#D55E00", ls="--", lw=0.6, label="simulated Qt")
    ax.axvline(QT_SHELL_NM, color="0.5", ls=":", lw=0.6, label="Qt shell")
    if em.get("min_voxels"):
        ax.axvline((6 * em["min_voxels"] * v ** 3 / np.pi) ** (1 / 3), color="#56B4E9", ls=":", lw=0.6,
                   label="size cut")
    ax.set_xlabel("equivalent diameter (nm)")
    ax.set_ylabel("cages")
    ax.legend(fontsize=5, loc="upper left", handlelength=1.2)
    ax2 = fig.add_axes((0.58, 0.25, 0.35, 0.14))
    n = cages.loc[inc, "n_voxels"]
    ax2.hist(n, bins=np.logspace(np.log10(max(1, n.min())), np.log10(n.max() + 1), 40), histtype="step",
             color=EM_COLOUR, lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("voxels per cage (included)")
    ax2.set_ylabel("cages")
    sel = em.get("selection_text", "")
    _cap(fig, f"Top: one slice of the FIB-SEM ({em['raw_name']}), the slice with the most cage centres, cropped to the "
              f"region with the most of them; middle: the same with the outlines of the segmented cages "
              f"({em['labels_name']}): colour = agglomerate (linked groups, centres ≤ {em['link_nm']:g} nm apart, ≥ "
              f"{em['min_qt']} Qt), grey = in no agglomerate, white = left out of the analysis{sel}. Bottom: "
              f"equivalent "
              f"diameter (sphere of the same volume, voxel {v:g} nm) of all cages and the voxels per included cage; "
              f"dashed: the simulated Qt ({2 * em['sim_radius_nm']:g} nm), dotted grey: the Qt shell "
              f"({QT_SHELL_NM:g} nm), dotted blue: the size cut ({em.get('min_voxels')} voxels); blue histogram: "
              f"cages left "
              f"out. Each cage enters the analysis as one Qt at its centre of mass.", 0.20)
    return fig


# ------------------------------------------------------------------------------------------------ F02 linking
def _slab(points, agg, depth_nm, thickness=SLAB_NM):
    """The slab (along z, at least FACE_NM from the faces if the depth allows) with the most agglomerated Qt: mask of
    the Qt inside and its z range."""
    z = points[:, 0]
    za = z[np.asarray(agg) > 0] if (np.asarray(agg) > 0).any() else z
    if not len(za):
        return np.zeros(len(z), bool), (0.0, thickness)
    lo = FACE_NM if depth_nm - 2 * FACE_NM >= thickness else 0.0
    starts = np.arange(lo, max(lo, depth_nm - lo - thickness) + 1, 25.0)
    best = starts[np.argmax([((za >= s) & (za < s + thickness)).sum() for s in starts])]
    return (z >= best) & (z < best + thickness), (best, best + thickness)


def _draw_slab(ax, points, agg, radius, volume, link_nm, title):
    from scipy.spatial import cKDTree
    m, (z0, z1) = _slab(points, agg, volume[0])
    P, a = points[m], np.asarray(agg)[m]
    r = np.broadcast_to(np.asarray(radius, float), (len(points),))[m]
    col = _agg_colours(np.asarray(agg))[m]
    if len(P) > 1:
        pairs = cKDTree(P).query_pairs(link_nm, output_type="ndarray")
        ax.add_collection(LineCollection([P[[i, j]][:, [2, 1]] for i, j in pairs], colors="0.2", linewidths=0.3))
    ax.add_collection(PatchCollection([Circle((x, y), rr) for (_, y, x), rr in zip(P, r)], facecolor=col,
                                      edgecolor=col * 0.6, linewidths=0.2))
    ax.add_patch(Rectangle((0, 0), volume[2], volume[1], fill=False, color="0.3", lw=0.5))
    ax.set_xlim(0, volume[2])
    ax.set_ylim(volume[1], 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{title}: slab z {_um(z0)}–{_um(z1)} µm, {len(P)} Qt, {len(set(a[a > 0]))} agglomerate(s) in it",
                 fontsize=6, loc="left")
    ax.plot([0.02 * volume[2], 0.02 * volume[2] + 1000], [0.96 * volume[1]] * 2, color="black", lw=1.2)
    ax.text(0.02 * volume[2] + 500, 0.94 * volume[1], "1 µm", fontsize=5, ha="center", va="bottom")


def page_linking(em: dict, run: dict):
    """F02: a slab of the EM volume and of the run's virtual volume (first replica), every Qt a disc of its radius,
    coloured by agglomerate, the links ≤ link_nm drawn."""
    ex, res = run["res"]["example"], run["res"]
    fig = plt.figure(figsize=A4)
    _title(fig, f"F02  Linking rule ({run['label']})")
    vols = [np.asarray(em["volume_zyx_nm"], float), np.asarray(ex["volume_zyx_nm"], float)]
    span = max(v[2] for v in vols)
    inc = em["cages"][em["cages"]["included"].astype(bool)]
    where = "virtual volume" if res["key_values"]["simulation"]["variant"] == "volume" else "whole box"
    y = 0.94
    for k, vol in enumerate(vols):
        w = 0.86 * vol[2] / span
        hgt = min(0.36, w * vol[1] / vol[2] * A4[0] / A4[1])
        y -= hgt + 0.03
        ax = fig.add_axes((0.07, y, w, hgt))
        if k == 0:
            _draw_slab(ax, inc[["z_nm", "y_nm", "x_nm"]].to_numpy(), inc["agglomerate"].fillna(0).to_numpy(int),
                       inc["equiv_diam_nm"].to_numpy() / 2, vol, em["link_nm"], f"{em['label']}")
        else:
            _draw_slab(ax, ex["points"], ex["agglomerate"], run["radius_nm"], vol, em["link_nm"],
                       f"{run['label']} ({ex['replica']}, {where})")
    split = em.get("split_min_qt")
    _cap(fig, f"A {SLAB_NM:g} nm thick slab (along z) of the EM volume (top) and of the run's "
              f"{'virtual FIB-SEM volume' if res['key_values']['simulation']['variant'] == 'volume' else 'box'} "
              f"(first replica, bottom), each where it holds the most agglomerated Qt (≥ {FACE_NM:g} nm from the "
              f"faces), projected along z at the same "
              f"scale. Every Qt is a disc of its radius (EM: equivalent radius of the segmented cage; simulation: "
              f"{run['radius_nm']:g} nm); lines: centres ≤ {em['link_nm']:g} nm apart (in 3D, inside the slab). "
              f"Linked groups of ≥ {em['min_qt']} Qt are agglomerates (one colour each, grey: none); links to Qt "
              f"outside the slab are not drawn, so a colour can look split."
              + (f" Agglomerates of ≥ {split} Qt are split at their necks (split_giants); the pieces have their own "
                 f"colours." if split else ""), y - 0.02)
    return fig


# ------------------------------------------------------------------------------------------------ F03 edges
def page_edges(em: dict, run: dict):
    """F03: agglomerates at the border of the volume, EM against every replica (virtual volume only)."""
    res = run["res"]
    info = res["key_values"]["simulation"]
    fig = plt.figure(figsize=A4)
    _title(fig, f"F03  Edges of the volume ({run['label']})")
    if info["variant"] != "volume":
        _cap(fig, "Variant 'box': the whole periodic box is analysed, with links and nearest neighbours across its "
                  "faces; there is no edge. Agglomerates that wrap around the box (percolating) are left out of the "
                  "geometry.", 0.92)
        return fig
    te, ts = em["table"], res["table"]
    reps = list(res["per_replica"])
    rows = []
    for rep in reps:
        t = ts[ts["replica"] == rep]
        b = t["touches_border"].astype(bool)
        rows.append(dict(replica=rep, agg=len(t), at_border=int(b.sum()), qt=int(t["n_qt"].sum()),
                         qt_border=int(t.loc[b, "n_qt"].sum()),
                         removed=info["windows"][rep].get("n_qt_removed_at_faces"),
                         n_window=info["windows"][rep]["n_qt"]))
    R = pd.DataFrame(rows)
    be = te["touches_border"].astype(bool)
    em_share = (be.mean(), te.loc[be, "n_qt"].sum() / max(1, te["n_qt"].sum()))
    ax = fig.add_axes((0.10, 0.70, 0.36, 0.22))
    for k, (name, a, b) in enumerate((("agglomerates", "at_border", "agg"), ("Qt in agglomerates", "qt_border", "qt"))):
        vals = 100 * R[a] / R[b].where(R[b] > 0)
        ax.bar(k - 0.18, 100 * em_share[k], width=0.32, color=EM_COLOUR, label=em["label"] if k == 0 else None)
        ax.bar(k + 0.18, 100 * R[a].sum() / max(1, R[b].sum()), width=0.32, color=run["color"], alpha=0.5,
               label=f"{run['label']} (pooled)" if k == 0 else None)
        ax.scatter(np.full(len(vals), k + 0.18) + np.linspace(-0.08, 0.08, len(vals)), vals, s=4, color=run["color"],
                   zorder=3, label="replicas" if k == 0 else None)
    ax.set_xticks([0, 1], ["agglomerates", "Qt in agglomerates"])
    ax.set_ylabel("at the border (%)")
    ax.legend(fontsize=5, loc="upper left")
    ax = fig.add_axes((0.58, 0.70, 0.36, 0.22))
    groups = [(em["label"], te, EM_COLOUR), (run["label"], ts, run["color"])]
    rng = np.random.default_rng(0)
    for k, (lab, t, c) in enumerate(groups):
        for j, flag in enumerate((False, True)):
            v = t.loc[t["touches_border"].astype(bool) == flag, "n_qt"].to_numpy()
            x = 2 * k + j + rng.uniform(-0.2, 0.2, len(v))
            ax.scatter(x, v, s=3, color=c, alpha=0.6 if flag else 1.0, lw=0)
            if len(v):
                ax.plot([2 * k + j - 0.3, 2 * k + j + 0.3], [np.median(v)] * 2, color=c, lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(4), [f"{groups[0][0]}\ninside", f"{groups[0][0]}\nat border", f"{groups[1][0]}\ninside",
                             f"{groups[1][0]}\nat border"], fontsize=5)
    ax.set_ylabel("Qt per agglomerate")
    tab = fig.add_axes((0.07, 0.36, 0.86, 0.27))
    tab.axis("off")
    cells = [[em["label"], len(te), int(be.sum()), f"{100 * em_share[0]:.0f}", f"{100 * em_share[1]:.0f}", "–", "–"]]
    for r in R.itertuples():
        cells.append([r.replica, r.agg, r.at_border, f"{100 * r.at_border / max(1, r.agg):.0f}",
                      f"{100 * r.qt_border / max(1, r.qt):.0f}", "–" if r.removed is None else r.removed,
                      "–" if r.removed is None else f"{100 * r.removed / max(1, r.removed + r.n_window):.1f}"])
    t = tab.table(cellText=cells, colLabels=["", "agglomerates", "at border", "% agglomerates", "% of their Qt",
                                             "Qt removed at faces", "% of Qt in window"], loc="upper center",
                  cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(5.5)
    t.scale(1, 1.1)
    rule = (f"EM: the segmentation removed the cages touching a face, so an agglomerate counts as at the border when "
            f"one of its cage centres lies within {em['edge_margin_nm']:g} nm (Qt radius + linking distance) of a "
            f"face; simulation alike: Qt whose sphere reaches a face of the virtual volume are removed first, then "
            f"the same margin." if em.get("edge_removed") else
            "An agglomerate counts as at the border when a cage (EM) or Qt sphere (simulation) reaches a face of the "
            "volume.")
    _cap(fig, f"{rule} Left: share of the agglomerates at the border and of the Qt in them, EM against every replica "
              f"(dots) and all replicas pooled (bar). Right: their size, inside the volume and at the border "
              f"(line: median). Agglomerates at the border are cut by the volume, so their size and shape are "
              f"those of a piece; they stay in all measures, flagged as touches_border in agglomerates.csv.", 0.33)
    return fig


# ------------------------------------------------------------------------------------------------ F04 volumes
def _intervals(o, s, L):
    """[o, o + s) on a periodic axis of length L as at most two pieces in [0, L)."""
    o = o % L
    return [(o, min(o + s, L))] + ([(0.0, o + s - L)] if o + s > L else [])


def densities(em: dict, res: dict, n_box: dict) -> pd.DataFrame:
    """Qt per µm³ of the EM (included cages / imaged volume) and of every replica: in its volume, counted like the EM
    (the Qt analysed, after the removal at the faces of an edge-removed segmentation), and in its whole box
    (n_box: replica -> Qt in the box). One row per dataset: label, offset (µm, z / y / x), Qt analysed, removed at
    faces, density in the volume and in the box."""
    info = res["key_values"]["simulation"]
    box = np.asarray(info["box_zyx_nm"], float)
    vol = np.asarray(info.get("volume_zyx_nm", box), float)
    wins = info.get("windows", {})
    em_n = int(em["cages"]["included"].astype(bool).sum())
    rows = [dict(label=em["label"], offset=None, analysed=em_n, removed=None,
                 rho_volume=em_n / (np.prod(np.asarray(em["volume_zyx_nm"], float)) / 1e9), rho_box=None)]
    for rep, pr in res["per_replica"].items():
        w = wins.get(rep)
        rows.append(dict(label=rep, offset=None if w is None else list(w["offset_zyx_nm"]), analysed=pr["n_qt"],
                         removed=None if w is None else w.get("n_qt_removed_at_faces", 0),
                         rho_volume=pr["n_qt"] / (np.prod(vol) / 1e9), rho_box=n_box[rep] / (np.prod(box) / 1e9)))
    return pd.DataFrame(rows)


def page_volumes(em: dict, run: dict):
    """F04: the window of every replica in its box (three projections), Qt counts and densities."""
    res, sim = run["res"], run["sim"]
    info = res["key_values"]["simulation"]
    box = np.asarray(info["box_zyx_nm"], float)
    vol = np.asarray(info.get("volume_zyx_nm", box), float)
    wins = info.get("windows", {})
    reps = list(res["per_replica"])
    fig = plt.figure(figsize=A4)
    _title(fig, f"F04  Virtual FIB-SEM volumes ({run['label']})")
    cmap = plt.get_cmap("tab10")
    for k, (h, v, name) in enumerate(((2, 1, "x–y"), (2, 0, "x–z"), (1, 0, "y–z"))):
        ax = fig.add_axes((0.07 + k * 0.30, 0.66, 0.26, 0.26))
        ax.add_patch(Rectangle((0, 0), box[h], box[v], fill=False, color="0.3", lw=0.6))
        for i, rep in enumerate(reps):
            if rep not in wins:
                continue
            off = wins[rep]["offset_zyx_nm"]
            for a0, a1 in _intervals(off[h], vol[h], box[h]):
                for b0, b1 in _intervals(off[v], vol[v], box[v]):
                    ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, fill=False, color=cmap(i % 10), lw=0.6,
                                           ls="--"))
        ax.set_xlim(0, box[h])
        ax.set_ylim(0, box[v])
        ax.set_aspect("equal")
        ax.set_xticks([0, box[h]], ["0", f"{box[h] / 1000:.1f} µm"], fontsize=5)
        ax.set_yticks([0, box[v]], ["0", f"{box[v] / 1000:.1f}"], fontsize=5)
        ax.set_title(f"{name} projection of the box", fontsize=6, loc="left")
    em_vol = np.prod(np.asarray(em["volume_zyx_nm"], float)) / 1e9
    D = densities(em, res, {rep: len(sim.positions(rep)) for rep in reps})
    em_rho, rho_win, rho_box = D["rho_volume"].iloc[0], D["rho_volume"].iloc[1:], D["rho_box"].iloc[1:]
    dash = lambda v, f="{}": "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)  # noqa: E731
    rows = [[r.label, "–" if r.offset is None else " / ".join(_um(o) for o in r.offset), r.analysed,
             dash(r.removed), f"{r.rho_volume:.0f}", dash(r.rho_box, "{:.0f}")] for r in D.itertuples()]
    tab = fig.add_axes((0.07, 0.36, 0.55, 0.26))
    tab.axis("off")
    t = tab.table(cellText=rows, colLabels=["", "offset z / y / x (µm)", "Qt analysed", "removed at faces",
                                            "Qt/µm³ volume", "Qt/µm³ box"], loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(5.5)
    t.scale(1, 1.1)
    ax = fig.add_axes((0.72, 0.40, 0.22, 0.20))
    ax.axhline(em_rho, color=EM_COLOUR, lw=0.8, label=em["label"])
    ax.scatter(np.zeros(len(rho_win)) + np.linspace(-0.1, 0.1, len(rho_win)), rho_win, s=5, color=run["color"],
               label="volume")
    ax.scatter(np.ones(len(rho_box)) + np.linspace(-0.1, 0.1, len(rho_box)), rho_box, s=5, color=run["color"],
               marker="s", label="box")
    ax.set_xticks([0, 1], ["volume", "box"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Qt per µm³")
    ax.legend(fontsize=5, loc="center right")
    variant = info["variant"]
    _cap(fig, (f"Variant 'volume' (seed {info['seed']}): every replica is seen through one window of the EM volume's "
               f"size ({' × '.join(_um(v) for v in vol)} µm, z × y × x; at most the box) at a random position in "
               f"its periodic box (dashed, one colour per replica; a window that crosses a face continues on the "
               f"other side). " if variant == "volume" else
               "Variant 'box': every replica's whole periodic box is analysed. ")
         + f"Table: Qt analysed per replica, the Qt removed at the faces (edge-removed segmentation) and the Qt "
           f"density in the volume and in the whole box, against the EM (included cages / imaged volume, "
           f"{em_vol:.1f} µm³). The density in the volume counts like the EM: the Qt analysed, after the removal at "
           f"the faces, as the segmentation has no cages touching a face. The EM volume holds the cell's cytoplasm and other structures, the "
           f"simulation only cytoplasm: equal densities mean an equal number of Qt per volume, not an equal "
           f"cytoplasmic concentration.", 0.33)
    return fig


# ------------------------------------------------------------------------------------------------ F05 statistics
def page_statistics(em: dict, run: dict):
    """F05: per-replica values against the EM, and the fits with their windows."""
    from ..datasets import Dataset
    from . import fibsem as ff
    res = run["res"]
    kv, ekv = res["key_values"], em["key_values"]
    reps = list(res["per_replica"])
    fig = plt.figure(figsize=A4)
    _title(fig, f"F05  Statistics and fits ({run['label']})")
    pr = res["per_replica"]
    frac = [pr[r]["n_qt_in_agglomerates"] / pr[r]["n_qt"] if pr[r]["n_qt"] else np.nan for r in reps]
    nn = [pr[r]["nn_all_median_nm"] for r in reps]
    slopes = {k: res.get(key, {}).get("slope_unit", {}) for k, key in (("dn", "neighbours"), ("dm", "volume"))}
    measures = [("Qt in agglomerates (%)", [100 * f for f in frac], 100 * (ekv.get("frac_agglomerated") or np.nan),
                 100 * (kv.get("frac_agglomerated") or np.nan)),
                ("median nearest Qt (nm)", nn, ekv.get("nn_all_median_nm"), kv.get("nn_all_median_nm")),
                ("$D_\\mathrm{f}$", [res["Df_unit"].get(r, np.nan) for r in reps], ekv.get("Df"), kv.get("Df")),
                ("$d_\\mathrm{n}$", [slopes["dn"].get(r, np.nan) for r in reps], ekv.get("dn"), kv.get("dn")),
                ("$d_\\mathrm{m}$", [slopes["dm"].get(r, np.nan) for r in reps], ekv.get("dm"), kv.get("dm"))]
    for k, (name, vals, e, pooled) in enumerate(measures):
        ax = fig.add_axes((0.07 + k * 0.18, 0.72, 0.13, 0.20))
        v = np.asarray([np.nan if x is None else x for x in vals], float)
        ax.scatter(np.linspace(-0.15, 0.15, len(v)), v, s=6, color=run["color"], zorder=3)
        if pooled is not None and np.isfinite(pooled):
            ax.plot([-0.3, 0.3], [pooled] * 2, color=run["color"], lw=0.8)
        if e is not None and np.isfinite(e):
            ax.axhline(e, color=EM_COLOUR, lw=0.8, ls="--")
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([])
        ax.set_title(name, fontsize=6)
    ds = [Dataset(em["label"], em["res"]), Dataset(run["label"], res, "simulation", run["color"])]
    s = res["settings"]
    ax = fig.add_axes((0.10, 0.40, 0.36, 0.24))
    ff.p_rg_vs_n_fit(ax, ds)
    ax.axhspan(ax.get_ylim()[0], s["df_min_n"], color="0.9", zorder=0, lw=0)
    ax = fig.add_axes((0.58, 0.40, 0.36, 0.24))
    ff.p_neighbours(ax, ds)
    for d, col in ((em["res"], "0.5"), (res, run["color"])):          # each dataset's own window
        c = d.get("neighbours")
        if c is not None and np.asarray(c["fit_mask"], bool).any():
            R = np.asarray(d["R"])[np.asarray(c["fit_mask"], bool)]
            ax.axvspan(R.min(), R.max(), color=col, alpha=0.15, zorder=0, lw=0)
    def windows(d, name):
        fr = d["fractal"].set_index("quantity")
        w = [f"{q} {fr.loc[q, 'fit_R0_nm']:.0f}–{fr.loc[q, 'fit_R1_nm']:.0f} nm" if q in fr.index and
             "fit_R0_nm" in fr.columns and np.isfinite(fr.loc[q, "fit_R0_nm"]) else f"{q} none" for q in ("d_n", "d_m")]
        return f"{name}: {', '.join(w)}"
    win = "; ".join([windows(em["res"], em["label"]), windows(res, run["label"])])
    n_rep = len(reps)
    _cap(fig, f"Top: per replica (dots), all replicas pooled (line) and the EM (dashed): share of the Qt in "
              f"agglomerates, median distance to the nearest Qt, and the three dimensions (D_f from R_g against N, "
              f"d_n from the neighbours within R, d_m from the volume within R). Bottom: the D_f fit (agglomerates "
              f"with ≥ {s['df_min_n']} Qt; grey: smaller ones, not fitted) and $\\langle N(R)\\rangle$ with the fit "
              f"window of each dataset (shaded in its colour; none: no scaling range); fit windows {win}. "
              f"95 % intervals and errors: simulation "
              + (f"{n_rep} replicas resampled (independent samples)" if n_rep > 1 else
                 "one replica: nothing to resample, so no simulation errors (a run needs ≥ 2 replicas for them)")
              + "; EM: agglomerates of the one imaged volume resampled. Fit window of each dataset: between 2 × its "
                "nearest-neighbour peak and 2 × the median R_g of its large agglomerates, the widest stretch spanning "
                "≥ 1.7× in R with the local slope within ±0.25 (FibsemSettings.window_*).", 0.36)
    return fig


# ------------------------------------------------------------------------------------------------ report
def write_methods(path, em: dict, runs: list[dict], png_dir=None) -> Path:
    """methods_<mode>.pdf: F01 once, F02–F05 for every run. em: label, cages, slice (em_slice, or None to leave F01
    out), voxel_nm, volume_zyx_nm, table, key_values, res, link_nm, min_qt, split_min_qt, edge_removed,
    edge_margin_nm, min_voxels, sim_radius_nm, raw_name, labels_name; runs: [dict(label, color, res, sim,
    radius_nm)] with res from process_run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    makers = ([lambda: page_segmentation(em)] if em.get("slice") is not None else [])
    for run in runs:
        makers += [lambda r=run: page_linking(em, r), lambda r=run: page_edges(em, r),
                   lambda r=run: page_volumes(em, r), lambda r=run: page_statistics(em, r)]
    with style(), PdfPages(path) as pdf:
        for k, make in enumerate(makers, start=1):
            fig = make()
            pdf.savefig(fig)
            if png_dir is not None:
                Path(png_dir).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(png_dir) / f"page_{k:02d}.png", dpi=110)
            plt.close(fig)
    return path
