"""Example page of the SEM report (as page C01 of the old notebook 04a): one SEM field of view, raw and with its
curated Qt outlines, and for every run one virtual field of view, as the section's Qt profiles and as outlines
coloured by agglomerate.

The raw SEM image and its outline file are not part of the Colab selection: they are copied from Google Drive into
data/neuron_sem/raw/ with their sub-paths ("Raw Data - all rounds/…", "curation_output_blind/…"). Without them the
page is left out.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon

from ..style import MM

A4 = (210 * MM, 297 * MM)
RAW_SUBDIR = "Raw Data - all rounds"
OUTLINE_SUBDIRS = {"R1": "curation_output/predictions_curated",
                   "R2": "curation_output_additional/predictions_curated",
                   "R3_blind": "curation_output_blind/predictions_curated"}
DATA_BAR_ROW = 725                     # rows below are the Zeiss data bar
SCALE_BAR_NM = 500
CENTROID_TOL_PX, AREA_TOL_PX = 1.0, 1.0
COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
           "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075"]


def example_files(raw_dir: Path, fov) -> tuple[Path, Path]:
    """Raw TIFF and curated outline file of one row of the selection's fov_table.csv, below raw_dir."""
    raw = Path(raw_dir) / RAW_SUBDIR / str(fov["organised_path"]).replace("\\", "/")
    outl = Path(raw_dir) / OUTLINE_SUBDIRS[fov["round"]] / Path(str(fov["seg_key"])).with_suffix(".json").as_posix()
    return raw, outl


def read_image(path) -> np.ndarray:
    """2-D uint8 grey values (palette TIFFs through their palette unless it is a plain ramp), data bar cut off."""
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        a = page.asarray()
        cm = page.colormap
    if cm is not None:
        ramp = np.linspace(0, cm.max(), cm.shape[1]).round()
        if not (np.allclose(cm[0], cm[1]) and np.allclose(cm[1], cm[2]) and np.allclose(cm[0], ramp, atol=1)):
            a = (cm[0][a] / cm.max() * 255).round().astype(np.uint8)
    if a.ndim == 3:
        a = a[..., 0]
    if a.dtype != np.uint8:
        a = (a.astype(float) / np.iinfo(a.dtype).max * 255).round().astype(np.uint8)
    return a[:DATA_BAR_ROW]


def _ring_props(ring):
    r = np.asarray(ring, float)
    if not np.allclose(r[0], r[-1]):
        r = np.vstack([r, r[:1]])
    x, y = r[:, 0], r[:, 1]
    c = x[:-1] * y[1:] - x[1:] * y[:-1]
    a = c.sum() / 2
    if a == 0:
        return 0.0, r[:-1, 0].mean(), r[:-1, 1].mean()
    return a, ((x[:-1] + x[1:]) * c).sum() / (6 * a), ((y[:-1] + y[1:]) * c).sum() / (6 * a)


def read_outlines(json_path, particles) -> dict:
    """Outer rings per object id, checked against the curated table rows of the image (same ids, area and centroid
    within 1 px), as notebook 01a. Raises ValueError if they do not match."""
    tab = particles.set_index("Object ID")
    feats = [f for f in json.loads(Path(json_path).read_text())["features"]
             if f["properties"].get("classification", {}).get("name") in set(particles["Class"])]
    out, worst_c, worst_a = {}, 0.0, 0.0
    for f in feats:
        i = int(f["properties"]["id"])
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        A = SX = SY = 0.0
        rings = []
        for p in polys:
            for k, ring in enumerate(p):
                a, cx, cy = _ring_props(ring)
                a = abs(a) * (1 if k == 0 else -1)
                A, SX, SY = A + a, SX + a * cx, SY + a * cy
                if k == 0:
                    rings.append(np.asarray(ring, float))
        if i in tab.index:
            t = tab.loc[i]
            worst_c = max(worst_c, math.hypot(SX / A - t["X Position"], SY / A - t["Y Position"]))
            worst_a = max(worst_a, abs(A - t["Area"]))
        out[i] = rings
    if set(out) != set(tab.index) or worst_c > CENTROID_TOL_PX or worst_a > AREA_TOL_PX:
        raise ValueError(f"{json_path}: outlines do not match the curated table (ids {len(out)} vs {len(tab)}, "
                         f"centroid {worst_c:.2f} px, area {worst_a:.1f} px)")
    return out


def pick_virtual_fov(fov_metrics, cluster_metrics):
    """The virtual FOV shown: among those passing the SEM selection filter, the one with the largest agglomerate
    (as the old default 'largest_cluster'); None if no FOV passes."""
    ok = fov_metrics[fov_metrics["passes_selection_filter"].astype(bool)]
    if not len(ok):
        return None
    big = cluster_metrics[cluster_metrics["key"].isin(ok["key"])].groupby("key")["n_qt"].max()
    return big.idxmax() if len(big) else ok["key"].iloc[0]


def _scale_bar(ax, W_nm, H_nm, colour="white"):
    x0, y0 = 0.04 * W_nm, 0.92 * H_nm
    ax.plot([x0, x0 + SCALE_BAR_NM], [y0, y0], color=colour, lw=1.5, solid_capstyle="butt")
    ax.text(x0 + SCALE_BAR_NM / 2, y0 - 0.02 * H_nm, f"{SCALE_BAR_NM} nm", color=colour, ha="center", va="bottom",
            fontsize=5)


def _frame(ax, W_nm, H_nm, title):
    ax.set_xlim(0, W_nm)
    ax.set_ylim(H_nm, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=6, loc="left")


def _cluster_colour(c):
    return "#ffffff" if c is None or c < 0 or not np.isfinite(c) else COLOURS[int(c) % len(COLOURS)]


def draw_sem(ax_raw, ax_out, img, px_nm, particles, outlines, title):
    H, W = img.shape
    W_nm, H_nm = W * px_nm, H * px_nm
    for ax in (ax_raw, ax_out):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(0, W_nm, H_nm, 0), interpolation="nearest")
    patches, cols = [], []
    for oid, cl in zip(particles["Object ID"], particles["cluster_merged"]):
        for ring in outlines.get(int(oid), []):
            patches.append(Polygon(ring * px_nm, closed=True))
            cols.append(_cluster_colour(cl))
    ax_out.add_collection(PatchCollection(patches, facecolor="none", edgecolor=cols, linewidth=0.5))
    _frame(ax_raw, W_nm, H_nm, f"{title}: raw")
    _frame(ax_out, W_nm, H_nm, f"{title}: curated Qt outlines")
    _scale_bar(ax_raw, W_nm, H_nm)


def draw_virtual(ax_sec, ax_out, det, W_nm, H_nm, title, seed=0):
    """The virtual FOV: Qt profiles white on black (the section), and their outlines coloured by agglomerate on a
    smooth grey noise background (a stand-in for the SEM grey)."""
    from scipy.ndimage import gaussian_filter
    ax_sec.add_patch(plt.Rectangle((0, 0), W_nm, H_nm, color="black"))
    ax_sec.add_collection(PatchCollection([Circle((x, y), d / 2) for x, y, d in
                                           zip(det["x_nm"], det["y_nm"], det["diam_nm"])],
                                          facecolor="white", edgecolor="none"))
    rng = np.random.default_rng(seed)
    bg = gaussian_filter(rng.normal(0, 1, (int(H_nm / 8), int(W_nm / 8))), 2)
    ax_out.imshow(0.55 + 0.08 * bg / bg.std(), cmap="gray", vmin=0, vmax=1, extent=(0, W_nm, H_nm, 0))
    ax_out.add_collection(PatchCollection([Circle((x, y), d / 2) for x, y, d in
                                           zip(det["x_nm"], det["y_nm"], det["diam_nm"])], facecolor="none",
                                          edgecolor=[_cluster_colour(c) for c in det["cluster"]],
                                          linewidth=0.6))
    _frame(ax_sec, W_nm, H_nm, f"{title}: virtual section (Qt profiles)")
    _frame(ax_out, W_nm, H_nm, f"{title}: Qt outlines")
    _scale_bar(ax_sec, W_nm, H_nm)


def example_page(sem: dict, sims: list[dict], caption: str):
    """A4 page: the SEM example (sem: img, px_nm, particles, outlines, title) and one virtual FOV per run (sims:
    det, W_nm, H_nm, title), two panels per row."""
    rows = 1 + len(sims)
    fig = plt.figure(figsize=A4)
    fig.text(0.06, 0.97, "Example: SEM field of view and virtual sections", fontsize=9, weight="bold", va="top")
    top, bottom = 0.94, 0.16
    h = min((top - bottom) / rows, 0.2)
    for r in range(rows):
        y = top - (r + 1) * h
        a1 = fig.add_axes((0.06, y + 0.012, 0.43, h - 0.03))
        a2 = fig.add_axes((0.51, y + 0.012, 0.43, h - 0.03))
        if r == 0:
            draw_sem(a1, a2, sem["img"], sem["px_nm"], sem["particles"], sem["outlines"], sem["title"])
        else:
            s = sims[r - 1]
            draw_virtual(a1, a2, s["det"], s["W_nm"], s["H_nm"], s["title"], seed=r)
    fig.text(0.06, top - rows * h - 0.01, caption, fontsize=6, va="top", wrap=True)
    return fig
