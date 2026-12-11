"""Draws the simulation figure next to SEM data from inputs/: python 02_code/render.py → outputs/

Needs numpy, scipy, pandas, matplotlib and Arial; nothing else. a model, b snapshots of the simulation, c SEM image,
how a section of the simulation box becomes a virtual SEM image, d densities, e nearest-neighbour distances, f pair
correlation, g size against radius of gyration, h diameters of the Qt profiles, i Qt per group size, j agglomerate
areas, k bonds per particle.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import panels as p  # noqa: E402
import spheres  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

SEM_COLOR = "#000000"
DATASETS = [("sem", "SEM", SEM_COLOR), (p.SIM, "Simulation", p.SIM_COLOR)]
AREA_EDGES = [0, 5, 7.5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640, 960, 1280, 1e6]       # 10⁻³ µm²
# outlines of the agglomerates in the SEM image; single Qt white
OUTLINES = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c"]
BEHIND, BESIDE = "#bdbdbd", "#cfcfcf"                      # Qt not in the section: in the box, in the side view
NN_MAX_NM = 250
SIDE_WIDTH_NM, SIDE_DEPTH_NM = 560.0, 160.0                # side view: width, and half depth along the line of sight
COLUMNS, WIDTH, HEIGHT = (10, 56, 102, 148), 31, 26        # panels (mm)
ROW_C, ROW_IMAGES, ROW_D, ROW_H = 43.1, 51.1, 93, 134


# ------------------------------------------------------------------------------------------------ c
def _scale_bar(ax, width, height, down) -> None:
    """500 nm in white in the lower left corner of an image of width × height nm."""
    y, text = ((0.93, 0.91) if down else (0.07, 0.09))
    ax.plot([0.04 * width, 0.04 * width + 500], [y * height] * 2, color="w", lw=1, solid_capstyle="butt")
    ax.text(0.04 * width + 250, text * height, "500 nm", color="w", ha="center", va="bottom", fontsize=5)


def _frame(ax) -> None:
    ax.set(xticks=[], yticks=[])
    ax.minorticks_off()


def sem_images(page, x, y, w, field, outlines, x2) -> float:
    """The SEM image, and again with the outlines of the Qt; returns their height (mm)."""
    img = plt.imread(p.INPUTS / "sem_field.png")[..., 0]
    W, H = (n * field["px_nm"] for n in field["size_px"])
    h = w * H / W
    axes = page.axes(x, y, w, h), page.axes(x2, y, w, h)
    for ax in axes:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, W, H, 0), interpolation="antialiased")
        _frame(ax)
    rings = [(d[["x_nm", "y_nm"]].to_numpy(float), int(d["agglomerate"].iloc[0]))
             for _, d in outlines.groupby("outline")]
    axes[1].add_collection(PatchCollection([Polygon(r, closed=True) for r, _ in rings], facecolor="none", linewidth=0.5,
                                           edgecolor=["#ffffff" if a < 0 else OUTLINES[a % len(OUTLINES)]
                                                      for _, a in rings]))
    for ax in axes:
        ax.set(xlim=(0, W), ylim=(H, 0))
    _scale_bar(axes[0], W, H, True)
    return h


def section_box(page, x, y, w, middle, section, qt) -> None:
    """The simulation box opened at the section: Qt behind it grey, in it in colour, in front of it left out. Dashed:
    the field of view of the virtual image. middle: the box is centred at this height (mm)."""
    view = spheres.View(20, 38)
    L = np.array(section["box_duv_nm"])
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * L
    U = view.plane(corners)
    m = 60
    e = (U[:, 0].min() - m, U[:, 0].max() + m, U[:, 1].min() - m, U[:, 1].max() + m)
    h = w * (e[3] - e[2]) / (e[1] - e[0])
    ax = page.axes(x, middle - h / 2, w, h)
    ax.axis("off")
    for i in range(8):
        for j in range(i):
            if (corners[i] != corners[j]).sum() == 1:
                ax.plot(*U[[i, j]].T, color="0.45", lw=0.4, zorder=1)
    Q, hit = qt[["d_nm", "u_nm", "v_nm"]].to_numpy(float), qt["in_section"].to_numpy(bool)
    d0, d1 = section["section_start_nm"], section["section_start_nm"] + section["section_nm"]
    r, px = section["qt_radius_nm"], w * p.IMAGE_PX_PER_MM / (e[1] - e[0])
    for mask, colour, z in ((~hit & (Q[:, 0] < d0), BEHIND, 2), (hit, p.SIM_COLOR, 4)):
        if mask.any():
            depth = view.depth(Q[mask]) * (z == 2)          # the section in full colour
            spheres.draw(ax, view.plane(Q[mask]), r, [colour] * mask.sum(), depth, px, extent=e, zorder=z)
    for d in (d0, d1):
        face = view.plane([[d, 0, 0], [d, L[1], 0], [d, L[1], L[2]], [d, 0, L[2]]])
        ax.add_patch(Polygon(face, fc=p.SIM_COLOR, alpha=0.2, ec="none", zorder=3))
        ax.add_patch(Polygon(face, fc="none", ec=p.SIM_COLOR, lw=0.6, zorder=3))
    (u0, v0), (fw, fh) = section["field_corner_uv_nm"], section["field_size_uv_nm"]
    field = view.plane([[d1, u0, v0], [d1, u0 + fw, v0], [d1, u0 + fw, v0 + fh], [d1, u0, v0 + fh]])
    ax.add_patch(Polygon(field, fc="none", ec="k", lw=0.6, ls="--", zorder=5))
    ax.set(xlim=e[:2], ylim=e[2:])


def section_side(page, x, y, w, h, section, qt, image) -> None:
    """The section seen from the side, at the largest agglomerate of the virtual image."""
    ax = page.axes(x, y, w, h)
    d0, thick, r = section["section_start_nm"], section["section_nm"], section["qt_radius_nm"]
    u0, v0 = section["field_corner_uv_nm"]
    largest = image.loc[image["agglomerate"] >= 0, "agglomerate"].value_counts().idxmax()
    at = image[image["agglomerate"] == largest]
    cu, cv, cd = u0 + at["x_nm"].mean(), v0 + at["y_nm"].mean(), d0 + thick / 2
    half = SIDE_WIDTH_NM / 2
    tall = SIDE_WIDTH_NM * h / w / 2
    e = (cu - half, cu + half, cd - tall, cd + tall)
    Q, hit = qt[["d_nm", "u_nm", "v_nm"]].to_numpy(float), qt["in_section"].to_numpy(bool)
    near = (np.abs(Q[:, 2] - cv) < SIDE_DEPTH_NM) & (np.abs(Q[:, 1] - cu) < half + r) & (
        np.abs(Q[:, 0] - cd) < tall + r)
    Q, hit = Q[near], hit[near]
    ax.add_patch(Rectangle((e[0], d0), SIDE_WIDTH_NM, thick, fc=p.SIM_COLOR, alpha=0.22, lw=0, zorder=1))
    for d in (d0, d0 + thick):
        ax.axhline(d, color=p.SIM_COLOR, lw=0.6, zorder=1)
    if len(Q):                                              # the Qt of the section in front
        spheres.draw(ax, Q[:, [1, 0]], r, np.where(hit, p.SIM_COLOR, BESIDE), (~hit) * 1.0,
                     w * p.IMAGE_PX_PER_MM / SIDE_WIDTH_NM, extent=e)
    ax.set(xlim=e[:2], ylim=e[2:])
    ax.annotate("", (e[0] + 22, d0), (e[0] + 22, d0 + thick),
                arrowprops=dict(arrowstyle="<->,head_width=.12,head_length=.2", lw=0.6, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(e[0] + 36, cd, f"{thick:g} nm", fontsize=5.5, va="center", zorder=7,
            bbox=dict(fc="w", ec="none", pad=0.4, alpha=0.8))
    _frame(ax)


def virtual_image(page, x, y, w, h, section, image) -> None:
    """The virtual SEM image: the Qt profiles of the section in white on black, upright as in the box."""
    ax = page.axes(x, y, w, h)
    W, H = section["field_size_uv_nm"]
    ax.add_patch(Rectangle((0, 0), W, H, color="k"))
    ax.add_collection(PatchCollection([Circle((a, b), d / 2) for a, b, d in zip(image["x_nm"], image["y_nm"],
                                                                              image["diam_nm"])], fc="w", ec="none"))
    ax.set(xlim=(0, W), ylim=(0, H))
    _scale_bar(ax, W, H, False)
    _frame(ax)


def panel_images(page) -> None:
    """SEM image, image with outlines | simulation box → section from the side → virtual image."""
    section, field = p.values("section"), p.values("sem_field")
    qt, image = p.table("section_qt"), p.table("section_image")
    x = (1.0, 38.5, 76.5, 114.5, 143.0)
    w, y = 36.0, ROW_IMAGES
    h = sem_images(page, x[0], y, w, field, p.table("sem_outlines"), x[1])
    middle = y + h / 2
    section_box(page, x[2], y, 33, middle + 1.5, section, qt)
    section_side(page, x[3], y, 24, h, section, qt, image)
    fw, fh = section["field_size_uv_nm"]
    virtual_image(page, x[4], y, w, w * fh / fw, section, image)
    thick = f"{section['section_nm']:g}"
    for xx, t, c in zip(x, ("SEM, glutamate neuron", "SEM, Qt outlines", f"Simulation box, {thick} nm section",
                            "Section, side view", "Virtual SEM image"), ("k", "k", *[p.SIM_COLOR] * 3)):
        page.text(xx, y - 2.6, t, color=c, va="bottom")
    page.text(x[3] + 12, y + h + 1, "Qt profile projection", fontsize=5.5, ha="center", color=p.SIM_COLOR)
    for xa in (110.2, 139.2):
        page.fig.add_artist(FancyArrowPatch((xa / p.W, 1 - middle / p.H), ((xa + 3.6) / p.W, 1 - middle / p.H),
                                            arrowstyle="-|>,head_width=1.6,head_length=2.4", lw=0.8, color="k",
                                            transform=page.fig.transFigure))


# ------------------------------------------------------------------------------------------------ statistics
def panel_densities(page, x, y, h, dens, numbers) -> None:
    """Densities of the single fields and cells (dots), median and 95 % interval (cross)."""
    groups = [("sem", "fields", "Fields", SEM_COLOR, 0.35), ("sem", "cells", "Cells", SEM_COLOR, 0.9),
              (p.SIM, "fields", "Sim.", p.SIM_COLOR, 0.35)]
    for k, (col, label) in enumerate((("qt_per_um2", "Qt per µm²"), ("agglomerates_per_um2", "Agglomerates per µm²"))):
        ax = page.axes(x + k * 23, y, 12.5, h)
        for i, (name, group, _, colour, alpha) in enumerate(groups):
            v = dens.loc[(dens["dataset"] == name) & (dens["group"] == group), col].to_numpy(float)
            ax.scatter(i + (np.random.default_rng(i).random(len(v)) - 0.5) * 0.4, v, s=3, color=colour, alpha=alpha,
                       lw=0)
            num = numbers[name].get(f"{col}_{group}")
            if num:
                ax.plot([i - 0.3, i + 0.3], [num["median"]] * 2, color="k", lw=0.8, zorder=3)
                if num["ci95"]:
                    ax.plot([i, i], num["ci95"], color="k", lw=0.8, zorder=3)
        ax.set(xlim=(-0.6, len(groups) - 0.4), ylabel=label)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(len(groups)), [g[2] for g in groups], rotation=40, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        p.no_minor_x(ax)
        ax.yaxis.set_major_locator(p.MaxNLocator(4))


def _stairs(ax, t, x_max, room=1.1) -> None:
    for name, _, colour in DATASETS:
        d = t[t["dataset"] == name]
        edges = np.r_[d["bin_lo_nm"], d["bin_hi_nm"].iloc[-1]]
        ax.stairs(100 * d["fraction"], edges, color=colour, lw=0.8)
    ax.set(xlim=(t["bin_lo_nm"].min() if x_max is None else 0, x_max or t["bin_hi_nm"].max()), ylabel="Qt (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * room)                 # room for the legend


def _legend(ax, title, text, loc="upper right") -> None:
    """Legend with a number per dataset. text: dataset key → text in brackets, or None."""
    for name, label, colour in DATASETS:
        t = text(name)
        ax.plot([], [], color=colour, label=label if t is None else f"{label} ({t})")
    ax.legend(title=title, loc=loc)


def panel_pair_correlation(ax, gr, numbers) -> None:
    for name, _, colour in DATASETS:
        d = gr[gr["dataset"] == name]
        if not len(d):
            continue
        ax.plot(d["r_nm"], d["g"], color=colour)
        ax.fill_between(d["r_nm"], d["lo"], d["hi"], color=colour, alpha=0.25, lw=0)
        ax.plot(d["r_nm"], d["g_random"], color=colour, lw=0.6, ls="--")
    ax.set(yscale="log", xlim=(0, gr["r_nm"].max()), ylim=(0.2, gr[["g", "hi"]].max().max() * 8),
           xlabel="Distance $r$ (nm)", ylabel="$g(r)$ in the image plane")
    p._plain_log(ax.yaxis, [1, 10, 100, 1000])
    _legend(ax, "peak", lambda n: f"{numbers[n]['gr_peak_nm']:.0f} nm" if "gr_peak_nm" in numbers[n] else None)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([*handles, Line2D([], [], color="0.4", lw=0.6, ls="--")], [*labels, "random"], title="peak",
              loc="upper right")


def panel_group_sizes(ax, groups) -> None:
    """Qt per size of the linked group they are in, with the 95 % interval."""
    order = list(dict.fromkeys(groups["group_size"]))
    for k, (name, label, colour) in enumerate(DATASETS):
        d = groups[groups["dataset"] == name].set_index("group_size").reindex(order).astype({
            c: float for c in ("percent", "lo", "hi")})
        x = np.arange(len(order)) + (k - 0.5) * 0.4
        ax.bar(x, d["percent"], width=0.4, color=colour, lw=0, label=label)
        ax.vlines(x, d["lo"], d["hi"], color="0.5", lw=0.6, zorder=4)
    ax.set_xticks(range(len(order)), order)
    ax.tick_params(axis="x", length=0)
    p.no_minor_x(ax)
    ax.set(xlim=(-0.6, len(order) - 0.4), xlabel="Qt in the linked group", ylabel="Qt (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper right")


def main():
    p.set_style()
    record, numbers, model = (p.values(n) for n in ("prepared", "numbers", "model"))
    agg = p.table("agglomerates")
    page = p.Page()

    page.letter(0, 1, "a", "Model")
    p.panel_model(page, 2, 4, model, p.table("calcium"))
    page.letter(90, 1, "b")
    p.panel_snapshots(page, 90, 5.5, model, p.table("snapshots"))
    page.letter(0, ROW_C, "c")
    panel_images(page)

    page.letter(0, ROW_D - 5, "d")
    panel_densities(page, 9, ROW_D, HEIGHT, p.table("densities"), numbers)
    page.letter(47, ROW_D - 5, "e")
    ax = page.axes(COLUMNS[1], ROW_D, WIDTH, HEIGHT)
    nn = p.table("nearest_neighbour")
    width = nn["bin_hi_nm"].iloc[0] - nn["bin_lo_nm"].iloc[0]
    _stairs(ax, nn, NN_MAX_NM)
    ax.set_xlabel("Nearest-neighbour distance (nm)")
    _legend(ax, f"peak ({width:g} nm bins)", lambda n: f"{numbers[n]['nn_peak_nm']:g} nm")
    page.letter(93, ROW_D - 5, "f")
    panel_pair_correlation(page.axes(COLUMNS[2], ROW_D, WIDTH, HEIGHT), p.table("pair_correlation"), numbers)
    page.letter(139, ROW_D - 5, "g")
    fits = {n: {"D_f": v["D"], "D_f_log_intercept": v["D_log_intercept"], "D_f_rg_range_nm": v["rg_range_nm"]}
            for n, v in numbers.items()}
    p.panel_gyration(page.axes(COLUMNS[3], ROW_D, WIDTH, HEIGHT), DATASETS, agg, fits, symbol="D", alpha=0.7)

    page.letter(0, ROW_H - 6, "h")
    ax = page.axes(COLUMNS[0], ROW_H, WIDTH, HEIGHT - 1)
    _stairs(ax, p.table("profiles"), None, room=1.5)
    ax.set_xlabel("Qt profile diameter (nm)")
    _legend(ax, "median", lambda n: None if numbers[n]["profile_median_nm"] is None
            else f"{numbers[n]['profile_median_nm']:.0f} nm", loc="upper left")
    page.letter(47, ROW_H - 6, "i")
    panel_group_sizes(page.axes(COLUMNS[1], ROW_H, WIDTH, HEIGHT - 1), p.table("group_sizes"))
    page.letter(93, ROW_H - 6, "j")
    p.panel_size_histogram(page.axes(COLUMNS[2], ROW_H, WIDTH, HEIGHT - 1), DATASETS, agg, "hull_area_um2", AREA_EDGES,
                           "Agglomerate area (×10$^{-3}$ µm²)")
    page.letter(139, ROW_H - 6, "k")
    p.panel_coordination(page.axes(COLUMNS[3], ROW_H, WIDTH, HEIGHT - 1), p.table("coordination"))
    page.save(record["figure"])
    p.save_numbers(record["figure"], numbers)


if __name__ == "__main__":
    main()
