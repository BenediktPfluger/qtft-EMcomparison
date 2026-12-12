"""Panels of the simulation figures, drawn from the files in inputs/ (needs numpy, scipy, pandas, matplotlib).

Page 180 × 170 mm, Arial, text 5–7 pt, panel letters 8 pt bold. Positions on the page in mm from its top left corner.
Nothing is computed here beyond histograms, medians and the mean and standard deviation over replicas.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib._mathtext as _mathtext
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spheres
from matplotlib.patches import Circle, Wedge
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
from render_volume import Renderer

FIGURE = Path(__file__).resolve().parents[1]
INPUTS, OUTPUTS = FIGURE / "inputs", FIGURE / "outputs"
MM = 1 / 25.4
W, H = 180.0, 170.0                                        # page (mm)
SIM = "simulation"
SIM_COLOR = "#C66B4E"
QT_FREE, QT_BOUND, FT_FREE, FT_BOUND = "#54aa00", "#55aaff", "#fea900", "#fe0000"
# agglomerates in the boxes: the colours of the manuscript's FIB-SEM figures
PALETTE = np.array([plt.get_cmap("tab20")(i)[:3] for i in range(20) if i not in (14, 15)])
NO_AGGLOMERATE = 0.42
BOX_VIEW = (-68, 25)                                       # azimuth, elevation (degrees) as in the manuscript
BOX_PX_PER_UM = 160                                        # about 600 dpi at 6 mm per µm
IMAGE_PX_PER_MM = 24                                       # 600 dpi
MIN_REPLICAS = 3                                           # from here on mean ± SD and the single replicas
VOLUME_EDGES = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]        # 10⁻³ µm³
VOLUME_EDGES_FINE = [m * 10.0 ** e for e in range(-1, 5) for m in (1, 2, 5)]               # 1-2-5: 0.1 to 50000

EXPORT = {"pdf.fonttype": 42, "pdf.use14corefonts": False, "pdf.compression": 9, "svg.fonttype": "none",
          "svg.image_inline": True, "svg.hashsalt": "CLEM-GECI-editable-vector-v1"}
STYLE = {
    "font.family": "Arial", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.cal": "Arial",
    "mathtext.default": "regular", "text.usetex": False,
    "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 6, "axes.titleweight": "normal", "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5, "legend.fontsize": 5.5, "legend.title_fontsize": 5.5, "legend.frameon": False,
    "legend.handlelength": 1.0, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "axes.linewidth": 0.5,
    "lines.linewidth": 0.8, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.labelpad": 1.5, "savefig.bbox": None,
}


def set_style() -> None:
    """Style of the figure; inside the manuscript repository its export settings come first."""
    plt.rcdefaults()
    for parent in FIGURE.parents:
        if (parent / "standards" / "export_profile.json").is_file():
            sys.path.insert(0, str(parent / "scripts"))
            from figure_exports import apply_export_profile
            apply_export_profile(parent)
            break
    else:
        plt.rcParams.update(EXPORT)
    plt.rcParams.update(STYLE)
    _mathtext.SHRINK_FACTOR = 0.85          # sub- and superscripts of 6 pt text at 5.1 pt (matplotlib: 4.2, below 5)


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(INPUTS / f"{name}.csv", keep_default_na=False, na_values={
        c: [""] for c in ("rg_nm", "hull_volume_um3", "hull_area_um2", "nn_nm", "g", "lo", "hi", "g_random",
                          "percent", "percent_of_bound", "fraction_in_agglomerates")})


def values(name: str) -> dict:
    return json.loads((INPUTS / f"{name}.json").read_text(encoding="utf-8"))


class Page:
    def __init__(self):
        self.fig = plt.figure(figsize=(W * MM, H * MM))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def canvas(self, x, y, w, h):
        """Empty axes in mm, y downward."""
        ax = self.axes(x, y, w, h)
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.axis("off")
        return ax

    def text(self, x, y, s, **kw):
        self.fig.text(x / W, 1 - y / H, s, **({"fontsize": 6, "va": "top"} | kw))

    def letter(self, x, y, s, title=None):
        self.text(x, y, s, fontsize=8, fontweight="bold")
        if title:
            self.text(x + 3.5, y + 0.15, title, fontsize=7)

    def save(self, name: str) -> None:
        """outputs/<name>_final_figure.pdf, .svg and .png."""
        OUTPUTS.mkdir(exist_ok=True)
        for ext, meta in (("pdf", {"CreationDate": None, "ModDate": None}), ("svg", {"Date": None}), ("png", {})):
            self.fig.savefig(OUTPUTS / f"{name}_final_figure.{ext}", dpi=450, metadata=meta)
        plt.close(self.fig)


def _lines(key, value) -> list:
    if isinstance(value, dict):
        return [line for k, v in value.items() for line in _lines(f"{key}, {k}" if key else k, v)]
    if isinstance(value, list):
        value = " to ".join(f"{v:.4g}" for v in value)
    return [f"{key}: {value:.6g}" if isinstance(value, float) else f"{key}: {'-' if value is None else value}"]


def save_numbers(name: str, numbers: dict, more=()) -> None:
    """outputs/<name>_numbers_for_legend.txt: the numbers of the figure (units in their names) and the densities."""
    lines = _lines("", numbers)
    for r in table("densities").to_dict("records") if "volume_um3" in table("densities") else []:
        who = " ".join(str(r.pop(k)) for k in ("dataset", "replica")).strip()
        lines += _lines(who, r)
    (OUTPUTS / f"{name}_numbers_for_legend.txt").write_text("\n".join([*lines, *more]) + "\n", encoding="utf-8",
                                                            newline="\n")


def no_minor_x(ax) -> None:
    ax.xaxis.set_minor_locator(NullLocator())


# ------------------------------------------------------------------------------------------------ a: model
def _spheres_mm(ax, pts, radii, colours) -> None:
    """Shaded spheres in a canvas, in the given order (the last one in front)."""
    w, h = ax.get_xlim()[1], ax.get_ylim()[0]
    p = np.array(pts, float)
    img = spheres.render((int(h * IMAGE_PX_PER_MM), int(w * IMAGE_PX_PER_MM)),
                         np.c_[p[:, 0], h - p[:, 1]] * IMAGE_PX_PER_MM, np.array(radii) * IMAGE_PX_PER_MM, colours,
                         np.zeros(len(p)))
    ax.imshow(img, extent=(0, w, h, 0), aspect="auto", zorder=2, interpolation="antialiased")
    ax.set(xlim=(0, w), ylim=(h, 0))


def _arrow(ax, tail, head) -> None:
    ax.annotate("", head, tail, arrowprops=dict(arrowstyle="-|>,head_width=.12,head_length=.25", lw=0.7, color="k",
                                                shrinkA=0, shrinkB=0))


def _rates(ax, x, y, w=8.0) -> None:
    """Forward and backward arrow with their rates."""
    _arrow(ax, (x, y - 0.6), (x + w, y - 0.6))
    _arrow(ax, (x + w, y + 0.6), (x, y + 0.6))
    ax.text(x + w / 2, y - 1.2, r"$k_\mathrm{on}$ · $f$", ha="center", va="bottom")
    ax.text(x + w / 2, y + 1.3, r"$k_\mathrm{off}(f)$", ha="center", va="top")


def _length(ax, x0, x1, y, label) -> None:
    ax.plot([x0, x1], [y, y], "k", lw=0.5)
    for x in (x0, x1):
        ax.plot([x, x], [y - 0.6, y + 0.6], "k", lw=0.5)
    ax.text((x0 + x1) / 2, y + 1.7, label, ha="center", va="center")


def panel_model(page, x, y, model, calcium) -> None:
    """The model: binding, anchored bond, calcium influx, growth of agglomerates. Sizes and times of the run."""
    ax = page.canvas(x, y, 86, 37)
    r_qt, r_ft = model["qt_radius_nm"], model["ft_radius_nm"]
    s = 3.4 / r_qt                                         # mm per nm
    q, f = r_qt * s, r_ft * s
    c = q + f - 0.1                                        # bound pair: touching
    pts, rad, col = [], [], []

    def put(xx, yy, kind, colour, scale=1.0):
        pts.append((xx, yy))
        rad.append((q if kind == "qt" else f) * scale)
        col.append(colour)

    # binding
    y1 = 10.5
    ax.text(0, 2.2, "Binding: Ca$^{2{+}}$-loaded Ftn binds Qt at contact", va="baseline")
    put(4.5, y1, "qt", QT_FREE)
    put(15, y1, "ft", FT_FREE)
    put(33.5, y1, "qt", QT_BOUND)
    put(33.5 + c, y1, "ft", FT_BOUND)
    for xx, t in ((4.5, "Qt"), (15, "Ftn")):
        ax.text(xx, y1 - 5, t, ha="center", va="center")
    ax.text(10.8, y1, "+", ha="center", va="center", fontsize=7)
    _rates(ax, 19.2, y1)
    _length(ax, 4.5 - q, 4.5 + q, y1 + 5.4, f"{2 * r_qt:g} nm")
    _length(ax, 15 - f, 15 + f, y1 + 5.4, f"{2 * r_ft:g} nm")
    _length(ax, 33.5, 33.5 + c, y1 + 5.4, f"$r_0$ = {model['bond_r0_nm']:g} nm")
    # bond
    anchored = model["bond_geometry"] == "anchored"
    ax.text(47.5, 2.2, "Anchored bond" if anchored else "Bond", va="baseline")
    ox, oy, big = 53.0, y1 - 1.0, 4.7 / q
    put(ox, oy, "qt", QT_BOUND, big)
    put(ox + (q + f) * big, oy, "ft", FT_BOUND, big)
    reach = (q + 2 * f) * big + 1.6
    wobble = model["anchor_wobble_nm"]
    if anchored:
        ax.add_patch(Wedge((ox, oy), reach, -17, 17, width=reach, fc="0.2", alpha=0.16, lw=0, zorder=3))
        ax.plot(ox + q * big, oy, "o", ms=2, color="k", zorder=5)
        note = f"bond tilt\n(wobble {wobble:g} nm)" if wobble is not None else "free bond tilt"
        ax.text(ox + 1, oy + q * big + 0.7, note, ha="center", va="top", fontsize=5.5, linespacing=1.1)
    ax.plot([ox, ox + (q + f) * big], [oy, oy], "k", lw=0.6, ls="--", zorder=4)
    # growth
    y2 = 28.0
    ax.text(0, 21.4, "Cluster growth and merge", va="center")
    put(4.5, y2, "qt", QT_BOUND)
    put(4.5 + c, y2, "ft", FT_BOUND)
    put(17.6, y2, "qt", QT_FREE)
    ax.text((4.5 + c + f + 17.6 - q) / 2, y2, "+", ha="center", va="center", fontsize=7)
    _rates(ax, 22.5, y2)
    for k, kind in enumerate(("qt", "ft", "qt")):
        put(36 + k * c, y2, kind, QT_BOUND if kind == "qt" else FT_BOUND)
    _arrow(ax, (51.5, y2), (58.5, y2))
    qs = np.array([(65, y2 + 2.6), (70.2, y2 - 5.4), (75.2, y2 + 3.6), (80.6, y2 - 4.2)])
    qs = qs.mean(0) + (qs - qs.mean(0)) * 0.95 + [0, 0.3]
    fts = [(qs[i] + qs[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (2, 3), (1, 3))]
    fts += [qs[3] + [c * 0.75, c * 0.62], qs[0] + [-c * 0.75, -c * 0.6]]
    for p in qs:
        put(*p, "qt", QT_BOUND)
    for p in fts:
        put(*p, "ft", FT_BOUND)
    ax.text(72.5, 36.6, "agglomerate", ha="center", va="center")
    _spheres_mm(ax, pts, rad, col)
    # calcium
    t0, end = model["t_influx_start_s"], model["time_s"]          # shown up to the frame of the figure
    t1 = min(model["t_influx_end_s"], end)
    i = page.axes(x + 70, y + 3.8, 14.5, 9)
    i.axvspan(t0, t1, color="#D3D3D3", alpha=0.5, lw=0)
    shown = calcium[calcium["time_s"] <= end + 1e-9]
    i.plot(np.r_[shown["time_s"], end], np.r_[shown["loading"], np.interp(end, calcium["time_s"], calcium["loading"])],
           color="k")
    span = end * 1.06
    i.set(xlim=(0, span), ylim=(0, 1.1), yticks=[0, 1], xticks=_time_ticks([0, end, t0], span))
    i.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    i.minorticks_off()
    i.tick_params(pad=1.5)
    i.set_xlabel("time (s)", fontsize=5.5, labelpad=0.5)
    i.set_ylabel("loading $f$", labelpad=0)
    i.set_title("Ca$^{2{+}}$ influx", pad=1.5)


# ------------------------------------------------------------------------------------------------ b: snapshots
def _phase(t, model) -> str:
    tol = 1e-6                                              # times are sums of many steps
    if t <= model["t_influx_start_s"] + tol:
        return "baseline"
    end = model["t_influx_end_s"]
    influx = "Ca$^{2{+}}$ influx"
    return f"end of {influx}" if abs(t - end) <= tol else influx if t < end else f"after {influx}"


def _influx_label(t, model) -> str:
    """How long the influx had run at time t: "30 s Ca²⁺ influx", "baseline", or "30 s Ca²⁺ influx + 10 s" after it."""
    tol = 1e-6
    t0, t1 = model["t_influx_start_s"], model["t_influx_end_s"]
    if t <= t0 + tol:
        return "baseline"
    label = f"{round(min(t, t1) - t0, 1):g} s Ca$^{{2{{+}}}}$ influx"
    return label if t <= t1 + tol else f"{label} + {round(t - t1, 1):g} s"


def _time_ticks(times, span, room=0.18) -> list:
    """The times that can be labelled on an axis without overlap, the first ones first."""
    ticks = []
    for t in times:
        if all(abs(t - o) >= room * span for o in ticks):
            ticks.append(t)
    return sorted(ticks)


def panel_snapshots(page, x, y, model, snap) -> None:
    """Cut-out of the simulation box at the snapshot times, free and bound particles."""
    view = spheres.View(22, -62)
    size = np.array(model["snapshot_cube_nm"], float)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * size
    U = view.plane(corners)
    m = 40
    e = (U[:, 0].min() - m, U[:, 0].max() + m, U[:, 1].min() - m, U[:, 1].max() + m)
    frames = list(snap.groupby("time_s"))
    for k, (t, d) in enumerate(frames):
        ax = page.axes(x + k * 30, y, 29.5, 30)
        for i in range(8):
            for j in range(i):
                if (corners[i] != corners[j]).sum() == 1:
                    ax.plot(*U[[i, j]].T, color="0.35", lw=0.4, zorder=1)
        P = d[["x_nm", "y_nm", "z_nm"]].to_numpy(float)
        qt, bound = (d["species"] == "Qt").to_numpy(), (d["n_bonds"] > 0).to_numpy()
        colour = np.where(qt, np.where(bound, QT_BOUND, QT_FREE), np.where(bound, FT_BOUND, FT_FREE))
        radius = np.where(qt, model["qt_radius_nm"], model["ft_radius_nm"])
        if len(P):
            spheres.draw(ax, view.plane(P), radius, colour, view.depth(P), 29.5 * IMAGE_PX_PER_MM / (e[1] - e[0]),
                         extent=e)
        ax.set(xlim=e[:2], ylim=e[2:])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{t:g} s, {_phase(t, model)}", pad=1)
        if k == 0:
            ax.plot([e[0] + 60, e[0] + 560], [e[2] - 60] * 2, "k", lw=1, clip_on=False, solid_capstyle="butt")
            ax.text(e[0] + 310, e[2] - 100, "500 nm", ha="center", va="top")
    ax = page.canvas(x + 30, y + 33.2, 62, 3)
    for k, (colour, label, r) in enumerate(((QT_FREE, "Qt free", 1.1), (QT_BOUND, "Qt bound", 1.1),
                                            (FT_FREE, "Ftn free", 0.65), (FT_BOUND, "Ftn bound", 0.65))):
        ax.add_patch(Circle((2 + k * 14.5, 1.4), r, color=colour, lw=0))
        ax.text(4 + k * 14.5, 1.5, label, va="center")


# ------------------------------------------------------------------------------------------------ c: boxes
def face_file(name, wall) -> Path:
    """Wall image of a box: inputs/face_<name>_<wall>.png, or the file inputs/faces.json names (relative to the figure
    folder; in the manuscript repository, the image of an experiment figure)."""
    ref = INPUTS / "faces.json"
    if ref.exists():
        return FIGURE / json.loads(ref.read_text(encoding="utf-8"))[name][wall]
    return INPUTS / f"face_{name}_{wall}.png"


def wall_image(name, wall) -> np.ndarray:
    """Grey values 0–255 of a wall image (RGBA as written here, or single-channel grey as in the experiment figures)."""
    a = plt.imread(face_file(name, wall))
    return np.round((a[..., 0] if a.ndim == 3 else a) * 255).astype(np.uint8)


def render_box(name, box, particles):
    """(image, extent, renderer) of a dataset's box, agglomerates coloured."""
    r = Renderer(box["volume_voxels_zyx"], box["voxel_nm"], box["downsample"], *BOX_VIEW)
    p = particles[(particles["dataset"] == name) & (particles["replica"] == box["replica"])]
    lab = p["agglomerate"].to_numpy(int)
    colours = np.full((max(1, len(lab)), 3), NO_AGGLOMERATE, np.float32)
    colours[:len(lab)][lab > 0] = PALETTE[((lab[lab > 0] - 1) * 7) % len(PALETTE)]
    faces = None
    if box["faces"]:
        faces = {f: wall_image(name, f) for f in box["faces"]}
    u = r.extent()
    with np.load(INPUTS / f"volume_{name}.npz") as z:
        image, extent = r.render(z["count"], z["number"], colours, faces, int(round((u[1] - u[0]) * BOX_PX_PER_UM)))
    return image, extent, r


def _box_axis(ax, r, points, vals, tick, name_at, name, name_off, rotation, mm):
    for p, v in zip(points, vals):
        u, w = (a[0] for a in r.project(p))
        ax.plot([u, u + tick[0] * mm * 0.35], [w, w + tick[1] * mm * 0.35], "k", lw=0.4, clip_on=False)
        ax.text(u + tick[0] * mm, w + tick[1] * mm, f"{v:g}", fontsize=5.5, ha="center", va="center")
    u, w = (a[0] for a in r.project(name_at))
    ax.text(u + name_off[0] * mm, w + name_off[1] * mm, name, fontsize=5.5, ha="center", va="center",
            rotation=rotation)


def panel_boxes(page, y, datasets, boxes, particles, x0=4.0, gap=9.0, height=34.5, centre=False) -> None:
    """The imaged boxes and the simulation box at one scale (headings at y), axes in µm."""
    drawn = [render_box(name, boxes[name], particles) for name, *_ in datasets]
    widths = [e[1] - e[0] for _, e, _ in drawn]
    heights = [e[3] - e[2] for _, e, _ in drawn]
    s = min((W - x0 - 1 - gap * len(drawn)) / sum(widths), height / max(heights))              # mm per µm
    x = x0 + (W - x0 - 1 - s * sum(widths) - gap * len(drawn)) / 2 * centre
    mm = 1 / s
    for (_, heading, colour), (image, e, r), w, h in zip(datasets, drawn, widths, heights):
        ax = page.axes(x, y + 4 + (max(heights) - h) * s, w * s, h * s)
        ax.imshow(image, extent=e, interpolation="antialiased")
        ax.set(xlim=e[:2], ylim=e[2:])
        ax.axis("off")
        X, Y, Z = r.box
        edges = [((0, b, c), (X, b, c)) for b in (0, Y) for c in (0, Z)]
        edges += [((a, 0, c), (a, Y, c)) for a in (0, X) for c in (0, Z)]
        edges += [((a, b, 0), (a, b, Z)) for a in (0, X) for b in (0, Y)]
        for p in edges:
            ax.plot(*r.project(np.array(p)), color="k", lw=0.4, clip_on=False)
        xs, zs = np.arange(0, X, 2), np.arange(0, Z + 0.01, 1)
        ys = np.arange(0, Y - 0.4, 1)                      # none close to the corner, where z starts with 0
        dx, dy = np.diff(np.array(r.project(np.array([[0, 0, 0], [X, 0, 0]]))), axis=1)[:, 0]
        _box_axis(ax, r, [(v, 0, 0) for v in xs], xs, (-0.3, -1.8), (X / 2, 0, 0), "x (µm)", (-1.2, -4.0),
                  np.degrees(np.arctan2(dy, dx)), mm)
        _box_axis(ax, r, [(X, v, 0) for v in ys], ys, (1.8, -0.8), (X, Y / 2, 0), "y", (4, -2.6), 0, mm)
        _box_axis(ax, r, [(X, Y, v) for v in zs], zs, (1.8, 0), (X, Y, Z / 2), "z", (4, 0), 0, mm)
        page.text(x, y + 1.9, heading, fontsize=7, color=colour, va="baseline")     # a superscript moves no heading
        x += w * s + gap


# ------------------------------------------------------------------------------------------------ statistics
def replica_stats(t, value) -> tuple[float, float | None, np.ndarray]:
    """(mean, standard deviation or None, single values) over the replicas of a dataset."""
    v = t.groupby("replica")[value].mean().to_numpy(float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) >= MIN_REPLICAS else None, v


def _bar(ax, x, t, value, colour, width):
    """Bar of a dataset; with at least MIN_REPLICAS replicas also the SD and the single replicas. Returns its top."""
    mean, sd, v = replica_stats(t, value)
    ax.bar(x, mean, width=width, color=colour, lw=0)
    if sd is None:
        return mean, mean
    ax.errorbar(x, mean, sd, color="k", lw=0.6, capsize=1.2, capthick=0.6, zorder=4)
    ax.scatter(x + np.linspace(-0.2, 0.2, len(v)) * width, v, s=3, fc="w", ec="k", lw=0.4, zorder=5)
    return mean, max(mean + sd, v.max())


def _number(v) -> str:
    return f"{v:.0f}" if v >= 10 else f"{v:.2g}"


def panel_densities(page, x, y, h, datasets, dens, columns, widths=(12.5, 12.5), step=23.0) -> None:
    """Two bar charts side by side. columns: (column, axis label); datasets: (key, short name, colour)."""
    for k, (col, label) in enumerate(columns):
        ax = page.axes(x + k * step, y, widths[k], h)
        tops = []
        for i, (name, _, colour) in enumerate(datasets):
            mean, top = _bar(ax, i, dens[dens["dataset"] == name], col, colour, 0.7)
            tops.append((i, mean, top))
        limit = max(t for _, _, t in tops) * 1.18
        ax.set(xlim=(-0.6, len(datasets) - 0.4), ylim=(0, limit), ylabel=label)
        for i, mean, top in tops:
            ax.text(i, top + limit * 0.015, _number(mean), ha="center", va="bottom", fontsize=5)
        ax.set_xticks(range(len(datasets)), [n for _, n, _ in datasets], rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        no_minor_x(ax)
        ax.yaxis.set_major_locator(MaxNLocator(4))


def panel_nearest(ax, datasets, nn, xmax, step=4.0) -> dict:
    """Nearest-neighbour distances of all Qt."""
    beyond = {}
    for name, label, colour in datasets:
        v = nn.loc[nn["dataset"] == name, "nn_nm"].dropna().to_numpy(float)
        if not len(v):
            continue
        ax.hist(v, bins=np.arange(0, xmax + step, step), weights=np.full(len(v), 100 / len(v)), histtype="step",
                color=colour, lw=0.8)
        ax.plot([], [], color=colour, label=f"{label} ({np.median(v):.0f} nm)")
        beyond[name] = int((v > xmax).sum())
    ax.set(xlim=(0, xmax), xlabel="Nearest-neighbour distance (nm)", ylabel="Qt (%)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
    ax.legend(title="median", loc="upper right")
    return beyond


def panel_pair_correlation(ax, datasets, gr, numbers, xmax=250) -> None:
    for name, label, colour in datasets:
        t = gr[(gr["dataset"] == name) & (gr["replica"] == "")]
        if len(t):
            peak = numbers[name]["gr_peak_nm"]
            ax.plot(t["r_nm"], t["g"], color=colour, label=label if peak is None else f"{label} ({peak:.0f} nm)")
    ax.set(xlim=(0, xmax), xlabel="Distance $r$ (nm)", ylabel="$g(r)$ in agglomerates")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    ax.legend(title="peak", loc="upper right")


def _plain_log(axis, ticks) -> None:
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def panel_gyration(ax, datasets, agg, numbers, symbol="D_\\mathrm{f}", alpha=1.0) -> None:
    """Qt per agglomerate against the radius of gyration, with the fits of D_f."""
    n_max, r_min, r_max = 10.0, np.inf, 0.0
    for name, label, colour in datasets:
        t = agg[(agg["dataset"] == name)].dropna(subset=["rg_nm"])
        ax.scatter(t["rg_nm"], t["n_qt"], s=3, color=colour, lw=0, alpha=alpha)
        num = numbers[name]
        if num.get("D_f") is not None:
            r = np.array(num["D_f_rg_range_nm"])
            ax.plot(r, np.exp(num["D_f_log_intercept"]) * r ** num["D_f"], color=colour, lw=0.6, ls="--")
            label = f"${symbol}$ = {num['D_f']:.2f}"
        else:
            label = "no fit"
        ax.plot([], [], "o", ms=2, color=colour, label=label)
        if len(t):
            n_max, r_min, r_max = max(n_max, t["n_qt"].max()), min(r_min, t["rg_nm"].min()), max(r_max,
                                                                                                  t["rg_nm"].max())
    ax.set(xscale="log", yscale="log", xlabel="Radius of gyration $R_\\mathrm{g}$ (nm)", ylabel="Qt per agglomerate",
           ylim=(4, n_max * 1.7))
    if r_max:
        ax.set_xlim(r_min * 0.85, r_max * 1.2)
    _plain_log(ax.xaxis, [20, 50, 100, 200, 500, 1000])
    _plain_log(ax.yaxis, [5, 10, 20, 50, 100] if n_max < 300 else [10, 100, 1000])
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=6)          # 6 pt: the subscript stays above 5 pt


def panel_equal_size(page, x, y, w, h, datasets, equal, sphere_colours=None) -> None:
    """Agglomerates of about the same size, one scale for all; rows: experiment and simulation. sphere_colours: other
    colours for the spheres of a dataset (black ones would show no shape)."""
    view = spheres.View(60, -90)
    targets = sorted(equal["target_qt"].unique())
    if not targets:
        page.text(x, y + 8, "no agglomerates to compare")
        return
    cw, ch, strip = w / len(targets), h / 2, 3.2
    cells = {}
    for (target, name), t in equal.groupby(["target_qt", "dataset"]):
        P = t[["x_nm", "y_nm", "z_nm"]].to_numpy(float)
        uv = view.plane(P)
        r = t["radius_nm"].to_numpy(float)
        lo, hi = (uv - r[:, None]).min(0), (uv + r[:, None]).max(0)
        cells[target, name] = uv - (lo + hi) / 2, hi - lo, view.depth(P), r, int(t["n_qt"].iloc[0])
    size = np.max([c[1] for c in cells.values()], axis=0)
    nm = max(size[0] / (cw - 0.6), size[1] / (ch - 2 * strip))             # nm per mm
    for i, target in enumerate(targets):
        for k, (name, label, colour) in enumerate(datasets):
            ax = page.axes(x + i * cw, y + k * ch, cw, ch)
            ax.axis("off")
            if (target, name) in cells:
                uv, _, depth, r, n = cells[target, name]
                spheres.draw(ax, uv, r, [(sphere_colours or {}).get(name, colour)] * len(uv), depth,
                             IMAGE_PX_PER_MM / nm)
                ax.text(0, -ch * nm / 2 + 0.4 * nm, f"{n} Qt", ha="center", va="bottom", fontsize=5.5)
            ax.set(xlim=(-cw * nm / 2, cw * nm / 2), ylim=(-ch * nm / 2, ch * nm / 2))
            if i == 0:
                ax.text(-cw * nm / 2, ch * nm / 2, label, color=colour, va="top")
    ax = page.canvas(x, y + h + 0.2, 20, 4)
    ax.plot([0, 100 / nm], [0.5, 0.5], "k", lw=1, solid_capstyle="butt", clip_on=False)
    ax.text(100 / nm + 0.8, 0.5, "100 nm", va="center", fontsize=5.5)


def _groups(ax, datasets, t, by, order, value, width=0.4) -> None:
    """Grouped bars of the datasets."""
    n = len(datasets)
    for k, (name, label, colour) in enumerate(datasets):
        d = t[t["dataset"] == name]
        for i, g in enumerate(order):
            _bar(ax, i + (k - (n - 1) / 2) * width, d[d[by] == g], value, colour, width)
        ax.bar([0], [0], color=colour, label=label)
    ax.set_xlim(-0.6, len(order) - 0.4)
    no_minor_x(ax)


def panel_group_sizes(ax, datasets, groups) -> None:
    order = list(dict.fromkeys(groups["group_size"]))
    _groups(ax, datasets, groups, "group_size", order, "percent")
    ax.set_xticks(range(len(order)), order, rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set(xlabel="Qt in the agglomerate", ylabel="Qt (%)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.05)
    ax.legend(loc="upper left" if groups["percent"].max() < 1 else "best")


def panel_size_histogram(ax, datasets, agg, column, edges, xlabel) -> None:
    """Agglomerates per class of their volume or area (shown in 10⁻³ of the unit of the column)."""
    agg = agg.assign(value=agg[column].astype(float) * 1e3)
    if "replica" not in agg:
        agg["replica"] = ""
    agg = agg[agg["dataset"].isin([d[0] for d in datasets])]
    edges = np.array(edges, float)
    if len(agg):
        lo, hi = agg["value"].min(), agg["value"].max()
        if not edges[0] <= lo <= hi < edges[-1]:
            raise ValueError(f"{column} outside the classes of the panel: {lo:g} to {hi:g}")
        edges = edges[np.searchsorted(edges, lo, side="right") - 1:np.searchsorted(edges, hi, side="right") + 1]
    rows, shown = [], []
    for name, label, colour in datasets:
        d = agg[agg["dataset"] == name]
        if not len(d):
            continue
        shown.append((name, f"{label} ({d['value'].median():.1f}; n = {len(d)})", colour))
        for rep, g in d.groupby("replica"):
            h = np.histogram(g["value"], edges)[0]
            rows += [{"dataset": name, "replica": rep, "bin": i, "percent": 100 * v / len(g)} for i, v in enumerate(h)]
    t = pd.DataFrame(rows, columns=["dataset", "replica", "bin", "percent"])
    _groups(ax, shown, t, "bin", list(range(len(edges) - 1)), "percent")
    many = len(edges) > 6
    ax.set_xticks(np.arange(len(edges)) - 0.5, [f"{e:,g}" for e in edges], rotation=40 if many else 0,
                  ha="right" if many else "center", rotation_mode="anchor")
    ax.set(xlim=(-0.5, len(edges) - 1.5), xlabel=xlabel, ylabel="Agglomerates (%)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)
    ax.legend(title="median", loc="upper right", handlelength=0.9)


def panel_coordination(ax, coordination) -> None:
    for k, (species, name, colour) in enumerate((("Qt", "Qt", QT_BOUND), ("Ft", "Ftn", FT_BOUND))):
        d = coordination[coordination["species"] == species]
        for b, g in d.groupby("n_bonds"):
            _bar(ax, b + (k - 0.5) * 0.4, g, "percent_of_bound", colour, 0.4)
        ax.bar([0], [0], color=colour, label=f"{name} bound")
    shown = coordination.loc[coordination["percent_of_bound"] >= 0.2, "n_bonds"]
    ax.set(xlim=(0.3, (shown.max() if len(shown) else 5) + 0.9), xlabel="Bonds per particle",
           ylabel="Bound particles (%)")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    no_minor_x(ax)
    ax.legend(loc="upper right")
