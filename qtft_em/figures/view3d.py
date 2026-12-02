"""3D views for the reports: the whole EM volume and the whole simulation box, every Qt a shaded sphere at its centre,
coloured by agglomerate (grey: not in an agglomerate), rendered as an image (spheres.py, orthographic, back to front,
no screen needed).

All panels of a page share one scale (nm per point), so the EM volume and the simulation box can be compared by
eye. In the simulation box, the virtual FIB-SEM volume of the comparison is outlined.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from ..style import MM

A4 = (210 * MM, 297 * MM)

GREY = (0.78, 0.78, 0.78)
PALETTE = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
ELEV, AZIM = 22, -58                  # view angle of every panel


@dataclass
class Scene:
    """One 3D panel: Qt centres (z, y, x, nm, in [0, volume]), agglomerate per Qt (0 = none), radius per Qt or one
    radius, the volume (z, y, x, nm) and optionally windows to outline [(offset_zyx, size_zyx)]."""
    title: str
    points: np.ndarray
    agglomerate: np.ndarray
    radius_nm: np.ndarray | float
    volume_nm: np.ndarray
    windows: list = field(default_factory=list)


def _colours(agg):
    """Colour per Qt: agglomerate k → palette (largest first, by label order), others grey."""
    agg = np.asarray(agg, int)
    out = np.tile(GREY, (len(agg), 1))
    for i, a in enumerate(sorted(set(agg[agg > 0]))):
        out[agg == a] = to_rgb(PALETTE[i % len(PALETTE)])
    return out


def _box_edges(ax, lo, hi, **kw):
    """The 12 edges of the box [lo, hi] (x, y, z order)."""
    for a in range(3):
        for c in product(*[(lo[i], hi[i]) for i in range(3) if i != a]):
            p, q = list(c), list(c)
            p.insert(a, lo[a])
            q.insert(a, hi[a])
            ax.plot(*zip(p, q), **kw)


def centre_window(points, box_nm, offset_nm, size_nm):
    """A periodic box shown with the window in its centre: the positions shifted (and wrapped) by the same vector,
    which changes nothing in a periodic box. Returns (points, offset of the window in the shown box), z y x nm."""
    box, off, size = (np.asarray(v, float) for v in (box_nm, offset_nm, size_nm))
    new_off = (box - size) / 2
    return np.mod(np.asarray(points, float) - off + new_off, box), new_off


RENDER_DPI = 400                     # resolution of the sphere images (pixels per inch of the page)


def _edges(view, vol):
    """The 12 box edges [0, vol] (x y z) in plane coordinates: (the three at the farthest corner, the others)."""
    corners = np.array(list(product(*[(0.0, v) for v in vol])))
    uv, depth = view.plane(corners), view.depth(corners)
    far = int(np.argmax(depth))
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.count_nonzero(corners[a] != corners[b]) == 1]
    seg = lambda ab: uv[list(ab)]                                                       # noqa: E731
    return [seg(p) for p in pairs if far in p], [seg(p) for p in pairs if far not in p]


def _draw(ax, sc: Scene, view, um_per_inch: float, size_in):
    """One scene: shaded spheres (spheres.draw) in the box, all panels at um_per_inch."""
    from matplotlib.collections import LineCollection
    from . import spheres
    xyz = np.asarray(sc.points, float).reshape(-1, 3)[:, ::-1] / 1000.0          # µm, x y z
    vol = np.asarray(sc.volume_nm, float)[::-1] / 1000.0
    r = np.broadcast_to(np.asarray(sc.radius_nm, float), (len(xyz),)) / 1000.0
    hidden, front = _edges(view, vol)
    ax.add_collection(LineCollection(hidden, colors="0.6", linewidths=0.4, zorder=1))
    spheres.draw(ax, view.plane(xyz), r, _colours(sc.agglomerate), view.depth(xyz), RENDER_DPI / um_per_inch)
    ax.add_collection(LineCollection(front, colors="0.25", linewidths=0.4, zorder=3))
    for off, size in sc.windows:
        lo = np.asarray(off, float)[::-1] / 1000.0
        h, f = _edges(view, np.asarray(size, float)[::-1] / 1000.0)
        ax.add_collection(LineCollection([s + view.plane(lo) for s in h + f], colors="#c0392b", linewidths=0.6,
                                         linestyles="--", zorder=4))
    corners = view.plane(np.array(list(product(*[(0.0, v) for v in vol]))))
    cu, cv = (corners.min(0) + corners.max(0)) / 2
    ax.set_xlim(cu - size_in[0] * um_per_inch / 2, cu + size_in[0] * um_per_inch / 2)
    ax.set_ylim(cv - size_in[1] * um_per_inch / 2, cv + size_in[1] * um_per_inch / 2)
    ax.set_axis_off()
    ax.set_title(sc.title, fontsize=7, loc="left")


def cube_page(scenes: list[Scene], title: str, caption: str):
    """A4 page with the scenes one below the other (two columns from four scenes), all at one scale."""
    from .spheres import View
    n = len(scenes)
    if not n:
        return None
    cols = 1 if n <= 3 else 2
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.965, title, fontsize=9, weight="bold", va="top")
    top, bottom = 0.94, 0.10
    h = (top - bottom) / rows
    w = 0.92 / cols
    view = View(ELEV, AZIM)
    size_in = (w * A4[0] * 0.96, (h - 0.03) * A4[1])
    extents = []
    for sc in scenes:
        vol = np.asarray(sc.volume_nm, float)[::-1] / 1000.0
        uv = view.plane(np.array(list(product(*[(0.0, v) for v in vol]))))
        extents.append(np.ptp(uv, axis=0))
    um_per_inch = 1.04 * max(max(e[0] / size_in[0], e[1] / size_in[1]) for e in extents)
    for k, sc in enumerate(scenes):
        r, c = divmod(k, cols)
        ax = fig.add_axes((0.04 + c * w, top - (r + 1) * h, w * 0.96, h - 0.03))
        _draw(ax, sc, view, um_per_inch, size_in)
    fig.text(0.08, bottom - 0.01, caption, fontsize=6, va="top", wrap=True)
    return fig


# ------------------------------------------------------------------------------------------------ scenes
def caption(radius: str, link_nm: float, min_qt: int, n_panels: int, simulation: str = "") -> str:
    """Caption of a 3D page; simulation: what to say about the simulation panels ("" = none)."""
    text = (f"Every Qt as a sphere at its centre ({radius}), coloured by agglomerate (linked groups, centres ≤ "
            f"{link_nm:g} nm apart, ≥ {min_qt} Qt), grey: not in an agglomerate.")
    if n_panels > 1:
        text += " Colours are not matched between panels; all panels at the same scale."
    return text + (" " + simulation if simulation else "")


SIM_TEXT = ("Simulation: the whole box of its first replica at the comparison frame, agglomerates with links across "
            "the periodic faces")


def _size_text(volume_nm) -> str:
    return " × ".join(f"{v / 1000:.1f}" for v in volume_nm) + " µm (z × y × x)"


def em_scene(cages, volume_nm, title: str) -> Scene:
    """The experiment from a reference cages.csv: included cages, their agglomerate, equivalent radius."""
    c = cages[cages["included"].astype(bool)]
    return Scene(f"{title}: whole imaged volume, {_size_text(volume_nm)}", c[["z_nm", "y_nm", "x_nm"]].to_numpy(),
                 c["agglomerate"].fillna(0).to_numpy(int), c["equiv_diam_nm"].to_numpy() / 2, volume_nm)


def sim_scene(sim, label: str, link_nm: float, min_qt: int, window=None) -> Scene:
    """The whole box of the first replica of a run (simulation.SimRun); window = (offset, size) of its virtual
    FIB-SEM volume, shown in the centre of the (periodic) box."""
    from ..agglomerates import linked_groups
    rep = sim.replicas[0]
    P = sim.positions(rep)
    box = np.asarray(sim.box_zyx, float)
    agg = linked_groups(P, link_nm, min_qt, box=box if sim.periodic else None)["agglomerate"].to_numpy()
    windows = []
    if window is not None:
        off, size = window
        if sim.periodic:
            P, off = centre_window(P, box, off, size)
        windows = [(off, size)]
    return Scene(f"{label}: whole box ({rep}), {_size_text(box)}", P, agg, sim.radius_nm, box, windows)
