"""Nature figure style, the same as qtft.figures (Arial with mathtext, 6 pt, minor ticks, no grid, 45 × 40 mm
publication panels at fixed margins, PDF + SVG + PNG). Copied, not imported: this package never imports qtft.

Use `with style():` around figure code, `panel()` for one publication panel and `save(fig, stem)` to write
the three formats. Colours: the experiment in black, the simulation runs in RUN_COLORS order.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

MM = 1 / 25.4
SINGLE, ONE_HALF, DOUBLE, MAX_HEIGHT = 89 * MM, 120 * MM, 183 * MM, 170 * MM
TEXT_PT = 6

BASE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.default": "regular",
    "mathtext.sf": "Arial", "mathtext.cal": "Arial",   # unused, but loaded with "custom" (default 'cursive': warning)
    "axes.grid": False, "xtick.minor.visible": True, "ytick.minor.visible": True,
}
STYLE = BASE_STYLE | {
    "font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "axes.titlesize": TEXT_PT, "axes.titleweight": "normal",
    "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT, "legend.fontsize": TEXT_PT,
    "axes.linewidth": 0.5, "lines.linewidth": 1.0,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.frameon": False,
    "axes.formatter.use_mathtext": True, "axes.formatter.useoffset": False,
    "axes.formatter.limits": (-2, 4),
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
}

# publication panel: 45 x 40 mm, axes box at fixed margins so that panels line up side by side
PANEL_SIZE = (45 * MM, 40 * MM)
PANEL_MARGINS = {"left": 9.5 * MM, "bottom": 8 * MM, "right": 2 * MM, "top": 2 * MM}
GUIDE_LW = 0.5                                       # thin guide lines: references, peaks, fits
BAND_ALPHA = 0.25

EXPERIMENT_COLOR = "#000000"                         # the experiment in every figure
# simulation runs: the Okabe–Ito colours (distinct from black also in small dots, safe for colour-blind readers):
# blue, vermillion, bluish green, reddish purple, orange, sky blue, yellow
RUN_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]
FORMATS = ("pdf", "svg", "png")


def run_color(i: int) -> str:
    """Colour of the i-th simulation run (cycled)."""
    return RUN_COLORS[i % len(RUN_COLORS)]


def check_font() -> None:
    """Warn if matplotlib has no Arial (figures then use the fallback font)."""
    try:
        font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        with plt.rc_context(BASE_STYLE):
            used = Path(font_manager.findfont(font_manager.FontProperties(family=["sans-serif"]))).stem
        warnings.warn(f"Arial not found by matplotlib: the figures use {used}", stacklevel=2)


@contextmanager
def style():
    """Figure code inside uses the Nature style."""
    with plt.rc_context(STYLE):
        yield


def figure(width: float, height: float):
    """A constrained-layout figure of width × height (inches; use MM)."""
    return plt.figure(figsize=(width, height), layout="constrained")


def panel():
    """One 45 × 40 mm publication panel with its axes at the fixed margins: (fig, ax)."""
    fig = plt.figure(figsize=PANEL_SIZE)
    w, h = PANEL_SIZE
    m = PANEL_MARGINS
    ax = fig.add_axes((m["left"] / w, m["bottom"] / h, 1 - (m["left"] + m["right"]) / w,
                       1 - (m["bottom"] + m["top"]) / h))
    return fig, ax


def save(fig, stem: str | Path, formats=FORMATS) -> list[Path]:
    """Write fig to stem.pdf / .svg / .png (folders created); returns the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300)
        paths.append(p)
    return paths
