"""Figures to files and the report PDF, for any figure list (name, title, caption, panel function) and datasets.

- `save_panels`: every figure as a 45 × 40 mm publication panel in out_dir/<name>/<name>.pdf/.svg/.png.
- `make_report`: one PDF on A4: a cover page (title, notes, table of key values per dataset), then the panels
  in a 3 × 3 grid per page with their captions below.

With several datasets the legend that only names them is taken out of every panel and drawn once: below the panels
on every report page, and as its own file out_dir/legend/legend.pdf/.svg/.png next to the panels. Legends with more
entries (fitted values such as D_f) stay in their panel.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from matplotlib.lines import Line2D

from .style import MM, save, style, panel

A4 = (210 * MM, 297 * MM)
GRID = (3, 3)


def _strip_dataset_legend(ax, ds) -> None:
    """Remove the legend of an axes if it only names the datasets (several datasets: drawn once elsewhere)."""
    leg = ax.get_legend()
    if leg is not None and len(ds) > 1 and {t.get_text() for t in leg.get_texts()} <= {d.label for d in ds}:
        leg.remove()


def _dataset_handles(ds):
    return [Line2D([], [], color=d.color, lw=1.2) for d in ds], [d.label for d in ds]


def save_panels(figures, ds, out_dir) -> list[Path]:
    """Each figure as its own publication panel (and, with several datasets, the legend as its own file);
    returns the PDF paths."""
    out = []
    with style():
        for name, _, _, func in figures:
            fig, ax = panel()
            func(ax, ds)
            _strip_dataset_legend(ax, ds)
            out.append(save(fig, Path(out_dir) / name / name)[0])
            plt.close(fig)
        if len(ds) > 1:
            fig = plt.figure(figsize=(90 * MM, (4 + 3.2 * len(ds)) * MM))
            fig.legend(*_dataset_handles(ds), loc="center", frameon=False)
            out.append(save(fig, Path(out_dir) / "legend" / "legend")[0])
            plt.close(fig)
    return out


def _fmt(v, fmt):
    """A value of the cover table: '–' for missing, ranges joined with '–'; an integer format ('d') prints a whole
    float as an integer and any other float with 'g' (never an error)."""
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (list, tuple)):
        return "–".join(_fmt(x, fmt) for x in v)
    if not isinstance(v, (int, float, np.floating, np.integer)) or isinstance(v, bool):
        return str(v)
    if fmt.endswith("d"):
        return format(int(v), fmt) if float(v).is_integer() else format(float(v), "g")
    return format(v, fmt)


def _emit(pdf, fig, png_dir, k):
    pdf.savefig(fig)
    if png_dir is not None:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(png_dir) / f"page_{k:02d}.png", dpi=110)
    plt.close(fig)


def _cover(pdf, title, notes, ds, key_rows, png_dir=None):
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.95, title, fontsize=11, weight="bold", va="top")
    y = 0.92
    for line in notes:
        fig.text(0.08, y, line, fontsize=7, va="top", wrap=True)
        y -= 0.018
    if key_rows:
        rows = [[label] + [_fmt(d.res["key_values"].get(k), fmt) for d in ds] for k, label, fmt in key_rows]
        ax = fig.add_axes((0.08, 0.05, 0.84, y - 0.07))
        ax.axis("off")
        tab = ax.table(cellText=rows, colLabels=["quantity"] + [d.label for d in ds], loc="upper left",
                       cellLoc="left", colLoc="left")
        tab.auto_set_font_size(False)
        tab.set_fontsize(6)
        tab.scale(1, 1.15)
        for (r, c), cell in tab.get_celld().items():
            cell.set_linewidth(0.3)
            if r == 0 and c > 0:
                cell.get_text().set_color(ds[c - 1].color)
    _emit(pdf, fig, png_dir, 1)


def report_name(mode: str) -> str:
    """File name of the report of a mode, e.g. report_neuron_sem.pdf (tells the reports apart side by side)."""
    return f"report_{mode}.pdf"


def make_report(path, title: str, notes, figures, ds, key_rows=(), png_dir=None, extra_pages=()) -> Path:
    """Report PDF: cover with key values, then the extra pages (functions returning an A4 figure, e.g. the 3D
    views), then all figures (3 × 3 per page) with captions. png_dir: also every page as a PNG there (quick look)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_page = GRID[0] * GRID[1]
    with style(), PdfPages(path) as pdf:
        _cover(pdf, title, notes, ds, key_rows, png_dir)
        page = 2
        for make_page in extra_pages:
            fig = make_page()
            if fig is not None:
                _emit(pdf, fig, png_dir, page)
                page += 1
        for p0 in range(0, len(figures), per_page):
            fig = plt.figure(figsize=A4)
            chunk = figures[p0:p0 + per_page]
            gs = fig.add_gridspec(GRID[0], GRID[1], left=0.08, right=0.97, top=0.96, bottom=0.40,
                                  hspace=0.55, wspace=0.45)
            captions = []
            for k, (name, ttl, cap, func) in enumerate(chunk):
                ax = fig.add_subplot(gs[k // GRID[1], k % GRID[1]])
                func(ax, ds)
                _strip_dataset_legend(ax, ds)
                letter = chr(ord("a") + k)
                ax.set_title(f"{letter}  {ttl}", loc="left", fontsize=6, weight="bold")
                captions.append(f"{letter}: {cap}")
            cap_top = 0.36
            if len(ds) > 1:
                fig.legend(*_dataset_handles(ds), loc="upper left", bbox_to_anchor=(0.08, 0.375),
                           ncol=min(len(ds), 4), frameon=False, fontsize=6)
                cap_top = 0.36 - 0.012 * ((len(ds) + 3) // 4)
            fig.text(0.08, cap_top, "\n".join(captions), fontsize=6, va="top", wrap=True,
                     transform=fig.transFigure)
            _emit(pdf, fig, png_dir, page + p0 // per_page)
    return path
