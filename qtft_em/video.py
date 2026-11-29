"""Video of a FIB-SEM volume: raw EM on top, coloured segmentation below, stepping through z (mp4).

Ported from the HEK pipeline (notebook 03_fibsem_media, section 2). A fixed random colour per label keeps every
cage (or agglomerate) the same colour in all slices; the z counter shows the absolute slice and its depth in nm;
a scale bar sits in the raw panel. Uses the ffmpeg of the conda env (or imageio-ffmpeg if installed).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle


def ffmpeg_path() -> str:
    """The ffmpeg binary: the conda env's, then PATH, then imageio-ffmpeg."""
    for cand in (Path(sys.prefix) / "bin" / "ffmpeg", shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return str(cand)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:
        raise RuntimeError("no ffmpeg found: install it in the env (conda install ffmpeg)") from e


def color_lut(n_labels: int, seed: int = 0) -> np.ndarray:
    """Random RGB colour per label 0..n (0 = black background)."""
    lut = np.random.default_rng(seed).random((n_labels + 1, 3))
    lut[0] = 0.0
    return lut


def _range(r, n):
    if r is None:
        return 0, n
    a, b = max(0, int(r[0])), min(n, int(r[1]))
    if b <= a:
        raise ValueError(f"empty range {r} for size {n}")
    return a, b


def range_tag(zr, yr, xr) -> str:
    """File-name tag such as z1-400_y0-783_x0-1500."""
    return f"z{zr[0]}-{zr[1]}_y{yr[0]}-{yr[1]}_x{xr[0]}-{xr[1]}"


def raw_vs_segmentation(raw, labels, out_path, voxel_nm=(4.0, 4.0, 4.0), z_range=None, y_range=None,
                        x_range=None, z_step: int = 1, fps: int = 15, dpi: int = 120, seed: int = 0,
                        seg_title: str = "Segmentation", raw_title: str = "FIB-SEM", scalebar_nm: float = 1000,
                        scalebar_height_nm: float = 100, contrast=None, width_in: float = 6.0) -> Path:
    """Write the two-panel mp4 of raw[z, y, x] and labels[z, y, x] (same shape) for the chosen sub-volume.

    contrast: (vmin, vmax) of the raw panel; default: min and max of the sub-volume.
    """
    if raw.shape != labels.shape:
        raise ValueError(f"raw {raw.shape} and labels {labels.shape} differ")
    (z0, z1), (y0, y1), (x0, x1) = (_range(r, n) for r, n in zip((z_range, y_range, x_range), labels.shape))
    raw_v = raw[z0:z1, y0:y1, x0:x1]
    lab_v = labels[z0:z1, y0:y1, x0:x1]
    lut = color_lut(int(labels.max()), seed)
    lo, hi = contrast if contrast is not None else (float(raw_v.min()), float(raw_v.max()))
    Zn, Yn, Xn = lab_v.shape

    header = 0.35
    fig_h = width_in * Yn / Xn * 2 + header
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(width_in, fig_h))
    im_top = ax_top.imshow(raw_v[0], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    im_bot = ax_bot.imshow(lut[lab_v[0]], interpolation="nearest")
    for ax, t in ((ax_top, raw_title), (ax_bot, seg_title)):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.01, 0.99, t, transform=ax.transAxes, color="white", ha="left", va="top", fontsize=12)
    bar_w, bar_h = scalebar_nm / voxel_nm[2], scalebar_height_nm / voxel_nm[1]
    if bar_w < Xn and bar_h < Yn:
        margin = 0.03 * Xn
        sx, sy = Xn - margin - bar_w, Yn - margin - bar_h
        ax_top.add_patch(Rectangle((sx, sy), bar_w, bar_h, facecolor="white", edgecolor="none", zorder=5))
        ax_top.text(sx + bar_w / 2, sy - 0.01 * Yn, f"{scalebar_nm:.0f} nm", color="white", ha="center",
                    va="bottom", fontsize=10, zorder=6)
    sup = fig.suptitle("", fontsize=11, y=0.995, va="top")
    fig.subplots_adjust(hspace=0.02, top=1 - header / fig_h, bottom=0.005, left=0.01, right=0.99)

    def update(z):
        im_top.set_data(raw_v[z])
        im_bot.set_data(lut[lab_v[z]])
        za = z0 + z
        sup.set_text(f"z = {za}  ({za * voxel_nm[0]:.0f} nm)")
        return im_top, im_bot, sup

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = range(0, Zn, z_step)
    with plt.rc_context({"animation.ffmpeg_path": ffmpeg_path()}):
        anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
        anim.save(str(out_path), writer=animation.FFMpegWriter(fps=fps, bitrate=4000), dpi=dpi)
    plt.close(fig)
    return out_path
