"""Figure sets of the modes (fibsem.py: both FIB-SEM modes, sem.py: neuronal SEM) and what they share."""

from __future__ import annotations

import numpy as np

PEAK_MIN_GAP = 0.07         # labels of peaks closer than this (axes fraction) are pushed apart


def peak_x(x, y) -> float | None:
    """Position of the maximum of a curve or histogram (y over x; bin centres for a histogram), None if empty."""
    y = np.asarray(y, float)
    if not np.isfinite(y).any() or np.nanmax(y) <= 0:
        return None
    return float(np.asarray(x, float)[np.nanargmax(y)])


def peak_labels(ax, peaks) -> None:
    """Write 'r = … nm' beside the peak of every dataset, vertical, at the top of the axes in the dataset colour (no
    line), as the old HEK notebook 06: with several peaks the leftmost label left of its peak, the others right of
    theirs; labels closer than PEAK_MIN_GAP are pushed apart. peaks: [(x, colour)]; call after the x limits."""
    peaks = sorted((x, c) for x, c in peaks if x is not None and np.isfinite(x))
    if not peaks:
        return
    lo, hi = ax.get_xlim()
    pad = 0.012                                          # label edge to peak (axes fraction)
    placed = []                                          # (centre of the label, ha)
    for k, (x, _) in enumerate(peaks):
        f = (x - lo) / (hi - lo)
        if k == 0 and len(peaks) > 1:
            placed.append((f - pad - PEAK_MIN_GAP / 2, f - pad))
        else:
            c = f + pad + PEAK_MIN_GAP / 2
            if placed:
                c = max(c, placed[-1][0] + PEAK_MIN_GAP)
            placed.append((c, None))
    for (x, colour), (c, _) in zip(peaks, placed):
        ax.text(min(c, 0.97), 0.97, f"$r$ = {x:.0f} nm", transform=ax.transAxes, rotation=90, ha="center",
                va="top", color=colour, fontsize=5)
