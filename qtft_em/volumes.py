"""Virtual FIB-SEM volumes: a window of the experiment's size cut from the simulation box.

An imaged FIB-SEM volume is finite: agglomerates at its border are cut. To compare like with like, the simulation is
seen through a window of the same size, with the same kind of border. Along each axis the window takes the size of
the experimental volume, but at most the box length (no periodic copies, which would count an agglomerate twice).
In a periodic box the window can sit anywhere (it wraps around the faces); with walls it lies inside the box.
Positions inside the window are returned in the window frame [0, size). Axes (z, y, x), nm. No file I/O.
"""

from __future__ import annotations

import numpy as np


def window_size(experiment_zyx, box_zyx) -> np.ndarray:
    """Size of the virtual volume: the experiment's size along each axis, at most the box length."""
    return np.minimum(np.asarray(experiment_zyx, float), np.asarray(box_zyx, float))


def random_offset(box_zyx, size_zyx, rng: np.random.Generator, periodic: bool) -> np.ndarray:
    """Lower corner of a window at a random position: anywhere in a periodic box, inside the box with walls."""
    box, size = np.asarray(box_zyx, float), np.asarray(size_zyx, float)
    return rng.random(3) * (box if periodic else np.maximum(box - size, 0.0))


def cut_window(points, box_zyx, size_zyx, offset_zyx, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Cages whose centre lies in the window [offset, offset + size) (modulo the box if periodic).

    Returns (mask over the input points, positions of the selected cages in the window frame)."""
    P = np.asarray(points, float)
    box, size, off = (np.asarray(v, float) for v in (box_zyx, size_zyx, offset_zyx))
    if (size > box + 1e-9).any():
        raise ValueError(f"window {size} larger than the box {box}")
    rel = np.mod(P - off, box) if periodic else P - off
    inside = ((rel >= 0) & (rel < size)).all(axis=1)
    return inside, rel[inside]
