"""Shaded spheres as an image (numpy, no screen needed), for the 3D views and the agglomerate close-ups.

Every sphere is one pre-shaded sprite (Lambert shading, a soft highlight towards the upper left, antialiased edge)
pasted back to front, the farthest ones slightly darker (depth cue). Orthographic projection along a fixed view
direction. The same renderer as qtft's animation (qtft/animation.py), here without the dependency on qtft.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from matplotlib.colors import to_rgb

DEPTH_CUE = 0.30                         # the farthest spheres are this much darker


@lru_cache(maxsize=8192)
def _sprite(rgb: tuple, radius_q: float) -> tuple[np.ndarray, np.ndarray]:
    """Shaded sphere of radius radius_q px: (rgb, alpha), odd size, centre in the middle."""
    r = max(radius_q, 0.5)
    half = math.ceil(r + 1)
    d = np.arange(-half, half + 1, dtype=np.float32)
    dx, dy = np.meshgrid(d, -d)                              # dy up
    alpha = np.clip(r + 0.5 - np.hypot(dx, dy), 0.0, 1.0)
    u, v = dx / r, dy / r
    nz = np.sqrt(np.clip(1.0 - u * u - v * v, 0.0, 1.0))
    light = np.array([-1.0, 1.0, 1.4]) / np.linalg.norm([-1.0, 1.0, 1.4])
    half_vec = (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1])
    lambert = np.clip(u * light[0] + v * light[1] + nz * light[2], 0.0, 1.0)
    spec = np.clip(u * half_vec[0] + v * half_vec[1] + nz * half_vec[2], 0.0, 1.0) ** 40
    base = np.asarray(rgb, np.float32)
    out = np.clip(base * (0.30 + 0.80 * lambert)[..., None] + 0.35 * spec[..., None], 0.0, 1.0)
    return out.astype(np.float32), alpha.astype(np.float32)


def render(shape: tuple[int, int], xy: np.ndarray, radius: np.ndarray, colours, depth: np.ndarray) -> np.ndarray:
    """RGBA image (rows, cols; row 0 at the top) of spheres at pixel positions xy (x right, y up from the lower left
    corner), pixel radii, colours (anything matplotlib takes, one per sphere) and depth in [0, 1] (1 = farthest:
    drawn first and darkest). The background stays transparent."""
    H, W = shape
    img = np.zeros((H, W, 4), np.float32)
    rgbs = [tuple(round(c, 3) for c in to_rgb(c)) for c in colours]
    for i in np.argsort(-np.asarray(depth), kind="stable"):
        rgb, alpha = _sprite(rgbs[i], round(float(radius[i]) * 4) / 4)
        half = alpha.shape[0] // 2
        col, row = int(round(xy[i, 0])), int(round(H - xy[i, 1]))
        r0, r1, c0, c1 = row - half, row + half + 1, col - half, col + half + 1
        if r1 <= 0 or c1 <= 0 or r0 >= H or c0 >= W:
            continue
        s = (slice(max(r0, 0) - r0, alpha.shape[0] - max(r1 - H, 0)),
             slice(max(c0, 0) - c0, alpha.shape[1] - max(c1 - W, 0)))
        a = alpha[s][..., None]
        target = img[max(r0, 0):min(r1, H), max(c0, 0):min(c1, W)]
        target[..., :3] = target[..., :3] * (1 - a) + rgb[s] * (1 - DEPTH_CUE * depth[i]) * a
        target[..., 3:] = target[..., 3:] * (1 - a) + a
    return img


class View:
    """Orthographic view from elevation / azimuth (degrees, as matplotlib's view_init) onto points given as x, y, z:
    plane coordinates (u right, v up, in the units of the points) and depth (larger = farther)."""

    def __init__(self, elev: float, azim: float):
        e, a = math.radians(elev), math.radians(azim)
        self.towards = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])  # to viewer
        self.right = np.array([-math.sin(a), math.cos(a), 0.0])
        self.up = np.cross(self.towards, self.right)

    def plane(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        return np.stack([xyz @ self.right, xyz @ self.up], axis=1)

    def depth(self, xyz) -> np.ndarray:
        return -(np.asarray(xyz, float).reshape(-1, 3) @ self.towards)


def draw(ax, uv, radius, colours, depth, px_per_unit: float, extent=None, zorder=2):
    """Render spheres at plane coordinates uv (radius in the same units) into ax as an image at px_per_unit, over
    extent (u0, u1, v0, v1; default: the spheres with a margin of the largest radius). Depth is normalised here.
    Returns the extent drawn."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    r = np.broadcast_to(np.asarray(radius, float), (len(uv),))
    if extent is None:
        m = float(r.max()) if len(r) else 0.0
        lo, hi = (uv.min(0) - m, uv.max(0) + m) if len(uv) else (np.zeros(2), np.ones(2))
        extent = (lo[0], hi[0], lo[1], hi[1])
    u0, u1, v0, v1 = extent
    W, H = max(1, int(math.ceil((u1 - u0) * px_per_unit))), max(1, int(math.ceil((v1 - v0) * px_per_unit)))
    d = np.asarray(depth, float)
    d = (d - d.min()) / (np.ptp(d) or 1.0) if len(d) else d
    xy = (uv - [u0, v0]) * px_per_unit
    img = render((H, W), xy, r * px_per_unit, colours, d)
    ax.imshow(img, extent=(u0, u0 + W / px_per_unit, v0, v0 + H / px_per_unit), origin="upper",
              interpolation="antialiased", zorder=zorder)
    return extent
