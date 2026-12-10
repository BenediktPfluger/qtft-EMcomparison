"""Ray-cast picture of the segmented particles inside an imaged box, z upward (numpy and scipy only).

The renderer of the manuscript's FIB-SEM figures (its 02_code/render_volume.py), so that experiment and simulation look
alike. Added here: a box without image data (faces None, the simulation) gets plain grey walls.
"""
import numpy as np
from scipy import ndimage as ndi


WALL_GREY = 225


class Renderer:
    def __init__(self, volume_voxels_zyx, voxel_nm, volume_downsample, azimuth_deg, elevation_deg):
        nz, ny, nx = volume_voxels_zyx
        self.box = np.array([nx, ny, nz]) * voxel_nm / 1000  # x, y, z (um)
        self.step = voxel_nm * volume_downsample / 1000
        self.ds = volume_downsample
        self.az, self.el = azimuth_deg, elevation_deg

    def camera(self):
        a, e = np.radians(self.az), np.radians(self.el)
        to_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
        return right, up, -to_camera

    def project(self, points):
        """(x, y, z) in um -> screen coordinates (u, v); z (depth from the first slice) is the upward world axis."""
        right, up, _ = self.camera()
        world = np.atleast_2d(points).astype(float)
        return world @ right, world @ up

    def extent(self):
        b = self.box
        u, v = self.project(np.array([[i, j, k] for i in (0, b[0]) for j in (0, b[1]) for k in (0, b[2])]))
        return u.min(), u.max(), v.min(), v.max()

    def render(self, count, number, colours, faces, width):
        """count/number: downsampled label volume (z, y, x); colours: RGB per particle; faces: floor (z first),
        back (y last) and left (x first) raw images, or None (grey walls); width: image width in pixels."""
        if faces is None:
            faces = dict.fromkeys(("floor", "back", "left"), np.full((4, 4), WALL_GREY, np.uint8))
        BOX, STEP = self.box, self.step
        right, up, direction = self.camera()
        extent = self.extent()
        pixel = (extent[1] - extent[0]) / width
        height = int(round((extent[3] - extent[2]) / pixel))
        uu, vv = np.meshgrid(extent[0] + (np.arange(width) + 0.5) * pixel,
                             extent[3] - (np.arange(height) + 0.5) * pixel)
        origin = (uu.ravel()[:, None] * right + vv.ravel()[:, None] * up).astype(np.float32)
        d = direction.astype(np.float32)
        low, high = (0 - origin) / d, (BOX.astype(np.float32) - origin) / d
        enter = np.minimum(low, high).max(1)
        leave = np.maximum(low, high).min(1)
        inside = leave > enter

        field = ndi.gaussian_filter(count.astype(np.float32) / self.ds ** 3, 0.6)
        filled = number.copy()
        for _ in range(2):  # let surface samples just outside a block still find their particle number
            filled = np.where(filled > 0, filled, ndi.grey_dilation(filled, size=3))

        def sample(points, volume, order):
            index = np.stack([points[:, 2] / STEP - 0.5, points[:, 1] / STEP - 0.5, points[:, 0] / STEP - 0.5])
            return ndi.map_coordinates(volume, index, order=order, mode='constant', output=np.float32)

        image = np.ones((height * width, 3), np.float32)
        active = np.flatnonzero(inside)
        t = enter[active] + 1e-4
        hit_index, hit_t = [], []
        dt = STEP * 0.6
        while active.size:
            value = sample(origin[active] + t[:, None] * d, field, 1)
            hit = value > 0.5
            if hit.any():
                hit_index.append(active[hit])
                hit_t.append(t[hit])
            keep = (~hit) & (t + dt < leave[active])
            active, t = active[keep], t[keep] + dt

        # background: the raw image on the far face where the ray leaves the box. Face images are stored with row 0 =
        # y 0 (floor, z 0 = first slice) or z 0 (back, left), so z 0 lies on the bottom edge of the back and left
        # faces, next to the floor.
        pixels = np.flatnonzero(inside)
        point = origin[pixels] + leave[pixels, None] * d
        for key, mask, a, b in (('floor', point[:, 2] < 1e-3, (point[:, 0], BOX[0]), (point[:, 1], BOX[1])),
                                ('back', point[:, 1] > BOX[1] - 1e-3, (point[:, 0], BOX[0]), (point[:, 2], BOX[2])),
                                ('left', point[:, 0] < 1e-3, (point[:, 1], BOX[1]), (point[:, 2], BOX[2]))):
            face = faces[key].astype(np.float32) / 255
            col = a[0][mask] / a[1] * face.shape[1] - 0.5
            row = b[0][mask] / b[1] * face.shape[0] - 0.5
            grey = ndi.map_coordinates(face, np.stack([row, col]), order=1, mode='nearest')
            shade = {'floor': 0.92, 'back': 1.0, 'left': 0.84}[key]
            image[pixels[mask]] = ((0.25 + 0.75 * grey) * shade)[:, None]

        if not hit_index:                                   # no particle in the box
            return (np.clip(image, 0, 1).reshape(height, width, 3) * 255).round().astype(np.uint8), extent
        index = np.concatenate(hit_index)
        t = np.concatenate(hit_t)
        lo, hi = t - dt, t.copy()
        for _ in range(4):
            mid = (lo + hi) / 2
            above = sample(origin[index] + mid[:, None] * d, field, 1) > 0.5
            hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
        surface = origin[index] + hi[:, None] * d
        gradient = np.empty((len(index), 3), np.float32)
        for axis in range(3):
            offset = np.zeros(3, np.float32)
            offset[axis] = STEP
            gradient[:, axis] = sample(surface + offset, field, 1) - sample(surface - offset, field, 1)
        normal = -gradient / (np.linalg.norm(gradient, axis=1, keepdims=True) + 1e-9)
        light = -direction + 0.5 * up - 0.35 * right
        light = (light / np.linalg.norm(light)).astype(np.float32)
        shade = 0.42 + 0.58 * np.clip(normal @ light, 0, 1)
        particle = sample(surface + 0.7 * STEP * d, filled.astype(np.float32), 0).astype(int)
        missing = particle == 0
        particle[missing] = sample(surface[missing], filled.astype(np.float32), 0).astype(int)
        rgb = np.where((particle > 0)[:, None], colours[np.maximum(particle - 1, 0)], 0.5)
        image[index] = rgb * shade[:, None]
        return (np.clip(image, 0, 1).reshape(height, width, 3) * 255).round().astype(np.uint8), extent
