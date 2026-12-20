"""Orthographic direct volume rendering of normalized ZYX electron microscopy data."""

import numpy as np

from .camera import frame
from .config import load_config


def projection(values, mode, axis=0):
    """Collapse an array axis (0=Z, 1=Y, 2=X), without camera or transfer effects."""
    reduce = {"max": np.max, "min": np.min, "mean": np.mean}.get(mode)
    if reduce is None:
        raise ValueError("projection mode must be max, min or mean")
    if np.ndim(values) != 3:
        raise ValueError("expected a ZYX volume")
    return reduce(values, axis=axis)


def _rays(grid, config):
    """Clip once in physical space; pack XYZ centre indices and length for each ray."""
    origin, right, down, forward, pixel, depth = frame(grid, config)
    h, w = config.renderer.height, config.renderer.width
    # Subtract the dataset offset in float64 before working in the ROI's local frame.
    start = (
        origin
        - grid.origin_xyz_nm
        + np.arange(w)[:, None] * pixel * right
        + np.arange(h)[:, None, None] * pixel * down
    )

    def keep(offset, slope):
        # Intersect with offset + t * slope >= 0, including parallel rays.
        if slope > 0:
            np.maximum(near, -offset / slope, out=near)
        elif slope < 0:
            np.minimum(far, -offset / slope, out=far)
        else:
            far[offset < 0] = 0

    extent = grid.extent_nm
    if config.renderer.backend == "newton":
        from ._warp import newton_bounds

        near, far, clip_axes = newton_bounds(start, forward, depth, extent, config.renderer)
    else:
        near = np.zeros((h, w))
        far = np.full((h, w), depth)
        clip_axes = range(3)
    for k in clip_axes:
        keep(start[..., k], forward[k])
        keep(extent[k] - start[..., k], -forward[k])
    v = config.volume
    if v.clip_plane is not None:
        normal = np.asarray(v.clip_plane[:3])
        local_d = v.clip_plane[3] - grid.origin_xyz_nm @ normal
        keep(start @ normal - local_d, forward @ normal)

    pitch = grid.spacing_xyz_nm.min()
    rays = np.empty((h, w, 4))
    rays[..., 3] = np.maximum(far - near, 0) / pitch
    near[far <= near] = 0
    rays[..., :3] = (start + near[..., None] * forward) / grid.spacing_xyz_nm - 0.5
    direction = forward * pitch / grid.spacing_xyz_nm
    step = 1.0 if v.ray_step == "auto" else v.ray_step / pitch
    return rays, direction, float(step)


def _numpy(values, rays, direction, step, config):
    from scipy.ndimage import map_coordinates

    v = config.volume
    order = int(v.interpolation == "trilinear")
    knots = np.asarray(v.transfer).T
    flat = rays.reshape(-1, 4)
    gray = np.zeros(len(flat))
    trans = np.ones(len(flat))
    active = np.flatnonzero(flat[:, 3] > 0)
    i = 0
    while active.size:
        t = i * step
        length = np.minimum(step, flat[active, 3] - t)
        xyz = flat[active, :3] + (t + 0.5 * length[:, None]) * direction
        # Extend edge voxel centres only within the clipped box, never into empty space.
        sample = map_coordinates(
            values, xyz.T[::-1].astype(np.float32), order=order, mode="nearest"
        )
        survival = (1 - v.opacity * np.interp(sample, *knots)) ** length
        gray[active] += trans[active] * (1 - survival) * sample
        trans[active] *= survival
        i += 1
        active = active[(flat[active, 3] > i * step) & (trans[active] > 1e-6)]

    rgb = gray[:, None] + trans[:, None] * config.renderer.background
    return rgb.reshape(*rays.shape[:2], 3).astype(np.float32)


def raycast(values, grid, config=None):
    """Composite VOXVALUE in [0, 1] front to back, returning float32 H×W×3 RGB.

    Opacity × interpolated transfer multiplier is alpha over one minimum voxel
    pitch. This is also the automatic ray step. For each segment of length L nm,
    including the shortened last one, transmission is (1 - alpha)**(L / pitch).
    Sample colour is the unmodified grayscale intensity. Remaining transmission
    sees the configured background. The optional plane keeps world n·xyz_nm >= d.
    """
    config = load_config() if config is None else config
    if config.coordinates.display_space != "physical":
        raise ValueError("raycast requires physical display space")
    values = np.ascontiguousarray(values, dtype=np.float32)
    if values.shape != grid.shape_zyx:
        raise ValueError("expected a ZYX volume matching the grid shape")
    if not (values.min() >= 0 and values.max() <= 1):
        raise ValueError("expected finite VOXVALUE intensities in [0, 1]")

    if config.renderer.backend in ("newton", "warp"):
        from ._warp import render
    elif config.renderer.backend == "numpy":
        if config.renderer.device not in ("auto", "cpu"):
            raise ValueError("the NumPy renderer requires 'auto' or 'cpu'")
        render = _numpy
    else:
        raise ValueError(f"unknown volume renderer: {config.renderer.backend}")
    image = render(values, *_rays(grid, config), config)
    return np.clip(image, 0, 1, out=image)
