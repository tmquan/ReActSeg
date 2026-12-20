"""Sample an agent camera without burning annotations or reference IDs into pixels."""

import numpy as np
from scipy.ndimage import map_coordinates

from .camera import frame, section_sites
from .config import load_config

CHANNELS = ("intensity", "proposal", "valid")


def observe(roi, position_xyz_nm, *, proposal=None, config=None):
    """Return a CHW float32 section and its pixel-to-world map. No access to ROI.labels."""
    config = config or load_config("agent_observation")
    if config.segmentation.show_reference:
        raise ValueError("reference segmentations are not agent observations")
    return sample_plane(roi, position_xyz_nm, proposal, config)


def sample_plane(roi, position_xyz_nm, mask, config):
    """Shared intensity and nearest-membership sampling for human and agent cameras."""
    if roi.grid is None or config.coordinates.display_space != "physical":
        raise ValueError("observation sampling requires a physical grid")
    position = np.asarray(position_xyz_nm, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("expected a finite XYZ camera position")
    if mask is not None and (mask.shape != roi.raw.shape or mask.dtype != bool):
        raise ValueError("the current proposal must be a boolean mask on the ROI grid")

    _, right, down, forward, scale, _ = frame(roi.grid, config)
    h, w = config.renderer.height, config.renderer.width
    dx, dy = right * scale, down * scale
    first = position - ((w - 1) * dx + (h - 1) * dy) / 2
    if config.renderer.backend == "newton":
        zyx, valid = section_sites(
            roi.grid, position, (h, w), dx, dy, forward, config.renderer.device
        )
    elif config.renderer.backend == "numpy":
        xyz = first + np.arange(w)[:, None] * dx + np.arange(h)[:, None, None] * dy
        zyx = roi.grid.index(xyz)
        valid = ((zyx >= -0.5) & (zyx < np.array(roi.raw.shape) - 0.5)).all(-1)
    else:
        raise ValueError("the standalone Warp marcher is for volumes, not section cameras")
    if config.volume.clip_plane is not None:
        *normal, offset = config.volume.clip_plane
        valid &= roi.grid.centers(zyx) @ normal >= offset

    image = np.zeros((len(CHANNELS), h, w), dtype=np.float32)
    order = 1 if config.volume.interpolation == "trilinear" else 0
    image[0, valid] = map_coordinates(
        roi.voxvalue(config.volume.intensity_window), zyx[valid].T, order=order, mode="nearest"
    )
    if mask is not None:
        nearest = np.floor(zyx[valid] + 0.5).astype(int)
        image[1, valid] = mask[tuple(nearest.T)]
    image[2] = valid
    transform = {
        "channels": CHANNELS,
        "position_xyz_nm": position.tolist(),
        "first_center_xyz_nm": first.tolist(),
        "column_xyz_nm": dx.tolist(),
        "row_xyz_nm": dy.tolist(),
        "forward_xyz": forward.tolist(),
    }
    return image, transform


def model_views(roi, position_xyz_nm, *, config=None):
    """Label-free visual inputs before any model-specific tokenization or resizing."""
    config = config or load_config("agent_observation")
    position = np.asarray(position_xyz_nm, float)
    if roi.grid is None or position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("expected a calibrated ROI and a finite XYZ position")
    relative = (position - roi.grid.origin_xyz_nm) / roi.grid.extent_nm
    if np.any(relative < 0) or np.any(relative >= 1):
        raise ValueError("the prompt must lie inside the ROI")
    z, y, x = np.floor(roi.grid.index(position) + 0.5).astype(int)
    images = []
    for plane in ("xy", "xz", "yz"):
        camera = config.camera.model_copy(update={"orientation": plane})
        tensor, _ = observe(roi, position, config=config.model_copy(update={"camera": camera}))
        images.append(np.repeat(np.rint(255 * tensor[0]).astype(np.uint8)[..., None], 3, axis=2))
    return {
        "cosmos.rgb": np.concatenate(images, axis=1),
        "gr00t.views": np.stack(images),
        "gr00t.pose_xyz": relative.astype(np.float32),
        "microsam2.image": roi.raw[z].copy(),
        "microsam2.section": int(z),
        "microsam2.prompt_xy": np.array([x, y], dtype=np.int64),
    }
