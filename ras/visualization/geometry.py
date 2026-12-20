"""One coordinate contract: index ZYX, physical XYZ nm, scene XYZ µm."""

from colorsys import hsv_to_rgb
from dataclasses import dataclass
from operator import index

import numpy as np


NM_PER_SCENE_UNIT = 1000.0


def to_scene(xyz_nm):
    return np.asarray(xyz_nm, dtype=float) / NM_PER_SCENE_UNIT


def from_scene(xyz_um):
    return np.asarray(xyz_um, dtype=float) * NM_PER_SCENE_UNIT


def color_rgb(instance_id):
    """Stable categorical RGB, including IDs above the exact range of float64."""
    key = index(instance_id)
    if not 0 <= key < 2**64:
        raise ValueError("expected a uint64 instance ID")
    if key == 0:
        return (0, 0, 0)
    hue = ((key * 11400714819323198485) % 2**64) / 2**64
    return tuple(round(255 * c) for c in hsv_to_rgb(hue, 0.65, 0.96))


def triplet(value, *, minimum=0):
    if len(value) != 3 or any(isinstance(n, (bool, np.bool_)) for n in value):
        raise ValueError("expected three integer coordinates")
    result = tuple(map(index, value))
    if min(result) < minimum:
        raise ValueError(f"all three coordinates must be >= {minimum}")
    return result


def shape_for_fov(fov_nm, spacing_xyz_nm):
    """Return an exact ZYX crop; do not silently round a non-integral FOV."""
    spacing = np.asarray(spacing_xyz_nm, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("expected positive finite spacing in XYZ nm")
    n = np.broadcast_to(fov_nm, (3,)) / spacing
    if not np.isfinite(n).all() or not np.allclose(n, np.rint(n), atol=1e-8, rtol=0):
        raise ValueError("field of view is not a whole number of voxels")
    return triplet(np.rint(n[::-1]).astype(int), minimum=1)


@dataclass(frozen=True, eq=False)
class Grid:
    """The origin is the lower corner, not the centre of the first voxel."""

    shape_zyx: tuple[int, int, int]
    spacing_xyz_nm: np.ndarray
    origin_xyz_nm: np.ndarray = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "shape_zyx", triplet(self.shape_zyx, minimum=1))
        for name in ("spacing_xyz_nm", "origin_xyz_nm"):
            vector = np.array(getattr(self, name), dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{name} must contain three finite XYZ coordinates")
            vector.flags.writeable = False
            object.__setattr__(self, name, vector)
        if (self.spacing_xyz_nm <= 0).any():
            raise ValueError("voxel spacing must be positive")

    @property
    def extent_nm(self):
        return self.spacing_xyz_nm * self.shape_zyx[::-1]

    @property
    def bounds_nm(self):
        return np.stack((self.origin_xyz_nm, self.origin_xyz_nm + self.extent_nm))

    @property
    def voxel_volume_nm3(self):
        return float(self.spacing_xyz_nm.prod())

    def centers(self, zyx):
        """Continuous ZYX centre index to XYZ nm, including fractional indices."""
        return self.origin_xyz_nm + (np.asarray(zyx)[..., ::-1] + 0.5) * self.spacing_xyz_nm

    def index(self, xyz_nm):
        """XYZ nm to continuous ZYX centre index. Never clips to the ROI."""
        return ((np.asarray(xyz_nm) - self.origin_xyz_nm) / self.spacing_xyz_nm - 0.5)[..., ::-1]

    def box_nm(self, mask):
        if mask.shape != self.shape_zyx or not mask.any():
            raise ValueError("expected a nonempty mask matching this grid")
        axes = np.nonzero(mask)
        corners = np.array([[a.min() for a in axes], [a.max() + 1 for a in axes]])
        return self.centers(corners - 0.5)
