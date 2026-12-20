"""A bounded pair of original EM values and exact integer instance labels."""

from dataclasses import dataclass, field
from operator import index

import numpy as np

from .geometry import Grid, triplet


def slices(start, size, shape):
    start = triplet(start)
    size = triplet(size, minimum=1)
    region = tuple(slice(a, a + n) for a, n in zip(start, size))
    if any(s.stop > n for s, n in zip(region, shape)):
        raise ValueError(f"crop {start} + {size} outside {shape}")
    return region


@dataclass(frozen=True)
class ROI:
    name: str
    raw: np.ndarray
    labels: np.ndarray | None
    grid: Grid | None
    window: tuple[float, float] | None = None
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.raw.ndim != 3 or not self.raw.size or self.raw.dtype.kind not in "iuf":
            raise ValueError("RAWVALUE must be a non-empty real ZYX volume")
        if self.grid is not None and self.raw.shape != self.grid.shape_zyx:
            raise ValueError("grid does not describe this ROI")
        if self.labels is not None and (
            self.labels.shape != self.raw.shape or self.labels.dtype.kind not in "iu"
        ):
            raise ValueError("expected co-registered integer instance labels")
        if self.window is not None:
            low, high = self.window
        elif self.raw.dtype.kind in "iu":
            limits = np.iinfo(self.raw.dtype)
            low, high = limits.min, limits.max
        else:
            low, high = float(self.raw.min()), float(self.raw.max())
            if low == high:
                high = low + 1
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("invalid intensity window")
        object.__setattr__(self, "window", (float(low), float(high)))

    def voxvalue(self, window="metadata"):
        """Create a separate clipped float32 field, never modify the raw array."""
        if window is None or (isinstance(window, str) and window == "metadata"):
            window = self.window
        low, high = window
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("window limits must be finite and increasing")
        values = self.raw.astype(np.float32)
        values -= low
        values /= high - low
        return np.clip(values, 0, 1, out=values)

    @property
    def ignore(self):
        if self.labels is None:
            raise ValueError("no segmentation in this crop")
        ignore = self.labels < 0
        if self.name.upper().startswith("CREMI") or self.provenance.get("dataset") == "CREMI3D":
            # CREMI void is uint64(-1) in original files, -1 in signed repacks.
            ignore |= self.labels == 0
            if self.labels.dtype.type is np.uint64:
                ignore |= self.labels == np.iinfo(np.uint64).max
        return ignore

    @property
    def instance_ids(self):
        """Largest first, with stable numeric tie-breaking and no float conversion."""
        valid = ~self.ignore & (self.labels != 0)
        ids, counts = np.unique(self.labels[valid], return_counts=True)
        return [int(i) for i in ids[np.argsort(-counts, kind="stable")]]

    def mask(self, ids):
        if self.labels is None:
            raise ValueError("no segmentation in this crop")
        ids = [index(ids)] if np.isscalar(ids) else list(map(index, ids))
        if not ids or min(ids) < 1 or max(ids) > np.iinfo(self.labels.dtype).max:
            raise ValueError("select positive instance identifiers in the source dtype")
        selected = np.asarray(ids, dtype=self.labels.dtype)
        return np.isin(self.labels, selected) & ~self.ignore

    def compact(self):
        """Return dense local indices and a lossless LUT, including background/void."""
        if self.labels is None:
            raise ValueError("no segmentation in this crop")
        original, indices = np.unique(self.labels, return_inverse=True)
        return indices.reshape(self.labels.shape).astype(np.uint32), original

    def crop(self, start_zyx, shape_zyx):
        region = slices(start_zyx, shape_zyx, self.raw.shape)
        grid = self.grid
        if grid is not None:
            corner = grid.origin_xyz_nm + grid.spacing_xyz_nm * start_zyx[::-1]
            grid = Grid(shape_zyx, grid.spacing_xyz_nm, corner)
        start = np.add(self.provenance.get("start_zyx", (0, 0, 0)), start_zyx).tolist()
        labels = None if self.labels is None else self.labels[region]
        return ROI(
            self.name,
            self.raw[region],
            labels,
            grid,
            self.window,
            {**self.provenance, "start_zyx": start},
        )
