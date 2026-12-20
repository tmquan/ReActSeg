"""Read-only HDF5 inspection and bounded, chunk-aware hyperslabs."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .geometry import Grid, triplet
from .roi import ROI, slices

MAX_ROI_BYTES = 128 * 1024**2


def structure(path):
    """Inventory datasets and their storage, without indexing any dataset."""
    rows = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            rows.append((name, obj.shape, str(obj.dtype), obj.chunks, list(obj.attrs)))

    with h5py.File(path, "r") as file:
        file.visititems(visit)
    return rows


def _unique_vector(vectors, kind):
    if not vectors:
        return None
    first = np.asarray(vectors[0], dtype=float)
    if (
        first.shape != (3,)
        or not np.isfinite(first).all()
        or any(
            np.shape(v) != (3,) or not np.allclose(first, v, rtol=0, atol=1e-7) for v in vectors[1:]
        )
    ):
        raise ValueError(f"invalid or conflicting {kind} metadata")
    return tuple(map(float, first))


def _spacing(attrs, key):
    """Unqualified 'resolution' is ZYX nm only under the CREMI volume convention."""
    values = []
    for field in ("spacing", "resolution", "voxel_size"):
        for order in ("xyz", "zyx"):
            name = f"{field}_{order}_nm"
            if name in attrs:
                v = attrs[name]
                values.append(v if order == "xyz" else np.flip(v))
    if key.startswith("volumes/") and "resolution" in attrs:
        values.append(np.flip(attrs["resolution"]))
    return values


@dataclass(frozen=True)
class Volume:
    path: Path
    key: str
    shape_zyx: tuple
    dtype: np.dtype
    chunks: tuple | None
    spacing_xyz_nm: tuple | None
    origin_xyz_nm: tuple | None
    attrs: dict
    window: tuple | None
    original_ids: np.ndarray | None = None

    @property
    def bytes_per_voxel(self):
        return self.dtype.itemsize + (
            self.original_ids.itemsize if self.original_ids is not None else 0
        )

    def read(self, start_zyx, shape_zyx):
        """HDF5 decompresses only the chunks touched by this selection."""
        region = slices(start_zyx, shape_zyx, self.shape_zyx)
        if tuple(shape_zyx) == self.shape_zyx:
            raise ValueError("whole-source reads are disabled; request a smaller ROI")
        if math.prod(map(int, shape_zyx)) * self.bytes_per_voxel > MAX_ROI_BYTES:
            raise ValueError("ROI exceeds 128 MiB; split it into tiles")
        with h5py.File(self.path, "r") as file:
            ds = file[self.key]
            if ds.shape != self.shape_zyx or ds.dtype != self.dtype:
                raise ValueError("source changed since inspection")
            values = ds[region]
        if self.original_ids is None:
            return values
        if values.min() < 0 or values.max() >= len(self.original_ids):
            raise ValueError("compact label outside instance_original_ids")
        return self.original_ids[values]


def inspect_volume(path, key="main"):
    """Read explicit axis/unit metadata; do not infer resolution from a dataset name."""
    path = Path(path)
    key = key.lstrip("/")
    with h5py.File(path, "r") as file:
        ds = file[key]
        if ds.ndim != 3 or ds.dtype.kind not in "iuf":
            raise ValueError(f"{key} must be a numeric ZYX dataset")
        shape, dtype, chunks = ds.shape, ds.dtype, ds.chunks
        headers = [dict(file.attrs), dict(ds.attrs)]
        original_ids = None
        if key == "instance" and "instance_original_ids" in file:
            lut = file["instance_original_ids"]
            if (
                ds.dtype.kind not in "iu"
                or lut.ndim != 1
                or lut.dtype.kind != "u"
                or not 0 < lut.nbytes <= MAX_ROI_BYTES
            ):
                raise ValueError("expected a bounded unsigned instance_original_ids vector")
            original_ids = lut[:]
            if original_ids[0] != 0 or len(np.unique(original_ids)) != len(original_ids):
                raise ValueError("instance_original_ids must be one-to-one and preserve zero")
            original_ids.flags.writeable = False
    sidecar = Path(f"{path}.metadata.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text())
        if not isinstance(meta, dict) or not meta.get("source"):
            raise ValueError("metadata sidecar must identify its calibration source")
        headers.append(meta)
    spacing = _unique_vector([v for a in headers for v in _spacing(a, key)], "spacing")
    origin = _unique_vector([a["origin_xyz_nm"] for a in headers if "origin_xyz_nm" in a], "origin")
    if spacing is not None and min(spacing) <= 0:
        raise ValueError("voxel spacing must be positive")
    attrs = {k: v for h in headers for k, v in h.items()}
    for header in headers:
        for key_name in ("array_order", "axis_order"):
            order = header.get(key_name, "zyx")
            if isinstance(order, bytes):
                order = order.decode("ascii")
            if str(order).lower() != "zyx":
                raise ValueError("expected ZYX storage")
    if origin is None and spacing and "source_offset_zyx" in attrs:
        origin = tuple(np.multiply(triplet(attrs["source_offset_zyx"])[::-1], spacing))
    norm = Path(f"{path}.norm.json")
    window = attrs.get("intensity_window")
    if window is None and "intensity_norm_min" in attrs and "intensity_norm_max" in attrs:
        window = attrs["intensity_norm_min"], attrs["intensity_norm_max"]
    if norm.is_file():
        levels = json.loads(norm.read_text())
        window = levels["min"], levels["max"]
    return Volume(path, key, shape, dtype, chunks, spacing, origin, attrs, window, original_ids)


@dataclass(frozen=True)
class Source:
    name: str
    raw: Volume
    labels: Volume | None = None
    corrected: Volume | None = None

    def __post_init__(self):
        if self.labels is not None and self.labels.dtype.kind not in "iu":
            raise ValueError("instance IDs must be integers")
        if any(v.shape_zyx != self.raw.shape_zyx for v in self.volumes):
            raise ValueError("raw/label/corrected shapes do not agree")
        _unique_vector([v.origin_xyz_nm for v in self.volumes if v.origin_xyz_nm], "origin")
        _unique_vector([v.spacing_xyz_nm for v in self.volumes if v.spacing_xyz_nm], "spacing")

    @property
    def volumes(self):
        return [v for v in (self.raw, self.labels, self.corrected) if v is not None]

    @property
    def spacing_xyz_nm(self):
        return next((v.spacing_xyz_nm for v in self.volumes if v.spacing_xyz_nm), None)

    def crop(self, shape_zyx, start_zyx=None):
        shape = triplet(shape_zyx, minimum=1)
        if start_zyx is None:
            start_zyx = [(a - b) // 2 for a, b in zip(self.raw.shape_zyx, shape)]
        start = triplet(start_zyx)
        if (
            math.prod(shape) * sum(v.bytes_per_voxel for v in (self.raw, self.labels) if v)
            > MAX_ROI_BYTES
        ):
            raise ValueError("paired ROI exceeds 128 MiB; split it into tiles")
        grid = None
        if self.spacing_xyz_nm:
            origin = next((v.origin_xyz_nm for v in self.volumes if v.origin_xyz_nm), (0, 0, 0))
            corner = np.add(origin, np.multiply(start[::-1], self.spacing_xyz_nm))
            grid = Grid(shape, self.spacing_xyz_nm, corner)
        provenance = {
            "dataset": self.name.split()[0],
            "start_zyx": start,
            "raw": f"{self.raw.path.name}:{self.raw.key}",
            "labels": f"{self.labels.path.name}:{self.labels.key}" if self.labels else None,
            "source": str(
                self.raw.attrs.get("source", self.raw.attrs.get("dataset_name", "not supplied"))
            ),
            "calibration": sorted({v.path.name for v in self.volumes if v.spacing_xyz_nm}),
        }
        raw = self.raw.read(start, shape)
        labels = self.labels.read(start, shape) if self.labels else None
        return ROI(self.name, raw, labels, grid, self.raw.window, provenance)
