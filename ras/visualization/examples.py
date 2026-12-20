"""Reproducible notebook inputs. No downloads or implicit physical calibrations."""

import os
from pathlib import Path

import numpy as np

from .data import Source, inspect_volume
from .geometry import Grid, triplet
from .roi import ROI

NOMINAL_XYZ_NM = {"SNEMI3D": (6, 6, 30), "CREMI3D": (4, 4, 40), "MICRONS": (8, 8, 40)}
LESSON_SHAPE = (16, 96, 96)


def data_root():
    default = Path(__file__).resolve().parents[2] / "data"
    return Path(os.getenv("RAS_DATA") or os.getenv("RAS_DATA_ROOT") or default).expanduser()


def sources(dataset, root=None):
    """Discover the supplied repacks, native CREMI and SNEMI challenge files."""
    folder = (data_root() if root is None else Path(root)) / dataset
    found = []
    if dataset == "CREMI3D":
        for sample in "ABC":
            base = folder / f"cremi3d_sample_{sample}_volume.h5"
            labels = folder / f"cremi3d_sample_{sample}_segmentation.h5"
            original = folder / f"sample_{sample}_20160501.hdf"
            name = f"CREMI3D {sample}"
            if base.is_file() and labels.is_file():
                found.append(Source(name, inspect_volume(base), inspect_volume(labels)))
            elif original.is_file():
                found.append(
                    Source(
                        name,
                        inspect_volume(original, "volumes/raw"),
                        inspect_volume(original, "volumes/labels/neuron_ids"),
                    )
                )
    elif dataset == "MICRONS":
        for raw in sorted(folder.glob("*_volume.h5")):
            if raw.name.startswith("."):
                continue
            stem = raw.name.removesuffix("_volume.h5")
            labels = sorted(folder.glob(f"{stem}_*segmentation.h5"))
            for path in labels or [None]:
                found.append(
                    Source(
                        f"MICrONS {stem}",
                        inspect_volume(raw),
                        inspect_volume(path) if path else None,
                    )
                )
    elif dataset == "SNEMI3D":
        files = sorted(p for p in folder.glob("*.h5") if not p.name.startswith("."))
        for split in ("train", "test", "ac3", "ac4"):
            group = [p for p in files if split in p.stem.lower()]
            labels = [p for p in group if any(k in p.stem.lower() for k in ("label", "segment"))]
            images = [p for p in group if p not in labels]
            corrected = [
                p
                for p in images
                if any(k in p.stem.lower() for k in ("correct", "contrast", "_cc_"))
            ]
            raw = [p for p in images if p not in corrected]
            if raw:
                found.append(
                    Source(
                        f"SNEMI3D {split}",
                        inspect_volume(raw[0]),
                        inspect_volume(labels[0]) if labels else None,
                        inspect_volume(corrected[0]) if corrected else None,
                    )
                )
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    # A packaged ROI has its own calibration. Never transfer its pitch to a different tile.
    samples = folder.parent / "samples"
    if root is None and "RAS_SAMPLES_ROOT" in os.environ:
        samples = Path(os.environ["RAS_SAMPLES_ROOT"]).expanduser()
    sample = samples / f"{dataset.lower()}.h5"
    if sample.is_file() and not any(s.labels and s.spacing_xyz_nm for s in found):
        raw = inspect_volume(sample, "raw")
        name = {"SNEMI3D": "SNEMI3D", "CREMI3D": "CREMI3D A", "MICRONS": "MICrONS"}[dataset]
        found.insert(0, Source(name, raw, inspect_volume(sample, "instance")))
    return found


def padded_pair(sample="A", root=None):
    """The '+' test samples are *not* the correspondingly lettered training ROIs."""
    if sample not in ("A", "B", "C"):
        raise ValueError("expected CREMI sample A, B or C")
    folder = (data_root() if root is None else Path(root)) / "CREMI3D"
    prefix = f"cremi3d_sample_{sample}+"
    original = folder / f"{prefix}_volume.h5"
    padded = folder / f"{prefix}_padded_volume.h5"
    if not (original.is_file() and padded.is_file()):
        return None
    a, b = inspect_volume(original), inspect_volume(padded)
    offset = triplet(b.attrs["cropped_region_offset_zyx"])
    if (
        triplet(b.attrs["cropped_region_shape_zyx"]) != a.shape_zyx
        or a.spacing_xyz_nm != b.spacing_xyz_nm
    ):
        raise ValueError("inconsistent padded region metadata")
    return a, b, offset


def phantom(dataset="SNEMI3D", shape_zyx=LESSON_SHAPE, sample="A"):
    """A labelled branching tube and a neighbour. Nominal spacing is for fixtures only."""
    grid = Grid(shape_zyx, NOMINAL_XYZ_NM[dataset])
    z, y, x = [
        (a + 0.5) / n - 0.5 for a, n in zip(np.ogrid[tuple(map(slice, shape_zyx))], shape_zyx)
    ]
    d = np.hypot(np.abs(x) - 0.68 * np.maximum(-y, 0), 1.4 * (z - 0.45 * y))
    neighbor = np.hypot(x - 0.33, z + 0.29)
    labels = np.zeros(shape_zyx, dtype=np.uint64)
    labels[d < 0.13] = 2**60 + 1
    labels[np.broadcast_to(neighbor < 0.075, shape_zyx)] = 2**60 + 2
    rng = np.random.default_rng(ord(sample))
    membrane = np.minimum(np.abs(d - 0.13), np.abs(neighbor - 0.075))
    raw = 154 - 95 * np.exp(-((membrane / 0.025) ** 2)) + rng.normal(0, 12, shape_zyx)
    return ROI(
        f"SYNTHETIC · {dataset} spacing · {sample}",
        np.clip(raw, 0, 255).astype("u1"),
        labels,
        grid,
        provenance={"dataset": dataset, "synthetic": True, "seed": ord(sample)},
    )


def selected():
    """One selection rule for V05–V14: largest ID by membership in the central A crop."""
    for source in sources("CREMI3D"):
        if source.name == "CREMI3D A" and source.spacing_xyz_nm:
            roi = source.crop(LESSON_SHAPE)
            if roi.instance_ids:
                return roi, roi.instance_ids[0]
    roi = phantom()
    return roi, roi.instance_ids[0]
