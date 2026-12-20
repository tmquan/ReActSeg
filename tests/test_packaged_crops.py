"""Check the read-only sample layout without depending on external acquisitions."""

import h5py
import numpy as np
import pytest

from ras.visualization.data import inspect_volume
from ras.visualization.examples import sources
from ras.visualization.geometry import color_rgb, shape_for_fov


@pytest.mark.parametrize(
    "dataset,spacing,shape",
    [
        ("SNEMI3D", (6, 6, 30), (16, 80, 80)),
        ("CREMI3D", (4, 4, 40), (12, 120, 120)),
        ("MICRONS", (8, 8, 40), (12, 60, 60)),
    ],
)
def test_source_frame_and_exact_ids(tmp_path, dataset, spacing, shape):
    folder = tmp_path / "samples"
    folder.mkdir()
    ids = np.array([0, 2**60 + 7, 2**60 + 8], np.uint64)
    with h5py.File(folder / f"{dataset.lower()}.h5", "w") as f:
        f.attrs.update(
            axis_order="zyx",
            voxel_size_zyx_nm=spacing[::-1],
            source_offset_zyx=(4, 7, 9),
            intensity_norm_min=12,
            intensity_norm_max=200,
        )
        f.create_dataset("raw", shape=(20, 128, 128), dtype="u1", chunks=True, fillvalue=106)
        labels = f.create_dataset("instance", shape=f["raw"].shape, dtype="u2", chunks=True)
        labels[1, 1, 1:3] = [1, 2]
        f["instance_original_ids"] = ids

    (source,) = sources(dataset, root=tmp_path)
    assert shape_for_fov(480, source.spacing_xyz_nm) == shape
    roi = source.crop(shape, start_zyx=(1, 1, 1))
    np.testing.assert_array_equal(roi.grid.origin_xyz_nm, np.multiply((10, 8, 5), spacing))
    np.testing.assert_array_equal(roi.grid.extent_nm, (480, 480, 480))
    np.testing.assert_array_equal(roi.voxvalue(), 0.5)
    assert roi.instance_ids == ids[1:].tolist()
    assert color_rgb(ids[1]) != color_rgb(ids[2])
    compact, original = roi.compact()
    np.testing.assert_array_equal(original[compact], roi.labels)
    np.testing.assert_array_equal(source.labels.read((1, 1, 1), (1, 1, 2))[0, 0], ids[1:])


def test_reject_ambiguous_or_invalid_sample_metadata(tmp_path):
    path = tmp_path / "sample.h5"
    with h5py.File(path, "w") as f:
        f.attrs["axis_order"] = "xyz"
        f["instance"] = np.ones((2, 2, 2), "u1")
        f["instance_original_ids"] = np.zeros(1, "u8")
    with pytest.raises(ValueError, match="ZYX"):
        inspect_volume(path, "instance")
    with h5py.File(path, "a") as f:
        f.attrs["axis_order"] = "zyx"
    with pytest.raises(ValueError, match="compact label"):
        inspect_volume(path, "instance").read((0, 0, 0), (1, 1, 1))
