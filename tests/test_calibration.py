"""Small inputs that expose plausible-looking scale, axis and label errors."""

from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from ras.visualization import Grid, ROI, load_config
from ras.visualization.data import Source, inspect_volume
from ras.visualization.geometry import shape_for_fov
from ras.visualization.inspection import components, instance_table, neighbors, trajectory


def test_hyperslabs_do_not_guess_spacing_or_load_the_source(tmp_path, monkeypatch):
    path = tmp_path / "mip0.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("main", (800, 4096, 4096), chunks=(8, 32, 32), dtype="u1", fillvalue=30)
    (tmp_path / "mip0.h5.norm.json").write_text('{"min": 10, "max": 50}')
    reads = []
    original = h5py.Dataset.__getitem__

    def checked_read(ds, key):
        assert len(key) == 3 and all(s.start is not None and s.stop is not None for s in key)
        reads.append(key)
        return original(ds, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", checked_read)
    volume = inspect_volume(path)
    assert not reads and volume.spacing_xyz_nm is None
    for invalid in (volume.shape_zyx, (50, 4000, 4000), (5, 5, 4097), (0, 10, 10)):
        with pytest.raises(ValueError):
            volume.read((0, 0, 0), invalid)
    roi = Source("MICrONS", volume).crop((3, 20, 25), (4, 5, 6))
    assert reads == [(slice(4, 7), slice(5, 25), slice(6, 31))]
    assert roi.grid is None
    np.testing.assert_array_equal(roi.voxvalue(), 0.5)
    np.testing.assert_array_equal(roi.raw, 30)
    with pytest.raises(ValueError, match="spacing"):
        instance_table(roi)

    sidecar = tmp_path / "mip0.h5.metadata.json"
    sidecar.write_text(json.dumps({"source": "fixture export", "spacing_xyz_nm": [8, 9, 40]}))
    roi = Source("MICrONS", inspect_volume(path)).crop((3, 20, 25), (4, 5, 6))
    np.testing.assert_array_equal(roi.grid.origin_xyz_nm, [48, 45, 160])
    tile = roi.crop((1, 2, 3), (2, 3, 4))
    np.testing.assert_array_equal(tile.grid.centers([0, 0, 0]), roi.grid.centers([1, 2, 3]))
    assert tile.provenance["start_zyx"] == [5, 7, 9]
    with h5py.File(path, "a") as f:
        f["main"].attrs["resolution_zyx_nm"] = (40, 8, 8)
    with pytest.raises(ValueError, match="conflicting"):
        inspect_volume(path)


def test_annotated_cremi_void_and_physical_overlap(tmp_path):
    path = tmp_path / "sample.hdf"
    void = np.iinfo("u8").max
    labels = np.zeros((6, 5, 4), dtype="u8")
    labels[1:3, 2, 1] = 3
    labels[1:3, 2, 2] = 4
    labels[1, 1, 1] = void
    with h5py.File(path, "w") as f:
        f["volumes/raw"] = np.zeros_like(labels, dtype="u1")
        f["volumes/labels/neuron_ids"] = labels
        f["volumes/raw"].attrs["resolution"] = [40, 5, 4]
    src = Source(
        "CREMI3D A",
        inspect_volume(path, "volumes/raw"),
        inspect_volume(path, "volumes/labels/neuron_ids"),
    )
    roi = src.crop((4, 5, 4), (0, 0, 0))
    assert roi.instance_ids == [3, 4] and roi.ignore.sum() == roi.raw.size - 4
    assert replace(roi, labels=roi.labels.astype("i8")).instance_ids == [3, 4]
    assert components(roi.mask([3, 4])).tolist() == [4]
    assert neighbors(roi, 3) == [(4, 2)]
    stats = instance_table(roi)[0]
    assert stats["volume_nm3"] == 2 * 4 * 5 * 40 and stats["adjacent_z_overlap"] == 1
    assert abs(stats["axis_xyz"][2]) == 1
    path = trajectory(src, 3, (0, 0, 0), (4, 5, 4), tile_depth=2)
    np.testing.assert_array_equal(path[1:3], [[1, 2, 1], [2, 2, 1]])
    assert np.isnan(path[[0, 3]]).all()


def test_grid_and_id_contracts():
    with pytest.raises(ValueError, match="whole number"):
        shape_for_fov(480, [6, 6, 29])
    g = Grid((2, 3, 4), (1, 2, 3))
    raw = np.arange(24, dtype=np.uint16).reshape(g.shape_zyx)
    roi = ROI("example", raw, raw.copy(), g)
    assert roi.voxvalue([4, 16]).dtype == np.float32
    np.testing.assert_array_equal(roi.voxvalue([4, 16]).ravel()[[0, 10, 22]], [0, 0.5, 1])
    with pytest.raises(TypeError):
        roi.mask(1.5)
    with pytest.raises(ValueError):
        roi.mask(65536)
    with pytest.raises(ValueError):
        replace(roi, labels=raw.astype(float))


@pytest.mark.parametrize(
    "patch",
    [
        {"schema_version": 2},
        {"renderer": {"width": 0}},
        {"renderer": {"backend": "numpy", "device": "cuda:0"}},
        {"renderer": {"backend": "unknown"}},
        {"volume": {"clip_plane": [0, 0, 0, 1]}},
        {"volume": {"intensity_window": [15, 14]}},
        {"volume": {"transfer": [[0, 0], [0, 0.4], [1, 1]]}},
        {"surface": {"smooth": "false"}},
        {"segmentation": {"interpolation": "trilinear"}},
        {"volume": {"opacity": float("nan")}},
        {"coordinates": {"sample_location": "corner"}},
        {"camera": {"ortho_typo": True}},
    ],
)
def test_reject_invalid_presets(patch):
    with pytest.raises(ValueError):
        load_config(overrides=patch)
