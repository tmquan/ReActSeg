import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from ras.visualization.examples import NOMINAL_XYZ_NM, phantom
from ras.visualization.figures import export_plate, plate
from ras.visualization.views import comparison


def test_synchronized_xz_scales_and_index_centers():
    rois = [phantom(name, (8, 40, 40)) for name in NOMINAL_XYZ_NM]
    fig = comparison(rois, plane="xz")
    try:
        fig.canvas.draw()
        spans = []
        for ax, roi in zip(fig.axes, rois):
            np.testing.assert_allclose(
                ax.images[0].get_extent(), [0, roi.grid.extent_nm[0], roi.grid.extent_nm[2], 0]
            )
            x = ax.lines[0].get_xdata()
            spans.append(
                [np.ptp(x), np.ptp(ax.transData.transform(ax.lines[0].get_xydata())[:, 0])]
            )
        np.testing.assert_allclose(spans, [spans[0]] * 3)
    finally:
        plt.close(fig)
    unknown = replace(rois[0], grid=None)
    with pytest.raises(ValueError, match="calibrated"):
        comparison([unknown])
    fig = comparison([unknown], physical=False, plane="xz")
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.images[0].get_extent(), [-0.5, 39.5, 7.5, -0.5])
        assert not ax.lines
    finally:
        plt.close(fig)


def test_plate_keeps_exact_source_and_calibration(tmp_path):
    roi = phantom()
    iid = roi.instance_ids[0]
    with pytest.raises(ValueError, match="calibrated"):
        plate(replace(roi, grid=None), iid)
    export_plate(roi, iid, tmp_path)
    saved = json.loads((tmp_path / "plate.json").read_text())
    z = saved["local_z"]
    assert saved["instance_id"] == str(iid) and iid > 2**53
    assert z == roi.mask(iid).sum((1, 2)).argmax()
    assert saved["config"]["schema_version"] == 1
    np.testing.assert_array_equal(saved["spacing_xyz_nm"], roi.grid.spacing_xyz_nm)
    with np.load(tmp_path / "source.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["raw"], roi.raw[z])
        np.testing.assert_array_equal(source["labels"], roi.labels[z])
        assert source["labels"].dtype == np.uint64
    with Image.open(tmp_path / "plate.png") as image:
        assert image.size == (2160, 810)
    assert (tmp_path / "plate.pdf").read_bytes().startswith(b"%PDF")
    assert "<text" in (tmp_path / "plate.svg").read_text()
    with pytest.raises(FileExistsError):
        export_plate(roi, iid, tmp_path)
