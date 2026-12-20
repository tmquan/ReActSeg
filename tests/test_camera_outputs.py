"""Spatial, provenance and label isolation checks for the seven-view workflow."""

from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from ras.visualization import Grid, ROI, RenderSpec, load_config, render, save_render
from ras.visualization.observation import model_views
from ras.visualization.rendering import REPRESENTATIONS


@pytest.fixture
def crop():
    grid = Grid((7, 9, 13), (3, 4, 12), (200, -150, 890))
    raw = np.arange(np.prod(grid.shape_zyx), dtype=np.uint8).reshape(grid.shape_zyx)
    labels = np.zeros_like(raw, dtype=np.uint64)
    labels[1:6, 2:7, 3:10] = 2**60 + 3
    return ROI("calibration", raw, labels, grid)


def test_seven_views_use_newton_and_preserve_inputs(crop, monkeypatch):
    import newton

    calls = []
    update = newton.sensors.SensorCamera.update
    intersect = newton.intersect_ray

    def trace_camera(self, *args, **kwargs):
        calls.append("camera")
        return update(self, *args, **kwargs)

    def trace_volume(*args, **kwargs):
        calls.append("volume")
        return intersect(*args, **kwargs)

    monkeypatch.setattr(newton.sensors.SensorCamera, "update", trace_camera)
    monkeypatch.setattr(newton, "intersect_ray", trace_volume)
    before = crop.raw.copy(), crop.labels.copy()
    config = load_config(
        "dataset_inspection",
        {
            "renderer": {"width": 113, "height": 97},
            "gaussian": {"enabled": True},
        },
    )
    assert config.renderer.backend == "newton"
    for name in REPRESENTATIONS:
        calls.clear()
        rgb = render(crop, name, instance_id=crop.instance_ids[0], spec=config)
        assert ("volume" if name == "voxvalue" else "camera") in calls, name
        assert rgb.shape == (97, 113, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
    np.testing.assert_array_equal(crop.raw, before[0])
    np.testing.assert_array_equal(crop.labels, before[1])


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_newton_sections_preserve_discrete_membership(crop, plane):
    from ras.visualization.views import slice_rgb

    settings = load_config("dataset_inspection")
    reference = load_config("dataset_inspection", {"renderer": {"backend": "numpy"}})
    axis = ("xy", "xz", "yz").index(plane)
    for index in (0, crop.raw.shape[axis] // 2, crop.raw.shape[axis] - 1):
        actual = slice_rgb(crop, plane, index, settings)
        expected = slice_rgb(crop, plane, index, reference)
        np.testing.assert_array_equal(actual, expected)


def test_prediction_inputs_exclude_reference_labels(crop):
    pos = crop.grid.centers([3, 4, 5])
    obs = model_views(crop, pos)
    blind = model_views(replace(crop, labels=None), pos)
    for name in obs:
        np.testing.assert_array_equal(obs[name], blind[name])
    np.testing.assert_array_equal(obs["microsam2.image"], crop.raw[3])
    np.testing.assert_array_equal(obs["microsam2.prompt_xy"], [5, 4])
    np.testing.assert_array_equal(obs["cosmos.rgb"], np.concatenate(obs["gr00t.views"], axis=1))
    with pytest.raises(ValueError, match="reference"):
        model_views(crop, pos, config=load_config("dataset_inspection"))
    with pytest.raises(ValueError, match="inside"):
        model_views(crop, crop.grid.bounds_nm[1])
    with pytest.raises(ValueError, match="reference"):
        render(
            crop,
            "instance",
            instance_id=crop.instance_ids[0],
            spec=load_config("agent_observation"),
        )


def test_export_replays_without_float_id_rounding(crop, tmp_path):
    spec_path = tmp_path / "camera.yaml"
    spec_path.write_text(
        "schema_version: 1\nrenderer: {width: 80, height: 60}\n"
        "camera: {orientation: xz}\nsegmentation: {show_reference: true}\n"
    )
    config = RenderSpec.from_yaml(spec_path)
    iid = crop.instance_ids[0]
    out = save_render(tmp_path, crop, "instance", instance_id=iid, spec=config)
    recipe = json.loads(out.with_suffix(".json").read_text())
    assert recipe["instance_id"] == str(iid)
    assert {"newton", "warp-lang"} <= recipe["versions"].keys()
    replay = render(
        crop,
        recipe["representation"],
        instance_id=int(recipe["instance_id"]),
        spec=RenderSpec.model_validate(recipe["config"]),
    )
    with Image.open(out) as img:
        np.testing.assert_array_equal(img, replay)
    with pytest.raises(FileExistsError):
        save_render(tmp_path, crop, "instance", instance_id=iid, spec=config)
