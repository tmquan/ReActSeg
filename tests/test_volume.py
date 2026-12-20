import sys

import numpy as np
import pytest

from ras.visualization.config import load_config
from ras.visualization.geometry import Grid
from ras.visualization.volume import projection, raycast


BG = np.array([0.125, 0.25, 0.5])
CENTER = (9, 12)


def _config(orientation="xy", backend="numpy", device="cpu", **volume):
    return load_config(
        overrides={
            "renderer": {
                "width": 25,
                "height": 19,
                "background": BG.tolist(),
                "backend": backend,
                "device": device,
            },
            "camera": {"orientation": orientation},
            "volume": volume,
        }
    )


def test_projections_use_array_axes():
    values = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(projection(values, "max"), values[1])
    np.testing.assert_array_equal(projection(values, "min", 1), values[:, 0])
    np.testing.assert_array_equal(projection(values, "mean", 2), values[:, :, 0] + 1.5)
    with pytest.raises(ValueError, match="mode"):
        projection(values, "median")


@pytest.mark.parametrize("orientation,axis", [("xy", 0), ("xz", 1), ("yz", 2)])
def test_front_to_back_layers(orientation, axis):
    values = np.expand_dims([0.2, 0.8], axis=tuple(i for i in range(3) if i != axis))
    grid = Grid(values.shape, (1, 1, 1))
    image = raycast(values, grid, _config(orientation, opacity=1))
    assert image.shape == (19, 25, 3) and image.dtype == np.float32
    assert 0 <= image.min() <= image.max() <= 1
    front, back = (0.8, 0.2) if orientation == "xz" else (0.2, 0.8)
    expected = front**2 + (1 - front) * (back**2 + (1 - back) * BG)
    np.testing.assert_allclose(image[CENTER], expected, atol=1e-6)


@pytest.mark.parametrize("step", ["auto", 0.75, 3.1, 17.0])
def test_oblique_cut_homogeneous_slab(step):
    grid = Grid((2, 3, 5), (2, 4, 5), (412000, -332000, 75000))
    values = np.full(grid.shape_zyx, 0.25, np.float32)
    n = np.array([0.5, -0.75, 2.0])
    cut = grid.bounds_nm.mean(0) + [0, 0, 0.25]
    config = _config(
        ray_step=step, clip_plane=(*n, n @ cut), opacity=0.5, transfer=((0, 0), (0.4, 0.9), (1, 1))
    )
    # Exactly 4.75 nm survives at the centre; opacity is defined per 2 nm.
    trans = (1 - 0.5 * 0.9 * (0.25 / 0.4)) ** (4.75 / 2)
    expected = 0.25 * (1 - trans) + trans * BG
    np.testing.assert_allclose(raycast(values, grid, config)[CENTER], expected, atol=1e-6)


@pytest.mark.parametrize("mode,expected", [("nearest", 0.8), ("trilinear", 0.65)])
def test_anisotropic_voxel_centres(mode, expected):
    grid = Grid((2, 1, 1), (1, 2, 2), (19, 29, 37))
    values = np.array([0.2, 0.8], np.float32).reshape(grid.shape_zyx)
    # One opaque sample at z=39.5 nm, 75% between the centres at 38 and 40 nm.
    config = _config(
        interpolation=mode,
        ray_step=8,
        opacity=1,
        transfer=((0, 1), (1, 1)),
        clip_plane=(0, 0, 1, 38),
    )
    np.testing.assert_allclose(raycast(values, grid, config)[CENTER], expected, atol=1e-6)


def test_empty_space_is_not_zero_intensity():
    grid = Grid((1, 3, 5), (2, 2, 5))
    values = np.zeros(grid.shape_zyx, np.float32)
    assert np.all(raycast(values, grid, _config()) == BG)
    config = _config(clip_plane=(1, 0, 0, 5), transfer=((0, 1), (1, 0)), opacity=1)
    image = raycast(values, grid, config)
    np.testing.assert_array_equal(image[CENTER], 0)  # On the plane: keep opaque black.
    np.testing.assert_array_equal(image[9, 11], BG)  # Clipped out.
    np.testing.assert_array_equal(image[0, 12], BG)  # Missed the box.


def test_physical_voxvalue_required():
    grid = Grid((1, 1, 1), (1, 1, 1))
    with pytest.raises(ValueError, match="physical"):
        raycast(np.ones(grid.shape_zyx), grid, load_config("index_space"))
    with pytest.raises(ValueError, match="shape"):
        raycast(np.ones((2, 1, 1)), grid)
    for bad in (np.nan, -0.1, 255):
        with pytest.raises(ValueError, match="VOXVALUE"):
            raycast(np.full(grid.shape_zyx, bad), grid)


def test_explicit_warp_does_not_fall_back(monkeypatch):
    monkeypatch.delitem(sys.modules, "ras.visualization._warp", raising=False)
    monkeypatch.setitem(sys.modules, "warp", None)
    grid = Grid((1, 1, 1), (1, 1, 1))
    with pytest.raises(ImportError, match="warp"):
        raycast(np.ones(grid.shape_zyx), grid, _config(backend="warp"))


def test_newton_intersection_does_not_fall_back(monkeypatch):
    newton = pytest.importorskip("newton")

    def fail(*args, **kwargs):
        raise RuntimeError("Newton ray query failed")

    monkeypatch.setattr(newton, "intersect_ray", fail)
    grid = Grid((1, 1, 1), (1, 1, 1))
    with pytest.raises(RuntimeError, match="Newton ray query failed"):
        raycast(np.ones(grid.shape_zyx), grid, _config(backend="newton"))


@pytest.mark.parametrize("dy,first_row", [(4, 5), (4 - 1e-8, 6)])
def test_newton_parallel_faces(dy, first_row):
    pytest.importorskip("newton")
    # At 2 nm/pixel, rows 5 and 13 lie exactly on the Y faces or just outside.
    grid = Grid((1, 4, 5), (10, dy, 7), (421000, -208000, 660000))
    image = raycast(np.ones(grid.shape_zyx), grid, _config(backend="newton", opacity=1))
    expected = np.broadcast_to(BG, image.shape).copy()
    expected[first_row:-first_row] = 1
    np.testing.assert_array_equal(image, expected)


def test_newton_grazing_rays_at_isometric_pole():
    pytest.importorskip("newton")
    grid = Grid((1, 4, 5), (10, 4, 7), (421000, -208000, 660000))
    values = np.ones(grid.shape_zyx)
    camera = _config("isometric").camera.model_copy(update={"azimuth_deg": 90, "elevation_deg": 90})

    def image(backend):
        config = _config(backend=backend).model_copy(update={"camera": camera})
        return raycast(values, grid, config)

    np.testing.assert_allclose(image("newton"), image("numpy"), rtol=0, atol=2e-6)


@pytest.mark.parametrize("backend", ["newton", "warp"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("mode", ["nearest", "trilinear"])
@pytest.mark.parametrize("orientation", ["xy", "xz", "yz", "isometric"])
@pytest.mark.parametrize("clipped", [False, True])
def test_volume_matches_numpy(backend, device, mode, orientation, clipped):
    wp = pytest.importorskip("warp")
    if backend == "newton":
        pytest.importorskip("newton")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    grid = Grid((5, 7, 9), (4, 6, 23), (421000, -208000, 660000))
    values = np.random.default_rng(17).random(grid.shape_zyx, dtype=np.float32)
    n = np.array([0.8, -0.3, 0.23])
    options = dict(
        interpolation=mode,
        opacity=0.43,
        ray_step=2.6,
        transfer=((0, 1), (0.25, 0.1), (0.6, 0.7), (1, 0)),
        clip_plane=(*n, n @ grid.bounds_nm.mean(0)) if clipped else None,
    )
    expected = raycast(values, grid, _config(orientation, **options))
    assert np.any(expected != BG)
    actual = raycast(values, grid, _config(orientation, backend, device, **options))
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
