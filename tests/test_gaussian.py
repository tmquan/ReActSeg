"""Analytic fixtures only: no crop data, notebooks or rendering devices required."""

from types import SimpleNamespace

import numpy as np
import pytest

from ras.visualization.config import load_config
from ras.visualization.gaussian import (
    Gaussian,
    benchmark_gaussians,
    density_field,
    evaluate_gaussians,
    fit_gaussians,
    gaussian_figure,
    splat_gaussians,
)
from ras.visualization.geometry import Grid

IID = np.uint64(2**64 - 13)


def test_one_layer_has_full_physical_box_moments():
    grid = Grid((1, 3, 4), (2, 4, 30), (100, -50, 20))
    (g,) = fit_gaussians(np.ones(grid.shape_zyx, bool), grid, IID)
    np.testing.assert_allclose(g.mean_nm, [104, -44, 35])
    np.testing.assert_allclose(g.covariance_nm2, np.diag(np.square([8, 12, 30]) / 12))
    assert g.weight == 1 and isinstance(g.instance_id, np.uint64) and g.instance_id == IID
    assert np.all(np.diff(g.scale_nm) < 0)
    np.testing.assert_allclose(g.principal_axes.T @ g.principal_axes, np.eye(3))
    assert np.linalg.det(g.orientation) == pytest.approx(1)
    basis = g.orientation * g.scale_nm
    np.testing.assert_allclose(basis @ basis.T, g.covariance_nm2)


def test_em_separates_lobes_and_sample_cap_is_reproducible():
    grid = Grid((1, 3, 25), (2, 3, 40), (10**6, 0, 0))
    mask = np.zeros(grid.shape_zyx, bool)
    mask[..., :3] = mask[..., -3:] = True
    one = fit_gaussians(mask, grid, IID)
    two = fit_gaussians(mask, grid, IID, count=2)
    np.testing.assert_allclose(sorted(g.mean_nm[0] for g in two), [1000003, 1000047])
    for g in two:
        assert g.weight == pytest.approx(0.5)
        assert g.covariance_nm2[2, 2] == pytest.approx(40**2 / 12)
    assert evaluate_gaussians(two, mask, grid)["iou"] > evaluate_gaussians(one, mask, grid)["iou"]
    tight = evaluate_gaussians(two, mask, grid, confidence_scale=0.5)
    assert tight["coverage"] == pytest.approx(2 / mask.sum())
    a, b = [fit_gaussians(mask, grid, IID, count=2, max_samples=12) for _ in range(2)]
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left.mean_nm, right.mean_nm)
        np.testing.assert_array_equal(left.covariance_nm2, right.covariance_nm2)
        assert left.instance_id == right.instance_id == IID


def test_junction_priority_and_adaptive_sampling_on_a_t():
    grid = Grid((1, 7, 13), (1, 1, 1))
    mask = np.zeros(grid.shape_zyx, bool)
    mask[0, :, 3] = mask[0, 6, :] = True
    # Row-major order: vertical arm, then bottom bar. The right tip is thick.
    guide = SimpleNamespace(
        vertices_nm=grid.centers(np.argwhere(mask)),
        radii_nm=np.ones(mask.sum()),
        branches=np.array([9]),
        endpoints=np.array([0, 6, 18]),
    )
    guide.radii_nm[-1] = 4
    plain, branch, adaptive = [
        fit_gaussians(mask, grid, IID, count=2, skeleton=guide, branch_aware=b, adaptive=a)
        for b, a in [(False, False), (True, False), (True, True)]
    ]
    assert plain[1].mean_nm[0] == 11  # centroid seed, then right tip
    assert branch[1].mean_nm[0] == 10.5  # junction seed, then right tip
    assert adaptive[1].mean_nm[0] == 3.5 and adaptive[1].mean_nm[1] < 3  # thin top
    for mixture in (plain, branch, adaptive):
        assert sum(g.weight for g in mixture) == pytest.approx(1)
        np.testing.assert_allclose(
            sum(g.weight * g.mean_nm for g in mixture), guide.vertices_nm.mean(0)
        )


def test_single_voxel_pdf_and_coverage_across_raster_blocks():
    grid = Grid((16, 96, 96), (4, 6, 40))
    mask = np.zeros(grid.shape_zyx, bool)
    mask[10, 14, 72] = True
    gs = fit_gaussians(mask, grid, IID)
    pdf = density_field(gs, grid)
    assert pdf.shape == mask.shape and pdf.dtype == np.float32
    peak = (12 / (2 * np.pi)) ** 1.5 / grid.spacing_xyz_nm.prod()
    assert pdf[10, 14, 72] == pytest.approx(peak)
    assert pdf[11, 14, 72] / peak == pytest.approx(np.exp(-6))
    scores = evaluate_gaussians(gs, mask, grid)
    assert scores["coverage"] == scores["iou"] == 1
    assert 0 < scores["rmse"] < 0.001


def test_ellipsoid_axes_have_physical_lengths_and_exact_id():
    grid = Grid((1, 7, 7), (2, 2, 1))
    (g,) = fit_gaussians(np.eye(7, dtype=bool)[None], grid, IID, opacity=0.3)
    fig = gaussian_figure([g])
    surface, *lines = fig.layers
    assert str(IID) in surface.name and surface.opacity == 0.3
    assert fig.config.renderer.backend == "newton"
    assert surface.faces.shape[1] == 3
    assert len(lines) == 3
    for axis, line in enumerate(lines):
        a, b = line.xyz[0]
        np.testing.assert_allclose((a + b) / 2, g.mean_nm)
        assert np.linalg.norm(b - a) == pytest.approx(4 * g.scale_nm[axis])


def test_splats_preserve_xy_cross_term_and_composite_by_depth():
    grid = Grid((5, 21, 21), (1, 1, 1), (100, 200, 300))
    cfg = load_config(
        "gaussian",
        {
            "camera": {"orientation": "xy"},
            "renderer": {"width": 21, "height": 21, "background": [0] * 3},
        },
    )
    cov = [[5, 4, 0], [4, 5, 0], [0, 0, 1]]
    near = Gaussian(grid.centers([0, 10, 10]), cov, 0.5, IID, (255, 0, 0), 0.5)
    far = Gaussian(grid.centers([4, 10, 10]), cov, 0.5, IID, (0, 0, 255), 1)
    image = splat_gaussians([near, far], grid, cfg)
    assert image.shape == (21, 21, 3) and image.dtype == np.uint8
    np.testing.assert_array_equal(image[10, 10], [128, 0, 128])
    assert image[12, 12, 0] == round(127.5 * np.exp(-4 / 9))
    assert image[12, 12, 0] > image[12, 8, 0]
    np.testing.assert_array_equal(image, splat_gaussians([far, near], grid, cfg))


def test_disabled_preset_keeps_configured_background():
    grid = Grid((1, 1, 1), (4, 4, 40))
    gs = fit_gaussians(np.ones(grid.shape_zyx), grid, IID)
    cfg = load_config(overrides={"renderer": {"width": 3, "height": 2}})
    assert not gaussian_figure(gs, cfg).layers
    background = np.rint(np.asarray(cfg.renderer.background) * 255)
    assert (splat_gaussians(gs, grid, cfg) == background).all()


def test_benchmark_counts_numeric_storage_and_times_rendering():
    grid = Grid((1, 3, 9), (2, 3, 4))
    cfg = load_config("gaussian", {"renderer": {"width": 32, "height": 16}})
    a, b = benchmark_gaussians(np.ones(grid.shape_zyx), grid, IID, counts=(1, 2), config=cfg)
    assert [a["count"], b["count"]] == [1, 2]
    assert b["numeric_bytes"] == 2 * a["numeric_bytes"] > 0
    assert min(a["splat_ms"], b["splat_ms"]) >= 0


def test_invalid_mask_budget_and_label_are_not_silently_coerced():
    grid = Grid((1, 2, 3), (1, 1, 1))
    mask = np.ones(grid.shape_zyx, bool)
    for bad in (~mask, mask[0], mask * 2):
        with pytest.raises(ValueError):
            fit_gaussians(bad, grid, IID)
    for count in (0, 7):
        with pytest.raises(ValueError):
            fit_gaussians(mask, grid, IID, count=count)
    with pytest.raises(ValueError):
        fit_gaussians(mask, grid, IID, count=2, max_samples=1)
    with pytest.raises(TypeError):
        fit_gaussians(mask, grid, float(IID))
