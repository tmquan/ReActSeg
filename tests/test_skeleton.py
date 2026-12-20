"""Analytic graphs and voxel masks; no external volumes or renderer required."""

from types import SimpleNamespace

import numpy as np
import pytest

from ras.visualization.config import load_config
from ras.visualization.geometry import Grid
from ras.visualization.skeleton import Skeleton, skeleton_figure, skeleton_projection, skeletonize


def test_unique_edges_branches_and_disconnected_diameter():
    xyz = [[0, 0, 0], [3, 0, 0], [3, 4, 0], [3, -4, 0], [9, 0, 0], [9, 0, 10]]
    sk = Skeleton(xyz, [[0, 1], [1, 0], [1, 2], [1, 3], [1, 1], [4, 5]], [1, 2, 3, 4, 5, 6])
    assert sk.length_nm == 21
    assert sk.endpoints.tolist() == [0, 2, 3, 4, 5]
    assert sk.branches.tolist() == [1]
    assert sk.parents.tolist() == [-1, 0, 1, 1, -1, 4]
    assert sk.branch_order.tolist() == [0, 0, 1, 1, 0, 0]
    assert sorted(sk.branch_angles_deg().values()) == pytest.approx([90, 90, 180])
    assert sk.tortuosity(0, 2) == pytest.approx(7 / 5)
    assert sk.distance_nm(0, 4) == np.inf and not sk.path(0, 4).size
    assert sorted(sk.longest_path()) == [4, 5]
    stats = sk.metrics()
    assert stats["components"] == 2 and stats["longest_path_nm"] == 10
    assert stats["mean_radius_nm"] == 3.5 and stats["tortuosity"] == 1


def test_geodesic_can_use_more_edges_than_fewest_hops():
    xyz = [[0, 0, 0], [0, 8, 0], [4, 0, 0], [1, 0, 0], [3, 0, 0]]
    sk = Skeleton(xyz, [[0, 1], [1, 2], [0, 3], [3, 4], [4, 2]], np.ones(5))
    assert sk.path(0, 2).tolist() == [0, 3, 4, 2]
    assert sk.distance_nm(0, 2) == 4
    assert not len(sk.endpoints) and len(sk.longest_path()) >= 2


@pytest.mark.parametrize("method", ["lee", "teasar"])
def test_calibrated_positions_radii_and_component_offsets(method):
    if method == "teasar":
        pytest.importorskip("kimimaro")
    mask = np.zeros((10, 8, 12), bool)
    mask[0, 0, 0] = mask[2:7, 2, 1] = mask[9, 7, 1:9] = True
    grid = Grid(mask.shape, (2, 3, 9), (1000, -50, 100))
    sk = skeletonize(mask, grid, method=method)
    assert len(sk.components) == 3 and sk.length_nm == 4 * 9 + 7 * 2
    assert len(sk.longest_path()) == 5
    zyx = grid.index(sk.vertices_nm)
    order = np.lexsort(zyx[:, ::-1].T)
    np.testing.assert_allclose(zyx[order], np.argwhere(mask))
    np.testing.assert_allclose(sk.radii_nm[order], [2] * 7 + [3] * 6 + [2])


def test_even_bars_and_trivial_masks_survive_thinning():
    mask = np.zeros((2, 2, 7), bool)
    grid = Grid(mask.shape, (1, 1, 1))
    assert not skeletonize(mask, grid).longest_path().size
    mask[0, 0, 0] = True
    sk = skeletonize(mask, grid)
    assert sk.longest_path().tolist() == [0] and sk.metrics()["tortuosity"] is None
    mask[:] = True
    sk = skeletonize(mask, grid)
    assert sk.length_nm == 6 and len(sk.endpoints) == 2
    with pytest.raises(ValueError):
        skeletonize(mask.astype(int) * 3, grid)


def test_3d_diagonal_preserves_physical_length():
    mask = np.zeros((5,) * 3, bool)
    np.fill_diagonal(mask, True)
    grid = Grid(mask.shape, (2, 3, 9))
    sk = skeletonize(mask, grid)
    assert sk.length_nm == pytest.approx(4 * np.linalg.norm(grid.spacing_xyz_nm))
    assert len(sk.endpoints) == 2 and not len(sk.branches)


def test_em_projection_clips_to_calibrated_slab():
    grid = Grid((5, 5, 5), (2, 3, 9), (100, -50, 10))
    roi = SimpleNamespace(grid=grid, raw=np.zeros(grid.shape_zyx))
    xyz = grid.centers(np.arange(5)[:, None] * np.ones(3))
    sk = Skeleton(xyz, [[0, 1], [1, 2], [2, 3], [3, 4]], np.ones(5))
    ax = skeleton_projection(sk, roi, 2).axes[0]
    np.testing.assert_allclose(ax.images[0].get_extent(), (100, 110, -35, -50))
    overlay = ax.images[1]
    left, right, bottom, top = overlay.get_extent()
    hit = overlay.get_alpha() > 0
    col = ((xyz[:, 0] - left) / (right - left) * hit.shape[1]).astype(int)
    row = ((xyz[:, 1] - top) / (bottom - top) * hit.shape[0]).astype(int)
    np.testing.assert_array_equal(hit[row, col], [False, True, True, True, False])
    assert hit[(row[1] + row[2]) // 2, (col[1] + col[2]) // 2]


def test_radius_tubes_path_and_display_switches():
    xyz = [[0, 0, 0], [5, 0, 0], [5, 5, 0], [5, 0, 5]]
    sk = Skeleton(xyz, [[0, 1], [1, 2], [1, 3]], [1, 2, 3, 4])
    fig = skeleton_figure(sk, color_by="branch_order", path=sk.path(0, 2), directions=True)
    assert fig.config.renderer.backend == "newton"
    layers = {layer.name: layer for layer in fig.layers}
    assert {"Branches", "Endpoints", "Selected path"} <= layers.keys()
    assert len(layers["Parent → child"].faces) == 8 * len(sk.edges)
    np.testing.assert_array_equal(layers["Centerline"].xyz, sk.vertices_nm[sk.edges])
    np.testing.assert_array_equal(layers["Selected path"].xyz, sk.vertices_nm[[[0, 1], [1, 2]]])
    rings = layers["Local radius"].xyz.reshape(len(sk.edges), 2, -1, 3)
    dist = np.linalg.norm(rings - sk.vertices_nm[sk.edges, None, :], axis=-1)
    np.testing.assert_allclose(dist, np.broadcast_to(sk.radii_nm[sk.edges, None], dist.shape))
    cfg = load_config(
        overrides={
            "skeleton": {"radius_mode": "line", "show_branches": False, "show_endpoints": False}
        }
    )
    assert [t.name for t in skeleton_figure(sk, cfg).layers] == ["Centerline"]
