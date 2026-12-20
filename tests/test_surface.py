"""Analytic shapes and Plotly trace checks; no file-backed volumes."""

import numpy as np
import pytest

from ras.visualization.geometry import Grid
from ras.visualization.surface import (
    Mesh,
    bricks_figure,
    clip_mesh,
    mesh_figure,
    simplify_mesh,
    smooth_mesh,
    surface_mesh,
)


@pytest.mark.parametrize("method", ["marching_cubes", "zmesh"])
def test_voxel_and_cavity_winding(method):
    if method == "zmesh":
        pytest.importorskip("zmesh")
    grid = Grid((5, 6, 8), (2, 4, 6), (1e7, -30, 17))
    mask = np.zeros(grid.shape_zyx, bool)
    mask[0, 2, 6] = True
    m = surface_mesh(mask, grid, method=method)
    # One boundary voxel becomes an octahedron with semiaxes 1, 2, 3 nm.
    center = grid.centers((0, 2, 6))
    np.testing.assert_array_equal(m.bounds_nm, center + np.array([[-1, -2, -3], [1, 2, 3]]))
    assert m.is_watertight and m.is_winding_consistent
    assert m.area_nm2 == pytest.approx(28)
    assert m.signed_volume_nm3 == m.volume_nm3 == pytest.approx(8)
    assert len(m.edges) == len(np.unique(m.edges, axis=0)) == 12
    assert (m.edges[:, 0] < m.edges[:, 1]).all()
    radial = m.vertices_nm - center
    np.testing.assert_allclose(m.vertex_normals, radial / np.linalg.norm(radial, axis=1)[:, None])

    mask[:] = True
    solid = surface_mesh(mask, grid, method=method)
    mask[2, 2, 3] = False
    hollow = surface_mesh(mask, grid, method=method)
    np.testing.assert_array_equal(hollow.bounds_nm, grid.bounds_nm)
    assert hollow.volume_nm3 == pytest.approx(solid.volume_nm3 - 8)
    delta = hollow.vertices_nm[hollow.faces].mean(1) - grid.centers((2, 2, 3))
    inner = (np.abs(delta) < grid.spacing_xyz_nm / 2).all(1)
    assert inner.sum() == 8
    assert ((delta[inner] * hollow.face_normals[inner]).sum(1) < 0).all()


def test_invalid_or_open_mesh_has_no_enclosed_volume():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    assert Mesh(v, f).volume_nm3 == pytest.approx(1 / 6)
    assert Mesh(v, f[:-1]).signed_volume_nm3 is None
    assert Mesh(v, f[:, ::-1]).signed_volume_nm3 == pytest.approx(-1 / 6)
    assert Mesh(v, f[:, ::-1]).volume_nm3 is None
    f[0] = f[0, ::-1]
    bad = Mesh(v, f)
    assert bad.is_watertight and not bad.is_winding_consistent and bad.volume_nm3 is None
    for face in ([[1, 2, 4]], [[0, -1, 1]], [[0, np.inf, 2]]):
        with pytest.raises(ValueError):
            Mesh(v, face)
    v[0, 0] = np.nan
    with pytest.raises(ValueError):
        Mesh(v, f)


@pytest.mark.parametrize(
    "grid, normal",
    [
        (Grid((1, 1, 1), (2, 4, 6), (-5, 10, 8)), (1, -2, 3)),
        (Grid((3, 5, 7), (4, 4, 40), (43000, 880000, 17520)), (1, -0.2, 0.2)),
    ],
)
def test_oblique_cut_shares_intersections_and_leaves_an_open_disk(grid, normal):
    mesh = surface_mesh(np.ones(grid.shape_zyx), grid)
    center = grid.bounds_nm.mean(0)
    half = clip_mesh(mesh, center, normal)
    assert ((half.vertices_nm - center) @ normal >= -1e-8).all()
    assert len(np.unique(half.vertices_nm, axis=0)) == len(half.vertices_nm)
    np.testing.assert_allclose(np.linalg.norm(half.face_normals, axis=1), 1)
    assert half.area_nm2 == pytest.approx(mesh.area_nm2 / 2)
    assert len(half.vertices_nm) - len(half.edges) + len(half.faces) == 1
    assert half.is_winding_consistent and not half.is_watertight and half.volume_nm3 is None
    with pytest.raises(ValueError):
        clip_mesh(mesh, center, (0, 0, 0))


def test_physical_filters_and_rendering_controls():
    from ras.visualization.config import load_config

    grid = Grid((5, 7, 9), (2, 4, 8), (20, 30, 40))
    mask = np.ones(grid.shape_zyx, bool)
    mask[1:4, 2:5, 2:7] = False
    original = mask.copy()
    base = surface_mesh(mask, grid)
    cfg = load_config(
        overrides={
            "surface": {"smooth": True, "smoothing_nm": 3, "simplify": True, "simplify_nm": 5},
            "wiremesh": {"enabled": True, "line_width_px": 2},
        }
    )
    result = surface_mesh(mask, grid, config=cfg)
    expected = simplify_mesh(smooth_mesh(base, 3), 5)
    np.testing.assert_array_equal(mask, original)
    np.testing.assert_allclose(result.vertices_nm, expected.vertices_nm)
    assert len(result.faces) < len(base.faces) and result.volume_nm3 > 0
    assert result.area_nm2 != base.area_nm2
    solid, wire = mesh_figure(result, cfg, opacity=0.25).layers
    assert solid.opacity == 0.25 and wire.width_px == 2
    np.testing.assert_allclose(solid.normals, result.vertex_normals)
    np.testing.assert_array_equal(wire.xyz, result.vertices_nm[result.edges])
    assert mesh_figure(base, cfg, smooth=False, wire=False).layers[0].normals is None
    cones = mesh_figure(base, cfg, normals=True).layers[-1]
    assert cones.name == "Face normals" and 0 < len(cones.xyz) // 9 <= 160
    center = cones.xyz[:8].mean(0)
    np.testing.assert_allclose(center, base.vertices_nm[base.faces[0]].mean(0))
    axis = cones.xyz[8] - center
    np.testing.assert_allclose(axis / np.linalg.norm(axis), base.face_normals[0], atol=1e-12)


def test_bricks_keep_id_interfaces_and_integer_index_centers():
    from ras.visualization.config import load_config
    from ras.visualization.roi import ROI

    iid = 2**60 + 1
    grid = Grid((2, 2, 4), (2, 3, 7), (10, 20, 30))
    labels = np.full(grid.shape_zyx, iid, np.uint64)
    labels[:, :, 2:] = iid + 1
    roi = ROI("pair", np.zeros_like(labels), labels, grid)
    fig = bricks_figure(roi, [iid, iid + 1], surface_only=True, opacity=0.3)
    a, b = fig.layers
    assert a.visible and b.visible and a.color != b.color
    assert str(iid) in a.name and str(iid + 1) in b.name
    assert a.opacity == 0.3 and len(a.faces) == len(b.faces) == 48
    shell = Mesh(a.xyz, a.faces)
    np.testing.assert_array_equal(shell.bounds_nm, [[10, 20, 30], [14, 26, 44]])
    assert shell.volume_nm3 == pytest.approx(8 * grid.voxel_volume_nm3)
    full = bricks_figure(roi, iid, config=load_config("index_space"))
    assert full.index_space and not fig.index_space
    assert len(full.layers[0].faces) == 96
    x = full.layers[0].xyz[:, 0]
    assert (min(x), max(x)) == (-0.5, 1.5)
