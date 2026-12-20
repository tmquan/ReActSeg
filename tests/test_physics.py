"""Exercise Newton on CPU and, when installed, Viser on loopback."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ras.visualization.geometry import color_rgb, from_scene
from ras.visualization.physics import (
    Rod,
    RodState,
    analytic_fixture,
    branched_rod,
    physics_figure,
    physics_layers,
    rod_from_skeleton,
    simulate_newton,
)
from ras.visualization.viser import ViserInstance, start_viser


@pytest.fixture
def skel():
    # The path turns a corner, skips a side branch and starts far from the origin.
    return SimpleNamespace(
        vertices_nm=np.array([[1000, 0, 0], [1000, 2000, 0], [0, 0, 0], [1000, 0, 100]])
        + [1_000_000, -2000, 333],
        edges=np.array([[2, 0], [0, 1], [0, 3]]),
        radii_nm=np.array([75, 50, 100, 999]),
        longest_path=lambda: np.array([2, 0, 1]),
    )


def test_ordered_physical_path_and_anchor_frame(skel):
    rod = rod_from_skeleton(skel, segments=3)
    local = rod.to_local_um(rod.rest_nm)
    np.testing.assert_allclose(local, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]])
    np.testing.assert_allclose(rod.to_world_nm(local), rod.rest_nm)
    np.testing.assert_array_equal(rod.anchors_nm, skel.vertices_nm[[2, 0]])
    assert rod.radius_nm == 75
    state = analytic_fixture(rod, tip_fraction=0.125)
    assert state.backend == "Analytic fixture"
    np.testing.assert_array_equal(state.deformed_nm[:2], rod.anchors_nm)
    np.testing.assert_allclose(state.displacement_nm[-1], [0, 0, -250])
    np.testing.assert_allclose(state.probe_nm, state.deformed_nm[-2:].mean(0))


def test_shared_junction_never_connects_siblings(skel):
    from ras.visualization.config import load_config
    from ras.visualization.skeleton import Skeleton

    tree = branched_rod(Skeleton(skel.vertices_nm, skel.edges, skel.radii_nm))
    np.testing.assert_array_equal(tree.edges, [[0, 1], [1, 2], [1, 3]])
    state = analytic_fixture(tree)
    layers = {name: xyz for name, xyz, *_ in physics_layers(state, load_config().physics)}
    np.testing.assert_array_equal(layers["Rest"], tree.rest_nm[tree.edges])
    np.testing.assert_array_equal(layers["Deformed"][1:, 0], [state.deformed_nm[1]] * 2)
    np.testing.assert_allclose(state.probe_nm, state.deformed_nm[[1, 3]].mean(0))
    with pytest.raises(ValueError, match="tree order"):
        Rod(tree.rest_nm, tree.radius_nm, [[0, 1], [3, 2], [2, 3]])


def test_invalid_rod_and_frame_inputs(skel):
    rod = rod_from_skeleton(skel)
    for convert in (rod.to_local_um, rod.to_world_nm):
        for bad in ([1, 2], [0, np.inf, 0], [np.nan, 0, 0]):
            with pytest.raises(ValueError):
                convert(bad)
    with pytest.raises(ValueError):
        Rod(rod.rest_nm, 0)
    with pytest.raises(ValueError):
        RodState(rod, rod.rest_nm[:-1], "bad")
    with pytest.raises(ValueError):
        simulate_newton(rod, load=np.nan)
    skel.longest_path = lambda: np.array([1])
    with pytest.raises(ValueError, match="positive length"):
        rod_from_skeleton(skel)


def test_newton_scene_nm_and_initial_visibility(skel):
    from ras.visualization.config import load_config

    cfg = load_config(
        "newton",
        overrides={
            "physics": {"show_rest_state": False},
            "renderer": {"width": 160, "height": 120},
        },
    )
    state = analytic_fixture(rod_from_skeleton(skel))
    fig = physics_figure(state, cfg)
    layers = {layer.name: layer for layer in fig.layers}
    assert state.backend in fig.title
    assert not layers["Rest"].visible
    np.testing.assert_allclose(layers["Anchors"].xyz, state.rod.anchors_nm)
    start, end = layers["Displacement"].xyz.transpose(1, 0, 2)
    np.testing.assert_allclose(end - start, state.displacement_nm)
    image = fig.render()
    layers["Rest"].visible = True
    assert np.any(image != fig.render())


def test_newton_cpu_clamps_root_and_responds_to_probe(skel):
    pytest.importorskip("newton", minversion="1.9")
    rod = rod_from_skeleton(skel, segments=12)
    unloaded = simulate_newton(rod, device="cpu", load=0)
    loaded = simulate_newton(rod, device="cpu")
    assert "Newton" in loaded.backend and "cpu" in loaded.backend
    np.testing.assert_allclose(unloaded.displacement_nm, 0, atol=0.1)
    np.testing.assert_allclose(loaded.deformed_nm[:2], rod.anchors_nm, atol=1e-4, rtol=0)
    assert loaded.displacement_nm[-1] @ rod.probe_axis > 1
    assert np.isfinite(loaded.deformed_nm).all()


def test_recorded_steps_match_independent_newton_solves(skel):
    rod = rod_from_skeleton(skel, segments=6)
    state = simulate_newton(rod, steps=12, record=True)
    frames = state.trajectory_nm
    assert frames.shape == (13, 7, 3) and not frames.flags.writeable
    np.testing.assert_array_equal(frames[0], rod.rest_nm)
    np.testing.assert_allclose(frames[:, :2] - rod.anchors_nm, 0, atol=1e-4)
    for step in (5, 12):
        independent = simulate_newton(rod, steps=step)
        assert independent.trajectory_nm is None
        np.testing.assert_allclose(frames[step], independent.deformed_nm, rtol=0, atol=1e-5)

    layers = {layer.name: layer for layer in physics_figure(state).layers}
    assert layers["Rest"].frames is layers["Anchors"].frames is None
    np.testing.assert_array_equal(layers["Deformed"].frames, frames[:, rod.edges])
    np.testing.assert_array_equal(layers["Displacement"].frames[:, :, 1], frames)
    np.testing.assert_allclose(layers["Probe"].frames[:, 0], frames[:, rod.edges[-1]].mean(1))


def test_inline_viser_recording_and_cleanup(skel, monkeypatch):
    from base64 import b64decode
    from html import unescape
    from socket import socket

    newton = pytest.importorskip("newton", minversion="1.9")
    pytest.importorskip("viser", minversion="1.1.1")
    import msgspec
    import zstandard

    from ras.visualization.surface import Mesh, mesh_figure
    from ras.visualization.viser import notebook_html

    ports = []
    close = newton.viewer.ViewerViser.close

    def track_close(viewer):
        ports.append(viewer.server.get_port())
        close(viewer)

    monkeypatch.setattr(newton.viewer.ViewerViser, "close", track_close)

    def recording(scene):
        markup = notebook_html(scene)
        assert 'srcdoc="' in markup and 'height="400"' in markup and '<iframe src="' not in markup
        data = unescape(markup).split('window.__VISER_EMBED_DATA__="', 1)[1].split('"', 1)[0]
        # Viser 1.1 stores length-prefixed MessagePack metadata before the geometry buffers.
        raw = zstandard.ZstdDecompressor().decompress(b64decode(data)[8:])
        return msgspec.msgpack.decode(raw[8 : 8 + int.from_bytes(raw[:8], "little")])

    iid = 2**63 + 1
    surface = mesh_figure(Mesh(skel.vertices_nm, [[2, 0, 1]]), iid=iid, wire=True)
    surface.layers[1].visible = False
    static = recording(surface)
    assert static["durationSeconds"] == 0
    assert any(
        m.get("name") == "/Wire" and m.get("visible") is False for _, m in static["messages"]
    )
    scene = physics_figure(simulate_newton(rod_from_skeleton(skel), steps=8, record=True))
    scene.layers.extend(surface.layers)
    clip = recording(scene)
    assert clip["durationSeconds"] == pytest.approx(8 / 60 + 0.5)
    messages = clip["messages"]
    assert sum(m["type"] == "MeshMessage" and m["name"] == f"/ID {iid}" for _, m in messages) == 1
    assert {m["name"] for t, m in messages if t} == {"/Deformed", "/Displacement", "/Probe"}
    np.testing.assert_allclose(sorted({t for t, _ in messages}), np.arange(9) / 60)

    monkeypatch.setattr(newton.viewer.ViewerViser, "log_mesh", Mock(side_effect=RuntimeError))
    with pytest.raises(RuntimeError):
        notebook_html(surface)
    assert len(ports) == 3
    for port in ports:
        with socket() as probe:
            assert probe.connect_ex(("127.0.0.1", port)) != 0


def test_explicit_engine_requests_do_not_silently_substitute(skel, monkeypatch):
    monkeypatch.setitem(sys.modules, "newton", None)
    monkeypatch.setitem(sys.modules, "viser", None)
    with pytest.raises(ImportError, match="Newton"):
        simulate_newton(rod_from_skeleton(skel))
    with pytest.raises(ImportError, match="viser"):
        start_viser({1: ViserInstance(skel)})


def test_viser_loopback_units_selection_toggles_and_cleanup(skel, monkeypatch):
    from contextlib import closing
    from http.client import HTTPConnection
    from socket import socket

    newton = pytest.importorskip("newton", minversion="1.9")
    viser = pytest.importorskip("viser", minversion="1.1.1")
    from ras.visualization.config import load_config
    from ras.visualization.surface import Mesh

    share = Mock(side_effect=AssertionError("unexpected share request"))
    monkeypatch.setattr(viser.ViserServer, "request_share_url", share)
    cfg = load_config("newton", {"physics": {"show_rest_state": False}})
    mesh = Mesh(skel.vertices_nm, [[2, 0, 1]])
    state = simulate_newton(rod_from_skeleton(skel), device="cpu", steps=4)
    a, b = 2**60 + 1, 2**60 + 2
    items = {a: ViserInstance(mesh, skel, state), b: ViserInstance(mesh)}
    viewer = start_viser(items, cfg, port=0)
    try:
        assert isinstance(viewer, newton.viewer.ViewerViser)
        assert viewer.is_running() and callable(viewer.show_notebook)
        assert viewer.server.get_host() == "127.0.0.1"
        port = viewer.get_port()
        assert port == viewer.server.get_port() > 0
        assert viewer.server.request_share_url() is None
        share.assert_not_called()
        with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as client:
            client.request("GET", "/")
            with client.getresponse() as response:
                assert response.status == 200

        controls = _live_controls(viewer)
        selector = controls["Instance"]
        assert selector.options == ("All", str(a), str(b))
        node = viewer.server.scene.get_handle_by_name
        prefix = f"/instances/{a}/"
        assert prefix + "Mesh" in viewer._meshes
        assert node(prefix + "Mesh").color == color_rgb(a)
        np.testing.assert_allclose(from_scene(node(prefix + "Mesh").vertices), mesh.vertices_nm)
        np.testing.assert_allclose(
            from_scene(node(prefix + "Skeleton").points), skel.vertices_nm[skel.edges]
        )
        for name, xyz, color, enabled in physics_layers(state, cfg.physics):
            layer = node(prefix + name)
            np.testing.assert_allclose(from_scene(layer.points), xyz, atol=0.04, rtol=0)
            np.testing.assert_array_equal(layer.colors, color)
            assert layer.visible == enabled
        selector.value = str(b)
        assert not node(prefix + "Probe").visible and node(f"/instances/{b}/Mesh").visible
        controls["Mesh"].value = False
        assert not node(f"/instances/{b}/Mesh").visible
        controls["Rest"].value = True
        assert not node(prefix + "Rest").visible
        selector.value = "All"
        assert node(prefix + "Rest").visible and not node(prefix + "Mesh").visible
    finally:
        viewer.stop()

    def assert_closed():
        with socket() as probe:
            assert probe.connect_ex(("127.0.0.1", port)) != 0

    def fail_mesh(viewer, *args, **kwargs):
        assert viewer.get_port() == port
        raise RuntimeError("scene failed")

    assert not viewer.is_running()
    assert_closed()
    monkeypatch.setattr(newton.viewer.ViewerViser, "log_mesh", fail_mesh)
    with pytest.raises(RuntimeError, match="scene failed"):
        start_viser(items, cfg, port=port).stop()
    assert_closed()


def _live_controls(viewer):
    # Exercise the registered Viser callbacks without a browser.
    return {w.label: w for w in viewer.server.gui._gui_input_handle_from_uuid.values()}


def test_open_viewer_newton_sections_wire_and_fitted_gaussians():
    newton = pytest.importorskip("newton", minversion="1.9")
    pytest.importorskip("viser", minversion="1.1.1")
    from scipy.spatial.transform import Rotation

    from ras.visualization import Grid, ROI, load_config, open_viewer
    from ras.visualization.geometry import to_scene

    a, b = np.uint64(2**64 - 3), np.uint64(2**64 - 2)
    grid = Grid((5, 6, 8), [12, 29, 47], [1_000_001, -2245.5, 1970.1])
    labels = np.zeros(grid.shape_zyx, dtype=np.uint64)
    labels[1:3, 1:3, 1:4] = a
    labels[2:5, 3:6, 4:7] = b
    raw = np.arange(labels.size, dtype=np.uint8).reshape(labels.shape)
    roi = ROI("microscope", raw, labels, grid)
    spec = load_config(
        "dataset_inspection",
        {"wiremesh": {"enabled": True, "line_width_px": 1.7}, "gaussian": {"enabled": True}},
    )
    viewer = open_viewer(roi, [a, b], spec=spec)
    try:
        assert isinstance(viewer, newton.viewer.ViewerViser)
        controls = _live_controls(viewer)
        selector = controls["Instance"]
        node = viewer.server.scene.get_handle_by_name
        prefix = f"/instances/{a}/"
        other = node(f"/instances/{b}/Mesh")
        image = node("/em")
        assert np.any(image.image[1, 2] != raw[2, 1, 2])
        np.testing.assert_allclose(from_scene(viewer._camera_request[1]), grid.bounds_nm.mean(0))
        np.testing.assert_allclose(from_scene(image.position), grid.bounds_nm.mean(0))
        np.testing.assert_allclose(
            from_scene([image.render_width, image.render_height]), grid.extent_nm[:2]
        )
        wire = node(prefix + "Wiremesh")
        assert wire.visible and wire.thickness == pytest.approx(spec.wiremesh.line_width_px)
        controls["Wiremesh"].value = False
        assert not wire.visible
        splats = node(prefix + "Gaussians")
        asset = viewer._gaussian_splats[prefix + "Gaussians"]["gaussian"]
        assert isinstance(asset, newton.Gaussian) and asset.count == 8
        np.testing.assert_allclose(
            np.average(from_scene(asset.positions), axis=0, weights=asset.opacities),
            grid.centers(np.argwhere(roi.mask(a))).mean(0),
            atol=0.04,
            rtol=0,
        )
        # Twelve foreground voxels in eight guided groups guarantee a singleton.
        i = asset.opacities.argmin()
        axes = Rotation.from_quat(asset.rotations[i]).as_matrix() * from_scene(asset.scales[i])
        np.testing.assert_allclose(axes @ axes.T, np.diag(grid.spacing_xyz_nm**2 / 12), atol=1e-5)
        assert not splats.visible
        controls["Gaussians"].value = True
        assert splats.visible

        hit = to_scene(grid.centers((2, 1, 2)))
        image._impl.click_cb[0].callback(
            SimpleNamespace(ray_origin=hit - [0, 0, 1], ray_direction=[0, 0, 1])
        )
        assert selector.value == str(a) and controls["Section"].value == 1
        assert splats.visible and not other.visible
        selector.value = "All"
        other._impl.click_cb[0].callback(None)
        assert selector.value == str(b) and other.visible and not splats.visible
        controls["Plane"].value = "yz"
        controls["Image"].value = "Raw EM"
        section = node("/em")
        np.testing.assert_array_equal(section.image[..., 0], raw[:, :, 4])
        np.testing.assert_allclose(from_scene(section.position)[0], grid.centers((0, 0, 4))[0])
        controls["Image"].value = "Hidden"
        assert not node("/em").visible
    finally:
        viewer.stop()


@pytest.mark.parametrize("port", [-1, 65536, True, "8080"])
def test_viser_rejects_bad_ports_before_binding(port):
    with pytest.raises(ValueError, match="port"):
        start_viser({1: ViserInstance(None)}, port=port)
