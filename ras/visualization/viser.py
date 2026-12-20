"""Newton ViewerViser recordings for notebooks and an opt-in live microscope."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from html import escape
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np

from .camera import view_axes
from .geometry import color_rgb, from_scene, to_scene
from .newton_scene import Layer
from .physics import RodState, physics_layers

if TYPE_CHECKING:
    from .skeleton import Skeleton
    from .surface import Mesh


@dataclass(frozen=True, eq=False)
class ViserInstance:
    """Co-registered physical geometry for one integer instance ID."""

    mesh: Mesh
    skeleton: Skeleton | None = None
    physics: RodState | None = None


def _viewer(port, *, live=False):
    try:
        import newton
    except ImportError as exc:
        raise ImportError("ViewerViser requires Newton 1.9, Warp and viser") from exc

    class InspectionViewer(newton.viewer.ViewerViser):
        def __init__(self):
            try:
                super().__init__(
                    host="127.0.0.1",
                    port=port,
                    label="ReActSeg · XYZ (µm)",
                    verbose=False,
                    share=False,
                )
            except BaseException:
                if hasattr(self, "server"):
                    self.close()
                raise

        def _setup_gui(self):
            # The microscope owns picking and controls, not a running simulation.
            self.picking_enabled = False
            self.server.gui.configure_theme(dark_mode=live, show_share_button=False)
            self.server.request_share_url = lambda verbose=True: None

        def get_port(self) -> int:
            return self.server.get_port()

        def stop(self) -> None:
            self.close()

    return InspectionViewer()


def _set_camera(viewer, config, low, high):
    _, down, forward = view_axes(config.camera)
    center, span = (low + high) / 2, max(np.linalg.norm(high - low), 1e-3)
    # Newton reapplies its cached camera on every client connection.
    viewer._set_camera_request(center - 1.4 * span * forward, center, -down)
    viewer.server.initial_camera.near = 0.001 * span
    return span


def _log_layer(viewer, path, layer, points, span):
    """Use the same Newton primitives for a recording and a pickable live scene."""
    import warp as wp

    color = np.asarray(layer.color, dtype=float) / 255
    if layer.faces is not None:
        viewer.log_mesh(
            path,
            wp.array(points, dtype=wp.vec3),
            wp.array(layer.faces.ravel(), dtype=wp.uint32),
            color=tuple(color),
            opacity=layer.opacity,
            backface_culling=False,
        )
    elif points.ndim == 3:
        viewer.log_lines(path, points[:, 0], points[:, 1], colors=color, width=layer.width_px / 100)
    else:
        viewer.log_points(path, points, colors=color, radii=span * layer.width_px / 400)

    node = viewer.server.scene.get_handle_by_name(path)
    if layer.faces is not None:
        node.flat_shading = layer.normals is None
    elif points.ndim == 2:
        # Newton defaults to float16; preserve fine motion and distant anchors.
        node.precision = "float32"
        node.points = points
    node.visible = layer.visible
    return node


def notebook_html(scene):
    """Bundle the native Viser player and recording, without a playback server."""
    import warp as wp
    from IPython.utils.capture import capture_output

    from .views import bar_length

    if scene.config.renderer.backend != "newton":
        raise ValueError("3D scenes require renderer.backend='newton'")
    low, high = scene.bounds(playback=True)
    center = (low + high) / 2
    low, high = to_scene([low - center, high - center])
    # Viser prints a URL even in quiet mode. It expires before this output is displayed.
    with capture_output(stderr=False), wp.ScopedDevice("cpu"), closing(_viewer(0)) as viewer:
        span = _set_camera(viewer, scene.config, low, high)
        recording = viewer.server.get_scene_serializer()
        viewer.begin_frame(0.0)
        cell = bar_length(span)
        unit = "voxels" if scene.index_space else "nm"
        viewer.server.scene.add_grid(
            f"/Grid · {from_scene(cell):g} {unit}",
            width=10 * cell,
            height=10 * cell,
            cell_size=cell,
            section_size=cell,
            cell_color=(150, 150, 150),
            section_color=(110, 110, 110),
            position=(0, 0, low[2] - 0.05 * span),
            visible=scene.config.camera.orientation == "isometric",
        )
        names = Counter()
        motion = []
        for layer in scene.layers:
            if not layer.xyz.size:
                continue
            names[layer.name] += 1
            n = names[layer.name]
            path = f"/{layer.name}" if n == 1 else f"/{layer.name} ({n})"
            xyz = layer.xyz if layer.frames is None else layer.frames[0]
            node = _log_layer(viewer, path, layer, to_scene(xyz - center), span)
            if layer.frames is not None:
                motion.append((node, layer.frames))
        viewer.end_frame()

        if motion:
            # One VBD step per 60 Hz frame: 4× slow motion, then hold the final pose.
            for i in range(1, max(len(frames) for _, frames in motion)):
                recording.insert_sleep(1 / 60)
                viewer.begin_frame(i / 60)
                for node, frames in motion:
                    if i < len(frames):
                        node.points = to_scene(frames[i] - center)
                viewer.end_frame()
            recording.insert_sleep(0.5)
        html = recording.as_html()

    title = escape(scene.title or "Newton scene")
    return (
        f'<div><iframe title="{title}" srcdoc="{escape(html)}" width="100%" height="400" '
        'style="display:block;border:none" allowfullscreen></iframe></div>'
    )


def _sections(server, roi, config, selector):
    """Place a pickable EM plane in the same world frame as the selected surfaces."""
    from scipy.spatial.transform import Rotation

    from .views import PLANES, slice_rgb

    gui, scene, grid = server.gui, server.scene, roi.grid
    lock = RLock()
    with gui.add_folder("Microscope"):
        plane = gui.add_dropdown("Plane", tuple(PLANES), initial_value="xy")
        section = gui.add_slider("Section", 0, max(1, len(roi.raw) - 1), 1, len(roi.raw) // 2)
        mode = gui.add_dropdown("Image", ("IDs over EM", "Raw EM", "Hidden"))
        window = config.volume.intensity_window
        lo, hi = roi.window if window == "metadata" else window
        low, high = min(lo, float(roi.raw.min())), max(hi, float(roi.raw.max()))
        contrast = gui.add_multi_slider(
            "Window", low, high, (high - low) / 512, (lo, hi), min_range=(high - low) / 512
        )
        gui.add_markdown("Pick a surface or click its section. **All** restores the full scene.")
        status = gui.add_markdown("")

    def redraw(event=None):
        with lock:
            name = plane.value
            axis = PLANES[name]
            selected = None if selector.value == "All" else int(selector.value)
            if event is None or event.target is plane or event.target is selector:
                n = grid.shape_zyx[axis]
                section.max, section.disabled = max(1, n - 1), n == 1
                at = n // 2
                if selected is not None:
                    at = int(
                        roi.mask(selected).sum(tuple(i for i in range(3) if i != axis)).argmax()
                    )
                if section.value != at:
                    section.value = at
                    return
            at = min(max(0, section.value), grid.shape_zyx[axis] - 1)
            center = grid.bounds_nm.mean(0)
            k = 2 - axis
            center[k] = grid.origin_xyz_nm[k] + (at + 0.5) * grid.spacing_xyz_nm[k]
            width, height = to_scene(np.delete(grid.extent_nm, k))
            camera = config.camera.model_copy(update={"orientation": name})
            rotation = Rotation.from_matrix(np.column_stack(view_axes(camera)))
            cfg = config.model_copy(
                update={
                    "volume": config.volume.model_copy(update={"intensity_window": contrast.value}),
                    "segmentation": config.segmentation.model_copy(
                        update={"show_reference": mode.value == "IDs over EM"}
                    ),
                }
            )
            rgb = slice_rgb(roi, name, at, cfg, ids=selected)
            image = scene.add_image(
                "/em",
                np.rint(255 * rgb).astype(np.uint8),
                width,
                height,
                format="png",
                wxyz=np.roll(rotation.as_quat(), 1),
                position=to_scene(center),
                visible=mode.value != "Hidden",
                cast_shadow=False,
            )
            w_nm, h_nm = from_scene([width, height])
            status.content = f"{name.upper()} · {w_nm:g} × {h_nm:g} nm"

            @image.on_click
            def pick(click):
                # Hit-test the original integer array, never the blended RGB texture.
                origin, direction = np.asarray(click.ray_origin), np.asarray(click.ray_direction)
                if abs(direction[k]) < 1e-9:
                    return
                depth = (image.position[k] - origin[k]) / direction[k]
                zyx = np.floor(grid.index(from_scene(origin + depth * direction)) + 0.5).astype(int)
                if depth < 0 or np.any(zyx < 0) or np.any(zyx >= roi.raw.shape):
                    return
                iid = str(roi.labels[tuple(zyx)])
                if iid in selector.options:
                    selector.value = iid
                else:
                    status.content = f"ID {iid} at {tuple(zyx.tolist())} ZYX is not a loaded mesh."

    for widget in (plane, section, mode, contrast, selector):
        widget.on_update(redraw)
    redraw()


def _gaussian_asset(roi, iid, skeleton, opacity):
    import newton
    from scipy.spatial.transform import Rotation

    from .gaussian import fit_gaussians

    mask = roi.mask(iid)
    count = min(8, int(mask.sum()))
    components = fit_gaussians(mask, roi.grid, iid, count=count, skeleton=skeleton)
    weights = np.array([g.weight for g in components])
    # Newton's degree-zero spherical harmonic decodes as RGB = 0.5 + c₀ / √(4π).
    dc = (np.asarray(color_rgb(iid)) / 255 - 0.5) * np.sqrt(4 * np.pi)
    return newton.Gaussian(
        positions=to_scene([g.mean_nm for g in components]),
        rotations=Rotation.from_matrix([g.orientation for g in components]).as_quat(),
        scales=to_scene([g.scale_nm for g in components]),
        sh_coeffs=np.tile(dc, (count, 1)),
        opacities=opacity * weights / weights.max(),
    )


def _populate(viewer, instances, config, roi=None):
    server = viewer.server
    scene, gui = server.scene, server.gui
    # String options avoid rounding 64-bit IDs in the browser.
    selector = None
    if len(instances) > 1 or roi is not None:
        selector = gui.add_dropdown("Instance", options=("All", *map(str, instances)))
    controls, nodes, bounds = {}, [], []

    def register(iid, name, enabled, node):
        if name not in controls:
            controls[name] = gui.add_checkbox(name, initial_value=enabled)
        nodes.append((str(iid), controls[name], node))

    for iid, item in instances.items():
        prefix = f"/instances/{iid}/"
        vertices = to_scene(item.mesh.vertices_nm)
        bounds.extend((vertices.min(0), vertices.max(0)))
        span = np.linalg.norm(np.ptp(vertices, axis=0))
        surface = Layer(
            "Mesh",
            item.mesh.vertices_nm,
            color_rgb(iid),
            faces=item.mesh.faces,
            normals=item.mesh.vertex_normals if config.surface.smooth else None,
            opacity=config.surface.opacity,
        )
        mesh = _log_layer(viewer, prefix + "Mesh", surface, vertices, span)
        register(iid, "Mesh", True, mesh)
        if selector is not None:

            @mesh.on_click
            def select(_event, key=str(iid)):
                selector.value = key

        if config.wiremesh.enabled:
            wire = Layer(
                "Wiremesh",
                item.mesh.vertices_nm[item.mesh.edges],
                (197, 219, 238),
                width_px=config.wiremesh.line_width_px,
            )
            node = _log_layer(viewer, prefix + wire.name, wire, to_scene(wire.xyz), span)
            register(iid, wire.name, True, node)
        if roi is not None and config.gaussian.enabled:
            asset = _gaussian_asset(roi, iid, item.skeleton, config.gaussian.opacity)
            viewer.log_gaussian(prefix + "Gaussians", asset)
            register(iid, "Gaussians", False, scene.get_handle_by_name(prefix + "Gaussians"))
        layers = []
        skel = item.skeleton
        if skel is not None and len(skel.edges):
            edges = skel.vertices_nm[skel.edges]
            layers.append(("Skeleton", edges, (174, 136, 255), config.skeleton.enabled))
        if item.physics is not None:
            gui.add_markdown(f"ID `{iid}` · **{item.physics.backend}**")
            layers.extend(physics_layers(item.physics, config.physics))
            bounds.extend(to_scene(item.physics.deformed_nm))

        for name, xyz_nm, color, enabled in layers:
            width = 10 if xyz_nm.ndim == 2 else (2 if name in ("Displacement", "Skeleton") else 4)
            layer = Layer(name, xyz_nm, color, width_px=width, visible=enabled)
            node = _log_layer(viewer, prefix + name, layer, to_scene(xyz_nm), span)
            register(iid, name, enabled, node)

    def refresh(_event=None):
        selected = selector.value if selector is not None else "All"
        for key, checkbox, node in nodes:
            node.visible = checkbox.value and selected in ("All", key)

    for control in controls.values():
        control.on_update(refresh)
    if selector is not None:
        selector.on_update(refresh)
    refresh()
    if roi is not None:
        bounds.extend(to_scene(roi.grid.bounds_nm))
        _sections(server, roi, config, selector)

    _set_camera(viewer, config, np.min(bounds, axis=0), np.max(bounds, axis=0))


def start_viser(instances: dict[int, ViserInstance], config=None, *, port=8080, roi=None):
    """Start Newton on loopback. Use get_port(), show_notebook() and stop() on the viewer."""
    if not instances:
        raise ValueError("supply at least one instance")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("expected an integer port from 0 to 65535")
    try:
        import warp as wp
    except ImportError as exc:
        raise ImportError("start_viser requires Newton 1.9, Warp and viser") from exc
    if config is None:
        from .config import load_config

        config = load_config("newton")
    if roi is not None:
        if roi.grid is None or config.coordinates.display_space != "physical":
            raise ValueError("synchronized inspection requires physical calibration")
        if not config.segmentation.show_reference or roi.labels is None:
            raise ValueError("enable reference display only in a human inspection view")
        if not set(instances).issubset(roi.instance_ids):
            raise ValueError("a requested instance is absent from this ROI")

    # ViewerViser reads host arrays, regardless of where the rod simulation ran.
    with wp.ScopedDevice("cpu"):
        viewer = _viewer(port, live=True)
        try:
            viewer.begin_frame(0.0)
            _populate(viewer, instances, config, roi)
            viewer.end_frame()
            return viewer
        except BaseException:
            viewer.close()
            raise


def open_viewer(volume, instance_ids, *, spec=None, port=0):
    """Inspect selected IDs in 2D and 3D with a local Newton ViewerViser."""
    from .config import load_config
    from .skeleton import skeletonize
    from .surface import surface_mesh

    spec = spec or load_config("dataset_inspection")
    if not spec.segmentation.show_reference or volume.grid is None:
        raise ValueError("open_viewer requires a calibrated human inspection preset")
    ids = [instance_ids] if np.isscalar(instance_ids) else instance_ids
    items = {}
    for iid in ids:
        mask = volume.mask(iid)
        mesh = surface_mesh(mask, volume.grid, config=spec)
        skeleton = skeletonize(mask, volume.grid) if spec.skeleton.enabled else None
        items[int(iid)] = ViserInstance(mesh, skeleton)
    return start_viser(items, spec, port=port, roi=volume)
