"""Shared geometry for Newton's inline ViewerViser and headless SensorCamera."""

import os
from dataclasses import dataclass, field

import numpy as np

from .camera import frame
from .geometry import Grid, to_scene


@dataclass
class Layer:
    """Triangles, independent line pairs, or point markers in one physical frame."""

    name: str
    xyz: np.ndarray
    color: tuple | np.ndarray
    faces: np.ndarray | None = None
    normals: np.ndarray | None = None
    opacity: float = 1.0
    width_px: float = 2.0
    visible: bool = True
    frames: np.ndarray | None = None

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=float)
        if (
            self.xyz.ndim not in (2, 3)
            or self.xyz.shape[-1] != 3
            or (self.xyz.ndim == 3 and self.xyz.shape[1] != 2)
            or not np.isfinite(self.xyz).all()
        ):
            raise ValueError("expected finite XYZ points or pairs of XYZ endpoints")
        if not 0 <= self.opacity <= 1 or not 0 < self.width_px < np.inf:
            raise ValueError("invalid opacity or line width")
        if self.frames is not None and (
            self.faces is not None
            or self.frames.shape[1:] != self.xyz.shape
            or len(self.frames) < 2
            or not np.isfinite(self.frames).all()
            or not np.array_equal(self.frames[-1], self.xyz)
        ):
            raise ValueError("expected point or line frames ending at the displayed XYZ")


def cones(name, starts, directions, length, color):
    """A single indexed mesh for direction glyphs with bases at the given positions."""
    axis = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    u = np.cross(axis, np.eye(3)[np.abs(axis).argmin(axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = np.arange(8)[:, None] * (np.pi / 4)
    ring = u[:, None] * np.cos(angle) + v[:, None] * np.sin(angle)
    vertices = starts[:, None] + length * np.concatenate((ring * 0.24, axis[:, None]), axis=1)
    base = np.arange(len(starts))[:, None] * 9
    a = base + np.arange(8)
    faces = np.stack((a, np.roll(a, -1, axis=1), np.broadcast_to(base + 8, a.shape)), axis=-1)
    return Layer(name, vertices.reshape(-1, 3), color, faces=faces.reshape(-1, 3))


def _ribbons(pairs, forward, width):
    """Batch screen-width edges into one mesh, not one body per wire."""
    a, b = pairs.transpose(1, 0, 2)
    side = np.cross(b - a, forward)
    length = np.linalg.norm(side, axis=1, keepdims=True)
    side *= (width / 2) / np.where(length > 0, length, 1)
    verts = np.stack((a - side, a + side, b + side, b - side), axis=1)
    faces = np.arange(len(a))[:, None] * 4 + [0, 1, 2, 0, 2, 3]
    return verts.reshape(-1, 3), faces.reshape(-1, 3)


def _add_layer(builder, layer, center, forward, pitch):
    import newton
    import warp as wp

    cfg = newton.ModelBuilder.ShapeConfig(
        density=0, has_shape_collision=False, has_particle_collision=False
    )
    xyz = to_scene(layer.xyz - center)
    colors = np.asarray(layer.color, dtype=float) / 255
    if layer.faces is None and xyz.ndim == 2:
        radius = float(to_scene(pitch * layer.width_px / 2))
        for point in xyz:
            pose = wp.transform(wp.vec3(*point), wp.quat_identity())
            builder.add_shape_sphere(-1, xform=pose, radius=radius, cfg=cfg, color=tuple(colors))
        return

    def add(vertices, faces, color, normals=None):
        asset = newton.Mesh(
            vertices, faces.ravel(), normals=normals, compute_inertia=False, is_solid=False
        )
        builder.add_shape_mesh(-1, mesh=asset, cfg=cfg, color=tuple(color), opacity=layer.opacity)

    if layer.faces is not None:
        add(xyz, layer.faces, colors, layer.normals)
    elif colors.ndim == 1:
        add(*_ribbons(xyz, forward, to_scene(pitch * layer.width_px)), colors)
    else:
        for color in np.unique(colors, axis=0):
            group = xyz[np.all(colors == color, axis=1)]
            add(*_ribbons(group, forward, to_scene(pitch * layer.width_px)), color)


def camera_rays(grid, config, device, zoom=1.0):
    """Parallel rays in a crop-centred µm frame; avoid float32 global-coordinate drift."""
    import warp as wp

    _, right, down, forward, pitch, depth = frame(grid, config)
    pitch /= zoom
    h, w = config.renderer.height, config.renderer.width
    rays = np.empty((h, w, 1, 2, 3), np.float32)
    x = (np.arange(w) - (w - 1) / 2) * pitch
    y = (np.arange(h) - (h - 1) / 2) * pitch
    rays[:, :, 0, 0] = to_scene(
        x[:, None] * right + y[:, None, None] * down - (depth / 2 + grid.extent_nm.max()) * forward
    )
    rays[:, :, 0, 1] = forward
    return wp.array(rays, dtype=wp.vec3, device=device)


def _render(layers, grid, config, zoom):
    """A separate Newton world for each translucent layer, depth-sorted per pixel."""
    import newton
    import warp as wp

    r = config.renderer
    if r.backend != "newton":
        raise ValueError("3D scenes require renderer.backend='newton'")
    if not layers:
        return np.full((r.height, r.width, 3), np.rint(np.array(r.background) * 255), np.uint8)
    _, _, _, forward, pitch, _ = frame(grid, config)
    center = grid.bounds_nm.mean(0)
    device = wp.get_preferred_device() if r.device == "auto" else wp.get_device(r.device)
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        for layer in layers:
            builder.begin_world()
            _add_layer(builder, layer, center, forward, pitch / zoom)
            builder.end_world()
        model = builder.finalize(device=device)
        camera = newton.sensors.SensorCamera(model, load_textures=False)
        camera.default_render_config.enable_backface_culling = False
        size = (len(layers), r.width, r.height)
        poses = wp.array([[0, 0, 0, 0, 0, 0, 1]] * len(layers), dtype=wp.transform)
        rays = camera_rays(grid, config, device, zoom)
        depth = camera.allocate_image_depth(*size)
        indices = camera.allocate_image_shape_index(*size)
        normals = camera.allocate_image_normal(*size)
        camera.update(
            model.state(),
            poses,
            rays,
            depth_image=depth,
            shape_index_image=indices,
            normal_image=normals,
        )
        distances = depth.numpy()
        shape_ids = indices.numpy()
        cosine = np.abs(normals.numpy() @ forward.astype(np.float32))
        palette = model.shape_color.numpy()

    # The sensor reports the closest surface per world. Blend those hits from back to front.
    rgb = np.full((r.height, r.width, 3), r.background, np.float32)
    alpha = np.asarray([layer.opacity for layer in layers], np.float32)
    shaded = np.asarray([layer.faces is not None for layer in layers])
    row, col = np.ogrid[: r.height, : r.width]
    for world in np.argsort(-distances, axis=0, kind="stable"):
        ids = shape_ids[world, row, col]
        hit = ids < len(palette)
        shade = np.where(shaded[world], 0.28 + 0.72 * cosine[world, row, col], 1.0)
        ink = palette[ids[hit]] * shade[hit, None]
        rgb[hit] += alpha[world[hit], None] * (ink - rgb[hit])
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


@dataclass
class NewtonScene:
    """A notebook preview and a headless RGB render of the same Newton geometry."""

    config: object
    title: str = ""
    layers: list[Layer] = field(default_factory=list)
    index_space: bool = False

    def bounds(self, *, playback=False):
        """Include hidden layers and, for playback, the full range of motion."""
        arrays = [
            layer.frames if playback and layer.frames is not None else layer.xyz
            for layer in self.layers
            if layer.xyz.size
        ]
        points = [xyz.reshape(-1, 3) for xyz in arrays]
        return np.min([p.min(0) for p in points], axis=0), np.max(
            [p.max(0) for p in points], axis=0
        )

    def render(self, *, grid=None, config=None, zoom=1.0):
        """Render a calibrated, orthographic RGB image without a browser."""
        if not 0 < zoom < np.inf:
            raise ValueError("expected positive finite zoom")
        layers = [item for item in self.layers if item.xyz.size]
        if grid is None and layers:
            low, high = self.bounds()
            pad = max((high - low).max() * 0.08, 0.5)
            grid = Grid((1, 1, 1), high - low + 2 * pad, low - pad)
        return _render([item for item in layers if item.visible], grid, config or self.config, zoom)

    def _ipython_display_(self):
        """Embed the Newton recording in the output, also for remote kernels."""
        from importlib.util import find_spec

        from IPython.display import HTML, display

        from .viser import notebook_html

        title = (
            f"{self.title or 'Newton scene'} · {'index space' if self.index_space else 'XYZ nm'}"
        )
        print(title)
        if not any(layer.xyz.size for layer in self.layers):
            print("No geometry to display.")
            return
        interactive = find_spec("viser") is not None
        if not interactive or os.getenv("RAS_NOTEBOOK_PREVIEWS") == "1":
            from PIL import Image

            # A separate PNG survives static viewers that select HTML and then strip the iframe.
            renderer = self.config.renderer
            scale = min(1, 720 / max(renderer.width, renderer.height))
            size = {k: max(1, round(getattr(renderer, k) * scale)) for k in ("width", "height")}
            preview = self.config.model_copy(update={"renderer": renderer.model_copy(update=size)})
            display(
                Image.fromarray(self.render(config=preview)),
                metadata={"image/png": {"alt": f"Orthographic view: {title}"}},
            )
        if interactive:
            display(HTML(notebook_html(self)))
        else:
            print("Static SensorCamera view. Install the notebooks extra for interactive playback.")
