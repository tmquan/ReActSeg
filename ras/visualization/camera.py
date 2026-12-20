"""A common right / down / forward basis for image pixels and 3-D viewers."""

import numpy as np


def view_axes(camera):
    if camera.orientation != "isometric":
        x, y, z = np.eye(3)
        return {"xy": (x, y, z), "xz": (x, z, -y), "yz": (y, z, x)}[camera.orientation]
    a, e = np.deg2rad((camera.azimuth_deg, camera.elevation_deg))
    right = np.array([-np.sin(a), np.cos(a), 0])
    forward = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return right, np.cross(forward, right), forward


def frame(grid, config):
    """Return ray origin of pixel (0,0), unit basis, nm/pixel, and full ray depth."""
    right, down, forward = view_axes(config.camera)
    w, h = config.renderer.width, config.renderer.height
    sx, sy, depth = np.abs([right, down, forward]) @ grid.extent_nm
    pixel = max(sx / w, sy / h) if config.camera.fit_to_roi else config.camera.vertical_fov_nm / h
    origin = (
        grid.bounds_nm.mean(0) - (((w - 1) * right + (h - 1) * down) * pixel + depth * forward) / 2
    )
    return origin, right, down, forward, float(pixel), float(depth)


def section_sites(grid, position, shape, dx, dy, forward, device):
    """Cast parallel Newton rays onto a physical section; return fractional ZYX and support.

    Newton supplies intersections, not lit RGB. Sample intensities and discrete labels
    separately so lighting, display gamma and color quantization cannot affect either.
    """
    import newton
    import warp as wp

    from .geometry import to_scene

    h, w = shape
    center = grid.bounds_nm.mean(0)
    right, down = (axis / np.linalg.norm(axis) for axis in (dx, dy))
    half = np.abs([right, down]) @ grid.extent_nm / 2
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    plane = corners @ np.stack([right, down]) + forward * ((position - center) @ forward)
    distance = grid.extent_nm.max()
    first = position - ((w - 1) * dx + (h - 1) * dy) / 2
    start = first - center - forward * distance
    origins = start + np.arange(w)[:, None] * dx + np.arange(h)[:, None, None] * dy
    bundle = np.empty((h, w, 1, 2, 3), dtype=np.float32)
    bundle[:, :, 0, 0] = to_scene(origins)
    bundle[:, :, 0, 1] = forward
    device = wp.get_preferred_device() if device == "auto" else wp.get_device(device)
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(
            -1,
            mesh=newton.Mesh(to_scene(plane), [0, 1, 2, 0, 2, 3], compute_inertia=False),
            cfg=builder.ShapeConfig(
                density=0, has_shape_collision=False, has_particle_collision=False
            ),
        )
        model = builder.finalize(device=device)
        camera = newton.sensors.SensorCamera(model, load_textures=False)
        camera.default_render_config.enable_backface_culling = False
        depth = camera.allocate_image_depth(1, w, h)
        pose = wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transform)
        camera.update(model.state(), pose, wp.array(bundle, dtype=wp.vec3), depth_image=depth)
        hits = depth.numpy()[0] > 0
    # The plane is perpendicular to the rays. Reconstruct at the exact requested
    # depth to prevent float32 ray jitter from changing a nearest-label tie.
    zyx = grid.index(center + origins + forward * distance)
    hits &= ((zyx >= -0.5) & (zyx < np.array(grid.shape_zyx) - 0.5)).all(-1)
    return zyx, hits
