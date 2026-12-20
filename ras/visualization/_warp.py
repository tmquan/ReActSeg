"""Newton ROI intersections and the shared Warp EM ray marcher."""

import numpy as np
import warp as wp

from .geometry import to_scene


def _device(r):
    return wp.get_preferred_device() if r.device == "auto" else wp.get_device(r.device)


def newton_bounds(start, forward, depth, extent, renderer):
    """Cast in local µm; return entry and exit in nm and any parallel axes."""
    import newton

    # Newton treats slopes below 1e-15 as parallel, including cos(90°). Pad
    # those BVH faces one float32 ULP; _rays clips them inclusively in float64.
    parallel = np.abs(forward) < 1e-15
    half = to_scene(extent / 2).astype(np.float32)
    half[parallel] = np.nextafter(half[parallel], np.float32(np.inf))
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    builder.add_shape_box(-1, hx=half[0], hy=half[1], hz=half[2], cfg=cfg)

    # Start strictly outside even when frame() places the camera on a face.
    local = to_scene(start - extent / 2)
    delta = to_scene(depth * forward)
    origins = np.empty((2, *start.shape), dtype=np.float32)
    np.subtract(local, delta, out=origins[0])
    np.add(local, 2 * delta, out=origins[1])
    directions = np.empty_like(origins)
    directions[0], directions[1] = forward, -forward
    with wp.ScopedDevice(_device(renderer)):
        model = builder.finalize()
        normals = wp.empty(origins.size // 3, dtype=wp.vec3)
        newton.intersect_ray(
            model,
            ray_origins=wp.array(origins.reshape(-1, 3), dtype=wp.vec3),
            ray_directions=wp.array(directions.reshape(-1, 3), dtype=wp.vec3),
            ray_worlds=wp.zeros(normals.size, dtype=wp.int32),
            out_normal=normals,
            fast_math=False,
        )
        faces = normals.numpy().reshape(origins.shape)

    # Recover depths on Newton's hit faces in float64 so float32 distance
    # rounding cannot move a nearest-neighbour sample across a voxel boundary.
    slope = faces @ forward
    t = np.maximum(faces, 0) @ extent - np.einsum("...k,...k->...", faces, start)
    np.divide(t, slope, out=t, where=slope != 0)
    near, far = np.clip(t, 0, depth, out=t)
    far[slope[0] == 0] = 0  # A miss has a zero normal.
    return near, far, np.flatnonzero(parallel)


@wp.func
def _sample(data: wp.array3d(dtype=float), p: wp.vec3, linear: bool):
    nx, ny, nz = data.shape[2], data.shape[1], data.shape[0]
    x = wp.clamp(p[0], 0.0, float(nx - 1))
    y = wp.clamp(p[1], 0.0, float(ny - 1))
    z = wp.clamp(p[2], 0.0, float(nz - 1))
    if not linear:
        return data[int(z + 0.5), int(y + 0.5), int(x + 0.5)]

    i, j, k = int(x), int(y), int(z)
    ii, jj, kk = wp.min(i + 1, nx - 1), wp.min(j + 1, ny - 1), wp.min(k + 1, nz - 1)
    u, v, w = x - float(i), y - float(j), z - float(k)
    a = wp.lerp(data[k, j, i], data[k, j, ii], u)
    b = wp.lerp(data[k, jj, i], data[k, jj, ii], u)
    c = wp.lerp(data[kk, j, i], data[kk, j, ii], u)
    d = wp.lerp(data[kk, jj, i], data[kk, jj, ii], u)
    return wp.lerp(wp.lerp(a, b, v), wp.lerp(c, d, v), w)


@wp.func
def _transfer(knots: wp.array(dtype=wp.vec2d), value: wp.float64):
    for i in range(1, knots.shape[0]):
        a, b = knots[i - 1], knots[i]
        if value <= b[0]:
            return wp.lerp(a[1], b[1], (value - a[0]) / (b[0] - a[0]))
    return knots[knots.shape[0] - 1][1]


@wp.kernel(enable_backward=False)
def _march(
    data: wp.array3d(dtype=float),
    rays: wp.array2d(dtype=wp.vec4d),
    direction: wp.vec3d,
    step: wp.float64,
    linear: bool,
    opacity: wp.float64,
    knots: wp.array(dtype=wp.vec2d),
    background: wp.vec3,
    image: wp.array2d(dtype=wp.vec3),
):
    y, x = wp.tid()
    ray = rays[y, x]
    start = wp.vec3d(ray[0], ray[1], ray[2])
    gray = wp.float64(0.0)
    trans = wp.float64(1.0)
    for i in range(int(wp.ceil(ray[3] / step))):
        t = wp.float64(i) * step
        length = wp.min(step, ray[3] - t)
        p = start + (t + wp.float64(0.5) * length) * direction
        value = wp.float64(_sample(data, wp.vec3(p), linear))
        alpha = opacity * _transfer(knots, value)
        survival = wp.pow(wp.float64(1.0) - alpha, length)
        gray += trans * (wp.float64(1.0) - survival) * value
        trans *= survival
        if trans <= wp.float64(1e-6):
            break
    image[y, x] = wp.vec3(float(gray)) + float(trans) * background


def render(values, rays, direction, step, config):
    r, v = config.renderer, config.volume
    device = _device(r)
    image = wp.empty((r.height, r.width), dtype=wp.vec3, device=device)
    wp.launch(
        _march,
        dim=image.shape,
        device=device,
        inputs=[
            wp.array(values, dtype=float, device=device),
            wp.array(rays, dtype=wp.vec4d, device=device),
            wp.vec3d(*direction),
            step,
            v.interpolation == "trilinear",
            v.opacity,
            wp.array(np.asarray(v.transfer), dtype=wp.vec2d, device=device),
            wp.vec3(*r.background),
        ],
        outputs=[image],
    )
    return image.numpy()
