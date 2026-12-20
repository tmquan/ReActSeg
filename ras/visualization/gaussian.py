"""Moment and mixture approximations of physical masks, not trained 3DGS."""

from dataclasses import dataclass, field
from operator import index

import numpy as np
from scipy.spatial import cKDTree

from .camera import frame
from .config import load_config
from .geometry import color_rgb, to_scene
from .newton_scene import Layer, NewtonScene, camera_rays


@dataclass(frozen=True, eq=False)
class Gaussian:
    """XYZ normal with mixture mass, optional 8-bit RGB and display opacity."""

    mean_nm: np.ndarray
    covariance_nm2: np.ndarray
    weight: float
    instance_id: np.uint64
    color: tuple[int, int, int] | None = None
    opacity: float | None = None
    orientation: np.ndarray = field(init=False)
    scale_nm: np.ndarray = field(init=False)

    def __post_init__(self):
        mean = np.array(self.mean_nm, dtype=float)
        cov = np.array(self.covariance_nm2, dtype=float)
        if mean.shape != (3,) or not np.isfinite(mean).all():
            raise ValueError("expected a finite XYZ mean")
        if cov.shape != (3, 3) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
            raise ValueError("expected a symmetric finite 3x3 covariance")
        if not 0 < self.weight <= 1 or (self.opacity is not None and not 0 <= self.opacity <= 1):
            raise ValueError("expected weight in (0, 1] and opacity in [0, 1]")
        if self.color is not None:
            rgb = tuple(map(index, self.color))
            if len(rgb) != 3 or min(rgb) < 0 or max(rgb) > 255:
                raise ValueError("expected RGB channels in [0, 255]")
            object.__setattr__(self, "color", rgb)
        values, vectors = np.linalg.eigh(cov)
        if values[0] <= 0:
            raise ValueError("covariance must be positive definite")
        rotation = vectors[:, ::-1]
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        scales = np.sqrt(values[::-1])
        for array in (mean, cov, rotation, scales):
            array.flags.writeable = False
        object.__setattr__(self, "instance_id", np.uint64(index(self.instance_id)))
        object.__setattr__(self, "mean_nm", mean)
        object.__setattr__(self, "covariance_nm2", cov)
        object.__setattr__(self, "orientation", rotation)
        object.__setattr__(self, "scale_nm", scales)

    @property
    def principal_axes(self):
        """Unit axes as columns, longest first; together a proper rotation."""
        return self.orientation


def _guided_labels(points, skeleton, count, branch_aware, adaptive, min_radius):
    # Snap to distinct foreground sites; exhaust the guide before falling back to the mask.
    sites = cKDTree(points).query(skeleton.vertices_nm)[1]
    priority = np.zeros(len(points), dtype=np.int8)
    priority[sites] = 1
    if branch_aware:
        priority[sites[skeleton.endpoints]] = 2
        priority[sites[skeleton.branches]] = 3
    radius = np.ones(len(points))
    if adaptive:
        radius[sites] = np.maximum(skeleton.radii_nm, min_radius)

    distance2 = np.full(len(points), np.inf)
    seeds = []
    for _ in range(count):
        ids = np.flatnonzero(priority == priority.max())
        if seeds:
            # Maximise the gap in local radii, favouring narrow, under-sampled limbs.
            choice = np.argmax(distance2[ids] / radius[ids] ** 2)
        else:
            choice = np.argmin(np.sum((points[ids] - points.mean(0)) ** 2, axis=1))
        seed = ids[choice]
        seeds.append(seed)
        priority[seed] = -1
        distance2 = np.minimum(distance2, np.sum((points - points[seed]) ** 2, axis=1))
    return cKDTree(points[seeds]).query(points)[1]


def _mask(mask, grid):
    mask = np.asarray(mask)
    if grid is None or mask.shape != grid.shape_zyx or not mask.any():
        raise ValueError("expected a non-empty mask on this grid")
    if mask.dtype != bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary mask, not instance labels")
    return mask.astype(bool, copy=False)


def fit_gaussians(
    mask,
    grid,
    instance_id,
    *,
    count=1,
    skeleton=None,
    branch_aware=True,
    adaptive=True,
    max_samples=4096,
    color=None,
    opacity=None,
):
    """Return a tuple of XYZ normals including uniform within-voxel thickness.

    A single normal matches the whole mask's moments. Multiple components use
    deterministic full-covariance EM on at most max_samples centres. Supplying
    a skeleton instead partitions *all* centres by nearest physical seed and
    fits each cell's moments. Junctions then tips have priority if branch_aware;
    adaptive scales the farthest-site sampling distance by local radius.
    """
    mask = _mask(mask, grid)
    count = index(count)
    ids = np.flatnonzero(mask)
    if not 1 <= count <= len(ids):
        raise ValueError("count must be between one and the foreground voxel count")
    free = count > 1 and skeleton is None
    if free:
        max_samples = index(max_samples)
        if max_samples < count:
            raise ValueError("max_samples must be at least count")
        if len(ids) > max_samples:
            ids = np.random.default_rng(0).choice(ids, size=max_samples, replace=False)
    points = grid.centers(np.column_stack(np.unravel_index(ids, grid.shape_zyx)))
    thickness = grid.spacing_xyz_nm**2 / 12

    if free:
        from sklearn.mixture import GaussianMixture

        # EM already adds an isotropic ridge; add only the remaining box variance.
        ridge = float(thickness.min())
        origin = points.mean(0)
        model = GaussianMixture(
            count, reg_covar=ridge, init_params="k-means++", max_iter=64, random_state=0
        ).fit(points - origin)
        return tuple(
            Gaussian(
                mean + origin,
                cov + np.diag(thickness - ridge),
                float(w),
                instance_id,
                color,
                opacity,
            )
            for mean, cov, w in zip(model.means_, model.covariances_, model.weights_)
        )

    groups = [points]
    if count > 1:
        labels = _guided_labels(
            points, skeleton, count, branch_aware, adaptive, grid.spacing_xyz_nm.min() / 2
        )
        groups = (points[labels == i] for i in range(count))
    result = []
    for group in groups:
        mean = group.mean(0)
        delta = group - mean
        cov = delta.T @ delta / len(group) + np.diag(thickness)
        result.append(Gaussian(mean, cov, len(group) / len(points), instance_id, color, opacity))
    return tuple(result)


def _raster(gaussians, grid, confidence_scale):
    """Evaluate in blocks; never allocate a volume per component."""
    shape = grid.shape_zyx
    density = np.zeros(np.prod(shape), dtype=np.float32)
    inside = np.zeros(density.size, dtype=bool)
    for start in range(0, density.size, 16384):
        stop = min(start + 16384, density.size)
        ids = np.unravel_index(np.arange(start, stop), shape)
        xyz = grid.centers(np.column_stack(ids))
        for g in gaussians:
            local = ((xyz - g.mean_nm) @ g.orientation) / g.scale_nm
            d2 = np.einsum("ij,ij->i", local, local)
            peak = g.weight / ((2 * np.pi) ** 1.5 * g.scale_nm.prod())
            density[start:stop] += peak * np.exp(-0.5 * d2)
            inside[start:stop] |= d2 <= confidence_scale**2
    return density.reshape(shape), inside.reshape(shape)


def density_field(gaussians, grid):
    """Mixture PDF (nm⁻³) at ZYX voxel centres, without crop renormalisation."""
    return _raster(gaussians, grid, 0)[0]


def evaluate_gaussians(gaussians, mask, grid, *, confidence_scale=2.0):
    """Score clipped midpoint occupancy (RMSE, IoU at 0.5) and ellipsoid coverage."""
    mask = _mask(mask, grid)
    if not np.isfinite(confidence_scale) or confidence_scale <= 0:
        raise ValueError("expected a positive finite confidence scale")
    density, covered = _raster(gaussians, grid, confidence_scale)
    occupancy = np.clip(density * (mask.sum() * grid.spacing_xyz_nm.prod()), 0, 1)
    prediction = occupancy >= 0.5
    return {
        "rmse": float(np.sqrt(np.mean((occupancy - mask) ** 2))),
        "iou": float((prediction & mask).sum() / (prediction | mask).sum()),
        "coverage": float(covered[mask].mean()),
    }


def gaussian_figure(gaussians, config=None, *, show_axes=True, title=None):
    """Transform a Newton sphere by the covariance basis and draw its diameters."""
    import newton

    config = config or load_config("gaussian")
    scene = NewtonScene(config, title)
    if not config.gaussian.enabled:
        return scene
    sphere = newton.Mesh.create_sphere(compute_inertia=False, compute_uvs=False)
    diameters = []
    for i, g in enumerate(gaussians, 1):
        axes = g.orientation * (config.gaussian.confidence_scale * g.scale_nm)
        xyz = g.mean_nm + sphere.vertices.reshape(-1, 3) @ axes.T
        scene.layers.append(
            Layer(
                f"{i} · ID {g.instance_id} · w={g.weight:.3g}",
                xyz,
                g.color or color_rgb(g.instance_id),
                faces=sphere.indices.reshape(-1, 3),
                opacity=config.gaussian.opacity if g.opacity is None else g.opacity,
            )
        )
        if show_axes:
            diameters.append(np.stack([g.mean_nm - axes.T, g.mean_nm + axes.T], axis=1))
    if diameters:
        for line, name, color in zip(
            np.stack(diameters, axis=1),
            ("major", "middle", "minor"),
            ((255, 121, 94), (111, 206, 141), (92, 184, 255)),
        ):
            scene.layers.append(Layer(name, line, color, width_px=4))
    return scene


def _newton_splats(footprints, max_peak, grid, config):
    """Ray-trace the fitted anisotropic Gaussians using the Newton Warp camera."""
    import newton
    import warp as wp
    from scipy.spatial.transform import Rotation

    r = config.renderer
    _, right, down, forward, pitch, depth = frame(grid, config)
    center = grid.bounds_nm.mean(0)
    span = max(pitch * max(r.width, r.height), depth)
    # Newton normalizes hit colors by accumulated alpha. A far, field-filling
    # background splat retains the configured opacity instead of flattening it.
    points = [(depth / 2 + span) * forward]
    rotations = [np.column_stack((right, down, forward))]
    scales = [[100 * span, 100 * span, span]]
    colors = [r.background]
    opacity = [1.0]
    for _, g, _, _, peak in footprints:
        points.append(g.mean_nm - center)
        rotations.append(g.orientation)
        scales.append(g.scale_nm)
        colors.append(np.array(g.color or color_rgb(g.instance_id)) / 255)
        alpha = config.gaussian.opacity if g.opacity is None else g.opacity
        opacity.append(alpha * peak / max_peak)

    device = wp.get_preferred_device() if r.device == "auto" else wp.get_device(r.device)
    with wp.ScopedDevice(device):
        asset = newton.Gaussian(
            positions=to_scene(points),
            rotations=Rotation.from_matrix(rotations).as_quat(),
            scales=to_scene(scales),
            opacities=np.asarray(opacity),
            sh_coeffs=(np.asarray(colors) - 0.5) * np.sqrt(4 * np.pi),
            sh_color_space=newton.utils.ColorSpace.LINEAR,
            min_response=np.exp(-8),
        )
        builder = newton.ModelBuilder()
        builder.add_shape_gaussian(
            -1,
            gaussian=asset,
            cfg=builder.ShapeConfig(
                density=0, has_shape_collision=False, has_particle_collision=False
            ),
        )
        model = builder.finalize(device=device)
        camera = newton.sensors.SensorCamera(model, load_textures=False)
        camera.default_render_config.gaussians_mode = camera.GaussianRenderMode.QUALITY
        camera.default_render_config.gaussians_min_transmittance = 0.999
        output = camera.allocate_image_color_hdr(1, r.width, r.height)
        pose = wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transform)
        camera.update(
            model.state(), pose, camera_rays(grid, config, device), hdr_color_image=output
        )
        return np.rint(255 * np.clip(output.numpy()[0], 0, 1)).astype(np.uint8)


def splat_gaussians(gaussians, grid, config=None):
    """Newton RGB8 splats, with an explicit NumPy projected-density reference."""
    config = config or load_config("gaussian")
    r = config.renderer
    image = np.full((r.height, r.width, 3), r.background, dtype=np.float32)
    origin, right, down, forward, pixel, depth = frame(grid, config)
    projection = np.stack((right, down)) / pixel
    footprints = []
    if not config.gaussian.enabled:
        gaussians = ()
    for g in gaussians:
        offset = g.mean_nm - origin
        z = offset @ forward
        if 0 <= z <= depth:
            cov = projection @ g.covariance_nm2 @ projection.T
            peak = g.weight / np.sqrt(np.linalg.det(cov))
            footprints.append((z, g, projection @ offset, cov, peak))
    max_peak = max((p[-1] for p in footprints), default=1)
    if r.backend == "newton" and footprints:
        return _newton_splats(footprints, max_peak, grid, config)
    if r.backend == "warp":
        raise ValueError("Use the Newton Warp camera or the numpy reference for Gaussians")
    for _, g, center, cov, peak in sorted(footprints, key=lambda p: -p[0]):
        extent = 4 * np.sqrt(np.diag(cov))
        x0, y0 = np.maximum(0, np.ceil(center - extent).astype(int))
        x1, y1 = np.minimum((r.width, r.height), np.floor(center + extent).astype(int) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        x, y = x - center[0], y - center[1]
        inv = np.linalg.inv(cov)
        d2 = inv[0, 0] * x**2 + 2 * inv[0, 1] * x * y + inv[1, 1] * y**2
        opacity = config.gaussian.opacity if g.opacity is None else g.opacity
        alpha = (opacity * peak / max_peak * np.exp(-0.5 * d2))[..., None]
        rgb = np.array(g.color or color_rgb(g.instance_id)) / 255
        tile = image[y0:y1, x0:x1]
        tile += alpha * (rgb - tile)
    return np.rint(255 * image).astype(np.uint8)


def benchmark_gaussians(mask, grid, instance_id, *, counts=(1, 2, 4, 8, 16), config=None, **fit):
    """Compare accuracy, numeric storage and median of three warm renders per k.

    Count cached axes and scales, float64 weights and uint64 IDs, but not
    optional styling, Python object overhead or temporary rendering buffers.
    """
    from timeit import repeat

    config = config or load_config("gaussian")
    if not config.gaussian.enabled:
        raise ValueError("benchmark requires Gaussian rendering to be enabled")
    rows = []
    for count in counts:
        model = fit_gaussians(mask, grid, instance_id, count=count, **fit)
        scores = evaluate_gaussians(
            model, mask, grid, confidence_scale=config.gaussian.confidence_scale
        )
        numeric_bytes = sum(
            a.nbytes
            for g in model
            for a in (
                g.mean_nm,
                g.covariance_nm2,
                g.orientation,
                g.scale_nm,
                np.float64(g.weight),
                g.instance_id,
            )
        )
        splat_gaussians(model, grid, config)
        times = repeat(lambda: splat_gaussians(model, grid, config), number=1, repeat=3)
        rows.append(
            dict(
                count=count,
                **scores,
                numeric_bytes=numeric_bytes,
                splat_ms=float(1000 * np.median(times)),
            )
        )
    return rows
