"""Headless, camera-matched renderings for comparisons outside a WebGL session."""

from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .config import load_config
from .gaussian import fit_gaussians, splat_gaussians
from .geometry import color_rgb
from .observation import sample_plane
from .skeleton import skeleton_figure, skeletonize
from .surface import clip_mesh, mesh_figure, surface_mesh
from .volume import raycast


REPRESENTATIONS = (
    "rawvalue",
    "voxvalue",
    "instance",
    "surface",
    "wiremesh",
    "skeleton",
    "gaussian",
)


def _canvas(settings):
    fig = Figure(
        figsize=(settings.width / 128, settings.height / 128),
        dpi=128,
        facecolor=settings.background,
    )
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-0.5, settings.width - 0.5), ylim=(settings.height - 0.5, -0.5))
    ax.set_axis_off()
    return fig, ax


def render(volume, representation="rawvalue", *, instance_id=None, spec=None, count=1):
    """Return an unannotated uint8 RGB frame. Only explicit human views can read labels."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}")
    spec = spec or load_config()
    if volume.grid is None or spec.coordinates.display_space != "physical":
        raise ValueError(
            "camera-matched renders require physical spacing; use draw_slice for index space"
        )
    r = spec.renderer
    if representation == "voxvalue":
        image = raycast(volume.voxvalue(spec.volume.intensity_window), volume.grid, spec)
        return np.rint(255 * image).astype(np.uint8)
    if r.backend == "warp":
        raise ValueError(
            "the standalone Warp reference is only for VOXVALUE; use newton for all views"
        )
    mask = None
    if representation != "rawvalue":
        if not spec.segmentation.show_reference or instance_id is None:
            raise ValueError(
                "select an instance_id and enable reference display for human inspection"
            )
        mask = volume.mask(instance_id)
        if not mask.any():
            raise ValueError("selected instance is absent from this ROI")
        color = np.asarray(color_rgb(instance_id)) / 255
        if representation == "gaussian":
            if not spec.gaussian.enabled:
                raise ValueError("enable the Gaussian layer in the rendering spec")
            mixture = fit_gaussians(mask, volume.grid, instance_id, count=count)
            return splat_gaussians(mixture, volume.grid, spec)
        if representation == "skeleton":
            if not spec.skeleton.enabled:
                raise ValueError("enable the skeleton layer in the rendering spec")
            scene = skeleton_figure(skeletonize(mask, volume.grid), spec)
            return scene.render(grid=volume.grid)
        if representation in ("surface", "wiremesh"):
            mesh = surface_mesh(mask, volume.grid, config=spec)
            if spec.volume.clip_plane:
                *normal, d = spec.volume.clip_plane
                mesh = clip_mesh(mesh, np.multiply(normal, d / np.dot(normal, normal)), normal)
            wire_only = representation == "wiremesh"
            scene = mesh_figure(
                mesh, spec, iid=instance_id, wire=wire_only or spec.wiremesh.enabled
            )
            if wire_only:
                scene.layers[0].visible = False
                scene.layers[1].color = color_rgb(instance_id)
            return scene.render(grid=volume.grid)

    # An even-depth crop has two central sections. Match the upper index used by draw_slice.
    center = volume.grid.bounds_nm.mean(0)
    if spec.camera.orientation in ("xy", "xz", "yz"):
        axis = ("yz", "xz", "xy").index(spec.camera.orientation)
        center[axis] = volume.grid.centers(np.array(volume.raw.shape) // 2)[axis]
    gray, selected, valid = sample_plane(volume, center, mask, spec)[0]
    rgb = np.where(valid[..., None] > 0, gray[..., None], r.background)
    if mask is not None:
        rgb += selected[..., None] * spec.segmentation.opacity * (color - rgb)
    return np.rint(255 * rgb).astype(np.uint8)


def save_render(directory, volume, representation, *, spec, instance_id=None, count=1):
    """Write a new image and the resolved configuration needed to reproduce it."""
    image = render(volume, representation, instance_id=instance_id, spec=spec, count=count)
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{representation}.{spec.output.format}"
    metadata = path.with_suffix(".json")
    if path.exists() or metadata.exists():
        raise FileExistsError(f"choose an unused destination for {representation}")
    info = {
        "dataset": volume.name,
        "source": volume.provenance,
        "shape_zyx": volume.raw.shape,
        "origin_xyz_nm": volume.grid.origin_xyz_nm.tolist(),
        "spacing_xyz_nm": volume.grid.spacing_xyz_nm.tolist(),
        "window": volume.window,
        "representation": representation,
        "instance_id": None if instance_id is None else str(instance_id),
        "gaussian_count": count if representation == "gaussian" else None,
        "config": spec.model_dump(mode="json"),
        "versions": {k: version(k) for k in ("numpy", "scipy", "matplotlib", "scikit-image")},
    }
    if spec.renderer.backend in ("newton", "warp"):
        info["versions"]["warp-lang"] = version("warp-lang")
    if spec.renderer.backend == "newton":
        info["versions"]["newton"] = version("newton")
    record = json.dumps(info, indent=2, allow_nan=False)
    with path.open("xb") as out:
        if spec.output.format == "png":
            from PIL import Image

            Image.fromarray(image).save(out, format="PNG")
        else:
            fig, ax = _canvas(spec.renderer)
            ax.imshow(image, interpolation="nearest")
            fig.savefig(out, format=spec.output.format)
    if spec.output.save_metadata:
        with metadata.open("x") as out:
            out.write(record + "\n")
    return path
