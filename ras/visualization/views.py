"""Section views use the same XYZ axes as the 3-D orthographic cameras."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects

from .camera import section_sites, view_axes
from .config import load_config
from .geometry import Grid, color_rgb

PLANES = {"xy": 0, "xz": 1, "yz": 2}


def section_indices(roi, plane, at, config):
    """ZYX indices for exact native pixels, shared by the human and print views."""
    axis = PLANES[plane]
    shape = roi.raw.shape
    if not 0 <= at < shape[axis]:
        raise ValueError("section outside the crop")
    if config.renderer.backend == "numpy":
        return tuple(at if k == axis else slice(None) for k in range(3))
    if config.renderer.backend != "newton":
        raise ValueError("section images require the Newton camera or NumPy reference")

    grid = Grid(shape, (1, 1, 1)) if config.coordinates.display_space == "index" else roi.grid
    if grid is None:
        raise ValueError("no physical calibration; use the index_space preset")
    right, down, forward = view_axes(config.camera.model_copy(update={"orientation": plane}))
    center = grid.bounds_nm.mean(0)
    k = 2 - axis
    center[k] = grid.origin_xyz_nm[k] + (at + 0.5) * grid.spacing_xyz_nm[k]
    zyx, hits = section_sites(
        grid,
        center,
        np.delete(shape, axis),
        right * grid.spacing_xyz_nm,
        down * grid.spacing_xyz_nm,
        forward,
        config.renderer.device,
    )
    if not hits.all():
        raise RuntimeError("Newton failed to cover all native section pixel centres")
    return tuple(np.moveaxis(np.rint(zyx).astype(np.intp), -1, 0))


def slice_rgb(roi, plane, at, config, ids=None, isolate=False):
    """Window only for display; never interpolate a label or cast its ID to float."""
    window = config.volume.intensity_window
    low, high = roi.window if window == "metadata" else window
    section = section_indices(roi, plane, at, config)
    raw = roi.raw[section].astype(np.float32)
    gray = np.clip((raw - low) / (high - low), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    if not config.segmentation.show_reference or roi.labels is None:
        return rgb
    labels = roi.labels[section]
    valid = (labels > 0) & ~roi.ignore[section]
    selected = valid if ids is None else roi.mask(ids)[section]
    if isolate:
        rgb[~selected] *= 0.14
        valid = selected
    lut, inverse = np.unique(labels[valid], return_inverse=True)
    if lut.size:
        colors = np.array([color_rgb(i) for i in lut], dtype=np.float32) / 255
        alpha = config.segmentation.opacity * np.where(selected[valid, None], 1.0, 0.18)
        rgb[valid] += alpha * (colors[inverse] - rgb[valid])
    return rgb


def bar_length(width_nm):
    target = width_nm / 4
    base = 10.0 ** np.floor(np.log10(target))
    return max(x * base for x in (1, 2, 5) if x * base <= target * (1 + 1e-12))


def scale_bar(ax, extent, length_nm, fontsize=8):
    """Place an exact data-coordinate bar inside the lower left of an image."""
    left, right, bottom, top = extent
    if not 0 < length_nm < 0.9 * (right - left):
        raise ValueError("scale bar must fit in the field of view")
    x = left + 0.06 * (right - left)
    y = bottom - 0.08 * (bottom - top)
    halo = [patheffects.withStroke(linewidth=3.5, foreground="black")]
    ax.plot(
        [x, x + length_nm], [y, y], color="white", lw=1.8, solid_capstyle="butt", path_effects=halo
    )
    ax.annotate(
        f"{length_nm:g} nm",
        (x + length_nm / 2, y),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        color="white",
        fontsize=fontsize,
        path_effects=halo,
    )


def draw_slice(
    ax, roi, plane="xy", at=None, *, config=None, ids=None, isolate=False, bar_nm=None, title=None
):
    config = config or load_config("default" if roi.grid else "index_space")
    physical = config.coordinates.display_space == "physical"
    if physical and roi.grid is None:
        raise ValueError("no physical calibration; use the index_space preset")
    axis = PLANES[plane]
    at = roi.raw.shape[axis] // 2 if at is None else at
    image = slice_rgb(roi, plane, at, config, ids, isolate)
    indices = ["xyz".index(c) for c in plane]
    if physical:
        (x, y), (xx, yy) = roi.grid.bounds_nm[:, indices]
    else:
        # An integer index marks the sample centre, as in the 3-D brick viewer.
        x = y = -0.5
        yy, xx = np.asarray(image.shape[:2]) - 0.5
    extent = (x, xx, yy, y)
    ax.imshow(image, extent=extent, interpolation="nearest", aspect="equal", origin="upper")
    a = config.annotations
    if a.scale_bar and physical:
        scale_bar(ax, extent, bar_length(xx - x) if bar_nm is None else bar_nm)
    unit = "nm" if physical else "voxels"
    if a.axis_labels:
        ax.set(xlabel=f"{plane[0].upper()} ({unit})", ylabel=f"{plane[1].upper()} ({unit})")
    else:
        ax.set_axis_off()
    if title is None:
        title = f"{plane.upper()} · {'ZYX'[axis]} = {at}"
        if a.physical_dimensions and physical:
            title += f" · {xx - x:g} × {yy - y:g} nm"
        if a.instance_id and ids is not None:
            title += f"\nID {ids}"
    ax.set_title(title, fontsize=10)
    if a.orientation_marker:
        ax.text(
            0.96,
            0.94,
            f"{plane[0].upper()}→ {plane[1].upper()}↓",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=8,
            path_effects=[patheffects.withStroke(linewidth=2, foreground="black")],
        )
    return ax


def orthogonal(roi, center_zyx=None, **kwargs):
    """Linked XY, XZ and YZ sections through the same voxel."""
    center = np.asarray(roi.raw.shape) // 2 if center_zyx is None else center_zyx
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, plane, at in zip(axes, PLANES, center, strict=True):
        draw_slice(ax, roi, plane, at, **kwargs)
    fig.suptitle(roi.name, fontsize=11)
    return fig


def montage(roi, count=5, **kwargs):
    if not 1 <= count <= roi.raw.shape[0]:
        raise ValueError("choose a positive number of sections within this crop")
    start = (roi.raw.shape[0] - count) // 2
    fig, axes = plt.subplots(
        1, count, figsize=(3 * count, 3.5), layout="constrained", squeeze=False
    )
    for at, ax in enumerate(axes.flat, start):
        draw_slice(ax, roi, "xy", at, title=f"z = {at}", **kwargs)
    fig.suptitle(roi.name, fontsize=11)
    return fig


def comparison(rois, *, physical=True, overlay=False, plane="xy"):
    """Lock the camera, scale and window across columns; never stretch a crop."""
    if physical and any(r.grid is None for r in rois):
        raise ValueError("physical comparisons require calibrated crops")
    config = load_config(
        "physical_space" if physical else "index_space",
        {
            "segmentation": {"show_reference": overlay},
            "volume": {
                "intensity_window": [min(r.window[0] for r in rois), max(r.window[1] for r in rois)]
            },
        },
    )
    dims = ["xyz".index(c) for c in plane]
    sizes = np.array([r.grid.extent_nm if physical else r.raw.shape[::-1] for r in rois])[:, dims]
    common_bar = bar_length(sizes[:, 0].min()) if physical else None
    fig, axes = plt.subplots(
        1, len(rois), figsize=(4 * len(rois), 4.6), layout="constrained", squeeze=False
    )
    for ax, roi in zip(axes.flat, rois):
        draw_slice(ax, roi, plane, config=config, bar_nm=common_bar, title=roi.name.split("_")[0])
        cx, cy = (
            roi.grid.bounds_nm.mean(0)[dims]
            if physical
            else (np.array(roi.raw.shape[::-1])[dims] - 1) / 2
        )
        dx, dy = sizes.max(0) / 2
        ax.set(xlim=(cx - dx, cx + dx), ylim=(cy + dy, cy - dy), facecolor="#252931")
        ax.set_box_aspect(dy / dx)
    return fig


def intensity_plots(rois):
    """Full-crop histograms and section brightness (mean ± pixel SD, not SEM)."""
    fig, (hist, mean) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    limits = (min(x.raw.min() for x in rois), max(x.raw.max() for x in rois))
    for roi in rois:
        name = roi.name.split("_")[0]
        hist.hist(roi.raw.ravel(), bins=64, range=limits, density=True, histtype="step", label=name)
        level = roi.raw.mean((1, 2))
        spread = roi.raw.std((1, 2))
        (line,) = mean.plot(level, label=name)
        mean.fill_between(
            np.arange(len(level)),
            level - spread,
            level + spread,
            color=line.get_color(),
            alpha=0.12,
        )
    hist.set(xlabel="Original intensity", ylabel="Probability density")
    mean.set(xlabel="Local section z", ylabel="Mean intensity ± SD")
    hist.legend(fontsize=8, frameon=False)
    return fig


def selector(roi, initial_id=None):
    """Exact IDs travel through the browser as strings, never JavaScript numbers."""
    import ipywidgets as widgets

    ids = roi.instance_ids
    if not ids:
        raise ValueError("no selectable instances")
    choices = widgets.SelectMultiple(
        options=list(map(str, ids)), value=(str(initial_id or ids[0]),), description="IDs"
    )
    section = widgets.IntSlider(
        value=roi.raw.shape[0] // 2,
        max=roi.raw.shape[0] - 1,
        description="Z",
        continuous_update=False,
    )
    isolate = widgets.Checkbox(value=True, description="Isolate selection")
    config = (
        load_config("instance")
        if roi.grid
        else load_config("index_space", {"segmentation": {"show_reference": True}})
    )

    def update(values, z, isolated):
        if values:
            _, ax = plt.subplots(figsize=(5, 5), layout="constrained")
            draw_slice(ax, roi, at=z, ids=list(map(int, values)), isolate=isolated, config=config)
            plt.show()

    if os.getenv("RAS_NOTEBOOK_PREVIEWS") == "1":
        # GitHub cannot display the image stored inside the widget's output area.
        update(choices.value, section.value, isolate.value)
    out = widgets.interactive_output(update, {"values": choices, "z": section, "isolated": isolate})
    return widgets.VBox([widgets.HBox([choices, widgets.VBox([section, isolate])]), out])
