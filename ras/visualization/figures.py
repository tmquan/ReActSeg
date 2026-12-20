"""A calibrated EM / segmentation / membership plate and reproducible source bundle."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import load_config
from .geometry import color_rgb
from .views import bar_length, scale_bar, section_indices, slice_rgb

STYLE = {
    "font.family": "sans-serif",
    "font.size": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "ras-plate-v1",
}


def require_matplotlib_panel_alignment(fig):
    """For this one-row plate, reject unequal image extents, labels or gutters."""
    fig.canvas.draw()
    boxes = np.array([ax.get_position().bounds for ax in fig.axes]) * np.tile(
        fig.get_size_inches() * 72, 2
    )
    gutters = np.diff(boxes[:, 0]) - boxes[:-1, 2]
    labels = [ax.texts[0].get_window_extent().y0 * 72 / fig.dpi for ax in fig.axes]
    if (
        min(gutters) < 0
        or max(np.ptp(boxes[:, 1:], axis=0).max(), np.ptp(gutters), np.ptp(labels)) > 1.5
    ):
        raise ValueError("publication panel alignment exceeds 1.5 pt")
    return boxes


def representation_plate(roi, iid, *, spec, count=8):
    """One physical field across seven views; bars measure image-plane distance only."""
    from .camera import frame
    from .rendering import REPRESENTATIONS, render

    pitch = frame(roi.grid, spec)[4]
    width, height = pitch * np.array([spec.renderer.width, spec.renderer.height])
    extent = (0, width, height, 0)
    captions = (
        "EM section",
        "Volume rendering",
        "Instance overlay",
        "Surface",
        "Wiremesh",
        "Skeleton",
        f"Gaussian fit · K = {count}",
    )
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.08)
    info = axes.flat[0]
    info.axis("off")
    info.text(0.03, 0.88, "One fragment", size=18, weight="bold", color="#162d41")
    info.text(0.03, 0.76, "Seven views", size=18, color="#146e77")
    info.text(0.03, 0.53, f"{roi.name}\nInstance {iid}", size=10, linespacing=1.6, wrap=True)
    info.text(
        0.03,
        0.18,
        f"{spec.camera.orientation.upper()} · {width:g} × {height:g} nm field\n"
        f"Pitch XYZ: {' × '.join(f'{x:g}' for x in roi.grid.spacing_xyz_nm)} nm",
        linespacing=1.6,
        size=9,
        color="#41586b",
    )
    for ax, mode, caption, letter in zip(
        axes.flat[1:], REPRESENTATIONS, captions, "abcdefg", strict=True
    ):
        image = render(roi, mode, spec=spec, instance_id=iid, count=count)
        ax.imshow(image, extent=extent, interpolation="nearest")
        if spec.annotations.scale_bar:
            scale_bar(ax, extent, bar_length(width))
        ax.set_title(f"{letter}    {caption}", loc="left", fontsize=10, color="#162d41")
        ax.set_axis_off()
    return fig


@mpl.rc_context(STYLE)
def plate(roi, iid, *, at=None, config=None):
    """Can the selected membership be traced back to this particular EM section?"""
    config = config or load_config("publication")
    if roi.grid is None or config.coordinates.display_space != "physical":
        raise ValueError("publication plates require a calibrated ROI")
    if config.camera.orientation != "xy" or not config.segmentation.show_reference:
        raise ValueError("this plate requires the XY camera and a reference overlay")
    mask = roi.mask(iid)
    if not mask.any():
        raise ValueError("selected instance absent")
    if at is None:
        at = int(mask.sum((1, 2)).argmax())
    if not 0 <= at < len(mask) or not mask[at].any():
        raise ValueError("select a section containing this ID")
    window = config.volume.intensity_window
    section = section_indices(roi, "xy", at, config)
    gray = roi.voxvalue(window)[section]
    overlay = slice_rgb(roi, "xy", at, config, ids=iid)
    width, height = roi.grid.extent_nm[:2]
    bar = bar_length(width)
    r = config.renderer
    fig, axes = plt.subplots(
        1, 3, figsize=(r.width / 300, r.height / 300), dpi=300, facecolor=r.background
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.135, top=0.875, wspace=0.045)
    captions = (
        "Synthetic intensity" if roi.provenance.get("synthetic") else "Windowed EM",
        f"Overlay · ID {iid}" if config.annotations.instance_id else "Instance overlay",
        "Selected voxels",
    )
    for ax, letter, title, image in zip(axes, "abc", captions, (gray, overlay, mask[section])):
        ax.imshow(
            image,
            extent=(0, width, height, 0),
            cmap="gray",
            vmin=0,
            vmax=1,
            origin="upper",
            interpolation="nearest",
        )
        ax.set_axis_off()
        ax.text(0, 1.05, letter, transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.text(0.52, 1.05, title, transform=ax.transAxes, ha="center")
        if config.annotations.scale_bar:
            ax.plot(
                [0, bar / width],
                [-0.075] * 2,
                transform=ax.transAxes,
                color="black",
                clip_on=False,
                linewidth=1.8,
                solid_capstyle="butt",
            )
            ax.text(bar / width + 0.035, -0.075, f"{bar:g} nm", va="center", transform=ax.transAxes)
    boxes = require_matplotlib_panel_alignment(fig)
    record = {
        "name": roi.name,
        "source": roi.provenance,
        "instance_id": str(iid),
        "local_z": int(at),
        "shape_zyx": roi.raw.shape,
        "spacing_xyz_nm": roi.grid.spacing_xyz_nm.tolist(),
        "origin_xyz_nm": roi.grid.origin_xyz_nm.tolist(),
        "id_rgb": color_rgb(iid),
        "display_window": roi.window if window == "metadata" else window,
        "scale_bar_nm": float(bar) if config.annotations.scale_bar else None,
        "panels_pt": boxes.tolist(),
        "config": config.model_dump(mode="json"),
        "matplotlib": mpl.__version__,
        "numpy": np.__version__,
        "processing": "Same XY section; linear window and clipping, deterministic label colors "
        "with unselected opacity ×0.18, binary membership. No resampling for measurement.",
    }
    return fig, record


@mpl.rc_context(STYLE)
def export_plate(roi, iid, directory, *, at=None, config=None):
    """Render once and keep the exact unwindowed section alongside editable graphics."""
    out = Path(directory)
    if any(
        (out / name).exists()
        for name in ("plate.png", "plate.svg", "plate.pdf", "source.npz", "plate.json")
    ):
        raise FileExistsError("choose a new destination for this figure bundle")
    fig, record = plate(roi, iid, at=at, config=config)
    try:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "plate.png", dpi=300)
        fig.savefig(out / "plate.svg", dpi=300, metadata={"Date": None})
        fig.savefig(out / "plate.pdf", dpi=300, metadata={"CreationDate": None})
        z = record["local_z"]
        np.savez_compressed(out / "source.npz", raw=roi.raw[z], labels=roi.labels[z])
        (out / "plate.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    finally:
        plt.close(fig)
    return record
