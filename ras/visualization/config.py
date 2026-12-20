"""Typed, immutable rendering schema. YAML holds the defaults exactly once."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .geometry import NM_PER_SCENE_UNIT

_ROOT = Path(__file__).resolve().parents[1]
PRESETS = _ROOT / "rendering_presets"
if not PRESETS.is_dir():  # Source checkout, before setuptools maps the package.
    PRESETS = _ROOT.parent / "configs" / "rendering"

Number = Annotated[float, Field(strict=True)]
Positive = Annotated[Number, Field(gt=0)]
Fraction = Annotated[Number, Field(ge=0, le=1)]
Pixels = Annotated[int, Field(strict=True, ge=1, le=16384)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Renderer(Section):
    backend: Literal["newton", "numpy", "warp"]
    device: str = Field(pattern=r"^(auto|cpu|cuda(:[0-9]+)?)$")
    width: Pixels
    height: Pixels
    background: tuple[Fraction, Fraction, Fraction]


class Coordinates(Section):
    array_order: Literal["zyx"]
    geometry_order: Literal["xyz"]
    physical_unit: Literal["nm"]
    scene_unit: Literal["um"]
    nm_per_scene_unit: Number = Field(ge=NM_PER_SCENE_UNIT, le=NM_PER_SCENE_UNIT)
    voxel_origin: Literal["corner"]
    sample_location: Literal["center"]
    display_space: Literal["physical", "index"]


class Camera(Section):
    projection: Literal["orthographic"]
    orientation: Literal["xy", "xz", "yz", "isometric"]
    vertical_fov_nm: Positive
    azimuth_deg: Number
    elevation_deg: Number = Field(ge=-90, le=90)
    fit_to_roi: StrictBool


class Volume(Section):
    interpolation: Literal["nearest", "trilinear"]
    intensity_window: Literal["metadata"] | tuple[Number, Number]
    opacity: Fraction
    ray_step: Literal["auto"] | Positive
    transfer: tuple[tuple[Fraction, Fraction], ...]
    clip_plane: tuple[Number, Number, Number, Number] | None

    @field_validator("intensity_window")
    @classmethod
    def increasing(cls, value):
        if value != "metadata" and value[0] >= value[1]:
            raise ValueError("intensity limits must increase")
        return value

    @field_validator("transfer")
    @classmethod
    def knots(cls, value):
        x = [pair[0] for pair in value]
        if not x or x[0] != 0 or x[-1] != 1 or any(a >= b for a, b in zip(x, x[1:])):
            raise ValueError("transfer intensities must increase from 0 to 1")
        return value

    @field_validator("clip_plane")
    @classmethod
    def plane(cls, value):
        if value is not None and not any(value[:3]):
            raise ValueError("clip plane needs a nonzero normal")
        return value


class Segmentation(Section):
    interpolation: Literal["nearest"]
    palette: Literal["deterministic"]
    opacity: Fraction
    show_reference: StrictBool


class Surface(Section):
    opacity: Fraction
    smooth: StrictBool
    simplify: StrictBool
    smoothing_nm: Positive
    simplify_nm: Positive


class Wiremesh(Section):
    enabled: StrictBool
    line_width_px: Positive


class Skeleton(Section):
    enabled: StrictBool
    radius_mode: Literal["physical", "line"]
    show_branches: StrictBool
    show_endpoints: StrictBool


class Gaussian(Section):
    enabled: StrictBool
    confidence_scale: Positive
    opacity: Fraction


class Physics(Section):
    show_rest_state: StrictBool
    show_deformed_state: StrictBool
    show_anchors: StrictBool
    show_displacement: StrictBool


class Annotations(Section):
    scale_bar: StrictBool
    axis_labels: StrictBool
    orientation_marker: StrictBool
    instance_id: StrictBool
    physical_dimensions: StrictBool


class Output(Section):
    format: Literal["png", "svg", "pdf"]
    save_metadata: StrictBool


class RenderConfig(Section):
    schema_version: Literal[1]
    renderer: Renderer
    coordinates: Coordinates
    camera: Camera
    volume: Volume
    segmentation: Segmentation
    surface: Surface
    wiremesh: Wiremesh
    skeleton: Skeleton
    gaussian: Gaussian
    physics: Physics
    annotations: Annotations
    output: Output

    @field_validator("schema_version", mode="before")
    @classmethod
    def version(cls, value):
        if type(value) is not int or value != 1:
            raise ValueError("unsupported rendering schema_version (expected 1)")
        return value

    @model_validator(mode="after")
    def compatible(self):
        if self.renderer.backend == "numpy" and self.renderer.device.startswith("cuda"):
            raise ValueError("the NumPy renderer requires 'auto' or 'cpu'")
        if self.coordinates.display_space == "index" and (
            self.annotations.scale_bar or self.annotations.physical_dimensions
        ):
            raise ValueError(
                "index space cannot show physical dimensions or a calibrated scale bar"
            )
        return self

    @classmethod
    def from_yaml(cls, path):
        return load_config(Path(path))


def _merge(base, patch):
    if not isinstance(patch, dict):
        raise ValueError("expected a mapping of rendering options")
    for key, value in patch.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            base[key].update(value)
        else:
            base[key] = value


def load_config(name="default", overrides=None):
    """Overlay a named preset or YAML path, then validate the resolved v1 spec."""
    path = Path(name)
    if not path.suffix:
        path = PRESETS / f"{name}.yaml"
    base = yaml.safe_load((PRESETS / "default.yaml").read_text())
    if path != PRESETS / "default.yaml":
        preset = yaml.safe_load(path.read_text())
        if not isinstance(preset, dict) or "schema_version" not in preset:
            raise ValueError("expected a versioned rendering preset")
        RenderConfig.version(preset["schema_version"])
        _merge(base, preset)
    if overrides is not None:
        _merge(base, overrides)
    return RenderConfig.model_validate(base)
