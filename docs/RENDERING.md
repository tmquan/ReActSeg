# RAS rendering specification · schema 1

The [curriculum](../notebooks/README.md) and Python API share a bounded `ROI`,
a physical `Grid` and a camera basis. Data selection, geometry and display are
separate: changing the window, mesh lighting or camera never edits a label.

## Quick start

From the project root, activate `ras` and run `uv pip install -r requirements.txt`
for the full editable install. Use `uv pip install -r notebooks/requirements.txt`
for the notebooks, or `uv pip install -e '.[notebooks,test]'` for the editable
project with Viser but without zmesh or kimimaro. Newton provides the required
camera and simulation runtime and depends on Warp. The development kernel uses
Python 3.15.2, Newton 1.9.0, Warp 1.20.0, Viser 1.1.1, kimimaro 5.9.0 and
zmesh 1.15.0. Some Python 3.15 packages require local native builds. Python
3.12 is an alternative if wheels are unavailable. No GPU or service is
required for the default Newton camera. On first use Warp compiles kernels.

```python
from ras.visualization import load_config, render
from ras.visualization.examples import selected
from ras.visualization.observation import observe

roi, iid = selected()
print(roi.name, iid, roi.provenance)
spec = load_config("dataset_inspection", {
    "renderer": {"width": 320, "height": 240},
    "gaussian": {"enabled": True},
})
rgb = render(roi, "surface", instance_id=iid, spec=spec)  # HWC uint8
tensor, pose = observe(roi, roi.grid.bounds_nm.mean(0))   # CHW float32, no reference
```

`selected()` chooses the largest non-void instance by voxel count (ties by ID)
in a central 16 × 96 × 96 ZYX crop of calibrated CREMI A. All representation
lessons use that selection. Without it a seeded, explicitly **synthetic**
branching tube exercises the same interfaces. A fixture is not biological evidence.

## Inputs and provenance

`RAS_DATA` defaults to `data/` in a checkout. `examples.sources(name)` reads
headers in the corresponding subdirectory; `.crop(shape_zyx, start_zyx=None)`
reads a centred or explicitly positioned hyperslab. Recognized layouts:

- `SNEMI3D/`: train/test or AC3/AC4 HDF5 stacks with `main`, label/segmentation
  partners and optional contrast-corrected images. Inspect the chosen filenames.
  AC4 contains challenge training tissue and AC3 includes challenge test tissue.
  Different releases and contrast corrections are not independent samples.
- `CREMI3D/`: `cremi3d_sample_A_volume.h5` and `_segmentation.h5` (also B/C),
  or native `sample_A_20160501.hdf` with `volumes/raw` and
  `volumes/labels/neuron_ids`. Do not attach training labels to the `+` test
  volumes. `padded_pair()` returns the voxel offset from the repack, not the
  physical offset used by the [native format](https://cremi.org/data/).
- `MICRONS/`: `<stem>_volume.h5` with matching `<stem>_v…_segmentation.h5`.
  Keep the chosen [snapshot](https://www.microns-explorer.org/cortical-mm3),
  cutout, mip and offsets together. A filename is not proof of voxel size.
- Optional `RAS_SAMPLES_ROOT` (default `data/samples/`) supplies `snemi3d.h5`,
  `cremi3d.h5` or `microns.h5` with `raw`, `instance` and an optional
  `instance_original_ids` lookup. These are independent, calibrated cutouts;
  their spacing is never transferred to another tile. Stored compact keys are
  expanded **after** cropping. For other layouts construct a `data.Source`
  from `data.inspect_volume(path, key)` for each array.

Files open read-only. `data.structure(path)` lists keys, shapes, dtypes, chunks
and attribute names without reading voxel payloads. A read must be a proper
subregion, inside the source, with a positive integer shape and nonnegative
offset. Raw and labels must agree in grid and shape. Whole-source requests and
paired payloads above 128 MiB are rejected. This is not a bound on downstream
geometry, the HDF5 chunk cache or figure memory. Tile large traversals, as in
[V03](../notebooks/visualization/V03_data_MICRONS.ipynb).

Supply `spacing_xyz_nm`, `voxel_size_zyx_nm`, `resolution_zyx_nm` or their
explicit XYZ/ZYX variants on the HDF5 file or array. CREMI `volumes/*` also
defines bare `resolution` as ZYX nm. A per-file `image.h5.metadata.json` can
carry externally verified calibration and **must name its source**. For example,
only after checking the cutout's exporter:

```json
{"spacing_xyz_nm": [8, 8, 40], "source": "replace with the exact export manifest and mip"}
```

Conflicting or nonpositive pitches fail. Missing calibration yields `grid=None`:
index views still work, physical metrics, ray casting and scale bars do not.
An `.h5.norm.json` sidecar with `min` and `max` is a display window, **not** a
calibration. Use a common window for comparisons and keep original values for
statistics. Never infer a biological effect from resolution differences alone.

## Coordinates and camera

- Arrays are `(z, y, x)`; geometry, radii and distances use XYZ nanometres.
  Boxes are half-open. The source origin is `origin_xyz_nm`, or the physical
  displacement of `source_offset_zyx`, otherwise the local outer corner.
  A crop beginning at `s` has corner `o = source_origin + reverse(s) * pitch`.
- `Grid.centers(i) = o + (reverse(i) + 0.5) * pitch`. `Grid.index(p)` is its
  fractional inverse, not a clipping or rounding operation. The outer extent is
  `reverse(shape) * pitch`; occupancy volume is count times `pitch.prod()`.
  Use `to_scene` / `from_scene` exactly once at a µm boundary (1 µm = 1000 nm).
- `shape_for_fov(480, pitch)` requires integral dimensions. At 6 × 6 × 30,
  4 × 4 × 40 and 8 × 8 × 40 nm XYZ the **ZYX** results are respectively
  `(16,80,80)`, `(12,120,120)` and `(12,60,60)`. Cubic index displays compress
  Z by factors of 5, 10 and 5. Display stretching adds no new samples.
- Orthographic `camera.view_axes` returns world directions **right, down,
  forward**: XY = +X,+Y,+Z; XZ = +X,+Z,−Y; YZ = +Y,+Z,+X. Isometric uses
  configured azimuth and elevation. `camera.frame` places the first ray through
  the centre of pixel (0,0). Square-pixel pitch is the larger projected extent
  per dimension when fitting, otherwise `vertical_fov_nm / height`.
  Newton `SensorCamera` receives one origin per pixel and a parallel direction.
  `scene.render()` uses the configured resolution. The interactive `ViewerViser`
  starts along the same direction with the same up vector, but uses perspective
  and fits all layers. The `newton` preset follows the workshop cable camera:
  yaw 120°, pitch −22° correspond to azimuth −60°, elevation 22° about the
  scene centre. Compare world landmarks, not screen distances.

## Validated configuration

[default.yaml](../configs/rendering/default.yaml) holds all defaults.
`load_config(name_or_yaml_path, overrides)` overlays one versioned preset, then
runtime section keys. Sequences replace, not append. `RenderSpec.from_yaml`
accepts a path; `spec.model_dump(mode="json")` gives the resolved record.
Unknown keys, other versions, invalid units, non-finite values, non-increasing
windows or transfer knots, out-of-range opacities and interpolated labels fail
validation. Use `index_space` for index views, never calibrated annotations.

The remaining [presets](../configs/rendering/) are `dataset_inspection`,
`physical_space`, `volume`, `instance`, `surface`, `skeleton`, `gaussian`,
`newton`, `agent_observation` and `publication`. A custom file can be as small as:

```yaml
schema_version: 1
renderer: {backend: newton, device: cpu, width: 256, height: 192}
camera: {orientation: xz, fit_to_roi: false, vertical_fov_nm: 480}
volume: {intensity_window: [35, 190], clip_plane: [1, 0, 0, 200]}
```

`renderer.backend: newton` is the default across the seven views. `device`
is `cpu` by default; `auto` and `cuda:0` are explicit alternatives. Use
`numpy` for reference section sampling, analytical splats or volume integration,
or `warp` for the standalone VOXVALUE reference marcher. An unsupported
combination fails rather than substituting another renderer. Matplotlib handles
quantitative plots, annotations and print layouts. It is not a 3D renderer.

### Notebook scenes

`mesh_figure`, `bricks_figure`, `skeleton_figure`, `gaussian_figure` and
`physics_figure` return `NewtonScene` objects. Combine related views with
`scene.layers.extend(other.layers)` in the same physical frame.

Leave `scene` as the last expression in a cell for the Newton workshop-style
player. The output embeds Viser’s WebGL client and recording in a full-width,
400 px high frame. No `.viser` file, playback server or SSH tunnel is needed.
Newton temporarily binds to loopback during recording and closes the viewer
before display. The recording includes hidden geometry. Do not publish
outputs generated with restricted data.

The [notebook refresh command](../notebooks/README.md#refresh-saved-outputs)
sets `RAS_NOTEBOOK_PREVIEWS=1`. It saves an independent PNG before each
interactive output so static renderers such as GitHub need no JavaScript.
Selectors show their initial selection. 3D previews use the orthographic
sensor at up to 720 pixels on the longest side and show the final pose for
motion sequences. The full Viser recording is retained for trusted Jupyter.

Drag to orbit, right-drag to pan, scroll to zoom and open **Scene tree** to
change visibility. All layers and poses use a single bounding-box centre
before conversion to float32. The XY reference grid is below the geometry;
its node name gives the cell pitch in nm or index units. It is not a
collision plane. A trusted frontend with WebGL and inline scripts is required.

For a static image use `from PIL import Image` and `Image.fromarray(scene.render())`.
This also works without Viser. The headless renderer builds visual-only
Newton geometry in a crop-centred µm frame and renders the final pose.
It traces one world per visible layer, takes its nearest hit and normal, then
composites these hits by pixel depth. Opacity controls a layer, not absorption
through tissue. Screen-width lines are camera-facing triangle ribbons, while
radius-aware tubes use physical vertices. Selecting a layer does not refit
the camera, change measurements, or run the physics solver again.

For EM sections Newton traces a finite plane. At valid sites we reconstruct
the exact requested plane depth to avoid float32 tie changes when sampling
integer masks. Intensities are sampled without lighting; ID lookup uses the
original integer array, never the RGB image. This also applies to agent views.

`annotations` controls human displays; model tensors and `render` frames are
unannotated. `segmentation.show_reference` defaults to false. Enable it and
pass an original ID for the label-derived human `render` modes. Enable the
Gaussian or skeleton layer when requesting those representations.

## Seven views of one ROI

`render` accepts the lower-case names below and returns camera-matched RGB.
Use the underlying modules for measurements and interactive controls.

- **RAWVALUE** — `roi.raw` preserves dtype and indexing. `views.orthogonal`,
  `montage`, `intensity_plots` and `draw_slice` separate inspection from
  normalization. `render` displays a windowed centre plane.
- **VOXVALUE** — `roi.voxvalue(window)` creates clipped float32 values in
  [0,1]. `volume.projection` supports max (hides dark membranes), min (confounds
  membranes with stain and debris) and mean (blurs narrow boundaries). All lose
  depth order. With the Newton backend, `raycast` intersects the ROI from
  both directions. The CPU refines entry and exit depths in float64 and clips
  the rays before Warp composites front-to-back. CUDA timings include this
  host round trip. The result is float32 RGB. A clip plane `[nx,ny,nz,d]`
  keeps `normal · xyz_nm >= d`. The transfer
  curve linearly interpolates opacity multipliers. A segment of length L has
  transmission `(1 − opacity × multiplier) ** (L / min_pitch)`; `ray_step`
  is nm or `auto` (minimum pitch). EM opacity is illustrative, not absorption.
- **INSTANCE** — `roi.mask(id_or_ids)` preserves integer membership.
  `compact, lut = roi.compact()` guarantees `lut[compact] == roi.labels`,
  including background and void. Zero is not an object; exclude negative IDs
  and CREMI zero/all-ones void. Use decimal strings at JSON/browser boundaries.
  `views.selector` isolates multiple IDs; `surface.bricks_figure` can omit
  internal faces while retaining the exact external voxel boundary.
- **SURFACE** — `surface_mesh` extracts a padded 0.5 marching-cubes contour
  (optional `method="zmesh"`). `smooth_mesh` weights neighbors by nm distance;
  `simplify_mesh` clusters connected vertices in nm cubes. Neither edits the
  mask. Shading is not smoothing. Use `mesh_figure(mesh, normals=True)` to
  inspect the outward directions at sampled face centres. Compare vertex bounds,
  area and signed volume. `volume_nm3` is undefined on open, inconsistent,
  degenerate or non-positive meshes. Check self-intersections separately.
  Crop caps are artificial; `clip_mesh` leaves a cut uncapped.
- **WIREMESH** — `Mesh.edges` contains unique undirected pairs. `mesh_figure`
  draws wire plus surface, with `line_width_px` in screen pixels.
- **SKELETON** — Lee thinning on a bounded expanded lattice or optional
  `method="teasar"` via kimimaro. Physical EDT radii measure distance to
  background centres. `Skeleton.metrics()` counts undirected edges once and
  reports components, endpoints, branch vertices, cable length, radius, local
  branch angles, diameter estimate and tortuosity. The shortest-path forest
  defines display parents, distances and branch order, not polarity. Two-sweep
  diameter is approximate on cycles; disconnected paths have infinite distance.
- **GAUSSIAN** — `fit_gaussians` fits moments, a seeded full-covariance GMM
  or skeleton-guided partitions with branch priority and adaptive spacing.
  Box variance `pitch²/12` retains voxel thickness. `gaussian_figure` shows
  principal axes and covariance ellipsoids. `splat_gaussians` uses Newton
  Gaussian assets, normalizing opacities by the projected density peak.
  A far, uniform background splat preserves opacity during Newton's color
  normalization. `benchmark_gaussians` compares memory,
  time, occupancy error, IoU and coverage versus component count. Fits are
  geometric approximations, **not** trained 3D Gaussian Splatting models.

## Simulation, observation and publication

[V10](../notebooks/visualization/V10_newton_physics_rendering.ipynb) compares
a resampled path with a branched Newton VBD rod. `branched_rod` selects the
component containing the estimated diameter, retains one shortest-path parent
per non-root vertex, and omits cycles and disconnected fragments. Each junction
is a shared vertex. The first segment is fixed and the last is loaded. Subtract
the first anchor before converting to local µm; restore it after the solve.
Deformations are illustrative, not calibrated tissue mechanics. `analytic_fixture`
is explicitly not a solver.

`simulate_newton(rod, record=True)` stores `trajectory_nm[step, node, xyz]`:
the rest pose and every VBD step, including the final `deformed_nm`. The
player updates only the displaced edges, connectors and probe. One step of
1/240 model time occupies 1/60 second of playback at 1×, followed by a 0.5 s
hold on the final pose. Pause or scrub to inspect the bend. Replaying never
reruns the solver. Leave `record` off for final-state-only measurements.

`server = open_viewer(roi, [iid])` starts a human inspection view only on loopback.
In [V11](../notebooks/visualization/V11_viser_interactive_rendering.ipynb), set
`START_VISER = True` and run the launch cell. Forward the printed port for a
remote kernel. Picking a surface selects its exact ID and centres the section
on its largest cross-section. Picking the plane looks up the original integer
at the ray intersection; only preloaded meshes can be selected. Gaussian
covariances use µm², positions µm. Call `server.stop()` in `finally`. Run All
leaves no live viewer running with the notebook defaults.

`observe(roi, position_xyz_nm, proposal=...)` returns intensity, nearest binary
proposal and valid coverage plus a pixel-to-world map. Outside samples are
zero. `observe` rejects reference-enabled configurations; it never reads
`roi.labels`. The caller must also prevent leakage through proposals, camera
paths or preprocessing. Do not train on screenshots or on reference overlays.
`observation.model_views` prepares a Cosmos RGB strip, separate GR00T views
and normalized position, and the raw µSAM2 section and XY prompt. These are
camera inputs, not inference results or a checkpoint-specific processor.

`save_render(directory, roi, "surface", instance_id=iid, spec=spec)` writes a
new unannotated frame. `output.format` selects PNG or a raster embedded in
SVG/PDF. `output.save_metadata` enables the JSON recipe (default true).
Reconstruct its preset using `RenderSpec.model_validate(record["config"])`.
The original ROI, version and identifier are required to reproduce the view.
`figures.representation_plate` compares all seven views at one scale.
`figures.export_plate` writes the matched EM, overlay and mask
as PNG, SVG and PDF plus `plate.json` and exact `source.npz` section arrays.
The default XY section maximizes the selected area (first tie). Record this
selection, any intensity clipping, pitch, original ID, release, crop, transforms
and scale bars. Protect the source arrays as data. A 300 dpi export does not
increase EM resolution. See [V14](../notebooks/visualization/V14_scientific_figures.ipynb).

Run `python -m pytest -q` for analytic geometry, metadata, device and saved
notebook output checks. `RAS_RUN_NOTEBOOKS=1 python -m pytest -q tests/test_curriculum.py`
also executes the lessons in fresh kernels without overwriting saved outputs.
Test both local data and a missing `RAS_DATA` directory. Optional engine
tests require the relevant extras.
