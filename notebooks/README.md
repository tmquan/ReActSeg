# Learn ReActSeg

Start with [01 · Coordinates and instances](01_coordinates_and_instances.ipynb).
It follows one voxel from HDF5 indexing to a physical object. Each lesson runs
in a fresh kernel and links back here. See the [rendering contract](../docs/RENDERING.md)
for file layouts, calibration, preset overrides and backend details.

**Reading on GitHub:** all 15 notebooks include saved outputs. GitHub shows
the figures and static snapshots. For orbit and playback, open the same
notebook in a trusted Jupyter session, locally or in a GitHub Codespace.
Rerun from the top to reconnect the section and instance controls.

From the project root, `conda activate ras`, install `uv pip install -r notebooks/requirements.txt`
for the lessons or `uv pip install -r requirements.txt` for all engines and tests,
then launch `python -m jupyter lab notebooks`. Select **RAS · Python 3.15** on
this machine. Restart the kernel and run from the top after upgrading.

**3D scenes play inline** in Newton’s Viser player. Drag to orbit, right-drag
to pan and scroll to zoom. Open **Scene tree** in the upper right of a static
view or on the playback bar in V10 and V11. Pause, scrub or change speed to
compare the recorded solver steps. No port forwarding is needed for playback.
Enable `START_VISER` in V11 only for live picking and EM section controls.

Use a trusted notebook frontend with WebGL. For a static image, assign the
figure to `scene` and display `PIL.Image.fromarray(scene.render())` after
`import PIL.Image`. The orthographic sensor runs on CPU by default.
Matplotlib draws measured curves, axes, scale bars and figure layouts.
See [setup](../docs/RENDERING.md#quick-start) for optional kimimaro and zmesh.
Data is read-only. Point `RAS_DATA` at a directory containing `SNEMI3D/`,
`CREMI3D/` and `MICRONS/`, or put them in `data/` at the project root.
For packaged `snemi3d.h5`, `cremi3d.h5` or `microns.h5` cutouts use
`RAS_SAMPLES_ROOT=/path/to/samples jupyter lab notebooks` instead of copying
files. Check the source and spacing printed in each lesson before measuring.
Nothing is downloaded. A visibly labelled synthetic fixture exercises the lessons
when tissue is unavailable. Missing calibration is never replaced with a literature
value for measurements.

## Refresh saved outputs

From the repository root, with the environment and data paths set, run:

```bash
RAS_NOTEBOOK_PREVIEWS=1 jupyter nbconvert --execute --inplace \
  --ExecutePreprocessor.kernel_name=ras --ExecutePreprocessor.timeout=300 \
  --ExecutePreprocessor.record_timing=False \
  '--ExecutePreprocessor.extra_arguments=["--IPKernelApp.exec_lines=import warp as _wp; _wp.config.log_level = _wp.LOG_WARNING; del _wp"]' \
  notebooks/01_coordinates_and_instances.ipynb notebooks/visualization/V*.ipynb
python -m pytest -q tests/test_curriculum.py
```

This replaces the saved results in the source notebooks. `RAS_NOTEBOOK_PREVIEWS=1`
adds a separate PNG for each widget and Viser scene without removing the interactive
output. Normal interactive runs skip the extra images. Review the data sources,
including geometry in hidden layers, before sharing the results.

## Inspect the data
- [V01 · SNEMI3D](visualization/V01_data_SNEMI3D.ipynb) — serial sections, gaps and provenance.
- [V02 · CREMI3D](visualization/V02_data_CREMI3D.ipynb) — dense labels, A/B/C and padded context.
- [V03 · MICrONS](visualization/V03_data_MICRONS.ipynb) — tiled I/O, exact identifiers and trajectories.
- [V04 · Compare datasets](visualization/V04_cross_dataset_comparison.ipynb) — equal counts vs equal physical fields.

## Follow one instance
- [V05 · Voxels and instances](visualization/V05_voxel_and_instance_rendering.ipynb)
- [V06 · Surfaces and wiremesh](visualization/V06_surface_and_wiremesh_rendering.ipynb)
- [V07 · Skeletons and graphs](visualization/V07_skeleton_and_graph_rendering.ipynb)
- [V08 · Gaussian approximations](visualization/V08_gaussian_rendering.ipynb)

## Render, simulate and verify
- [V09 · Newton and Warp volume rendering](visualization/V09_warp_volume_rendering.ipynb)
- [V10 · Newton physics](visualization/V10_newton_physics_rendering.ipynb)
- [V11 · Newton ViewerViser](visualization/V11_viser_interactive_rendering.ipynb)
- [V12 · Agent observations](visualization/V12_agent_observation_rendering.ipynb)
- [V13 · Rendering validation](visualization/V13_rendering_validation.ipynb)
- [V14 · Scientific figures](visualization/V14_scientific_figures.ipynb)
