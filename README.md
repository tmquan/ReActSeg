# ReActSeg

Explore EM volumes, labelled neuronal geometry and agent observations with
NVIDIA Newton. The notebooks embed interactive `ViewerViser` recordings.
[V10](notebooks/visualization/V10_newton_physics_rendering.ipynb) replays a
rod simulation; [V11](notebooks/visualization/V11_viser_interactive_rendering.ipynb)
shows it inside the segmented tissue. Calibrated images and agent observations
use Newton’s orthographic camera.

**On GitHub**, open [V01 · SNEMI3D](notebooks/visualization/V01_data_SNEMI3D.ipynb)
to see saved figures and measurements without running Python. GitHub’s file
preview is static. Open the notebook in a trusted WebGL-capable Jupyter
session for the embedded 3D player. Rerun the cells to use Python controls.

From the repository root, install ReActSeg with all rendering engines and tests:

```bash
conda activate ras
uv pip install -r requirements.txt
python -m jupyter lab notebooks
```

For a new environment, first run `conda create -n ras python=3.15 pip`.
For a notebook-only install, use `uv pip install -r notebooks/requirements.txt`.
Select the `ras` kernel, restart it after upgrading and run from the top.
Drag to orbit, scroll to zoom and use **Scene tree** to toggle layers.
Playback needs a trusted WebGL-capable notebook frontend but no forwarded
port. Only V11’s optional live picking needs a running viewer.
See the [setup and version notes](docs/RENDERING.md#quick-start).

Start with [Coordinates and instances](notebooks/01_coordinates_and_instances.ipynb),
then follow the [14 visualization lessons](notebooks/README.md). The
[rendering specification](docs/RENDERING.md) covers calibration, optional
engines, headless rendering, validation and figure export.

Set `RAS_DATA` to the local volume root and, optionally, `RAS_SAMPLES_ROOT`
to a directory of calibrated HDF5 cutouts **before launching Jupyter**.
The notebooks do not download data. Clearly labelled synthetic examples run
without local acquisitions.