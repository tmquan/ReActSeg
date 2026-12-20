"""A clamped Newton rod for illustration, not a calibrated model of a neurite."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .geometry import from_scene, to_scene


def _xyz(points):
    xyz = np.asarray(points, dtype=float)
    if xyz.shape[-1:] != (3,) or not np.isfinite(xyz).all():
        raise ValueError("expected finite XYZ coordinates")
    return xyz


def _lengths(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


@dataclass(frozen=True, eq=False)
class Rod:
    """Physical tree, with segment i ending at node i+1. The default is a path."""

    rest_nm: np.ndarray
    radius_nm: float
    edges: np.ndarray | None = None

    def __post_init__(self):
        points = _xyz(self.rest_nm).copy()
        if points.ndim != 2 or len(points) < 3:
            raise ValueError("a clamped rod needs at least two nonzero segments")
        ends = np.arange(1, len(points))
        edges = np.column_stack((ends - 1, ends)) if self.edges is None else np.array(self.edges)
        if (
            edges.shape != (len(ends), 2)
            or edges.dtype.kind not in "iu"
            or not np.array_equal(edges[:, 1], ends)
            or np.any(edges[:, 0] < 0)
            or np.any(edges[:, 0] >= ends)
        ):
            raise ValueError("rod edges must be in parent-first tree order")
        if np.any(np.all(points[edges[:, 0]] == points[ends], axis=1)):
            raise ValueError("a clamped rod needs at least two nonzero segments")
        if not np.isfinite(self.radius_nm) or self.radius_nm <= 0:
            raise ValueError("radius_nm must be finite and positive")
        points.flags.writeable = edges.flags.writeable = False
        object.__setattr__(self, "rest_nm", points)
        object.__setattr__(self, "edges", edges)

    @property
    def anchors_nm(self):
        return self.rest_nm[:2]  # Both endpoints of the kinematic first capsule.

    @property
    def probe_axis(self):
        """Use the negative XYZ axis least parallel to the end-to-end chord."""
        return -np.eye(3)[np.argmin(abs(self.rest_nm[-1] - self.rest_nm[0]))]

    def to_local_um(self, xyz_nm):
        return _xyz(to_scene(_xyz(xyz_nm) - self.rest_nm[0]))

    def to_world_nm(self, xyz_um):
        return _xyz(from_scene(_xyz(xyz_um)) + self.rest_nm[0])


def rod_from_skeleton(skeleton, *, segments=16):
    """Sample the longest ordered path by physical arc length; leave branches out."""
    segments = index(segments)
    if segments < 2:
        raise ValueError("need at least two segments")
    path = skeleton.longest_path()
    points = _xyz(skeleton.vertices_nm[path])
    lengths = _lengths(points)
    if not np.any(lengths > 0):
        raise ValueError("skeleton needs a path with positive length")
    keep = np.r_[True, lengths > 0]
    arc = np.r_[0, lengths.cumsum()][keep]
    samples = np.linspace(0, arc[-1], segments + 1)
    rest = np.column_stack([np.interp(samples, arc, axis) for axis in points[keep].T])
    return Rod(rest, float(np.median(skeleton.radii_nm[path])))


def branched_rod(skeleton):
    """Retain the shortest-path tree of the component containing the diameter estimate."""
    path = skeleton.longest_path()
    if len(path) < 2:
        raise ValueError("need a connected skeleton path")
    component = next(c for c in skeleton.components if path[0] in c)
    order = component[np.argsort(skeleton.root_distance_nm[component], kind="stable")]
    local = np.full(len(skeleton.vertices_nm), -1, dtype=int)
    local[order] = np.arange(len(order))
    parents = local[skeleton.parents[order[1:]]]
    edges = np.column_stack((parents, np.arange(1, len(order))))
    return Rod(skeleton.vertices_nm[order], float(np.median(skeleton.radii_nm[order])), edges)


@dataclass(frozen=True, eq=False)
class RodState:
    rod: Rod
    deformed_nm: np.ndarray
    backend: str
    trajectory_nm: np.ndarray | None = None

    def __post_init__(self):
        points = _xyz(self.deformed_nm).copy()
        if points.shape != self.rod.rest_nm.shape:
            raise ValueError("rest and deformed nodes must correspond")
        points.flags.writeable = False
        object.__setattr__(self, "deformed_nm", points)
        if self.trajectory_nm is not None:
            frames = _xyz(self.trajectory_nm).copy()
            if (
                frames.shape[1:] != points.shape
                or len(frames) < 2
                or not np.array_equal(frames[0], self.rod.rest_nm)
                or not np.array_equal(frames[-1], points)
            ):
                raise ValueError("trajectory must run from the rest to the final rod nodes")
            frames.flags.writeable = False
            object.__setattr__(self, "trajectory_nm", frames)

    @property
    def displacement_nm(self):
        return self.deformed_nm - self.rod.rest_nm

    @property
    def probe_nm(self):
        return self.deformed_nm[self.rod.edges[-1]].mean(axis=0)


def analytic_fixture(rod, *, tip_fraction=0.12):
    """Cubic test shape with a prescribed tip offset. No solver or force inference."""
    free_arc = np.zeros(len(rod.rest_nm))
    for a, b in rod.edges[1:]:
        free_arc[b] = free_arc[a] + np.linalg.norm(rod.rest_nm[b] - rod.rest_nm[a])
    t = free_arc / free_arc[-1]
    offset = tip_fraction * free_arc[-1] * t**2 * (3 - t) / 2
    return RodState(rod, rod.rest_nm + offset[:, None] * rod.probe_axis, "Analytic fixture")


def simulate_newton(rod, *, device="cpu", steps=120, load=0.35, bend=14.0, record=False):
    """Run Newton 1.9 VBD with a transverse probe force at the last capsule's COM.

    Coordinates are local µm, *not* SI metres. At fixed unit mass, scale force
    by length and angular stiffness by length² for comparable illustrative bends.
    Gravity, contact and biological material calibration are intentionally absent.
    With record=True, retain the initial nodes and every 1/240 model-time step.
    """
    steps = index(steps)
    if steps < 1 or not np.isfinite([load, bend]).all() or bend <= 0:
        raise ValueError("expected finite load and positive steps and bend stiffness")
    try:
        import newton
        import warp as wp
    except ImportError as exc:
        raise ImportError("simulate_newton requires Newton 1.9 and Warp") from exc

    points = rod.to_local_um(rod.rest_nm)
    lengths = np.linalg.norm(points[rod.edges[:, 1]] - points[rod.edges[:, 0]], axis=1)
    length = lengths.sum()
    stiffness = bend * length**2
    with wp.ScopedDevice(wp.get_preferred_device() if device == "auto" else device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        bodies, _ = builder.add_rod(
            rod=newton.Rod(points, edges=rod.edges, radius=float(to_scene(rod.radius_nm))),
            total_mass=1.0,
            stretch_stiffness=1e5,
            bend_stiffness=stiffness,
            bend_damping=0.08 * stiffness,
        )
        builder.body_flags[bodies[0]] = int(newton.BodyFlags.KINEMATIC)
        builder.color()
        model = builder.finalize()
        solver = newton.solvers.SolverVBD(model, iterations=10)
        current, following, control = model.state(), model.state(), model.control()

        def nodes(state):
            # Newton 1.9 poses are capsule midpoints; local +Z follows the tangent.
            poses = state.body_q.numpy()[bodies]
            rows = np.vstack((poses[0], poses))
            offsets = np.r_[-lengths[0], lengths] / 2
            return np.array(
                [
                    np.asarray(wp.transform_point(wp.transform(*q), wp.vec3(0, 0, z)))
                    for q, z in zip(rows, offsets)
                ],
                dtype=float,
            )

        initial = nodes(current)
        frames = [rod.rest_nm]
        wrench = np.zeros((model.body_count, 6), dtype=np.float32)
        wrench[bodies[-1], :3] = load * length * rod.probe_axis
        for step in range(1, steps + 1):
            current.body_f.assign(wrench)
            solver.step(current, following, control, None, 1 / 240)
            current, following = following, current
            if record or step == steps:
                # Difference solver poses before adding the large world offset.
                frames.append(rod.rest_nm + from_scene(nodes(current) - initial))
        trajectory = np.stack(frames) if record else None
        return RodState(rod, frames[-1], f"Newton VBD · {model.device}", trajectory)


def _moving_geometry(rod, nodes):
    """Project one pose or a sequence onto the same parent-child edges."""
    bent = nodes[..., rod.edges, :]
    rest = np.broadcast_to(rod.rest_nm, nodes.shape)
    return {
        "Deformed": bent,
        "Displacement": np.stack((rest, nodes), axis=-2),
        "Probe": bent[..., -1, :, :].mean(axis=-2, keepdims=True),
    }


def physics_layers(state, physics):
    """Shared Newton camera and live viewer layers: XYZ nm, RGB, initial visibility."""
    moving = _moving_geometry(state.rod, state.deformed_nm)
    yield "Rest", state.rod.rest_nm[state.rod.edges], (111, 175, 255), physics.show_rest_state
    yield "Deformed", moving["Deformed"], (255, 151, 68), physics.show_deformed_state
    yield "Displacement", moving["Displacement"], (117, 222, 172), physics.show_displacement
    yield "Anchors", state.rod.anchors_nm, (242, 90, 147), physics.show_anchors
    yield "Probe", moving["Probe"], (255, 220, 83), physics.show_deformed_state


def physics_figure(state, config=None):
    """Display solver coordinates without advancing or rebuilding the simulation."""
    from .config import load_config
    from .newton_scene import Layer, NewtonScene

    config = config or load_config("newton")
    scene = NewtonScene(config, f"{state.backend} · illustrative rod")
    frames = {}
    if state.trajectory_nm is not None:
        frames = _moving_geometry(state.rod, state.trajectory_nm)
    for name, xyz, rgb, visible in physics_layers(state, config.physics):
        width = 10 if xyz.ndim == 2 else (2 if name == "Displacement" else 5)
        scene.layers.append(
            Layer(name, xyz, rgb, width_px=width, visible=visible, frames=frames.get(name))
        )
    return scene
