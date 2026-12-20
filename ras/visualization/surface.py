"""Triangular surfaces in physical XYZ nm, derived from ZYX instance masks."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import find_objects
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from .config import load_config
from .geometry import color_rgb
from .newton_scene import Layer, NewtonScene, cones


def _unit(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


@dataclass(frozen=True, eq=False)
class Mesh:
    """Indexed triangles. Edge checks detect holes and winding errors, not self-intersections."""

    vertices_nm: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        v = np.array(self.vertices_nm, dtype=float, copy=True)
        f = np.asarray(self.faces)
        if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
            raise ValueError("expected non-empty finite XYZ vertices")
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError("expected non-empty triangles with valid integer vertex indices")
        f = f.astype(np.intp)
        v.flags.writeable = f.flags.writeable = False
        object.__setattr__(self, "vertices_nm", v)
        object.__setattr__(self, "faces", f)

    @property
    def bounds_nm(self):
        return np.stack((self.vertices_nm.min(0), self.vertices_nm.max(0)))

    @cached_property
    def _topology(self):
        # Pack each undirected pair into one sortable integer.
        n = len(self.vertices_nm)
        a, b = self.faces.ravel(), self.faces[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b) * n + np.maximum(a, b)
        keys, group, count = np.unique(key, return_inverse=True, return_counts=True)
        forward = np.bincount(group, weights=a < b)
        consistent = (count == 1) | ((count == 2) & (forward == 1))
        edges = np.column_stack(divmod(keys, n))
        edges.flags.writeable = False
        return edges, count, bool(consistent.all())

    @property
    def edges(self):
        return self._topology[0]

    @property
    def is_watertight(self):
        return bool((self._topology[1] == 2).all())

    @property
    def is_winding_consistent(self):
        return self._topology[2]

    @cached_property
    def _cross(self):
        a, b, c = self.vertices_nm[self.faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    @property
    def face_normals(self):
        return _unit(self._cross)

    @property
    def vertex_normals(self):
        normals = np.zeros_like(self.vertices_nm)
        for corner in self.faces.T:
            np.add.at(normals, corner, self._cross)
        return _unit(normals)

    @property
    def area_nm2(self):
        return float(np.linalg.norm(self._cross, axis=1).sum() / 2)

    @cached_property
    def signed_volume_nm3(self):
        """Use a local reference for precision; inward-facing cavity walls subtract."""
        if not (self.is_watertight and self.is_winding_consistent and self._cross.any(1).all()):
            return None
        a = self.vertices_nm[self.faces[:, 0]] - self.vertices_nm[0]
        return float(np.einsum("ij,ij->", a, self._cross) / 6)

    @property
    def volume_nm3(self):
        volume = self.signed_volume_nm3
        return volume if volume is not None and volume > 0 else None


def surface_mesh(
    mask, grid, *, method="marching_cubes", config=None, smoothing_nm=None, simplify_nm=None
):
    """Extract a closed half-level contour. Explicit lengths override config; zero disables."""
    mask = np.asarray(mask)
    if grid is None or mask.shape != grid.shape_zyx or not mask.any():
        raise ValueError("expected a non-empty mask on a calibrated grid")
    if mask.dtype != bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary mask, not instance labels")
    padded = np.pad(mask.astype(np.uint8), 1)
    if method == "marching_cubes":
        # Classic cases avoid ambiguous binary saddle ties at 0.5. ZYX -> XYZ
        # reverses handedness, making descent winding outward even inside holes.
        zyx, faces, _, _ = marching_cubes(
            padded, 0.5, method="lorensen", gradient_direction="descent"
        )
    elif method == "zmesh":
        import zmesh

        engine = zmesh.Mesher((1, 1, 1))
        engine.mesh(padded.T)  # Modern get() takes XYZ and returns XYZ centre indices.
        result = engine.get(1, voxel_centered=False)
        zyx, faces = result.vertices[:, ::-1], result.faces
        box = find_objects(padded, max_label=1)[0]
        expected = np.array([(s.start, s.stop) for s in box]).T - 0.5
        if not np.array_equal([zyx.min(0), zyx.max(0)], expected):
            raise ValueError("zmesh coordinates disagree with the padded voxel box")
    else:
        raise ValueError("method must be 'marching_cubes' or 'zmesh'")
    mesh = Mesh(grid.centers(zyx - 1), faces)
    if config is not None:
        s = config.surface
        if smoothing_nm is None and s.smooth:
            smoothing_nm = s.smoothing_nm
        if simplify_nm is None and s.simplify:
            simplify_nm = s.simplify_nm
    if smoothing_nm:
        mesh = smooth_mesh(mesh, smoothing_nm)
    if simplify_nm:
        mesh = simplify_mesh(mesh, simplify_nm)
    return mesh


def smooth_mesh(mesh, sigma_nm):
    """Move halfway to the local Gaussian-weighted mean over each vertex and its neighbours."""
    if not np.isfinite(sigma_nm) or sigma_nm <= 0:
        raise ValueError("smoothing sigma must be positive in nm")
    v = mesh.vertices_nm
    a, b = mesh.edges.T
    weights = np.exp(-0.5 * np.sum(((v[a] - v[b]) / sigma_nm) ** 2, axis=1))
    w = coo_array((weights, (a, b)), shape=(len(v), len(v)))
    w = w + w.T
    mean = (v + w @ v) / (1 + w.sum(axis=1)[:, None])
    return Mesh((v + mean) / 2, mesh.faces)


def _compact(vertices, faces):
    if not len(faces):
        raise ValueError("no triangles remain")
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    return Mesh(vertices[used], indices.reshape(-1, 3))


def simplify_mesh(mesh, cell_nm):
    """Cluster connected vertices in physical cubes, undoing pinches and face flips."""
    if not np.isfinite(cell_nm) or cell_nm <= 0:
        raise ValueError("cluster width must be positive in nm")
    v = mesh.vertices_nm
    cells = np.floor((v - v.min(0)) / cell_nm)
    a, b = mesh.edges.T
    internal = mesh.edges[(cells[a] == cells[b]).all(1)]
    graph = coo_array((np.ones(len(internal)), internal.T), shape=(len(v), len(v)))
    _, group = connected_components(graph, directed=False)
    while True:
        _, group, count = np.unique(group, return_inverse=True, return_counts=True)
        centers = np.column_stack([np.bincount(group, weights=x) / count for x in v.T])
        faces = group[mesh.faces]
        keep = (np.diff(np.sort(faces, axis=1), axis=1) != 0).all(1)
        if not keep.any():
            return mesh
        trial = Mesh(centers, faces[keep])
        edges, incidence, _ = trial._topology
        flipped = np.einsum("ij,ij->i", trial._cross, mesh._cross[keep]) <= 0
        # Split unsafe clusters into singletons. Each pass strictly reduces merges.
        unsafe = np.ones(len(count), bool)
        unsafe[trial.faces] = False
        unsafe[trial.faces[flipped]] = True
        unsafe[edges[incidence > 2]] = True
        split = (unsafe & (count > 1))[group]
        if not split.any():
            return _compact(centers, trial.faces)
        group[split] = len(count) + np.arange(split.sum())


def clip_mesh(mesh, point_nm, normal_xyz):
    """Keep (xyz - point_nm) · normal_xyz >= 0. The cut is deliberately uncapped."""
    point, normal = np.asarray(point_nm, float), np.asarray(normal_xyz, float)
    if (
        point.shape != (3,)
        or normal.shape != (3,)
        or not np.isfinite([point, normal]).all()
        or not normal.any()
    ):
        raise ValueError("expected a finite XYZ point and nonzero plane normal")
    v, f = mesh.vertices_nm, mesh.faces
    normal = normal / np.abs(normal).max()
    d = (v - point) @ normal
    # Keep vertices on the plane once, even at large world-coordinate offsets.
    scale = (np.abs(v).max(0) + np.abs(point)) @ np.abs(normal)
    d[np.abs(d) <= 8 * np.finfo(float).eps * scale] = 0
    inside = d[f] >= 0
    whole = inside.all(1)
    # Process only intersected triangles. Reuse each edge crossing on both sides.
    extra, crossings, cut = [], {}, []
    for a, b, c in f[inside.any(1) & ~whole]:
        polygon = []
        for i, j in ((a, b), (b, c), (c, a)):
            if d[i] >= 0:
                polygon.append(i)
            if d[i] < 0 < d[j] or d[j] < 0 < d[i]:
                key = min(i, j), max(i, j)
                if key not in crossings:
                    crossings[key] = len(v) + len(extra)
                    extra.append(v[i] + d[i] / (d[i] - d[j]) * (v[j] - v[i]))
                polygon.append(crossings[key])
        for k in range(1, len(polygon) - 1):
            cut.append((polygon[0], polygon[k], polygon[k + 1]))
    vertices = np.vstack((v, np.asarray(extra).reshape(-1, 3)))
    triangles = np.vstack((f[whole], np.asarray(cut, dtype=int).reshape(-1, 3)))
    return _compact(vertices, triangles)


def mesh_figure(
    mesh,
    config=None,
    *,
    iid=None,
    opacity=None,
    smooth=None,
    wire=None,
    line_width_px=None,
    normals=False,
    title=None,
):
    """Build Newton mesh, edge and normal layers without changing the physical geometry."""
    cfg = load_config() if config is None else config
    opacity = cfg.surface.opacity if opacity is None else opacity
    smooth = cfg.surface.smooth if smooth is None else smooth
    wire = cfg.wiremesh.enabled if wire is None else wire
    name = f"ID {iid}" if iid is not None and cfg.annotations.instance_id else "Surface"
    color = (88, 181, 221) if iid is None else color_rgb(iid)
    layer = Layer(
        name,
        mesh.vertices_nm,
        color,
        faces=mesh.faces,
        opacity=opacity,
        normals=mesh.vertex_normals if smooth else None,
    )
    scene = NewtonScene(cfg, title, [layer])
    if wire:
        width = cfg.wiremesh.line_width_px if line_width_px is None else line_width_px
        wire_color = (239, 246, 255) if np.mean(cfg.renderer.background) < 0.5 else (16, 22, 34)
        scene.layers.append(Layer("Wire", mesh.vertices_nm[mesh.edges], wire_color, width_px=width))
    if normals:
        stride = max(1, (len(mesh.faces) + 159) // 160)
        centers = mesh.vertices_nm[mesh.faces[::stride]].mean(axis=1)
        length = 0.045 * np.ptp(mesh.vertices_nm, axis=0).max()
        scene.layers.append(
            cones("Face normals", centers, mesh.face_normals[::stride], length, (67, 206, 228))
        )
    return scene


def _brick_geometry(mask, surface_only):
    """Share lattice corners. Each occupancy transition is one exposed quad."""
    xyz = mask.T.astype(np.int8)
    shape = np.add(xyz.shape, 1)
    stride = (shape[1] * shape[2], shape[2], 1)
    if not surface_only:
        base = np.ravel_multi_index(xyz.nonzero(), shape)
    quads = []
    for axis in range(3):
        if surface_only:
            change = np.diff(xyz, axis=axis, prepend=np.int8(0), append=np.int8(0))
            where = change.nonzero()
            start = np.ravel_multi_index(where, shape)
            negative = change[where] > 0
        else:
            start = np.concatenate((base, base + stride[axis]))
            negative = slice(0, len(base))
        u, v = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        quad = start[:, None] + [0, u, u + v, v]
        quad[negative] = quad[negative, ::-1]
        quads.append(quad)
    quads = np.vstack(quads)
    used = np.zeros(shape.prod(), bool)
    used[quads] = True
    corners = np.column_stack(np.unravel_index(used.nonzero()[0], shape))
    indices = used.cumsum(dtype=np.int32)[quads] - 1
    return corners, indices[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def bricks_figure(roi, ids, *, surface_only=False, config=None, opacity=None, title=None):
    """One Newton mesh per ID. Cull faces shared within an ID in surface-only mode."""
    cfg = load_config() if config is None else config
    index_space = cfg.coordinates.display_space == "index"
    if not index_space and roi.grid is None:
        raise ValueError("physical bricks require voxel spacing")
    opacity = cfg.segmentation.opacity if opacity is None else opacity
    scene = NewtonScene(cfg, title, index_space=index_space)
    ids = [ids] if np.isscalar(ids) else list(dict.fromkeys(ids))
    if not ids:
        raise ValueError("select at least one instance")
    for n, iid in enumerate(ids, 1):
        mask = roi.mask(iid)
        if not mask.any():
            raise ValueError(f"instance {iid} is absent from this ROI")
        corners, faces = _brick_geometry(mask, surface_only)
        xyz = (
            corners - 0.5
            if index_space
            else corners * roi.grid.spacing_xyz_nm + roi.grid.origin_xyz_nm
        )
        name = f"ID {iid}" if cfg.annotations.instance_id else f"Instance {n}"
        scene.layers.append(Layer(name, xyz, color_rgb(iid), faces=faces, opacity=opacity))
    return scene
