"""Voxel-centred 3-D skeletons. Graph coordinates, radii and distances are in nm."""

from itertools import combinations
from operator import index

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize as thin


class Skeleton:
    """Undirected graph with a deterministic shortest-path forest for display."""

    def __init__(self, vertices_nm, edges, radii_nm):
        v = np.array(vertices_nm, dtype=float)
        r = np.array(radii_nm, dtype=float)
        e = np.asarray(edges)
        if not v.size:
            v = v.reshape(0, 3)
        if not e.size:
            e = np.empty((0, 2), dtype=int)
        if v.ndim != 2 or v.shape[1] != 3 or r.shape != (len(v),):
            raise ValueError("expected XYZ vertices (N, 3) and radii (N,)")
        if not np.isfinite(v).all() or not np.isfinite(r).all() or (r < 0).any():
            raise ValueError("expected finite positions and nonnegative finite radii")
        if e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in "iu":
            raise ValueError("expected integer edges (E, 2)")
        if (e < 0).any() or (e >= len(v)).any():
            raise ValueError("edge index out of range")
        e = np.unique(np.sort(e[e[:, 0] != e[:, 1]].astype(int), axis=1), axis=0)
        weights = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
        if (weights == 0).any():
            raise ValueError("edges must have positive physical length")
        v.flags.writeable = r.flags.writeable = e.flags.writeable = False
        self.vertices_nm, self.edges, self.radii_nm = v, e, r
        self.length_nm = float(weights.sum())
        self.degree = np.bincount(e.ravel(), minlength=len(v))
        self.endpoints = np.flatnonzero(self.degree == 1)
        self.branches = np.flatnonzero(self.degree > 2)

        g = self._graph = nx.Graph()
        g.add_nodes_from(range(len(v)))
        g.add_weighted_edges_from(zip(e[:, 0], e[:, 1], weights))
        self.components = [np.array(sorted(c)) for c in nx.connected_components(g)]
        self.parents = np.full(len(v), -1, dtype=int)
        self.root_distance_nm = np.zeros(len(v))
        self.branch_order = np.zeros(len(v), dtype=int)
        for nodes in self.components:
            tips = nodes[self.degree[nodes] == 1]
            root = tips[0] if len(tips) else nodes[0]
            pred, dist = nx.dijkstra_predecessor_and_distance(g, root)
            for child in sorted(dist, key=dist.get):
                if child != root:
                    p = self.parents[child] = pred[child][0]
                    self.root_distance_nm[child] = dist[child]
                    self.branch_order[child] = self.branch_order[p] + (self.degree[p] > 2)

    def path(self, i, j):
        """Ordered indices on a shortest physical path; empty if disconnected."""
        try:
            return np.asarray(nx.shortest_path(self._graph, i, j, weight="weight"), dtype=int)
        except nx.NetworkXNoPath:
            return np.empty(0, dtype=int)

    def distance_nm(self, i, j):
        """Geodesic distance, or infinity between components."""
        try:
            return float(nx.shortest_path_length(self._graph, i, j, weight="weight"))
        except nx.NetworkXNoPath:
            return np.inf

    def longest_path(self):
        """Weighted two-sweep diameter across components; approximate on cycles."""
        best, pair = -1, None
        for nodes in self.components:
            a = nodes[self.root_distance_nm[nodes].argmax()]
            dist = nx.single_source_dijkstra_path_length(self._graph, a)
            b = max(dist, key=dist.get)
            if dist[b] > best:
                best, pair = dist[b], (a, b)
        return self.path(*pair) if pair else np.empty(0, dtype=int)

    def tortuosity(self, i, j):
        """Arc/chord ratio; undefined for coincident or disconnected points."""
        chord = np.linalg.norm(self.vertices_nm[i] - self.vertices_nm[j])
        arc = self.distance_nm(i, j)
        return float(arc / chord) if chord and np.isfinite(arc) else None

    def branch_angles_deg(self):
        """Local angles between incident edges, keyed by (arm, junction, arm)."""
        angles = {}
        for j in self.branches:
            for i, k in combinations(self._graph[j], 2):
                arms = self.vertices_nm[[i, k]] - self.vertices_nm[j]
                a, b = arms / np.linalg.norm(arms, axis=1, keepdims=True)
                angle = np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
                angles[int(i), int(j), int(k)] = float(angle)
        return angles

    def metrics(self):
        """Whole-graph totals; tortuosity is for the longest path only."""
        path = self.longest_path()
        angles = list(self.branch_angles_deg().values())
        ends = path[[0, -1]] if len(path) else None
        return dict(
            vertices=len(self.vertices_nm),
            edges=len(self.edges),
            components=len(self.components),
            endpoints=len(self.endpoints),
            branches=len(self.branches),
            length_nm=self.length_nm,
            mean_radius_nm=float(self.radii_nm.mean()) if len(path) else None,
            mean_branch_angle_deg=float(np.mean(angles)) if angles else None,
            longest_path_nm=self.distance_nm(*ends) if len(path) else 0.0,
            tortuosity=self.tortuosity(*ends) if len(path) else None,
        )


def _voxel_edges(points, lattice):
    """26-neighbours without diagonal shortcuts across occupied grid corners."""
    edges = cKDTree(points).query_pairs(1, p=np.inf, output_type="ndarray")
    a, b = points[edges.T]
    diagonal = (a != b).sum(axis=1) > 1
    skip = np.zeros(len(edges), dtype=bool)
    for axis in range(3):
        changed = diagonal & (a[:, axis] != b[:, axis])
        for p, q in ((a, b), (b, a)):
            corner = p.copy()
            corner[:, axis] = q[:, axis]
            skip |= changed & lattice[tuple(corner.T)]
    return edges[~skip]


def _medial_path(radius, spacing):
    """Lee can erase even-width bars. Trace an interior path across the longest span."""
    axis = np.argmax((np.array(radius.shape) - 1) * spacing)
    points = np.argwhere(radius)
    ends = []
    for side in (0, radius.shape[axis] - 1):
        face = points[points[:, axis] == side]
        dist = np.linalg.norm((face - face.mean(axis=0)) * spacing, axis=1)
        ends.append(tuple(face[dist.argmin()]))
    costs = np.divide(1, radius, out=np.full_like(radius, np.inf), where=radius > 0)
    solver = MCP_Geometric(costs, sampling=tuple(spacing))
    solver.find_costs(ends[:1], ends[1:])
    points = np.asarray(solver.traceback(ends[1]))
    i = np.arange(len(points) - 1)
    return points, np.column_stack((i, i + 1))


def _lee(mask, spacing, radius):
    # Reduce lattice anisotropy before thinning, then snap to original voxel centres.
    scale = np.clip(np.rint(spacing / spacing.min()), 1, 10).astype(int)
    scale[np.array(mask.shape) == 1] = 1
    expanded = mask
    for axis, factor in enumerate(scale):
        if factor > 1:
            expanded = expanded.repeat(factor, axis=axis)
    lattice = thin(expanded, method="lee")
    indices = np.argwhere(lattice)
    points, inverse = np.unique(indices // scale, axis=0, return_inverse=True)
    if len(points) < 2:
        return _medial_path(radius, spacing)
    # Determine neighbours before snapping: coarse slices can bring distinct arms close.
    return points, inverse.ravel()[_voxel_edges(indices, lattice)]


def _teasar(mask, spacing):
    import kimimaro

    # Kimimaro consumes XYZ, and returns physical offsets from index zero.
    result = kimimaro.skeletonize(
        np.pad(mask.T.astype(np.uint8), 1),
        anisotropy=tuple(spacing[::-1]),
        teasar_params=dict(scale=1.5, const=2 * spacing.min(), pdrf_scale=1e5, pdrf_exponent=4),
        dust_threshold=0,
        fix_borders=False,
        progress=False,
        parallel=1,
    )[1]
    points = np.rint(result.vertices[:, ::-1] / spacing).astype(int) - 1
    return points, result.edges.astype(int)


def skeletonize(mask, grid, *, method="lee") -> Skeleton:
    """Thin each foreground component. Radii are distances to background voxel centres.

    Lee uses bounded coarse-axis replication (up to 10× per axis). The optional
    'teasar' method uses kimimaro's native anisotropy. Outside the crop is background.
    """
    mask = np.asarray(mask)
    if grid is None or mask.shape != grid.shape_zyx:
        raise ValueError("mask must match the calibrated ZYX grid")
    if mask.dtype != bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary mask, not instance labels")
    if method not in ("lee", "teasar", "kimimaro"):
        raise ValueError("expected 'lee' or 'teasar' (kimimaro)")
    labels, count = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if not count:
        return Skeleton([], [], [])
    spacing = grid.spacing_xyz_nm[::-1]
    vertices, edges, radii = [], [], []
    offset = 0
    for label, box in enumerate(ndi.find_objects(labels), 1):
        part = labels[box] == label
        radius = ndi.distance_transform_edt(np.pad(part, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        if part.size == 1:
            p, e = np.zeros((1, 3), dtype=int), np.empty((0, 2), dtype=int)
        elif method == "lee":
            p, e = _lee(part, spacing, radius)
        else:
            p, e = _teasar(part, spacing)
        vertices.append(grid.centers(p + [s.start for s in box]))
        edges.append(e + offset)
        radii.append(radius[tuple(p.T)])
        offset += len(p)
    return Skeleton(np.concatenate(vertices), np.concatenate(edges), np.concatenate(radii))


def skeleton_projection(skel, roi, z):
    """Project only edges inside a three-slice EM slab centred at local index z."""
    from matplotlib.figure import Figure
    from .camera import frame
    from .config import load_config
    from .newton_scene import Layer, NewtonScene

    z = index(z)
    if roi.grid is None or not 0 <= z < len(roi.raw):
        raise ValueError("expected a calibrated ROI and an in-bounds slice")
    start, stop = max(0, z - 1), min(len(roi.raw), z + 2)
    lo, hi = roi.grid.bounds_nm
    xyz = skel.vertices_nm
    visible = np.abs(roi.grid.index(xyz)[:, 0] - z) < 1.5
    edges = skel.edges[visible[skel.edges].all(axis=1)]
    fig = Figure(figsize=(6, 6), layout="constrained")
    ax = fig.subplots()
    ax.imshow(
        roi.raw[start:stop].mean(axis=0),
        cmap="gray",
        origin="upper",
        extent=(lo[0], hi[0], hi[1], lo[1]),
    )
    spec = load_config(
        "skeleton",
        {
            "renderer": {"width": 512, "height": 512, "background": [0, 0, 0]},
            "camera": {"orientation": "xy"},
        },
    )
    scene = NewtonScene(
        spec,
        layers=[
            Layer("Slab edges", xyz[edges], (0, 255, 255), width_px=2),
            Layer("Slab vertices", xyz[visible], (0, 255, 255), width_px=5),
        ],
    )
    overlay = scene.render(grid=roi.grid)
    # The sensor fits a square view; the physical EM section need not be square.
    x, y = (lo + hi)[:2] / 2
    half = frame(roi.grid, spec)[4] * spec.renderer.width / 2
    ax.imshow(
        overlay,
        alpha=(overlay[..., 1] > 0).astype(float),
        interpolation="nearest",
        extent=(x - half, x + half, y + half, y - half),
    )
    ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
    ax.set(xlabel="X (nm)", ylabel="Y (nm)", title=f"EM + centerline · z[{start}:{stop}]")
    return fig


def _tubes(skel, sides=10):
    """One tapered, open tube per edge; a display aid, not a closed surface."""
    from .newton_scene import Layer

    e = skel.edges
    points = skel.vertices_nm[e]
    axis = points[:, 1] - points[:, 0]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    u = np.cross(axis, np.eye(3)[np.abs(axis).argmin(axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = np.arange(sides)[:, None] * (2 * np.pi / sides)
    ring = u[:, None] * np.cos(angle) + v[:, None] * np.sin(angle)
    xyz = points[:, :, None] + skel.radii_nm[e, None, None] * ring[:, None]
    a = np.arange(len(e))[:, None] * (2 * sides) + np.arange(sides)
    a, b = a.ravel(), np.roll(a, -1, axis=1).ravel()
    i, j, k = np.hstack(([a, b, a + sides], [b, b + sides, a + sides]))
    return Layer(
        "Local radius",
        xyz.reshape(-1, 3),
        (107, 192, 228),
        faces=np.column_stack((i, j, k)),
        opacity=0.35,
    )


def skeleton_figure(
    skel, config=None, *, color_by="path_length", path=None, directions=False, title="Skeleton"
):
    """Newton layers coloured by root distance or branch order."""
    from matplotlib import colormaps

    from .config import load_config
    from .newton_scene import Layer, NewtonScene, cones

    config = load_config() if config is None else config
    options = config.skeleton
    scene = NewtonScene(config, title)
    if not options.enabled:
        return scene
    if color_by == "path_length":
        values, label = skel.root_distance_nm, "Path from root (nm)"
    elif color_by == "branch_order":
        values, label = skel.branch_order, "Branch order"
    else:
        raise ValueError("color_by must be 'path_length' or 'branch_order'")

    v, e = skel.vertices_nm, skel.edges
    if len(e):
        if options.radius_mode == "physical":
            scene.layers.append(_tubes(skel))
        maximum = float(values.max())
        scale = values[e].mean(axis=1) / (maximum or 1)
        colors = colormaps["viridis"].resampled(24)(scale, bytes=True)[:, :3]
        scene.layers.append(Layer("Centerline", v[e], colors, width_px=4))
        scene.title = f"{title} · {label}: 0 → {maximum:g} (purple → yellow)"
    if directions and len(e):
        children = np.flatnonzero(skel.parents >= 0)
        children = children[:: max(1, int(np.ceil(len(children) / 32)))]
        starts = v[skel.parents[children]]
        delta = v[children] - starts
        length = np.median(np.linalg.norm(delta, axis=1))
        scene.layers.append(cones("Parent → child", starts, delta, length, (50, 223, 204)))
    if path is not None and len(path):
        path = np.asarray(path)
        if (
            path.ndim != 1
            or path.dtype.kind not in "iu"
            or path[0] not in skel._graph
            or any(not skel._graph.has_edge(a, b) for a, b in zip(path, path[1:]))
        ):
            raise ValueError("path must follow skeleton edges")
        points = v[path] if len(path) == 1 else v[np.column_stack((path[:-1], path[1:]))]
        scene.layers.append(Layer("Selected path", points, (255, 220, 84), width_px=8))
    for ids, name, color in (
        (skel.branches if options.show_branches else [], "Branches", (255, 97, 159)),
        (skel.endpoints if options.show_endpoints else [], "Endpoints", (82, 228, 252)),
        (np.flatnonzero(skel.degree == 0), "Isolated", (186, 154, 255)),
    ):
        if len(ids):
            scene.layers.append(Layer(name, v[ids], color, width_px=9))
    return scene
