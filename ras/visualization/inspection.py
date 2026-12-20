"""Descriptive measurements of *cropped* tissue, not whole-cell estimates."""

from operator import index

import numpy as np
from scipy import ndimage as ndi

from .roi import slices


def components(mask):
    """6-connected component sizes, in descending voxel count."""
    numbered, _ = ndi.label(mask)
    return np.sort(np.bincount(numbered.ravel())[1:])[::-1]


def instance_table(roi):
    """Physical PCA of voxel bricks, including within-brick variance on the diagonal."""
    if roi.grid is None:
        raise ValueError("morphometry requires measured spacing")
    rows = []
    for iid in roi.instance_ids:
        mask = roi.mask(iid)
        indices = np.argwhere(mask)
        xyz = roi.grid.centers(indices)
        centered = xyz - xyz.mean(0)
        cov = centered.T @ centered / len(xyz) + np.diag(roi.grid.spacing_xyz_nm**2 / 12)
        values, vectors = np.linalg.eigh(cov)
        start, stop = indices[:, 0].min(), indices[:, 0].max() + 1
        subset = mask[start:stop]
        contact = np.any(subset[:-1] & subset[1:], axis=(1, 2))
        rows.append(
            {
                "id": iid,
                "voxels": len(xyz),
                "volume_nm3": len(xyz) * roi.grid.voxel_volume_nm3,
                "elongation": float(np.sqrt(values[-1] / values[0])),
                "axis_xyz": vectors[:, -1].round(4).tolist(),
                "adjacent_z_overlap": float(contact.mean()) if contact.size else None,
                "truncated": bool(
                    (indices.min(0) == 0).any()
                    or (indices.max(0) == np.array(mask.shape) - 1).any()
                ),
            }
        )
    return rows


def neighbors(roi, iid):
    """Count touching voxel faces. Proximity is neither directionality nor a synapse."""
    mask = roi.mask(iid)
    faces = ndi.convolve(
        mask.astype(np.uint8),
        ndi.generate_binary_structure(3, 1).astype(int),
        mode="constant",
        cval=0,
    )
    border = (faces > 0) & ~mask & ~roi.ignore & (roi.labels != 0)
    labels, inverse = np.unique(roi.labels[border], return_inverse=True)
    counts = np.bincount(inverse, weights=faces[border])
    return sorted(((int(i), int(n)) for i, n in zip(labels, counts)), key=lambda x: -x[1])


def trajectory(source, iid, start_zyx, shape_zyx, tile_depth=8):
    """Track one ID in a fixed XY corridor; missing sections stay NaN, not interpolated."""
    iid = index(iid)
    if source.labels is None or tile_depth < 1 or iid <= 0:
        raise ValueError("expected a segmentation, positive ID and positive tile depth")
    slices(start_zyx, shape_zyx, source.labels.shape_zyx)
    z, y, x = start_zyx
    depth, height, width = shape_zyx
    path = np.full((depth, 3), np.nan)
    for offset in range(0, depth, tile_depth):
        count = min(tile_depth, depth - offset)
        labels = source.labels.read((z + offset, y, x), (count, height, width))
        for j, section in enumerate(labels):
            points = np.argwhere(section == iid)
            if points.size:
                path[offset + j] = z + offset + j, *(points.mean(0) + (y, x))
    return path


def compare_metrics(roi):
    """Whole-ROI contrast and density; geometry refers to the largest observed fragment."""
    from .skeleton import skeletonize
    from .surface import surface_mesh

    ids = roi.instance_ids if roi.labels is not None else []
    stats = {
        "name": roi.name,
        "contrast_sd": float(roi.raw.std()),
        "ids": len(ids),
        "shape_zyx": roi.raw.shape,
        "mean": float(roi.raw.mean()),
    }
    if roi.grid is None or not ids:
        return stats
    mask = roi.mask(ids[0])
    mesh = surface_mesh(mask, roi.grid)
    graph = skeletonize(mask, roi.grid)
    stats.update(
        spacing_xyz_nm=roi.grid.spacing_xyz_nm.tolist(),
        anisotropy_zx=float(roi.grid.spacing_xyz_nm[2] / roi.grid.spacing_xyz_nm[0]),
        ids_per_um3=float(1e9 * len(ids) / roi.grid.extent_nm.prod()),
        id=ids[0],
        volume_nm3=float(mask.sum() * roi.grid.voxel_volume_nm3),
        area_nm2=mesh.area_nm2,
        length_nm=graph.length_nm,
        branch_points=len(graph.branches),
    )
    return stats
