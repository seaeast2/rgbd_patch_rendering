"""Deterministic voxel fusion that preserves depth boundaries and provenance."""

import numpy as np


NORMAL_COS = np.cos(np.deg2rad(30))
MAX_PLANE_OFFSET = 0.25


def normals_from_grid(world, ids, depth):
    # Forward differences are accepted only within a local depth layer.
    grid = np.full((*depth.shape, 3), np.nan)
    grid.reshape(-1, 3)[ids] = world
    normal = np.full_like(grid, np.nan)
    base = depth[:-1, :-1]
    horizontal = depth[:-1, 1:]
    vertical = depth[1:, :-1]
    close = ((abs(horizontal - base) <= 0.05 * base)
             & (abs(vertical - base) <= 0.05 * base))
    origin = grid[:-1, :-1]
    n = np.cross(grid[:-1, 1:] - origin, grid[1:, :-1] - origin)
    length = np.linalg.norm(n, axis=2)
    valid = close & np.isfinite(length) & (length > 1e-12)
    normal[:-1, :-1][valid] = n[valid] / length[valid, None]
    return normal.reshape(-1, 3)[ids]


def fuse(xyz, rgb, normal, size):
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Voxel size must be positive")
    voxel = np.floor(xyz / size).astype(np.int64)
    order = np.lexsort((voxel[:, 2], voxel[:, 1], voxel[:, 0]))
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(voxel[order], axis=0) != 0, axis=1)) + 1]
    stops = np.r_[starts[1:], len(xyz)]
    assignment = np.empty(len(xyz), np.int32)
    single = stops - starts == 1
    assignment[order[starts[single]]] = np.arange(single.sum())
    next_group = int(single.sum())
    for start, stop in zip(starts[~single], stops[~single]):
        pool = order[start:stop]
        while pool.size:
            ref = pool[0]
            compatible = np.zeros(len(pool), bool)
            compatible[0] = True
            if np.isfinite(normal[ref]).all():
                delta = xyz[pool[1:]] - xyz[ref]
                candidate_normal = normal[pool[1:]]
                compatible[1:] = ((abs(candidate_normal @ normal[ref]) >= NORMAL_COS)
                                  & (abs(delta @ normal[ref]) <= MAX_PLANE_OFFSET * size)
                                  & (abs(np.sum(delta * candidate_normal, axis=1))
                                     <= MAX_PLANE_OFFSET * size)
                                  & (np.linalg.norm(delta, axis=1) <= size))
            assignment[pool[compatible]] = next_group
            next_group += 1
            pool = pool[~compatible]
    count = np.bincount(assignment)
    members = np.argsort(assignment, kind="stable")
    offsets = np.r_[0, np.cumsum(count)]
    fused_xyz = np.add.reduceat(xyz[members], offsets[:-1], axis=0) / count[:, None]
    fused_rgb = np.rint(np.add.reduceat(rgb[members], offsets[:-1], axis=0)
                        / count[:, None]).astype(np.uint8)
    return fused_xyz, fused_rgb, offsets, members
