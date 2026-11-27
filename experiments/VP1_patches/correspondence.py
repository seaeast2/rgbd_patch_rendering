"""Nearest-pixel, reciprocal surface matches for VP1."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from experiments.VP0_data import freeze_manifest as vp0


def project_samples(world, source_ids, k, e, shape):
    """Expose both the z-buffer winner and each sample's continuous projection."""
    uv, z, positive = vp0.project(world, k, e)
    width = shape[1]
    col, row = np.rint(uv).astype(np.int64).T
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < shape[0])
    source = source_ids[positive][inside]
    target = row[inside] * width + col[inside]
    order = np.lexsort((source, z[inside], target))
    ordered = target[order]
    first = order[np.r_[True, np.diff(ordered) != 0]] if order.size else order
    total = np.prod(shape)
    winner = np.full(total, -1, np.int32)
    winner[target[first]] = source[first]
    xy_by_source = np.full((total, 2), np.nan)
    z_by_source = np.full(total, np.nan)
    xy_by_source[source] = uv[inside]
    z_by_source[source] = z[inside]
    return winner, xy_by_source, z_by_source


def mutual_matches(view_a, view_b, relative_threshold=0.05, retain_candidates=False):
    """Return conserved one-to-one matches, with mutually visible depths."""
    grid_shape = view_a["depth"].shape
    if view_b["depth"].shape != grid_shape:
        raise ValueError("Both views must use the common grid")
    width = grid_shape[1]
    ab, ab_uv, ab_z = project_samples(view_a["world"], view_a["ids"],
                                      view_b["k"], view_b["e"], grid_shape)
    ba, ba_uv, ba_z = project_samples(view_b["world"], view_b["ids"],
                                      view_a["k"], view_a["e"], grid_shape)
    target = np.flatnonzero(ab >= 0)
    source = ab[target]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_forward = np.log(ab_z[source] / view_b["depth"].ravel()[target])
        log_reverse = np.log(ba_z[target] / view_a["depth"].ravel()[source])
    # disjoint stages let the counts explain why a sample failed.
    mutually_visible = ba[source] == target
    tolerance = np.log1p(relative_threshold)
    depth_agrees = (abs(log_forward) <= tolerance) & (abs(log_reverse) <= tolerance)
    source_xy = np.column_stack((source % width, source // width))
    target_xy = np.column_stack((target % width, target // width))
    round_trip_px = np.linalg.norm(ba_uv[target] - source_xy, axis=1)
    forward_px = np.linalg.norm(ab_uv[source] - target_xy, axis=1)
    usable = mutually_visible & depth_agrees & (round_trip_px <= 1) & (forward_px <= 1)
    counts = {
        "source_valid_pixels": int(len(view_a["ids"])),
        "forward_winners": int(len(source)),
        "lost_forward_visibility": int(len(view_a["ids"]) - len(source)),
        "lost_reciprocal_visibility": int((~mutually_visible).sum()),
        "failed_depth_agreement": int((mutually_visible & ~depth_agrees).sum()),
        "failed_round_trip": int((mutually_visible & depth_agrees & ~usable).sum()),
        "accepted": int(usable.sum()),
    }
    relation = {
        "pixel_a": source[usable], "pixel_b": target[usable],
        "depth_ratio_a_to_b": np.exp(log_forward[usable]),
        "depth_ratio_b_to_a": np.exp(log_reverse[usable]),
        "round_trip_px": round_trip_px[usable], "forward_px": forward_px[usable],
    }
    if retain_candidates:
        status = np.select([~mutually_visible, ~depth_agrees, ~usable], [1, 2, 3], default=0)
        relation.update(candidate_pixel_a=source, candidate_pixel_b=target,
                        candidate_depth_ratio_a_to_b=np.exp(log_forward),
                        candidate_depth_ratio_b_to_a=np.exp(log_reverse),
                        candidate_mutually_visible=mutually_visible,
                        candidate_status=status.astype(np.uint8))
    return relation, counts


def components(signature, valid):
    """Index four-connected components of identical tuples by first pixel."""
    ids = np.full(valid.shape, -1, dtype=np.int64)
    ids[valid] = np.arange(valid.sum())
    pairs = []
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]),
                        (np.s_[:-1, :], np.s_[1:, :])):
        join = valid[left] & valid[right] & np.all(signature[left] == signature[right], axis=-1)
        pairs.append((ids[left][join], ids[right][join]))
    u, v = (np.concatenate(axis) for axis in zip(*pairs))
    graph = coo_matrix((np.ones(len(u), dtype=bool), (u, v)), shape=(valid.sum(), valid.sum()))
    count, labels = connected_components(graph.tocsr(), directed=False)
    first = np.full(count, len(labels), dtype=np.int64)
    np.minimum.at(first, labels, np.arange(len(labels)))
    renumber = np.empty(count, dtype=np.int64)
    renumber[np.argsort(first)] = np.arange(count)
    ids[valid] = renumber[labels]
    return count, ids
