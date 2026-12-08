"""Change only source-observation scores for frozen B3/B4 point selections.

Invoke from the repository root with ``python -m
experiments.VP2_render.observation_scoring --help``.  Saved VP2 selections can be
replayed by the existing, unmodified VP5 fixed-Gaussian renderer.  This module
never loads target RGB images and never optimizes geometry or appearance.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as vp2
from experiments.VP2_render.render import rasterize
from experiments.VP2_render.render_patch_priority import patch_score_components


COMPONENTS = ("distance", "confidence", "incidence")


def array_sha256(array):
    """Digest raw contiguous bytes; each manifest field documents its dtype."""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def checked_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be three finite, nonnegative D C A values")
    return weights


def observation_patch_mapping(points, obs, pieces, table, view_count):
    """Check all point runs and map each observation to one native source patch.

    A source patch receives one cost regardless of how many pieces it touches.
    Taking an arbitrary first point without these checks would hide a mismatch
    between statistics and the frozen patch store.
    """
    count = np.asarray(obs["count"])
    first = np.asarray(obs["first"])
    if count.ndim != 1 or not len(count) or count.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer observation counts")
    if first.dtype.kind not in "iu" or first.shape != count.shape or (count <= 0).any():
        raise ValueError("Invalid observation point ranges")
    expected_first = np.r_[0, np.cumsum(count, dtype=np.int64)[:-1]]
    npoints = len(points["world_xyz"])
    if not np.array_equal(first, expected_first) or int(count.sum()) != npoints:
        raise ValueError("Observations must partition the complete point array")
    if not np.isfinite(points["world_xyz"]).all():
        raise ValueError("Point positions must be finite")

    view, local = np.asarray(obs["view_id"]), np.asarray(obs["local_patch_id"])
    piece = np.asarray(obs["piece_id"])
    if any(a.shape != count.shape or a.dtype.kind not in "iu" for a in (view, local, piece)):
        raise ValueError("Invalid observation identifier arrays")
    if (view < 0).any() or (view >= view_count).any() or (local < 0).any():
        raise ValueError("Observation source identifiers are out of range")
    npieces = len(pieces["piece_id"])
    if (not npieces or not np.array_equal(pieces["piece_id"], np.arange(npieces))
            or (piece < 0).any() or (piece >= npieces).any()):
        raise ValueError("Invalid piece identifiers")
    parent = np.asarray(pieces["parent_id"])
    anchor = np.asarray(pieces["candidate_first"])
    if (parent.shape != (npieces,) or parent.dtype.kind not in "iu" or (parent < 0).any()
            or anchor.shape != (npieces,) or anchor.dtype.kind not in "iu"
            or (anchor < 0).any() or (anchor >= len(count)).any()
            or not np.array_equal(piece[anchor], np.arange(npieces))):
        raise ValueError("Invalid parent or anchor-observation mapping")

    patch = np.asarray(table["point_patch_id"])
    table_view = np.asarray(table["view_id"])
    table_local = np.asarray(table["local_patch_id"])
    npatches = len(table_view)
    if (patch.shape != (npoints,) or patch.dtype.kind not in "iu"
            or not npatches or (patch < 0).any() or (patch >= npatches).any()
            or table_local.shape != table_view.shape
            or table_view.dtype.kind not in "iu" or table_local.dtype.kind not in "iu"):
        raise ValueError("Invalid native source-patch statistics mapping")
    keys = np.column_stack((table_view, table_local))
    if len(np.unique(keys, axis=0)) != npatches:
        raise ValueError("Duplicate source patch in statistics")
    original = np.asarray(patch[first], dtype=np.int64)
    if not np.array_equal(patch, np.repeat(original, count)):
        raise ValueError("An observation contains more than one native source patch")
    for actual, expected in ((points["source_frame"], np.repeat(view, count)),
                             (points["local_patch_id"], np.repeat(local, count)),
                             (table_view[original], view), (table_local[original], local)):
        if not np.array_equal(actual, expected):
            raise ValueError("Source identifiers disagree between points, observations and statistics")
    if (not np.array_equal(np.bincount(patch, minlength=npatches), table["point_count"])
            or (np.asarray(table["point_count"]) <= 0).any()):
        raise ValueError("Native patch statistics counts do not match the point store")
    return original


def validate_features(table, view_count):
    """Reject malformed finite values; preserve only documented missing values."""
    n = len(table["view_id"])
    if (np.asarray(table["view_id"]) < 0).any() or (np.asarray(table["view_id"]) >= view_count).any():
        raise ValueError("Statistics camera identifiers are out of range")
    q = np.asarray(table["mean_confidence_percentile"])
    xyz = np.asarray(table["mean_world_xyz"])
    normal = np.asarray(table["mean_normal_world"])
    valid = np.asarray(table["normal_valid"])
    if (q.shape != (n,) or np.isinf(q).any()
            or ((q[np.isfinite(q)] < 0) | (q[np.isfinite(q)] > 1)).any()):
        raise ValueError("Confidence percentiles must be in [0,1] or NaN")
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("Native patch positions must be finite 3-vectors")
    if normal.shape != (n, 3) or valid.shape != (n,) or valid.dtype.kind != "b":
        raise ValueError("Invalid normal arrays")
    if (not np.isfinite(normal[valid]).all()
            or not np.allclose(np.linalg.norm(normal[valid], axis=1), 1., atol=1e-6)):
        raise ValueError("Valid native patch normals must be finite unit vectors")


def score_observations(table, camera, centers, baseline, original, weights, incidence="target"):
    """Use the legacy feature costs, one common score vector for both methods."""
    weights = checked_weights(weights)
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Distinct source cameras are required for distance normalization")
    camera = np.asarray(camera, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if (camera.shape != (3,) or centers.ndim != 2 or centers.shape[1] != 3
            or not np.isfinite(camera).all() or not np.isfinite(centers).all()):
        raise ValueError("Camera positions must be finite 3-vectors")
    components = patch_score_components(table, camera, centers, baseline, incidence=incidence)
    if any(not np.isfinite(value).all() for value in components.values()):
        raise ValueError("Observation score components are not finite")
    # Keep the same left-to-right arithmetic as historical D+C+.25*A.
    native = (weights[0]*components["distance"] + weights[1]*components["confidence"]
              + weights[2]*components["incidence"])
    score = np.ascontiguousarray(native[original], dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("Observation scores overflowed")
    return score, components


def load_scoring_inputs(patches, statistics, path_file, alternate_path_manifest=None):
    patches, statistics, path_file = map(Path, (patches, statistics, path_file))
    manifest_file = patches / "manifest.json"
    patch_meta = json.loads(manifest_file.read_text())
    if patch_meta["status"] != "passed":
        raise ValueError("Expected a verified, frozen patch store")
    source_manifest = Path(patch_meta["vp0_manifest"])
    if vp0.sha256(source_manifest) != patch_meta["vp0_manifest_sha256"]:
        raise ValueError("VP0 source manifest changed")
    source = json.loads(source_manifest.read_text())
    path, path_hash = vp0.checked_camera_path(path_file, source, alternate_path_manifest)
    frames = path["frames"]
    if (not frames or len({frame["index"] for frame in frames}) != len(frames)
            or any(not isinstance(frame["index"], int) or frame["index"] < 0 for frame in frames)):
        raise ValueError("Camera path requires nonempty, unique nonnegative frame indices")
    shape = tuple(path["grid_hw"])
    if len(shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("Invalid output image shape")
    views_file = patches / "views.json"
    views = json.loads(views_file.read_text())
    if views != source["views"]:
        raise ValueError("Patch views differ from the frozen VP0 source views")
    centers = np.asarray([v["center"] for v in views], dtype=np.float64)
    if centers.shape != (len(views), 3) or not np.isfinite(centers).all():
        raise ValueError("Invalid source camera centers")
    pairwise = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    positive = pairwise[pairwise > 0]
    if not len(positive):
        raise ValueError("Distinct source cameras are required")
    baseline = float(np.median(positive))
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Source camera baseline must be positive and finite")
    stats_manifest_file = statistics / "manifest.json"
    stats_file = statistics / "patch_statistics.npz"
    stats_meta = json.loads(stats_manifest_file.read_text())
    if (stats_meta["status"] != "passed"
            or stats_meta["patch_manifest_sha256"] != vp0.sha256(manifest_file)
            or stats_meta["statistics_sha256"] != vp0.sha256(stats_file)):
        raise ValueError("Statistics must match this exact frozen patch store")
    with np.load(stats_file, allow_pickle=False) as arrays:
        table = dict(arrays)
    points, obs, pieces = vp2.checked_tables(patches, patch_meta)
    original = observation_patch_mapping(points, obs, pieces, table, len(centers))
    validate_features(table, len(centers))
    inputs = [manifest_file, source_manifest, views_file, stats_manifest_file, stats_file,
              path_file, *(patches / f"{name}.npz" for name in ("points", "observations", "pieces"))]
    if alternate_path_manifest is not None:
        inputs.append(Path(alternate_path_manifest))
    return dict(points=points, obs=obs, pieces=pieces, table=table, original=original,
                centers=centers, baseline=baseline, path=path, path_hash=path_hash,
                patch_manifest=manifest_file, inputs=inputs)


def render_selected(points, obs, chosen, frame, shape, grid_order=None, ties=None):
    """Replay the original nearest-point rasterization and source/pixel ties."""
    world = points["world_xyz"].astype(np.float64)
    if grid_order is None:
        grid_order = np.lexsort((points["source_pixel"], points["source_frame"]))
    if ties is None:
        ties = np.empty(len(world), dtype=np.int32)
        ties[grid_order] = np.arange(len(world))
    active = np.zeros(len(obs["count"]), bool)
    active[chosen[chosen >= 0]] = True
    include = np.repeat(active, obs["count"])
    rgb, z, tie, competitors, depth_span = rasterize(
        world[include], ties[include], points["rgb"][grid_order],
        np.asarray(frame["K"]), np.asarray(frame["world_to_camera"]), shape,
        include_depth_span=True, footprint="nearest")
    valid = tie >= 0
    point_id = np.full(shape, -1, np.int32)
    point_id[valid] = grid_order[tie[valid]]
    # Preserve legacy array dtypes and winner lookup, including invalid pixels.
    buffers = dict(camera_z=z, valid=valid,
                   source_id=np.where(valid, points["source_frame"][point_id], -1),
                   source_pixel=np.where(valid, points["source_pixel"][point_id].astype(np.int64), -1),
                   winner=point_id, candidate_count=competitors,
                   candidate_depth_span=depth_span,
                   local_patch_id=np.where(valid, points["local_patch_id"][point_id], -1))
    return rgb, buffers, int(include.sum())


def run(patches, statistics, path_file, out, weights=(1., 1., .25), incidence="target",
        alternate_path_manifest=None):
    weights = checked_weights(weights)
    if incidence not in ("target", "source"):
        raise ValueError("incidence must be 'target' or 'source'")
    data = load_scoring_inputs(patches, statistics, path_file, alternate_path_manifest)
    points, obs, pieces, table = (data[name] for name in ("points", "obs", "pieces", "table"))
    original, centers, baseline = (data[name] for name in ("original", "centers", "baseline"))
    path = data["path"]
    shape = tuple(path["grid_hw"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    methods = ("B3", "B4")
    for method in methods:
        for kind in ("rgb", "buffers"):
            (out / f"VP2_{method}" / f"VP2_{kind}").mkdir(parents=True)
    code_files = (__file__, vp0.__file__, vp2.__file__, rasterize.__code__.co_filename,
                  patch_score_components.__code__.co_filename)
    meta = dict(stage="VP2", status="started", experiment="observation_score_only",
                methods=list(methods), camera_path_sha256=data["path_hash"],
                patch_manifest=str(data["patch_manifest"].resolve()),
                patch_manifest_sha256=vp0.sha256(data["patch_manifest"]),
                alternate_path_manifest_sha256=(vp0.sha256(alternate_path_manifest)
                                                if alternate_path_manifest else None),
                normal_checks=True, footprint="nearest", reverse=False, B4_hysteresis=0.,
                B3_score="observation_score", B4_score="observation_score",
                rank="same native source-patch score for B3 and B4; ties by frame/local patch",
                depth_tie="source frame, source pixel", baseline_world_units=baseline,
                scoring=dict(weights=weights.tolist(), incidence=incidence,
                             confidence="mean_within_image_percentile", unit="original_source_patch",
                             formula="wD*D + wC*(1-q) + wA*(1-clipped_normal_ray_cosine)",
                             missing_confidence_cost=.5, invalid_normal_cost=0., zero_ray_cost=0.),
                missing_features=dict(native_patches=len(table["view_id"]),
                                      confidence_nan=int(np.isnan(table["mean_confidence_percentile"]).sum()),
                                      normal_invalid=int((~table["normal_valid"]).sum())),
                original_patch_mapping_sha256=array_sha256(original),
                digest_dtypes=dict(score="float64", available="bool", selection="int32",
                                   original_patch_mapping="int64"),
                score_by_frame={}, available_by_frame={}, selection_by_frame={},
                point_buffer_sha256={method:{} for method in methods},
                input_sha256={str(p.resolve()):vp0.sha256(p) for p in data["inputs"]},
                code_sha256={str(Path(p).resolve()):vp0.sha256(p) for p in code_files},
                environment=vp0.runtime())
    vp0.write_json(out / "manifest.json", meta)
    world = points["world_xyz"].astype(np.float64)
    grid_order = np.lexsort((points["source_pixel"], points["source_frame"]))
    ties = np.empty(len(world), dtype=np.int32)
    ties[grid_order] = np.arange(len(world))
    rows = []
    distance_only = bool(weights[0] > 0 and weights[1] == 0 and weights[2] == 0)
    for frame in path["frames"]:
        camera = np.asarray(frame["center"], dtype=np.float64)
        k, e = np.asarray(frame["K"]), np.asarray(frame["world_to_camera"])
        if (k.shape != (3, 3) or e.shape != (3, 4) or not np.isfinite(k).all()
                or not np.isfinite(e).all()):
            raise ValueError("Invalid target camera matrices")
        started = perf_counter()
        available, projected, frustum, front = vp2.point_visibility(
            world, camera, k, e, shape, obs, True, "nearest")
        scores, costs = score_observations(table, camera, centers, baseline, original, weights, incidence)
        shared_ms = (perf_counter() - started)*1000
        distance = np.linalg.norm(centers-camera, axis=1)
        stem = f'{frame["index"]:03d}'
        score_hash, availability_hash = array_sha256(scores), array_sha256(available)
        meta["score_by_frame"][stem] = score_hash
        meta["available_by_frame"][stem] = availability_hash
        meta["selection_by_frame"][stem] = {}
        for method in methods:
            started = perf_counter()
            chosen, fallback = vp2.select(method, obs, pieces, available, None, scores=scores)
            if distance_only:
                old_chosen, old_fallback = vp2.select(method, obs, pieces, available, distance)
                if not (np.array_equal(chosen, old_chosen) and np.array_equal(fallback, old_fallback)):
                    raise RuntimeError("D-only selection differs from the original distance baseline")
            active = chosen[chosen >= 0]
            if (not available[active].all()
                    or not np.array_equal(obs["piece_id"][active], np.flatnonzero(chosen >= 0))):
                raise RuntimeError("Invalid saved observation selection")
            rgb, buffers, submitted = render_selected(points, obs, chosen, frame, shape, grid_order, ties)
            buffers.update(selected_observation=chosen, available_observation=available,
                           observation_in_frame_points=projected, fallback=fallback,
                           observation_score=scores)
            folder = out / f"VP2_{method}"
            Image.fromarray(rgb).save(folder / "VP2_rgb" / f"{stem}.png")
            buffer_file = folder / "VP2_buffers" / f"{stem}.npz"
            np.savez_compressed(buffer_file, **buffers)
            meta["point_buffer_sha256"][method][buffer_file.name] = vp0.sha256(buffer_file)
            meta["selection_by_frame"][stem][method] = array_sha256(chosen)
            selected_native = original[active]
            rows.append(dict(frame=frame["index"], alpha=frame["alpha"], method=method,
                             coverage=float(buffers["valid"].mean()), submitted_points=submitted,
                             available_observations=int(available.sum()),
                             frustum_rejected=int((~frustum).sum()),
                             backface_in_frustum=int((frustum & ~front).sum()),
                             selected_pieces=int((chosen >= 0).sum()), fallback_pieces=int(fallback.sum()),
                             selected_missing_confidence=int(np.isnan(table["mean_confidence_percentile"][selected_native]).sum()),
                             selected_invalid_normals=int((~table["normal_valid"][selected_native]).sum()),
                             render_ms=(perf_counter()-started)*1000+shared_ms))
    with (out / "selection_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(status="rendered", frames=len(path["frames"]), methods=list(methods),
                   scoring=meta["scoring"], distance_baseline_selection_parity=("exact" if distance_only else "not_applicable"),
                   quality_metrics="not_evaluated_here", identical_score_for_B3_B4=True,
                   fixed_visibility="original observation normals, nearest footprint")
    vp0.write_json(out / "summary.json", summary)
    meta.update(status="passed", distance_baseline_selection_parity=summary["distance_baseline_selection_parity"])
    vp0.write_json(out / "manifest.json", meta)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("patches", "statistics", "path", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--alternate-path-manifest", type=Path)
    parser.add_argument("--weights", nargs=3, type=float, metavar=("D", "C", "A"), default=(1., 1., .25))
    parser.add_argument("--incidence", choices=("target", "source"), default="target")
    args = parser.parse_args()
    try:
        checked_weights(args.weights)
    except ValueError as error:
        parser.error(str(error))
    summary = run(args.patches, args.statistics, args.path, args.out, args.weights,
                  args.incidence, args.alternate_path_manifest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
