"""Replay B3/B4 distance selection with a conservative B4 substitution gate."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as vp2
from experiments.VP2_render.render import raster_footprint, rasterize

REASONS = ("unchanged", "b4_fill", "b4_missing", "distance_rejected",
           "no_depth_support", "depth_disagreement", "b4_switch")


def depth_maps(points, views):
    """Reconstruct native camera-Z from immutable VP1 source samples, without RGB."""
    raster = []
    frame = points["source_frame"]
    pixels = points["source_pixel"].astype(np.int64)
    depths = points["source_depth"]
    if ((frame < 0) | (frame >= len(views))).any():
        raise ValueError("Source sample names an unknown view")
    for j, view in enumerate(views):
        shape = tuple(view["grid_hw"])
        native = np.full(int(np.prod(shape)), np.nan, dtype=np.float64)
        ids = pixels[frame == j]
        values = depths[frame == j]
        if ((ids < 0) | (ids >= native.size)).any() or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Invalid or duplicate native pixels in view {j}")
        if not (np.isfinite(values) & (values > vp0.NEAR)).all():
            raise ValueError(f"Invalid native camera-Z in view {j}")
        native[ids] = values
        k, e = np.asarray(view["K"]), np.asarray(view["world_to_camera"])
        if k.shape != (3, 3) or e.shape != (3, 4) or not (
                np.isfinite(k).all() and np.isfinite(e).all()):
            raise ValueError(f"Invalid source calibration in view {j}")
        raster.append((native.reshape(shape), k, e))
    return raster


def check_depth(world, source, reference, relative, min_samples, coverage, agreement):
    """Return (reason, view, comparable, agreeing) for the best eligible donor."""
    best = None
    for j, (native, k, e) in enumerate(reference):
        if j == source:
            continue
        uv, z, _ = vp0.project(world, k, e)
        finite = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 2**30).all(axis=1)
        uv, z = uv[finite], z[finite]
        hits, pixels = raster_footprint(uv, native.shape, "nearest")
        z = z[hits]
        # Multiple candidate samples projected to the same witness pixel count once.
        order = np.lexsort((z, pixels))
        unique = order[np.r_[True, pixels[order][1:] != pixels[order][:-1]]] if len(order) else order
        other = native.ravel()[pixels[unique]]
        query = z[unique]
        valid = np.isfinite(other)
        comparable = int(valid.sum())
        agreeing = int((np.abs(query[valid] - other[valid]) <= relative * other[valid]).sum())
        if comparable < min_samples or comparable < coverage * len(world):
            continue
        quality = (agreeing / comparable, comparable, -j)
        if best is None or quality > best[0]:
            best = (quality, j, comparable, agreeing)
    if best is None:
        return 4, -1, 0, 0
    quality, view, comparable, agreeing = best
    return (6 if quality[0] >= agreement else 5), view, comparable, agreeing


def selective(b3, b4, scores, margin, support=None):
    """Select B4 only on a fill or a sufficiently supported change."""
    result = b3.copy()
    reason = np.zeros(len(b3), dtype=np.uint8)
    witness = np.full(len(b3), -1, dtype=np.int32)
    checked = np.zeros(len(b3), dtype=np.int32)
    matched = np.zeros(len(b3), dtype=np.int32)
    gain = np.full(len(b3), np.nan)
    fill = (b3 < 0) & (b4 >= 0)
    result[fill], reason[fill] = b4[fill], 1
    reason[(b3 >= 0) & (b4 < 0)] = 2
    for cell in np.flatnonzero((b3 >= 0) & (b4 >= 0) & (b3 != b4)):
        a, b = b3[cell], b4[cell]
        gain[cell] = scores[a] - scores[b]
        if gain[cell] <= 0.0 or gain[cell] < margin:
            reason[cell] = 3
            continue
        verdict = support(b) if support is not None else (6, -1, 0, 0)
        reason[cell], witness[cell], checked[cell], matched[cell] = verdict
        if reason[cell] == 6:
            result[cell] = b
    return result, reason, witness, checked, matched, gain


def read_baseline(root, stem, expected, possible, method):
    path = root / f"VP2_{method}" / "VP2_buffers" / f"{stem}.npz"
    with np.load(path, allow_pickle=False) as values:
        if not np.array_equal(values["available_observation"], possible) or not np.array_equal(
                values["selected_observation"], expected):
            raise ValueError(f"Distance baseline selection or visibility did not reproduce: {path}")
    return vp0.sha256(path)


def run(args):
    patch_manifest = args.patches / "manifest.json"
    patch_meta = json.loads(patch_manifest.read_text())
    point_manifest = args.point_render / "manifest.json"
    point_meta = json.loads(point_manifest.read_text())
    path = json.loads(args.path.read_text())
    patch_hash, path_hash = vp0.sha256(patch_manifest), vp0.sha256(args.path)
    if (patch_meta["status"] != "passed" or point_meta["status"] != "passed"
            or point_meta.get("patch_manifest_sha256") != patch_hash
            or point_meta.get("camera_path_sha256") != path_hash
            or set(point_meta.get("methods", [])) != {"B3", "B4"}
            or point_meta.get("B4_score") != "distance"
            or point_meta.get("B4_hysteresis") != 0
            or point_meta.get("reverse")
            or point_meta.get("normal_checks") is not True
            or point_meta.get("footprint") != "nearest"):
        raise ValueError("Use passed B3/B4 distance buffers with default visibility, hysteresis and footprint")
    points, obs, pieces = vp2.checked_tables(args.patches, patch_meta)
    view_file = args.patches / "views.json"
    views = json.loads(view_file.read_text())
    vp0_path = Path(patch_meta["vp0_manifest"])
    if vp0.sha256(vp0_path) != patch_meta["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest has changed")
    if views != json.loads(vp0_path.read_text())["views"] or path["source_ids"] != [v["id"] for v in views]:
        raise ValueError("Frozen source views or source camera order differ")
    centers = np.asarray([v["center"] for v in views])
    d = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    baseline = float(np.median(d[d > 0])) if (d > 0).any() else 0.
    if not np.isfinite(baseline) or baseline <= 0.:
        raise ValueError("Need at least two distinct finite source camera centers")
    shape = tuple(path["grid_hw"])
    world = points["world_xyz"].astype(np.float64)
    order = np.lexsort((points["source_pixel"], points["source_frame"]))
    ties = np.empty(len(world), np.int32)
    ties[order] = np.arange(len(world))
    native = depth_maps(points, views) if args.gate == "depth" else None
    memo = {}

    def witness(index):
        index = int(index)
        if index not in memo:
            first = obs["first"][index]
            samples = world[first:first + obs["count"][index]]
            memo[index] = check_depth(samples, obs["view_id"][index], native, args.depth_relative,
                                      args.min_depth_samples, args.min_depth_coverage,
                                      args.min_depth_agreement)
        return memo[index]

    args.out.mkdir(parents=True, exist_ok=False)
    folder = args.out / "VP2_B4"
    rgb_folder, buffers_folder = folder / "VP2_rgb", folder / "VP2_buffers"
    rgb_folder.mkdir(parents=True)
    buffers_folder.mkdir()
    params = {k: getattr(args, k) for k in ("gate", "distance_margin", "depth_relative",
               "min_depth_samples", "min_depth_coverage", "min_depth_agreement")}
    output_manifest = args.out / "manifest.json"
    manifest = dict(stage="VP2", status="started", methods=["B4"], variant="selective B4",
                    camera_path_sha256=path_hash, patch_manifest_sha256=patch_hash,
                    baseline_point_manifest_sha256=vp0.sha256(point_manifest),
                    views_sha256=vp0.sha256(view_file), footprint="nearest", policy=params,
                    normalized_distance_baseline=baseline, reason_codes=list(REASONS),
                    code_sha256={Path(f).name: vp0.sha256(f) for f in
                                 (__file__, vp2.__file__, vp0.__file__, rasterize.__code__.co_filename)},
                    baseline_buffers_sha256={})
    vp0.write_json(output_manifest, manifest)
    records = []
    if not path["frames"] or len({f["index"] for f in path["frames"]}) != len(path["frames"]):
        raise ValueError("Expected unique nonempty camera frame indices")
    for frame in path["frames"]:
        stem = f'{frame["index"]:03d}'
        camera, k, e = map(np.asarray, (frame["center"], frame["K"], frame["world_to_camera"]))
        available, projected, _, _ = vp2.point_visibility(world, camera, k, e, shape, obs, True)
        distance = np.linalg.norm(centers - camera, axis=1)
        b3, fallback = vp2.select("B3", obs, pieces, available, distance)
        b4, _ = vp2.select("B4", obs, pieces, available, distance)
        manifest["baseline_buffers_sha256"][stem] = {
            method: read_baseline(args.point_render, stem, selected, available, method)
            for method, selected in (("B3", b3), ("B4", b4))}
        changed = (b3 >= 0) & (b4 >= 0) & (b3 != b4)
        if (changed & ~fallback).any():
            raise ValueError("With frozen shared distance orders, changed valid B3 choices must be anchor fallbacks")
        chosen, reason, donor, checked, matched, gain = selective(
            b3, b4, distance[obs["view_id"]] / baseline, args.distance_margin,
            witness if native is not None else None)
        active = np.zeros(len(available), dtype=bool)
        active[chosen[chosen >= 0]] = True
        include = np.repeat(active, obs["count"])
        rgb, z, tie, competitors, depth_span = rasterize(
            world[include], ties[include], points["rgb"][order], k, e, shape, include_depth_span=True)
        valid = tie >= 0
        point_id = np.full(shape, -1, np.int32)
        point_id[valid] = order[tie[valid]]
        Image.fromarray(rgb).save(rgb_folder / f"{stem}.png")
        np.savez_compressed(
            buffers_folder / f"{stem}.npz", selected_observation=chosen, available_observation=available,
            valid=valid, camera_z=z, winner=point_id, candidate_count=competitors,
            candidate_depth_span=depth_span, observation_in_frame_points=projected,
            source_id=np.where(valid, points["source_frame"][point_id], -1),
            source_pixel=np.where(valid, points["source_pixel"][point_id].astype(np.int64), -1),
            local_patch_id=np.where(valid, points["local_patch_id"][point_id], -1),
            fallback=fallback & (chosen == b3), b3_selection=b3, b4_selection=b4,
            selection_reason=reason, depth_witness_view=donor, depth_comparable=checked,
            depth_agreeing=matched, distance_gain=gain)
        counts = dict(zip(REASONS, np.bincount(reason, minlength=len(REASONS)).tolist()))
        records.append(dict(frame=frame["index"], both_valid_different=int(changed.sum()),
                            b3_anchor_fallbacks=int(fallback.sum()),
                            point_coverage=float(valid.mean()), **counts))
    with (args.out / "selection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest["status"] = "passed"
    vp0.write_json(output_manifest, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("patches", "path", "point-render", "out"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--gate", choices=("depth", "margin-only"), default="depth")
    parser.add_argument("--distance-margin", type=float, default=0.02)
    parser.add_argument("--depth-relative", type=float, default=0.03)
    parser.add_argument("--min-depth-samples", type=int, default=8)
    parser.add_argument("--min-depth-coverage", type=float, default=0.5)
    parser.add_argument("--min-depth-agreement", type=float, default=0.8)
    args = parser.parse_args()
    if (not np.isfinite(args.distance_margin) or args.distance_margin < 0
            or not 0 < args.depth_relative <= 1 or args.min_depth_samples < 1
            or not 0 < args.min_depth_coverage <= 1 or not 0 < args.min_depth_agreement <= 1):
        parser.error("Invalid threshold: use a nonnegative finite margin, positive sample count and fractions in (0, 1]")
    run(args)


if __name__ == "__main__":
    main()
