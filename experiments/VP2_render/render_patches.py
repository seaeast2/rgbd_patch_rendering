"""Render B3 parent selection and B4 cross-view piece selection."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.render import rasterize, raster_footprint


def choose_first(group, score, view, local):
    """Indices of the winning item from each group in sorted group order."""
    order = np.lexsort((local, view, score, group))
    if not len(order):
        return order
    return order[np.r_[True, group[order][1:] != group[order][:-1]]]


def select(method, obs, pieces, possible, distance, scores=None, previous=None, margin=0.):
    """Resolve B3 at parent granularity or B4 at piece granularity."""
    piece = obs["piece_id"]
    parent = pieces["parent_id"][piece]
    view, local = obs["view_id"], obs["local_patch_id"]
    candidates = np.flatnonzero(possible)
    score = distance[view[candidates]] if scores is None else scores[candidates]
    chosen = np.full(len(pieces["piece_id"]), -1, dtype=np.int32)
    fallback = np.zeros(len(chosen), bool)
    if method == "B4":
        winners = candidates[choose_first(piece[candidates], score, view[candidates], local[candidates])]
        chosen[piece[winners]] = winners
        if previous is not None:
            eligible = (previous >= 0) & (chosen >= 0) & possible[np.maximum(previous, 0)]
            eligible &= (scores[np.maximum(previous, 0)] - scores[np.maximum(chosen, 0)]) < margin
            chosen[eligible] = previous[eligible]
        return chosen, fallback

    winners = candidates[choose_first(parent[candidates], score, view[candidates], local[candidates])]
    parent_count = int(parent.max()) + 1
    chosen_view = np.full(parent_count, -1)
    chosen_local = np.full(parent_count, -1)
    chosen_view[parent[winners]], chosen_local[parent[winners]] = view[winners], local[winners]
    use = possible & (view == chosen_view[parent]) & (local == chosen_local[parent])
    winners = np.flatnonzero(use)
    chosen[piece[winners]] = winners
    anchor = pieces["candidate_first"]
    fallback = ((chosen < 0) & possible[anchor]
                & (chosen_view[pieces["parent_id"]] >= 0))
    chosen[fallback] = anchor[fallback]
    return chosen, fallback


def view_scores(mode, obs, pieces, centers, camera, distance, baseline):
    if mode == "distance":
        return distance[obs["view_id"]] / baseline
    center = obs["center"][pieces["candidate_first"][obs["piece_id"]]]
    capture, target = centers[obs["view_id"]]-center, camera-center
    norm = np.linalg.norm(capture, axis=1)*np.linalg.norm(target, axis=1)
    cos = np.divide(np.sum(capture*target,axis=1), norm, out=np.zeros(len(obs["view_id"])), where=norm>0)
    angle = 1-np.clip(cos, -1, 1)
    return angle if mode == "angle" else angle + distance[obs["view_id"]]/baseline


def point_visibility(xyz, camera, k, e, shape, obs, check_normals, footprint="nearest"):
    low, high = obs["aabb_min"], obs["aabb_max"]
    # Conservative AABB frustum rejection using homogeneous screen planes.
    edge = .5 if footprint=="nearest" else 1.
    planes = np.array([k[0]+edge*k[2], (shape[1]-1+edge)*k[2]-k[0],
                       k[1]+edge*k[2], (shape[0]-1+edge)*k[2]-k[1], [0,0,1.]])
    world_planes = planes @ e[:, :3]
    box_max = high @ np.maximum(world_planes, 0).T + low @ np.minimum(world_planes, 0).T
    box_max += planes @ e[:, 3]
    frustum = np.all(box_max >= np.array([0.,0.,0.,0.,vp0.NEAR])-1e-12, axis=1)
    front = ~obs["normal_valid"] | (np.sum(obs["normal"] * (camera - obs["center"]), axis=1) >= 0)
    box_ok = frustum & front if check_normals else frustum

    sample_ids = np.flatnonzero(np.repeat(box_ok, obs["count"]))
    uv, _, positive = vp0.project(xyz[sample_ids], k, e)
    hits, _ = raster_footprint(uv,shape,footprint)
    hit = np.zeros(len(xyz), bool)
    hit[sample_ids[positive][hits]] = True
    projected = np.add.reduceat(hit.astype(np.int32), obs["first"])
    return box_ok & (projected > 0), projected, frustum, front


def checked_tables(folder, manifest):
    tables = []
    for name in ("points", "observations", "pieces"):
        path = folder / f"{name}.npz"
        if vp0.sha256(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"Changed patch input: {path}")
        with np.load(path, allow_pickle=False) as data:
            tables.append(dict(data))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--alternate-path-manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-normals", action="store_true")
    parser.add_argument("--b4-score", choices=["distance", "angle", "combined"], default="distance")
    parser.add_argument("--hysteresis", type=float, default=0.)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--footprint", choices=["nearest","2x2"], default="nearest")
    args = parser.parse_args()
    if args.hysteresis < 0 or (args.hysteresis and args.b4_score != "distance"):
        parser.error("Hysteresis uses a nonnegative normalized distance margin")
    patch_meta_path = args.patches / "manifest.json"
    patch_meta = json.loads(patch_meta_path.read_text())
    if patch_meta["status"] != "passed":
        raise ValueError("Expected a verified patch store")
    vp0_path = Path(patch_meta["vp0_manifest"])
    if vp0.sha256(vp0_path) != patch_meta["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest has changed")
    path,path_hash = vp0.checked_camera_path(args.path,json.loads(vp0_path.read_text()),
                                             args.alternate_path_manifest)
    points, obs, pieces = checked_tables(args.patches, patch_meta)
    centers = np.array([v["center"] for v in json.loads((args.patches / "views.json").read_text())])
    baselines = np.linalg.norm(centers[:,None]-centers[None,:], axis=2)
    baseline = float(np.median(baselines[baselines > 0]))
    if not np.isfinite(baseline):
        raise ValueError("Normalized distances require distinct camera centers")
    world = points["world_xyz"].astype(np.float64)
    grid_order = np.lexsort((points["source_pixel"], points["source_frame"]))
    ties = np.empty(len(world), dtype=np.int32)
    ties[grid_order] = np.arange(len(world))
    rgb_sorted = points["rgb"][grid_order]
    shape = tuple(path["grid_hw"])

    args.out.mkdir(parents=True, exist_ok=False)
    meta = {"stage":"VP2", "status":"started", "methods":["B3","B4"],
            "camera_path_sha256":path_hash, "patch_manifest_sha256":vp0.sha256(patch_meta_path),
            "alternate_path_manifest_sha256":vp0.sha256(args.alternate_path_manifest) if args.alternate_path_manifest else None,
            "patch_manifest":str(patch_meta_path.resolve()), "environment":vp0.runtime(),
            "normal_checks":not args.no_normals, "rank":"B3 distance; B4 configurable; ties by frame/local patch",
            "B4_score":args.b4_score, "B4_hysteresis":args.hysteresis,
            "B4_combined_weights":[1.,1.], "baseline_world_units":baseline, "reverse":args.reverse,
            "depth_tie":"source frame, source pixel", "footprint":args.footprint,
            "code_sha256":{Path(f).name:vp0.sha256(f) for f in
                           (__file__,vp0.__file__,rasterize.__code__.co_filename)}}
    vp0.write_json(args.out / "manifest.json", meta)
    for method in meta["methods"]:
        for kind in ("rgb", "buffers"):
            (args.out / f"VP2_{method}" / f"VP2_{kind}").mkdir(parents=True)
    stats, diffs = {m:[] for m in meta["methods"]}, []
    cols = (0, 15, 29, 30, 44, 59)
    panel = Image.new("RGB", (len(cols)*312, 2*232), "white")
    draw = ImageDraw.Draw(panel)
    previous = {}
    for frame in (path["frames"][::-1] if args.reverse else path["frames"]):
        index = frame["index"]
        camera = np.array(frame["center"])
        k, e = np.array(frame["K"]), np.array(frame["world_to_camera"])
        t0 = perf_counter()
        available, projected, frustum, front = point_visibility(world, camera,k,e,shape,obs,
                                                               not args.no_normals,args.footprint)
        visibility_ms = (perf_counter()-t0)*1e3
        distance = np.linalg.norm(centers-camera, axis=1)
        scores = view_scores(args.b4_score, obs, pieces, centers, camera, distance, baseline) if (
            args.b4_score != "distance" or args.hysteresis) else None
        selected, results = {}, {}
        for mi, method in enumerate(meta["methods"]):
            start = perf_counter()
            previous_choice = previous.get(method)
            chosen, fallback = select(method, obs, pieces, available, distance,
                                      scores if method == "B4" else None,
                                      previous_choice if method == "B4" and args.hysteresis else None,
                                      args.hysteresis)
            both = np.zeros(len(chosen), bool) if previous_choice is None else (previous_choice >= 0) & (chosen >= 0)
            previous[method] = chosen
            active = np.zeros(len(obs["first"]), bool)
            active[chosen[chosen >= 0]] = True
            include = np.repeat(active, obs["count"])
            rgb, z, tie, competitors, depth_span = rasterize(world[include], ties[include], rgb_sorted, k, e, shape,
                                                            include_depth_span=True, footprint=args.footprint)
            valid = tie >= 0
            point_id = np.full(shape, -1, np.int32)
            point_id[valid] = grid_order[tie[valid]]
            source = np.where(valid, points["source_frame"][point_id], -1)
            pixel = np.where(valid, points["source_pixel"][point_id].astype(np.int64), -1)
            local_patch = np.where(valid, points["local_patch_id"][point_id], -1)
            elapsed = (perf_counter()-start)*1e3 + visibility_ms
            image = Image.fromarray(rgb)
            folder = args.out / f"VP2_{method}"
            stem = f"{index:03d}"
            image.save(folder / "VP2_rgb" / f"{stem}.png")
            np.savez_compressed(folder / "VP2_buffers" / f"{stem}.npz", camera_z=z, valid=valid,
                                source_id=source, source_pixel=pixel, winner=point_id,
                                candidate_count=competitors, candidate_depth_span=depth_span,
                                local_patch_id=local_patch, selected_observation=chosen,
                                available_observation=available, observation_in_frame_points=projected,
                                fallback=fallback)
            stats[method].append(dict(frame=index, alpha=frame["alpha"], coverage=float(valid.mean()),
                                      submitted_points=int(include.sum()), available_observations=int(available.sum()),
                                      frustum_rejected=int((~frustum).sum()),
                                      backface_in_frustum=int((frustum & ~front).sum()),
                                      unselected_pieces=int((chosen < 0).sum()),
                                      fallback_pieces=int(fallback.sum()),
                                      fallback_points=int(obs["count"][chosen[fallback]].sum()),
                                      continuous_pieces=int(both.sum()),
                                      source_switch_pieces=int((chosen[both] != previous_choice[both]).sum()) if both.any() else 0,
                                      collisions=int((competitors > 1).sum()), render_ms=elapsed))
            selected[method] = chosen
            results[method] = (point_id, valid)
            if index in cols:
                x, y = cols.index(index)*312, mi*232
                draw.text((x+7,y+5), f"{method} frame {index} | coverage {valid.mean():.1%}", fill="black")
                panel.paste(image.resize((312,208)), (x,y+24))
        id3, v3 = results["B3"]
        id4, v4 = results["B4"]
        diffs.append(dict(frame=index, alpha=frame["alpha"],
                          different_piece_selections=int((selected["B3"] != selected["B4"]).sum()),
                          shared_coverage_fraction=float((v3 & v4).mean()),
                          changed_winner_on_shared=int(((id3 != id4) & v3 & v4).sum())))
    panel.save(args.out / "comparison.png")
    summary = {}
    for label, rows in {**stats, "comparison":diffs}.items():
        with (args.out / f"{label}_metrics.csv").open("w", newline="") as ar:
            writer = csv.DictWriter(ar, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        central = [r for r in rows if 0.1 <= r["alpha"] <= 0.9]
        summary[label] = {key:float(np.mean([r[key] for r in central]))
                          for key in central[0] if key not in ("frame","alpha")}
    summary["frame_count"] = len(path["frames"])
    summary["source_switches_full_path"] = {m:sum(r["source_switch_pieces"] for r in rows)
                                            for m, rows in stats.items()}
    vp0.write_json(args.out / "summary.json", summary)
    meta["status"] = "passed"
    vp0.write_json(args.out / "manifest.json", meta)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
