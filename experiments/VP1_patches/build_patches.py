"""Build a reproducible VP1 point, observation, and piece store."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP1_patches import correspondence as corr
from experiments.VP1_patches import footprint_projection as footprint


def read_views(manifest, grouping):
    summary_path = grouping / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["inference_manifest_sha256"] != manifest["inference_sha256"]:
        raise ValueError("Expected native segmentation from this exact joint prediction run")
    views, sources = [], {}
    for view in manifest["views"]:
        name = view["id"]
        prediction = view["prediction"]
        if summary["cache_sha256"][name] != vp0.sha256(prediction) or summary["cache_sha256"][name] != view["prediction_sha256"]:
            raise ValueError(f"Prediction hash mismatch for {name}")
        rgb, depth, k, e = vp0.load_prediction(prediction)
        world, ids, _ = vp0.unproject(depth, k, e)
        label_paths = sorted(grouping.glob(f"*__to__{name}/pair.npz"))
        if not label_paths:
            raise ValueError(f"No native labels found for {name}")
        arrays = []
        for path in label_paths:
            with np.load(path, allow_pickle=False) as pair:
                arrays.append(pair["native_full"].astype(np.int32))
        labels = arrays[0]
        if labels.shape != depth.shape or any(not np.array_equal(labels, a) for a in arrays):
            raise ValueError(f"Inconsistent native segmentation for {name}")
        if not np.array_equal(labels.ravel() > 0, np.isin(np.arange(depth.size), ids)):
            raise ValueError(f"Segmentation and VP0 validity differ for {name}")
        lookup = np.full(depth.size, -1, np.int32)
        lookup[ids] = np.arange(len(ids))
        views.append(dict(id=name, rgb=rgb, depth=depth, k=k, e=e, world=world,
                          ids=ids, labels=labels.ravel(), lookup=lookup))
        sources[name] = {str(path): vp0.sha256(path) for path in label_paths}
    return views, {"summary": str(summary_path), "summary_sha256": vp0.sha256(summary_path),
                   "imported_array":"native_full, independent of source projection footprint",
                   "native_label_sources": sources, "graph_parameters": summary["graph_parameters"],
                   "graph_sha256": summary["graph_sha256"], "config_sha256": summary["config_sha256"]}


def read_synthetic_views(manifest):
    views = []
    for entry in manifest["views"]:
        path = entry["prediction"]
        if vp0.sha256(path) != entry["prediction_sha256"]:
            raise ValueError(f"Changed synthetic input: {path}")
        rgb, depth, k, e = vp0.load_prediction(path)
        with np.load(path, allow_pickle=False) as data:
            labels = data["local_patch_id"].astype(np.int32)
        world, ids, _ = vp0.unproject(depth, k, e)
        if labels.shape != depth.shape or not (labels.ravel()[ids] > 0).all():
            raise ValueError(f"Invalid synthetic labels: {path}")
        views.append(dict(id=entry["id"], rgb=rgb, depth=depth, k=k, e=e, world=world,
                          ids=ids, labels=labels.ravel()))
    return views, {"policy": "controlled synthetic labels"}


def segment_cached_views(manifest, code, policy):
    config_path = policy / "config.json"
    library = policy / "graph.so"
    params = json.loads(config_path.read_text())["graph"]["rgbd"]["64"]
    sys.path.insert(0, str(code.resolve()))
    from grouping import Frame, Graph

    views = []
    for entry in manifest["views"]:
        path = Path(entry["prediction"])
        if vp0.sha256(path) != entry["prediction_sha256"]:
            raise ValueError(f"Changed input: {path}")
        rgb, depth, k, e = vp0.load_prediction(path)
        world, ids, _ = vp0.unproject(depth, k, e)
        labels = Graph(library, Frame(path.parent)).run("rgbd", *params)
        if labels.shape != depth.shape or not np.array_equal(np.flatnonzero(labels), ids):
            raise ValueError(f"Invalid RGB+D segmentation: {path}")
        views.append(dict(id=entry["id"], rgb=rgb, depth=depth, k=k, e=e, world=world,
                          ids=ids, labels=labels.ravel()))
    return views, {"policy":"RGB + log depth, frozen target-64 settings", "parameters":params,
                   "input_sha256":{str(p):vp0.sha256(p) for p in
                                   (config_path,library,code/"grouping.py")}}


def make_footprint_pieces(views, relative_threshold, order):
    """Intersect native labels with projected native support; conserve source samples."""
    n = len(views)
    shape = views[0]["depth"].shape
    grid = int(np.prod(shape))
    maps = np.full((n,grid),-1,np.int32)
    anchors,records,stats = [],{},{}
    for pos,i in enumerate(order):
        target=views[i]
        native_valid=np.zeros(grid,bool)
        native_valid[target["ids"]]=True
        active=native_valid & (maps[i]<0)
        if not active.any():
            continue
        signature=np.full((grid,n),-1,np.int32)
        signature[:,i]=target["labels"]
        links={}
        for j in order[pos+1:]:
            projection=footprint.rasterize_footprint(views[j],target,relative_threshold)
            signature[:,j]=projection[0]
            pixels,at=footprint.assign_samples(views[j],target,projection,active,maps[j]<0,relative_threshold)
            links[j]=pixels,at
            key=f"v{j}_projected_to_v{i}"
            records[f"{key}_native_patch_label"]=projection[0].reshape(shape)
            records[f"{key}_source_pixel"]=pixels
            records[f"{key}_target_pixel"]=at
            stats[key]={"overlap_pixels":int((active & (projection[0]>=0)).sum()),
                        "assigned_existing_samples":len(pixels)}
        # Already-assigned holes must not split a native intersection. Form the
        # regions first, then retain only the samples still owned by this anchor.
        _,local=corr.components(signature.reshape(*shape,n),native_valid.reshape(shape))
        used,indices=np.unique(local.ravel()[active],return_inverse=True)
        maps[i,active]=indices+len(anchors)
        for j,(pixels,at) in links.items():
            maps[j,pixels]=maps[i,at]
        anchors.extend([i]*len(used))
    for j,view in enumerate(views):
        np.testing.assert_array_equal(np.flatnonzero(maps[j]>=0),view["ids"])
    return maps,np.array(anchors),records,stats,None


def make_pieces(views, relative_threshold, anchor_order=None, intersection="point"):
    """Assign each sample once in fixed anchor order, with no transitive merging."""
    n = len(views)
    order = list(range(n)) if anchor_order is None else list(anchor_order)
    if sorted(order) != list(range(n)):
        raise ValueError("Anchor order must be a view permutation")
    if intersection == "footprint":
        return make_footprint_pieces(views,relative_threshold,order)
    if intersection != "point":
        raise ValueError(f"Unsupported intersection mode: {intersection}")
    shape = views[0]["depth"].shape
    grid = np.prod(shape)
    assigned = np.zeros((n, grid), bool)
    piece_maps = np.full((n, grid), -1, np.int32)
    maps, records, stats = {}, {}, {}
    for i, j in combinations(range(n), 2):
        relation, counts = corr.mutual_matches(views[i], views[j], relative_threshold, retain_candidates=True)
        for a, b, pixels, matches in ((i, j, "pixel_a", "pixel_b"), (j, i, "pixel_b", "pixel_a")):
            lookup = np.full(grid, -1, np.int32)
            lookup[relation[pixels]] = relation[matches]
            maps[a, b] = lookup
        key = f"v{i}_v{j}"
        stats[key] = counts
        relation["patch_a"] = views[i]["labels"][relation["pixel_a"]]
        relation["patch_b"] = views[j]["labels"][relation["pixel_b"]]
        records.update({f"{key}_{name}": values for name, values in relation.items()})

    anchor_ids, offset, conflicts = [], 0, 0
    for offset_in_order, i in enumerate(order):
        view = views[i]
        remaining = order[offset_in_order+1:]
        anchors = view["ids"][~assigned[i, view["ids"]]]
        linked = np.full((grid, n), -1, np.int32)
        linked[anchors, i] = anchors
        for pos, j in enumerate(remaining):
            candidate = maps[i, j][anchors]
            allow = (candidate >= 0) & ~assigned[j, np.maximum(candidate, 0)]
            for k in remaining[:pos]:
                other = linked[anchors, k]
                conflict = allow & (other >= 0) & (maps[k, j][np.maximum(other, 0)] != candidate)
                conflicts += int(conflict.sum())
                allow &= ~conflict
            linked[anchors[allow], j] = candidate[allow]

        valid = linked[:, i] >= 0
        signature = np.full((grid, n), -1, np.int32)
        for j in (i,*remaining):
            available = linked[:, j] >= 0
            signature[available, j] = views[j]["labels"][linked[available, j]]
        count, labels = corr.components(signature.reshape(*shape, n), valid.reshape(shape))
        labels = labels.ravel()
        for j in (i,*remaining):
            linked_mask = linked[:, j] >= 0
            pixels = linked[linked_mask, j]
            if len(np.unique(pixels)) != len(pixels) or assigned[j, pixels].any():
                raise RuntimeError("A sample appears in several pieces")
            piece_maps[j, pixels] = labels[linked_mask] + offset
            assigned[j, pixels] = True
        anchor_ids.extend([i] * count)
        offset += count

    for j, view in enumerate(views):
        np.testing.assert_array_equal(np.flatnonzero(assigned[j]), view["ids"])
    return piece_maps, np.array(anchor_ids), records, stats, conflicts


def ranges(array):
    return np.r_[0, np.flatnonzero(array[1:] != array[:-1]) + 1, len(array)]


def geometry(points, camera, center):
    if len(points) < 30:
        return np.zeros(3), False, np.full(3, np.nan), np.full(3, np.nan)
    shifted = points - center
    values, axes = np.linalg.eigh(shifted.T @ shifted / len(points))
    normal = axes[:, 0]
    if normal @ (camera - center) < 0:
        normal = -normal
    valid = (values[2] > 1e-14 and values[1] >= 1e-3 * values[2]
             and values[0] <= 0.1 * values[1])
    return normal, bool(valid), np.quantile(abs(shifted @ normal), [.5, .9, .99]), values


def materialize(views, piece_maps, anchors, anchor_order=None):
    pieces = np.concatenate([piece_maps[j, v["ids"]] for j, v in enumerate(views)])
    view_ids = np.repeat(np.arange(len(views)), [len(v["ids"]) for v in views])
    pixels = np.concatenate([v["ids"] for v in views])
    priority = np.arange(len(views)) if anchor_order is None else np.argsort(anchor_order)
    order = np.lexsort((pixels, priority[view_ids], pieces))
    piece_ids, view_ids, pixels = pieces[order], view_ids[order], pixels[order]
    points = {
        "world_xyz": np.concatenate([v["world"] for v in views])[order].astype(np.float32),
        "rgb": np.concatenate([v["rgb"].reshape(-1, 3)[v["ids"]] for v in views])[order],
        "source_depth": np.concatenate([v["depth"].ravel()[v["ids"]] for v in views])[order].astype(np.float32),
        "source_pixel": pixels.astype(np.uint32), "source_frame": view_ids.astype(np.uint16),
        "local_patch_id": np.concatenate([v["labels"][v["ids"]] for v in views])[order],
    }
    obs_edges = ranges(piece_ids * len(views) + view_ids)
    first, stop = obs_edges[:-1], obs_edges[1:]
    obs_pieces, obs_views = piece_ids[first], view_ids[first]
    obs_labels = points["local_patch_id"][first]
    xyz = points["world_xyz"].astype(np.float64)
    centers = np.add.reduceat(xyz, first, axis=0) / (stop-first)[:, None]
    normals = [geometry(xyz[a:b], vp0.center(views[j]["e"]), c)
               for a, b, j, c in zip(first, stop, obs_views, centers)]
    observations = dict(piece_id=obs_pieces, view_id=obs_views, local_patch_id=obs_labels,
                        first=first, count=stop-first, center=centers,
                        aabb_min=np.minimum.reduceat(xyz, first, axis=0),
                        aabb_max=np.maximum.reduceat(xyz, first, axis=0),
                        normal=np.array([i[0] for i in normals]),
                        normal_valid=np.array([i[1] for i in normals]),
                        residual_quantiles=np.array([i[2] for i in normals]),
                        covariance_eigenvalues=np.array([i[3] for i in normals]), source_pixel_count=stop-first)
    piece_edges = ranges(obs_pieces)
    if not np.array_equal(obs_views[piece_edges[:-1]], anchors):
        raise RuntimeError("First observation must be the anchor")
    anchor_label = obs_labels[piece_edges[:-1]]
    _, parent = np.unique(np.column_stack((anchors, anchor_label)), axis=0, return_inverse=True)
    piece_min = np.minimum.reduceat(observations["aabb_min"], piece_edges[:-1], axis=0)
    piece_max = np.maximum.reduceat(observations["aabb_max"], piece_edges[:-1], axis=0)
    width = views[0]["depth"].shape[1]
    bounds = []
    for obs in piece_edges[:-1]:
        ys, xs = np.divmod(pixels[first[obs]:stop[obs]], width)
        bounds.append((xs.min(), ys.min(), xs.max(), ys.max()))
    counts = np.diff(piece_edges)
    pieces = dict(piece_id=np.arange(len(anchors)), parent_id=parent, anchor_frame=anchors,
                  anchor_patch=anchor_label, candidate_first=piece_edges[:-1], candidate_count=counts,
                  anchor_pixel_bounds=np.array(bounds), support_type=np.where(counts > 1, "shared", "single"),
                  aabb_min=piece_min, aabb_max=piece_max,
                  unmatched_reason=np.where(counts > 1, "", "no_assigned_reciprocal_support"))
    return points, observations, pieces


def write_preview(out, views, piece_maps):
    h, w = views[0]["depth"].shape
    panel = Image.new("RGB", (2*w, len(views)*h))
    rng = np.random.default_rng(0)
    palette = rng.integers(32, 256, size=(int(piece_maps.max()) + 1, 3), dtype=np.uint8)
    for j, view in enumerate(views):
        ids = piece_maps[j]
        colors = np.zeros((h*w, 3), np.uint8)
        colors[ids >= 0] = palette[ids[ids >= 0]]
        panel.paste(Image.fromarray(view["rgb"]), (0, j*h))
        panel.paste(Image.fromarray(colors.reshape(h, w, 3)), (w, j*h))
    panel.save(out / "joint_pieces.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--grouping", type=Path)
    parser.add_argument("--grouping-code", type=Path)
    parser.add_argument("--graph-policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth-threshold", type=float, choices=[.03, .05], default=.05)
    parser.add_argument("--reverse-anchors", action="store_true")
    parser.add_argument("--intersection",choices=("point","footprint"),default="point")
    args = parser.parse_args()
    vp0_manifest = json.loads(args.manifest.read_text())
    if args.grouping is not None:
        views, label_sources = read_views(vp0_manifest, args.grouping.resolve())
    elif args.grouping_code is not None and args.graph_policy is not None:
        if vp0_manifest["status"] != "passed_real_holdout":
            parser.error("Graph policy path requires a passing real holdout manifest")
        views, label_sources = segment_cached_views(vp0_manifest,args.grouping_code,args.graph_policy)
    elif vp0_manifest["status"] == "passed_synthetic_generation":
        views, label_sources = read_synthetic_views(vp0_manifest)
    else:
        parser.error("--grouping is required for real-scene inputs")
    args.out.mkdir(parents=True, exist_ok=False)
    anchor_order = list(range(len(views)))
    if args.reverse_anchors:
        anchor_order.reverse()
    meta = {"stage":"VP1", "status":"started", "schema_version":2, "environment":vp0.runtime(),
            "vp0_manifest":str(args.manifest.resolve()), "vp0_manifest_sha256":vp0.sha256(args.manifest),
            "labels":label_sources, "anchor_order":[views[i]["id"] for i in anchor_order],
            "intersection":args.intersection,
            "depth_threshold":args.depth_threshold, "coordinate_convention":"world, camera-Z",
            "relation_candidate_status":{"0":"accepted", "1":"failed_reciprocal_visibility",
                "2":"failed_depth_agreement", "3":"failed_round_trip"},
            "code_sha256":{Path(f).name:vp0.sha256(f) for f in (__file__, corr.__file__, vp0.__file__)}}
    vp0.write_json(args.out / "manifest.json", meta)
    if args.intersection == "footprint":
        meta["code_sha256"][Path(footprint.__file__).name]=vp0.sha256(footprint.__file__)
        meta["intersection_rule"] = ("triangulate adjacent same-patch source pixels with compatible depth; "
            "project and depth-test whole native support before intersecting native anchor labels")
    maps, anchors, relations, stats, conflicts = make_pieces(views,args.depth_threshold,anchor_order,args.intersection)
    points, observations, pieces = materialize(views, maps, anchors, anchor_order)
    summary = {"points":len(points["world_xyz"]), "observations":len(observations["piece_id"]),
               "pieces":len(anchors), "shared_pieces":int((pieces["candidate_count"] > 1).sum()),
               "parents":int(pieces["parent_id"].max()+1), "valid_normals":int(observations["normal_valid"].sum()),
               "multi_view_conflicts":conflicts, "matches":stats,
               "piece_size_quantiles":np.quantile(np.add.reduceat(observations["count"], pieces["candidate_first"]),
                                                  [0, .5, .9, .99, 1]).tolist()}
    for filename, arrays in (("points",points), ("observations",observations),
                             ("pieces",pieces), ("relations",relations)):
        np.savez_compressed(args.out / (filename + ".npz"), **arrays)
    write_preview(args.out, views, maps)
    vp0.write_json(args.out / "views.json", vp0_manifest["views"])
    vp0.write_json(args.out / "summary.json", summary)
    meta.update(status="passed", output_sha256={p.name:vp0.sha256(p)
                                                for p in args.out.glob("*.npz")})
    vp0.write_json(args.out / "manifest.json", meta)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
