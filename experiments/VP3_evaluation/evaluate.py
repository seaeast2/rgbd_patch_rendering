"""Evaluate saved render buffers against analytical VP0 targets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from experiments.VP0_data import freeze_manifest as vp0


def boundary(labels, valid, surface):
    edges = np.zeros_like(valid)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        different = (valid[a] & valid[b] & (labels[a] != labels[b])
                     & ((labels[a] == surface) | (labels[b] == surface)))
        edges[a] |= different
        edges[b] |= different
    return edges


def boundary_metrics(pred, gt, valid):
    f1s, extra = [], 0
    roi = np.ones_like(valid)
    for surface in np.unique(gt):
        target = boundary(gt, roi, surface)
        if not target.any():
            continue
        found = boundary(pred, valid, surface)
        gt_distance = distance_transform_edt(~target)
        extra += int((found & (gt_distance > 2) & (gt_distance <= 10)).sum())
        precision = float((gt_distance[found] <= 2).mean()) if found.any() else 0.
        recall = float((distance_transform_edt(~found)[target] <= 2).mean()) if found.any() else 0.
        f1s.append(2*precision*recall/(precision+recall) if precision+recall else 0.)
    return float(np.mean(f1s)) if f1s else None, extra


def measure(rgb, valid, labels, reference, common):
    error = abs(rgb.astype(float)-reference["rgb"])
    error[~valid] = 255.
    common_error = error[common]
    f1, extra = boundary_metrics(labels, reference["surface_id"], valid)
    correct_surface = labels == reference["surface_id"]
    supported = reference["supported_by_either_input"]
    return dict(coverage=float(valid.mean()), roi_mae=float(error.mean()),
                common_mae=float(common_error.mean()) if common.any() else None,
                common_mse=float((common_error**2).mean()) if common.any() else None,
                surface_boundary_f1=f1, unmatched_boundary_surface_pixel_incidences=extra,
                wrong_surface_fraction_roi=float((valid & ~correct_surface).mean()),
                missing_supported_pixels=int((supported & ~valid).sum()),
                unsupported_pixels=int((~supported).sum()))


def average(rows):
    fields = {name:[r[name] for r in rows if r[name] is not None]
              for name in rows[0] if name not in ("method", "frame", "alpha")}
    result = {name:float(np.mean(values)) if values else None for name, values in fields.items()}
    mse = result["common_mse"]
    result["common_psnr_db"] = float(10*np.log10(255**2/mse)) if mse else None
    result["common_psnr_is_infinite"] = mse == 0
    return result


def track_surface(previous, current, frame):
    """Track prior raster samples into the next raster using known static geometry."""
    shape = current["surface_id"].shape
    xyz = previous["world_xyz"].reshape(-1, 3).astype(np.float64)
    uv, z, positive = vp0.project(xyz, np.array(frame["K"]), np.array(frame["world_to_camera"]))
    col, row = np.rint(uv).astype(np.int64).T
    inside = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    dest = row[inside]*shape[1]+col[inside]
    start = np.flatnonzero(positive)[inside]
    same = ((previous["surface_id"].ravel()[start] == current["surface_id"].ravel()[dest])
            & np.isclose(z[inside], current["camera_z"].ravel()[dest], rtol=.01))
    return start[same], dest[same]


def transition(previous, current, start, dest, previous_gt, current_gt):
    prev_rgb, prev = previous
    cur_rgb, cur = current
    valid = prev["valid"].ravel()[start] & cur["valid"].ravel()[dest]
    a, b = start[valid], dest[valid]
    change = prev["source_id"].ravel()[a] != cur["source_id"].ravel()[b]
    a, b = a[change], b[change]
    first = prev_rgb.reshape(-1,3)[a].astype(float)-previous_gt["rgb"].reshape(-1,3)[a]
    second = cur_rgb.reshape(-1,3)[b].astype(float)-current_gt["rgb"].reshape(-1,3)[b]
    da = prev["camera_z"].ravel()[a]-previous_gt["camera_z"].ravel()[a]
    db = cur["camera_z"].ravel()[b]-current_gt["camera_z"].ravel()[b]
    shared = changed_pieces = 0
    if "selected_observation" in prev and "selected_observation" in cur:
        before, after = prev["selected_observation"], cur["selected_observation"]
        both = (before >= 0) & (after >= 0)
        shared = int(both.sum())
        changed_pieces = int((both & (before != after)).sum())
    return dict(tracked_visible_in_both=int(valid.sum()), tracked_source_changes=len(a),
                rgb_jump_sum=float(abs(first-second).mean(axis=1).sum()),
                camera_z_jump_sum=float(abs(da-db).sum()),
                pieces_selected_in_both=shared, changed_pieces=changed_pieces)


def temporal_summary(rows):
    totals = {key:sum(r[key] for r in rows) for key in rows[0] if key not in ("method", "frame")}
    n = totals["tracked_source_changes"]
    pieces = totals["pieces_selected_in_both"]
    return {**totals, "mean_residual_rgb_jump_on_switch":totals["rgb_jump_sum"]/n if n else None,
            "mean_residual_camera_z_jump_on_switch":totals["camera_z_jump_sum"]/n if n else None,
            "piece_source_switch_rate":totals["changed_pieces"]/pieces if pieces else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rendered", type=Path, action="append", required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ref_root = args.references.parent
    references = json.loads(args.references.read_text())
    camera_path = ref_root / "camera_path.json"
    if (references["status"] != "passed_synthetic_generation"
            or vp0.sha256(camera_path) != references["camera_path_sha256"]):
        raise ValueError("Expected verified synthetic reference and path")
    render_paths, method_roots = [], {}
    for root in args.rendered:
        render_path = root / "manifest.json"
        render_paths.append(render_path)
        rendering = json.loads(render_path.read_text())
        if (rendering["status"] != "passed"
                or references["camera_path_sha256"] != rendering["camera_path_sha256"]):
            raise ValueError("Reference and render camera paths must agree")
        for method in rendering["methods"]:
            if method in method_roots:
                raise ValueError(f"More than one render for {method}")
            method_roots[method] = root
    path = json.loads(camera_path.read_text())
    source_labels = []
    for view in references["views"]:
        cache = view["prediction"]
        if vp0.sha256(cache) != view["prediction_sha256"]:
            raise ValueError(f"Changed input: {cache}")
        with np.load(cache, allow_pickle=False) as data:
            source_labels.append(data["surface_id"].ravel())
    source_labels = np.array(source_labels)
    args.out.mkdir(parents=True, exist_ok=False)
    methods, rows, selection_deltas = sorted(method_roots), [], []
    transitions = []
    previous = previous_reference = None
    gt_hashes = {}
    for frame in path["frames"]:
        index, alpha = frame["index"], frame["alpha"]
        stem = f"{index:03d}"
        gt_path = ref_root / "VP0_gt" / f"{stem}.npz"
        with np.load(gt_path, allow_pickle=False) as data:
            reference = dict(data)
        gt_hashes[gt_path.name] = vp0.sha256(gt_path)
        data = {}
        for method in methods:
            folder = method_roots[method] / f"VP2_{method}"
            with np.load(folder / "VP2_buffers" / f"{stem}.npz", allow_pickle=False) as raw:
                buffers = dict(raw)
            with Image.open(folder / "VP2_rgb" / f"{stem}.png") as image:
                rgb = np.array(image)
            data[method] = (rgb, buffers)
        common = np.logical_and.reduce([buffers["valid"] for _, buffers in data.values()])
        if previous is not None:
            start, dest = track_surface(previous_reference, reference, frame)
            for method in methods:
                transitions.append(dict(method=method, frame=index, **transition(
                    previous[method], data[method], start, dest, previous_reference, reference)))
        for method, (rgb, buf) in data.items():
            valid = buf["valid"]
            label = np.full(valid.shape, -1, dtype=np.int16)
            label[valid] = source_labels[buf["source_id"][valid], buf["source_pixel"][valid]]
            rows.append(dict(method=method, frame=index, alpha=alpha, **measure(rgb, valid, label, reference, common)))
        if "B3" in data and "B4" in data:
            rgb3, b3 = data["B3"]
            rgb4, b4 = data["B4"]
            selection_deltas.append({"frame":index,
                "changed_pieces":int((b3["selected_observation"] != b4["selected_observation"]).sum()),
                "changed_winner_pixels":int((b3["winner"] != b4["winner"]).sum()),
                "changed_rgb_pixels":int(np.any(rgb3 != rgb4, axis=2).sum())})
        previous, previous_reference = data, reference
    if references["case"] == "aligned" and any(d["changed_pieces"] or d["changed_winner_pixels"]
                                               or d["changed_rgb_pixels"] for d in selection_deltas):
        raise RuntimeError("Matching partitions must return identical selection and rendered output")
    if references["case"] == "crossed" and not any(d["changed_pieces"] and d["changed_winner_pixels"]
                                                   for d in selection_deltas):
        raise RuntimeError("Crossed control did not exercise differing observations")
    for filename, records in (("frames",rows), ("selection_deltas",selection_deltas),
                              ("transitions",transitions)):
        if records:
            with (args.out / f"{filename}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    summary = {method:average([r for r in rows if r["method"]==method and .1<=r["alpha"]<=.9])
               for method in methods}
    summary["temporal"] = {method:temporal_summary([r for r in transitions if r["method"] == method])
                           for method in methods} if transitions else {}
    if "B3" in summary and "B4" in summary:
        a,b = summary["B3"],summary["B4"]
        f1_delta = (b["surface_boundary_f1"] - a["surface_boundary_f1"]
                    if a["surface_boundary_f1"] is not None else None)
        mae_gain = (a["roi_mae"]-b["roi_mae"])/a["roi_mae"] if a["roi_mae"] else None
        coverage_delta = b["coverage"] - a["coverage"]
        passed = (coverage_delta >= -.02 and ((f1_delta is not None and f1_delta >= .02)
                  or (mae_gain is not None and mae_gain >= .05)))
        summary["B4_vs_B3"] = dict(boundary_f1_delta=f1_delta, relative_roi_mae_gain=mae_gain,
                                  coverage_delta=coverage_delta, practical_threshold_met=passed,
                                  frames_with_selection_change=sum(d["changed_pieces"]>0 for d in selection_deltas))
    vp0.write_json(args.out / "summary.json", summary)
    vp0.write_json(args.out / "manifest.json", {"stage":"VP3", "status":"passed",
        "case":references["case"], "environment":vp0.runtime(), "code_sha256":vp0.sha256(__file__),
        "reference_manifest_sha256":vp0.sha256(args.references), "gt_sha256":gt_hashes,
        "render_manifest_sha256":{str(p):vp0.sha256(p) for p in render_paths},
        "camera_path_sha256":references["camera_path_sha256"],
        "evaluation_roi":"full raster", "central_path_alpha":[.1,.9], "boundary_tolerance_px":2,
        "transition_scope":"all adjacent frames, nearest GT reprojection, 1% depth agreement, rendered in both"})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
