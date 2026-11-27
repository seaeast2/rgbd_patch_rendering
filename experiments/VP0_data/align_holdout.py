"""Fit a single input-only Sim(3) and freeze the calibrated holdout target."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from experiments.VP0_data import freeze_manifest as vp0


GATES = {"max_rotation_error_deg":8.0, "center_rmse_over_span":0.12,
         "max_center_error_over_span":0.2, "calibration_track_p95_px":1.0}


def fit_sim3(pred_e, calibration_e):
    predicted = np.stack([vp0.center(e) for e in pred_e])
    calibrated = np.stack([vp0.center(e) for e in calibration_e])
    relative = calibration_e[:,:,:3].transpose(0,2,1)@pred_e[:,:,:3]
    q = Rotation.from_matrix(relative).mean().as_matrix()
    rotated = predicted@q.T
    x, y = rotated-rotated.mean(axis=0), calibrated-calibrated.mean(axis=0)
    scale = np.sum(x*y)/np.sum(x*x)
    translation = calibrated.mean(axis=0)-scale*rotated.mean(axis=0)
    center_error = np.linalg.norm(scale*rotated+translation-calibrated,axis=1)
    span = np.linalg.norm(calibrated[:,None]-calibrated[None,:],axis=2).max()
    angular = Rotation.from_matrix(relative@q.T).magnitude()*180/np.pi
    return q, float(scale), translation, {"angular_error_deg":angular.tolist(),
        "max_rotation_error_deg":float(angular.max()), "center_error_world":center_error.tolist(),
        "center_rmse_over_span":float(np.sqrt(np.mean(center_error**2))/span),
        "max_center_error_over_span":float(center_error.max()/span), "calibrated_span":float(span)}


def target_intrinsics(row, crop, shape):
    left, top, right, bottom = crop
    h,w = shape
    sx, sy = w/(right-left), h/(bottom-top)
    raw_to_target = np.array([[sx,0,-left*sx-.5], [0,sy,-top*sy-.5], [0,0,1.]])
    return raw_to_target@np.array(row["K_colmap"]), raw_to_target


def calibration_track_test(row, camera_folder, k, raw_to_target):
    """Check the resized camera projection against archived COLMAP tracks."""
    image_path = camera_folder/"images.txt"
    points_path = camera_folder/"points3D.txt"
    lines = [line for line in image_path.read_text().splitlines() if not line.startswith("#")]
    measured, point_ids = [], []
    for header, tracks in zip(lines[::2],lines[1::2]):
        if header.split()[-1] != row["image_relative"]:
            continue
        records = tracks.split()
        for i in range(0,len(records),3):
            x,y,pid = records[i:i+3]
            if int(pid) >= 0:
                measured.append((float(x),float(y),1.))
                point_ids.append(int(pid))
        break
    xyz_by_id = {}
    required = set(point_ids)
    for line in points_path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        pid,x,y,z,*_ = line.split()
        if int(pid) in required:
            xyz_by_id[int(pid)] = (float(x),float(y),float(z))
    if len(point_ids) < 100 or set(xyz_by_id) != required:
        raise ValueError("Missing COLMAP tracks for the held-out camera")
    xyz = np.array([xyz_by_id[p] for p in point_ids])
    uv, _, positive = vp0.project(xyz, k, np.array(row["world_to_camera"]))
    target = np.array(measured)@raw_to_target.T
    errors = np.linalg.norm(uv-target[positive,:2],axis=1)
    return {"calibration_track_count":len(errors), "calibration_track_p95_px":float(np.percentile(errors,95)),
            "points3D_sha256":vp0.sha256(points_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--inference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    rows = split["rows"]
    train = [r for r in rows if r["role"]=="input"]
    targets = [r for r in rows if r["role"]=="holdout"]
    inference_meta = args.inference/"inference.json"
    frames_path = args.inference/"frames.json"
    inference = json.loads(inference_meta.read_text())
    if (split["status"] != "split_frozen" or inference["one_image_per_forward"]
            or vp0.sha256(frames_path) != split["input_frames_sha256"]):
        raise ValueError("Inference does not exactly match the frozen input-only split")
    for name, digest in split["calibration_files"].items():
        if vp0.sha256(name) != digest:
            raise ValueError(f"Changed calibration: {name}")
    args.out.mkdir(parents=True, exist_ok=False)
    results = [vp0.inspect_view(args.inference.resolve(),r["id"],{r["id"]:r}) for r in train]
    views, checks = zip(*results)
    if (not all(c["passed"] for c in checks) or len({tuple(v["grid_hw"]) for v in views}) != 1
            or any(v["rgb_sha256"] != r["rgb_sha256"] for v,r in zip(views,train))):
        raise RuntimeError("Input image identity, grid, or self-reprojection failed")
    shape = tuple(views[0]["grid_hw"])
    q, scale, translation, fit = fit_sim3(np.array([v["world_to_camera"] for v in views]),
                                         np.array([r["world_to_camera"] for r in train]))
    camera_folder = Path(next(iter(split["calibration_files"]))).parent
    frames, target_results = [], []
    ref_dir = args.out / "VP0_gt"
    ref_dir.mkdir()
    for index, row in enumerate(targets):
        if vp0.sha256(row["rgb"]) != row["rgb_sha256"] or tuple(row["image_wh"]) != tuple(views[0]["original_wh"]):
            raise ValueError("Holdout image differs from the frozen split or input grid")
        crop = views[0]["crop_xyxy"]
        k, pix = target_intrinsics(row,crop,shape)
        track = calibration_track_test(row,camera_folder,k,pix)
        reference = np.array(row["world_to_camera"])
        r = reference[:,:3]
        e = np.column_stack((r@q,(r@translation+reference[:,3])/scale))
        frames.append(dict(index=index, alpha=.5, target_id=row["id"], center=vp0.center(e).tolist(),
                           K=k.tolist(), world_to_camera=e.tolist()))
        with Image.open(row["rgb"]) as image:
            rgb = image.convert("RGB").crop(crop).resize(shape[::-1],Image.Resampling.BICUBIC)
        dest = ref_dir/f"{index:03d}.png"
        rgb.save(dest)
        target_results.append({"id":row["id"],"rgb_sha256":vp0.sha256(dest),
                               "raw_colmap_to_output_grid":pix.tolist(), **track})
    passed = (scale>0 and all(fit[key] <= GATES[key] for key in GATES if key in fit)
              and all(t["calibration_track_p95_px"] <= GATES["calibration_track_p95_px"] for t in target_results))
    output_path = args.out/"camera_path.json"
    vp0.write_json(output_path,{"grid_hw":list(shape),"source_ids":[v["id"] for v in views],"frames":frames})
    metadata = {"stage":"VP0","status":"passed_real_holdout" if passed else "failed_calibration_gate",
        "scene":(f"{train[0]['scene']}_holdout" if "target_track_support_fraction" in split else "corridor_holdout"),
        "split_sha256":vp0.sha256(args.split),"views":views,
        "inference_sha256":vp0.sha256(inference_meta),"joint_input_order":[v["id"] for v in views],
        "camera_path_sha256":vp0.sha256(output_path),"self_projection":dict(zip([r["id"] for r in train],checks)),
        "sim3_predicted_to_colmap":{"rotation":q.tolist(),"scale":scale,"translation":translation.tolist()},
        "input_only_fit":fit,"targets":target_results,"gates":GATES,
        "environment":vp0.runtime(),"code_sha256":vp0.sha256(__file__)}
    vp0.write_json(args.out/"manifest.json",metadata)
    print(json.dumps({"fit":fit,"targets":target_results,"status":metadata["status"]},indent=2))


if __name__ == "__main__":
    main()
