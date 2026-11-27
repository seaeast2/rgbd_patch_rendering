"""Freeze a joint prediction cache and verify the corridor camera convention."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.spatial.transform import Rotation, Slerp


FRAME_IDS = ("delivery_DSC_0701", "delivery_DSC_0702")
NEAR = 1e-9


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_prediction(path):
    with np.load(path, allow_pickle=False) as cache:
        rgb = cache["rgb_processed"]
        depth = cache["depth_raw"].astype(np.float64)
        k = cache["intrinsics"].astype(np.float64)
        e = cache["extrinsics"].astype(np.float64)
    return rgb, depth, k, e


def unproject(depth, k, e):
    ids = np.flatnonzero(np.isfinite(depth) & (depth > NEAR))
    v, u = np.divmod(ids, depth.shape[1])
    xy = np.column_stack((u, v))
    rays = np.column_stack((xy, np.ones(len(ids)))) @ np.linalg.inv(k).T
    world = (rays * depth.ravel()[ids, None] - e[:, 3]) @ e[:, :3]
    return world, ids, xy


def project(world, k, e):
    camera = world @ e[:, :3].T + e[:, 3]
    z = camera[:, 2]
    positive = np.isfinite(camera).all(axis=1) & (z > NEAR)
    p = camera[positive] @ k.T
    return p[:, :2] / p[:, 2, None], z[positive], positive


def center(e):
    return -e[:, :3].T @ e[:, 3]


def runtime():
    return {
        "execution_context": "CPU in workspace sandbox",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def inspect_view(cache, frame_id, frames):
    folder = cache / "cache" / frame_id
    prediction = folder / "prediction.npz"
    meta_path = folder / "frame.json"
    meta = json.loads(meta_path.read_text())
    rgb, depth, k, e = load_prediction(prediction)
    if (meta["id"] != frame_id or meta["rgb"] != frames[frame_id]["rgb"]
            or depth.shape != tuple(meta["grid_hw"]) or rgb.shape != (*depth.shape, 3)
            or rgb.dtype != np.uint8 or k.shape != (3, 3) or e.shape != (3, 4)
            or not np.isfinite(k).all() or not np.isfinite(e).all()):
        raise ValueError(f"Invalid cache metadata or grid for {frame_id}")
    if not np.allclose(k[2], [0, 0, 1]) or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"Invalid pinhole intrinsics for {frame_id}")
    r = e[:, :3]
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError(f"Invalid camera rotation for {frame_id}")
    world, ids, xy = unproject(depth, k, e)
    uv, z, positive = project(world, k, e)
    if not ids.size or not positive.all():
        raise ValueError(f"Invalid self-projection support for {frame_id}")
    z_error = abs(z - depth.ravel()[ids])
    check = {
        "valid_pixels": int(ids.size),
        "total_pixels": int(depth.size),
        "max_pixel_l2_error": float(np.linalg.norm(uv - xy, axis=1).max()),
        "max_camera_z_abs_error": float(z_error.max()),
        "max_camera_z_rel_error": float((z_error / depth.ravel()[ids]).max()),
        "nearest_pixel_mismatches": int(np.any(np.rint(uv) != xy, axis=1).sum()),
    }
    check["passed"] = (check["max_pixel_l2_error"] <= 1e-3
                       and check["max_camera_z_rel_error"] <= 1e-5
                       and check["nearest_pixel_mismatches"] == 0)
    view = {
        **meta, "K": k.tolist(), "world_to_camera": e.tolist(),
        "center": center(e).tolist(), "prediction": str(prediction),
        "prediction_sha256": sha256(prediction), "frame_metadata_sha256": sha256(meta_path),
    }
    return view, check


def camera_path(views):
    endpoints = (views[0], views[-1])
    extrinsics = np.array([view["world_to_camera"] for view in endpoints])
    rotations = Slerp([0, 1], Rotation.from_matrix(extrinsics[:, :, :3]))
    centers = np.array([view["center"] for view in endpoints])
    intrinsics = np.array([view["K"] for view in endpoints])
    frames = []
    for i, alpha in enumerate(np.linspace(0, 1, 60)):
        k = (1 - alpha) * intrinsics[0] + alpha * intrinsics[1]
        c = (1 - alpha) * centers[0] + alpha * centers[1]
        r = rotations(alpha).as_matrix()
        e = np.column_stack((r, -r @ c))
        if i in (0, 59):
            e = extrinsics[0 if i == 0 else 1]
        frames.append({"index": i, "alpha": alpha, "center": c.tolist(),
                       "K": k.tolist(), "world_to_camera": e.tolist()})
    return {"grid_hw": views[0]["grid_hw"], "source_ids": [view["id"] for view in views],
            "path_endpoints": [view["id"] for view in endpoints],
            "interpolation": "linear center and K, quaternion SLERP rotation",
            "frames": frames}


def checked_camera_path(path_file, manifest, alternate_manifest_path=None):
    digest = sha256(path_file)
    if digest != manifest["camera_path_sha256"]:
        if alternate_manifest_path is None:
            raise ValueError("Expected the original frozen camera path")
        alternate = json.loads(alternate_manifest_path.read_text())
        if (alternate["camera_path_sha256"] != digest
                or alternate["base_camera_path_sha256"] != manifest["camera_path_sha256"]):
            raise ValueError("Alternate path was not derived from this VP0 dataset")
    path = json.loads(path_file.read_text())
    if (path["source_ids"] != [v["id"] for v in manifest["views"]]
            or path["grid_hw"] != manifest["views"][0]["grid_hw"]):
        raise ValueError("Camera path source order or grid differs from the dataset")
    return path, digest


def observations_for_scene(scene, frames):
    if scene == "corridor":
        return FRAME_IDS, {"policy":"preselected still photo pair", "timestamps_verified":False}
    if scene == "office":
        ids = ("office_DSC_0219", "office_DSC_0220", "office_DSC_0230")
        return ids, {"policy":"preselected office still photos", "timestamps_verified":False}
    timestamp_path = Path(frames[0]["rgb"]).parents[1] / "timestamps.txt"
    timestamps = timestamp_path.read_text().splitlines()
    available = sorted((np.datetime64(timestamps[int(Path(frame["rgb"]).stem)], "ns"), frame["id"])
                       for frame in frames)
    selected = []
    for time, name in available:
        if not selected or time - selected[-1][0] >= np.timedelta64(1, "s"):
            selected.append((time, name))
    if len(selected) < 2:
        raise ValueError("Fewer than two cached observations meet the 1 Hz rule")
    return [name for _, name in selected], {"policy":"first cached frame at least 1 s from previous selection",
        "timestamp_file":str(timestamp_path), "timestamp_file_sha256":sha256(timestamp_path),
        "timestamps":{name:str(time) for time, name in selected},
        "selected_intervals_s":[float((b[0]-a[0])/np.timedelta64(1,"s"))
                                 for a,b in zip(selected,selected[1:])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["corridor", "office", "kitti"], required=True)
    parser.add_argument("--corridor-pair", nargs=2, metavar=("FIRST", "SECOND"),
                        help="Explicit pair of frame IDs from the corridor joint cache")
    parser.add_argument("--joint-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cache = args.joint_cache.resolve()
    inference_path = cache / "inference.json"
    frames_path = cache / "frames.json"
    inference = json.loads(inference_path.read_text())
    frames = json.loads(frames_path.read_text())
    if inference.get("one_image_per_forward") is not False:
        raise ValueError("Expected a joint inference cache")
    frame_ids, selection = observations_for_scene(args.scene, frames)
    if args.corridor_pair:
        if (args.scene != "corridor" or len(set(args.corridor_pair)) != 2
                or not set(args.corridor_pair) <= {frame["id"] for frame in frames}):
            parser.error("--corridor-pair needs two distinct corridor cache frame IDs")
        frame_ids = args.corridor_pair
        selection = {"policy":"explicit still-photo pair for spacing sensitivity",
                     "timestamps_verified":False}
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "stage": "VP0", "scene": args.scene, "status": "started",
        "joint_cache": str(cache), "joint_input_order": [f["id"] for f in frames],
        "observation_selection": selection,
        "joint_inference": inference, "inference_sha256": sha256(inference_path),
        "frames_sha256": sha256(frames_path), "code_sha256": sha256(__file__),
        "environment": runtime(), "coordinate_convention": "world-to-camera, positive camera-Z",
        "thresholds": {"max_pixel_l2_error": 1e-3, "max_camera_z_rel_error": 1e-5},
    }
    manifest_path = args.out / "manifest.json"
    write_json(manifest_path, manifest)
    by_id = {f["id"]: f for f in frames}
    views, checks = zip(*(inspect_view(cache, frame_id, by_id) for frame_id in frame_ids))
    manifest["views"] = views
    manifest["self_projection"] = dict(zip(frame_ids, checks))
    if not all(check["passed"] for check in checks) or len({tuple(v["grid_hw"]) for v in views}) != 1:
        manifest["status"] = "failed"
        write_json(manifest_path, manifest)
        raise ValueError("Self-projection or common-grid validation failed")
    path = args.out / "camera_path.json"
    write_json(path, camera_path(views))
    manifest.update(status="passed_corridor_pilot" if args.scene == "corridor" else "passed",
                    camera_path_sha256=sha256(path))
    write_json(manifest_path, manifest)
    print(json.dumps(manifest["self_projection"], indent=2))


if __name__ == "__main__":
    main()
