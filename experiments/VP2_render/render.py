"""Render the B0 nearest-camera pilot from a frozen VP0 path."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

from experiments.VP0_data import freeze_manifest as vp0


def raster_footprint(uv, shape, footprint):
    """Return indices into projected points and their flattened covered pixels."""
    h,w = shape
    if footprint == "nearest":
        col,row = np.rint(uv).astype(np.int64).T
        inside = (col>=0) & (col<w) & (row>=0) & (row<h)
        return np.flatnonzero(inside),row[inside]*w+col[inside]
    if footprint != "2x2":
        raise ValueError(f"Unsupported footprint: {footprint}")
    base = np.floor(uv).astype(np.int64)
    corners = base[:,None,:]+np.array([[0,0],[0,1],[1,0],[1,1]])
    col,row = corners[:,:,0],corners[:,:,1]
    weight = np.prod(1-abs(corners-uv[:,None,:]),axis=2)
    keep = (weight>=.05) & (col>=0) & (col<w) & (row>=0) & (row<h)
    indices,corner = np.nonzero(keep)
    return indices,row[indices,corner]*w+col[indices,corner]


def rasterize(world, source_ids, rgb, k, e, shape, *, include_depth_span=False, footprint="nearest"):
    uv, z, positive = vp0.project(world, k, e)
    h, w = shape
    hit, pixel = raster_footprint(uv, shape, footprint)
    source = source_ids[positive][hit]
    z = z[hit]
    order = np.lexsort((source, z, pixel))
    ordered_pixels = pixel[order]
    first = np.r_[True, np.diff(ordered_pixels) != 0] if len(order) else np.empty(0, bool)
    winners = order[first]
    at = pixel[winners]
    winner = np.full(shape, -1, np.int32)
    depth = np.full(shape, np.nan, np.float32)
    color = np.zeros((*shape, 3), np.uint8)
    winner.ravel()[at] = source[winners]
    depth.ravel()[at] = z[winners]
    color.reshape(-1, 3)[at] = rgb.reshape(-1, 3)[source[winners]]
    count = np.bincount(pixel, minlength=h * w).reshape(shape).astype(np.int32)
    if include_depth_span:
        last = np.r_[np.diff(ordered_pixels) != 0, True] if len(order) else first
        span = np.full(shape, np.nan, np.float32)
        span.ravel()[at] = z[order[last]] - z[winners]
        return color, depth, winner, count, span
    return color, depth, winner, count


def check_collision():
    world = np.array([[0, 0, 2], [0, 0, 1], [0, 0, 1]], dtype=float)
    source = np.array([0, 2, 1])
    color = np.array([[[0, 0, 255], [255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    rgb, z, winner, count, span = rasterize(
        world, source, color, np.eye(3), np.eye(3, 4), (1, 2), include_depth_span=True
    )
    if (winner.tolist() != [[1, -1]] or count.tolist() != [[3, 0]]
            or z[0, 0] != 1 or not np.isnan(z[0, 1])
            or span[0, 0] != 1 or not np.isnan(span[0, 1])
            or not np.array_equal(rgb[0, 0], color[0, 1])):
        raise RuntimeError("Z-buffer depth ordering or tie-break check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--methods", choices=["B0"], default="B0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    path = json.loads(args.path.read_text())
    if manifest["status"] != "passed_corridor_pilot":
        raise ValueError("Expected a passing VP0 corridor manifest")
    if vp0.sha256(args.path) != manifest["camera_path_sha256"]:
        raise ValueError("Path does not match the frozen VP0 camera path")
    inputs = []
    for view in manifest["views"]:
        prediction = view["prediction"]
        if vp0.sha256(prediction) != view["prediction_sha256"]:
            raise ValueError(f"Prediction changed for {view['id']}")
        rgb, depth, k, e = vp0.load_prediction(prediction)
        world, source, _ = vp0.unproject(depth, k, e)
        inputs.append((rgb, depth, world, source))
    shape = tuple(path["grid_hw"])
    centers = np.array([view["center"] for view in manifest["views"]])
    endpoints = {}
    stats = []
    preview = []
    check_collision()

    args.out.mkdir(parents=True, exist_ok=False)
    rgb_folder = args.out / "VP2_rgb"
    buffers_folder = args.out / "VP2_buffers"
    rgb_folder.mkdir()
    buffers_folder.mkdir()
    metadata = {
        "stage": "VP2", "status": "started", "method": "B0",
        "raster": "nearest pixel, camera-Z z-buffer, source pixel ID tie-break",
        "near": vp0.NEAR, "source_ids": path["source_ids"],
        "invalid_buffer_values": {"camera_z": "NaN", "source_id": -1, "source_pixel": -1},
        "vp0_manifest": str(args.manifest.resolve()),
        "vp0_manifest_sha256": vp0.sha256(args.manifest),
        "camera_path": str(args.path.resolve()), "camera_path_sha256": vp0.sha256(args.path),
        "code_sha256": {"renderer": vp0.sha256(__file__), "projection": vp0.sha256(vp0.__file__)},
        "environment": {**vp0.runtime(), "pillow": pillow_version},
        "synthetic_collision_check": "passed",
    }
    vp0.write_json(args.out / "manifest.json", metadata)

    for frame in path["frames"]:
        index, alpha = frame["index"], frame["alpha"]
        distances = np.linalg.norm(centers - np.array(frame["center"]), axis=1)
        selected = int(np.argmin(distances))
        rgb, depth, world, ids = inputs[selected]
        image, z, winner, count = rasterize(
            world, ids, rgb, np.array(frame["K"]), np.array(frame["world_to_camera"]), shape
        )
        valid = winner >= 0
        source_id = np.where(valid, selected, -1).astype(np.int16)
        if alpha in (0, 1):
            expected = np.full(shape, -1, np.int32)
            expected.ravel()[ids] = ids
            rgb_matches = np.array_equal(image[valid], rgb[valid])
            winner_matches = np.array_equal(winner, expected)
            max_relative_z_error = float(np.max(abs(z[valid] - depth[valid]) / depth[valid]))
            if selected != int(alpha) or not rgb_matches or not winner_matches or max_relative_z_error > 1e-5:
                raise RuntimeError(f"B0 endpoint reproduction failed at frame {index}")
            endpoints[index] = {"rgb_exact": rgb_matches, "winner_exact": winner_matches,
                                "max_camera_z_rel_error": max_relative_z_error}
        png = Image.fromarray(image)
        png.save(rgb_folder / f"{index:03d}.png")
        np.savez_compressed(buffers_folder / f"{index:03d}.npz", camera_z=z,
                            source_id=source_id, source_pixel=winner, valid=valid,
                            candidate_count=count)
        stats.append({"frame": index, "alpha": alpha, "source": path["source_ids"][selected],
                      "submitted_points": len(ids), "valid_pixels": int(valid.sum()),
                      "coverage": float(valid.mean()), "collisions": int((count > 1).sum())})
        if index in (0, 15, 29, 30, 44, 59):
            preview.append((index, path["source_ids"][selected], png.resize((312, 208))))

    sheet = Image.new("RGB", (936, 464), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (index, source, image) in enumerate(preview):
        x, y = (i % 3) * 312, (i // 3) * 232
        draw.text((x + 8, y + 6), f"Frame {index:02d}  |  {source}", fill="black")
        sheet.paste(image, (x, y + 24))
    sheet.save(args.out / "contact_sheet.png")
    with (args.out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)

    central = [row["coverage"] for row in stats if 0.1 <= row["alpha"] <= 0.9]
    summary = {
        "frame_count": len(stats), "endpoint_checks": endpoints,
        "coverage_central_10_to_90_percent": {"min": min(central), "mean": float(np.mean(central)),
                                               "max": max(central)},
        "first_frame_after_switch": [
            row["frame"] for prev, row in zip(stats, stats[1:]) if prev["source"] != row["source"]
        ],
        "middle_frames": stats[29:31],
    }
    vp0.write_json(args.out / "summary.json", summary)
    metadata["status"] = "passed_B0_pilot"
    vp0.write_json(args.out / "manifest.json", metadata)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
