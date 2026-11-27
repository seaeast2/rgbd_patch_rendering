"""Render B1 and two B2 candidates on the exact VP0 camera path."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render, voxel


def load_samples(manifest):
    xyz, rgb, normals, source, pixel, footprints = [], [], [], [], [], []
    for index, view in enumerate(manifest["views"]):
        prediction = view["prediction"]
        if vp0.sha256(prediction) != view["prediction_sha256"]:
            raise ValueError(f"Prediction changed for {view['id']}")
        image, depth, k, e = vp0.load_prediction(prediction)
        world, ids, _ = vp0.unproject(depth, k, e)
        xyz.append(world)
        rgb.append(image.reshape(-1, 3)[ids])
        normals.append(voxel.normals_from_grid(world, ids, depth))
        source.append(np.full(len(ids), index, np.int16))
        pixel.append(ids)
        footprints.append(depth.ravel()[ids] / np.sqrt(k[0, 0] * k[1, 1]))
    return (*map(np.concatenate, (xyz, rgb, normals, source, pixel)),
            float(np.median(np.concatenate(footprints))))


def write_sequence(out, path, xyz, rgb, source, pixel, offsets, members):
    out.mkdir()
    np.savez_compressed(out / "provenance.npz", offsets=offsets, members=members,
                        input_source_id=source, input_source_pixel=pixel)
    rgb_dir = out / "VP2_rgb"
    buffer_dir = out / "VP2_buffers"
    rgb_dir.mkdir()
    buffer_dir.mkdir()
    ids = np.arange(len(xyz))
    representative = members[offsets[:-1]]
    rows = []
    for frame in path["frames"]:
        t0 = perf_counter()
        color, depth, winner, candidates = render.rasterize(
            xyz, ids, rgb, np.asarray(frame["K"]),
            np.asarray(frame["world_to_camera"]), tuple(path["grid_hw"])
        )
        elapsed_ms = (perf_counter() - t0) * 1000
        valid = winner >= 0
        source_id = np.full(winner.shape, -1, dtype=np.int16)
        source_pixel = np.full(winner.shape, -1, dtype=np.int32)
        source_id[valid] = source[representative[winner[valid]]]
        source_pixel[valid] = pixel[representative[winner[valid]]]
        stem = f'{frame["index"]:03d}'
        Image.fromarray(color).save(rgb_dir / f"{stem}.png")
        np.savez_compressed(buffer_dir / f"{stem}.npz", camera_z=depth, valid=valid,
                            source_id=source_id, source_pixel=source_pixel,
                            winner=winner, candidate_count=candidates)
        rows.append({"frame": frame["index"], "alpha": frame["alpha"],
                     "coverage": float(valid.mean()), "collisions": int((candidates > 1).sum()),
                     "submitted_points": len(xyz), "raster_ms": elapsed_ms})
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    central = [row["coverage"] for row in rows if 0.1 <= row["alpha"] <= 0.9]
    return {"frame_count": len(rows), "submitted_points": len(xyz),
            "central_coverage_mean": float(np.mean(central)), "central_coverage_min": min(central),
            "raster_ms_p50_p95": np.percentile([row["raster_ms"] for row in rows], [50, 95]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    path = json.loads(args.path.read_text())
    path_hash = vp0.sha256(args.path)
    if path_hash != manifest["camera_path_sha256"] or manifest["status"] != "passed_corridor_pilot":
        raise ValueError("Expected the VP0 corridor camera path")
    render.check_collision()
    xyz, rgb, normal, source, pixel, footprint = load_samples(manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"stage": "VP2", "status": "started", "environment": vp0.runtime(),
                "camera_path_sha256": path_hash, "vp0_manifest_sha256": vp0.sha256(args.manifest),
                "vp0_manifest": str(args.manifest.resolve()), "path": str(args.path.resolve()),
                "code_sha256": {Path(f).name: vp0.sha256(f) for f in
                                (__file__, vp0.__file__, voxel.__file__, render.__file__)},
                "voxel_candidates_in_median_input_pixel_widths": [1, 2],
                "median_input_pixel_width_world_units": footprint,
                "normal_angle_degrees": 30, "normal_depth_edge_rel_threshold": 0.05,
                "max_normal_plane_offset_voxel_fraction": voxel.MAX_PLANE_OFFSET,
                "max_point_distance_voxel_fraction": 1,
                "unknown_normal": "singleton",
                "B2_tuning_rule": "Maximize central coverage on the corridor development path; ties favor fewer points",
                "source_id_semantics": "B2 displays first member; full member list in provenance.npz"}
    vp0.write_json(args.out / "manifest.json", metadata)
    indices = np.arange(len(xyz))
    summary = {"B1": write_sequence(args.out / "VP2_B1", path, xyz, rgb, source,
                                    pixel, np.arange(len(xyz) + 1), indices)}
    for factor in (1, 2):
        label = f"B2_size{factor}"
        size = factor * footprint
        points, colors, offsets, members = voxel.fuse(xyz, rgb, normal, size)
        if (offsets[-1] != len(xyz) or not np.array_equal(np.sort(members), indices)
                or not np.all(np.diff(offsets) > 0)):
            raise RuntimeError("Voxel fusion did not preserve every input observation exactly once")
        summary[label] = write_sequence(args.out / f"VP2_{label}", path, points, colors, source,
                                        pixel, offsets, members)
        summary[label].update(voxel_size_world_units=size,
                              fused_groups=int((np.diff(offsets) > 1).sum()))
    summary["selected_B2"] = max(("B2_size1", "B2_size2"), key=lambda label: (
        summary[label]["central_coverage_mean"], -summary[label]["submitted_points"]
    ))
    vp0.write_json(args.out / "summary.json", summary)
    metadata.update(status="passed", selected_B2=summary["selected_B2"],
                    selected_voxel_size_world_units=summary[summary["selected_B2"]]["voxel_size_world_units"])
    vp0.write_json(args.out / "manifest.json", metadata)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
