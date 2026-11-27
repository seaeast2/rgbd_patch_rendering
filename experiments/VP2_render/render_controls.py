"""Render single-view, union, voxel, and depth-aware pixel controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_baselines, voxel
from experiments.VP2_render.render import rasterize, check_collision


def single(world, ids, rgb, frame, shape, footprint):
    color, z, winner, count = rasterize(world, ids, rgb, np.asarray(frame["K"]),
                                       np.asarray(frame["world_to_camera"]), shape,footprint=footprint)
    return color, z, winner, count


def blend_two(a, b, distances):
    """Mix RGB with inverse-distance weights when the two camera-Z values agree."""
    rgb_a, z_a, id_a, count_a = a
    rgb_b, z_b, id_b, count_b = b
    valid_a, valid_b = id_a >= 0, id_b >= 0
    common = valid_a & valid_b
    first = valid_a & (~valid_b | (z_a < z_b) | ((z_a == z_b) & (id_a <= id_b)))
    ratio = np.ones(id_a.shape)
    np.divide(z_a, z_b, where=common, out=ratio)
    agree = common & (ratio >= 1 / 1.05) & (ratio <= 1.05)
    total = distances.sum()
    w_a = distances[1] / total if total else 0.5
    color = np.where(first[..., None], rgb_a, rgb_b)
    color[agree] = np.rint(w_a * rgb_a[agree] + (1 - w_a) * rgb_b[agree]).astype(np.uint8)
    winner = np.where(first, id_a, id_b)
    other = np.where(agree, np.where(first, id_b, id_a), -1)
    return (color, np.where(first, z_a, z_b), winner, count_a + count_b), other


def save_frame(folder, frame, result, source, pixel, other):
    rgb, z, winner, count = result
    valid = winner >= 0
    source_id = np.where(valid, source[winner], -1)
    source_pixel = np.where(valid, pixel[winner], -1)
    stem = f'{frame["index"]:03d}'
    Image.fromarray(rgb).save(folder / "VP2_rgb" / f"{stem}.png")
    np.savez_compressed(folder / "VP2_buffers" / f"{stem}.npz", camera_z=z, valid=valid,
                        winner=winner, candidate_count=count, source_id=source_id,
                        source_pixel=source_pixel, blend_source_id=np.where(other >= 0, source[other], -1),
                        blend_source_pixel=np.where(other >= 0, pixel[other], -1))
    return dict(frame=frame["index"], alpha=frame["alpha"], coverage=float(valid.mean()),
                collided_pixels=int((count > 1).sum()), mixed_pixels=int((other >= 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--alternate-path-manifest", type=Path)
    parser.add_argument("--frozen-voxel", type=Path, required=True)
    parser.add_argument("--methods", default="B0,B1,B2,B5")
    parser.add_argument("--footprint", choices=["nearest","2x2"], default="nearest")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    method_set = set(args.methods.split(","))
    methods = [m for m in ("B0", "B1", "B2", "B5") if m in method_set]
    if not methods or set(methods) != method_set:
        parser.error("Choose B0,B1,B2,B5")
    manifest = json.loads(args.manifest.read_text())
    frozen = json.loads(args.frozen_voxel.read_text())
    path,path_hash = vp0.checked_camera_path(args.path,manifest,args.alternate_path_manifest)
    selected = frozen["selected_B2"]
    factor = {"B2_size1":1, "B2_size2":2}[selected]
    check_collision()
    xyz, rgb, normals, source, pixel, footprint = render_baselines.load_samples(manifest)
    centers = np.array([view["center"] for view in manifest["views"]])
    rows = {m:[] for m in methods}
    shape = tuple(path["grid_hw"])
    ids = np.arange(len(xyz))
    by_view = [np.flatnonzero(source == index) for index in range(len(centers))]
    rgb_by_id = rgb
    alternate = np.full(shape, -1, np.int32)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {"stage":"VP2", "status":"started", "methods":methods, "camera_path_sha256":path_hash,
            "footprint":args.footprint,
            "alternate_path_manifest_sha256":vp0.sha256(args.alternate_path_manifest) if args.alternate_path_manifest else None,
            "vp0_manifest_sha256":vp0.sha256(args.manifest), "frozen_voxel_sha256":vp0.sha256(args.frozen_voxel),
            "voxel_factor":factor, "voxel_size_world_units":factor*footprint, "B5_depth_ratio":1.05,
            "B5_color_rule":"inverse camera distance if depths agree, otherwise nearest z",
            "B5_depth_rule":"nearest z, contributor identities stored",
            "environment":vp0.runtime(), "code_sha256":{Path(f).name:vp0.sha256(f) for f in
                 (__file__,vp0.__file__,render_baselines.__file__,voxel.__file__)}}
    vp0.write_json(args.out / "manifest.json", meta)
    folders = {m:args.out/f"VP2_{m}" for m in methods}
    for folder in folders.values():
        for name in ("VP2_rgb", "VP2_buffers"):
            (folder/name).mkdir(parents=True)
    if "B2" in methods:
        fused, fused_rgb, offsets, members = voxel.fuse(xyz, rgb, normals, factor*footprint)
        representative = members[offsets[:-1]]
        np.testing.assert_array_equal(np.sort(members), ids)
        np.savez_compressed(folders["B2"]/"provenance.npz", offsets=offsets, members=members,
                            input_source_id=source, input_source_pixel=pixel)
    for frame in path["frames"]:
        distance = np.linalg.norm(centers-np.array(frame["center"]), axis=1)
        nearest = np.argsort(distance, kind="stable")[:2]
        views = [single(xyz[by_view[v]], by_view[v], rgb_by_id, frame, shape,args.footprint) for v in nearest
                 if "B0" in methods or "B5" in methods]
        if "B0" in methods:
            rows["B0"].append(save_frame(folders["B0"], frame, views[0], source, pixel, alternate))
        if "B1" in methods:
            result = single(xyz, ids, rgb,frame,shape,args.footprint)
            rows["B1"].append(save_frame(folders["B1"], frame, result, source, pixel, alternate))
        if "B2" in methods:
            result = single(fused,np.arange(len(fused)),fused_rgb,frame,shape,args.footprint)
            rows["B2"].append(save_frame(folders["B2"], frame, result,
                                         source[representative], pixel[representative], alternate))
        if "B5" in methods:
            if len(views) != 2:
                raise ValueError("B5 needs at least two views")
            result, other = blend_two(*views, distance[nearest])
            rows["B5"].append(save_frame(folders["B5"], frame, result, source, pixel, other))
    for method, records in rows.items():
        with (folders[method]/"metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = {m:{field:float(np.mean([r[field] for r in records if .1<=r["alpha"]<=.9]))
                  for field in ("coverage","collided_pixels","mixed_pixels")}
               for m, records in rows.items()}
    vp0.write_json(args.out/"summary.json", summary)
    meta["status"] = "passed"
    vp0.write_json(args.out/"manifest.json", meta)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
