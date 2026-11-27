"""Generate analytically visible RGB, camera-Z, and surface IDs for validation."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0


SHAPE = (120, 160)
K = np.array([[120., 0, 79.5], [0, 120., 59.5], [0, 0, 1.]])
CASE_NAMES = ("aligned", "crossed", "duplicate", "disocclusion", "angled")


def camera(x):
    return np.column_stack((np.eye(3), [-x, 0, 0]))


def rectangle(center, rays, z, xmin, xmax, ymin, ymax):
    depths = np.full(SHAPE, z)
    xyz = center + depths[..., None] * rays
    inside = ((xyz[..., 0] >= xmin) & (xyz[..., 0] <= xmax)
              & (xyz[..., 1] >= ymin) & (xyz[..., 1] <= ymax))
    return np.where(inside, depths, np.inf)


def ray_scene(case, e):
    rows, cols = np.indices(SHAPE)
    rays = np.stack((cols, rows, np.ones(SHAPE)), axis=-1) @ np.linalg.inv(K).T
    center = vp0.center(e)
    surfaces = [np.full(SHAPE, 4.)]
    if case in ("duplicate", "disocclusion", "angled"):
        surfaces.append(rectangle(center, rays, 2., -0.07, 0.07, -0.67, 0.67))
    if case == "angled":
        # Plane z = 3 + 0.75*x, bounded to the right of the image.
        depth = (3 + 0.75*center[0]) / (1 - 0.75*rays[..., 0])
        x = center[0] + depth*rays[..., 0]
        y = depth*rays[..., 1]
        surfaces.append(np.where((x >= 0.35) & (x <= 1.8) & (abs(y) <= 0.85), depth, np.inf))
    depths = np.stack(surfaces)
    surface = np.argmin(depths, axis=0).astype(np.uint8)
    z = np.min(depths, axis=0)
    xyz = center + z[..., None] * rays
    x, y = xyz[..., 0], xyz[..., 1]
    # Continuous Lambertian wall texture and fixed foreground materials.
    rgb = np.stack((158 + 48*np.sin(4*x), 147 + 49*np.sin(5*y),
                    135 + 35*np.cos(4*x + 3*y)), axis=-1)
    rgb[surface == 1] = [220, 59, 29]
    rgb[surface == 2] = [30, 135, 205]
    return np.rint(rgb).astype(np.uint8), z, surface, xyz


def input_observation(case, index, position, perturbation, anchor_color_bias=0):
    e = camera(position)
    rgb, z, surface, xyz = ray_scene(case, e)
    y = xyz[..., 1]
    # Deliberate partition differences isolate the selection mechanism.
    label = surface.astype(np.int32) + 1
    if case == "crossed" and index == 1:
        label[(y >= 0) & (surface == 0)] = 4
    if anchor_color_bias and index == 0:
        lower = (y >= 0) & (surface == 0)
        rgb[lower] = np.clip(rgb[lower].astype(np.int16) +
                             anchor_color_bias * np.array([1,-1,1]),0,255)
    depth = z.copy()
    if case == "duplicate" and index == 1 and perturbation:
        x = xyz[..., 0]
        local = (surface == 0) & (x >= -0.6) & (x <= 0.65) & (abs(y) <= 0.8)
        depth[local] *= 1 + perturbation
    return {"rgb_processed":rgb, "depth_raw":depth.astype(np.float32),
            "gt_camera_z":z.astype(np.float32), "gt_world_xyz":xyz.astype(np.float32),
            "surface_id":surface, "local_patch_id":label,
            "intrinsics":K, "extrinsics":e}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_NAMES, required=True)
    parser.add_argument("--perturbation", type=float, choices=[-.10, -.05, 0., .05, .10], default=0.)
    parser.add_argument("--anchor-color-bias", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.perturbation and args.case != "duplicate":
        parser.error("Only duplicate can use a nonzero perturbation")
    if not 0<=args.anchor_color_bias<=35 or (args.anchor_color_bias and args.case!="crossed"):
        parser.error("--anchor-color-bias is 0 to 35 and only applies to crossed")
    args.out.mkdir(parents=True, exist_ok=False)
    positions = (-0.2, 0.2)
    source_ids = [f"synthetic_{i}" for i in range(2)]
    inputs = []
    for i, position in enumerate(positions):
        data = input_observation(args.case, i, position, args.perturbation,args.anchor_color_bias)
        dest = args.out / f"input_{i:02d}.npz"
        np.savez_compressed(dest, **data)
        inputs.append({"id":source_ids[i], "prediction":str(dest.resolve()),
                       "prediction_sha256":vp0.sha256(dest), "grid_hw":list(SHAPE),
                       "K":K.tolist(), "world_to_camera":data["extrinsics"].tolist(),
                       "center":[position,0,0]})
    gt_dir = args.out / "VP0_gt"
    gt_dir.mkdir()
    frames = []
    for i, position in enumerate(np.linspace(*positions, 60)):
        e = camera(position)
        rgb, z, surface, xyz = ray_scene(args.case, e)
        _, support_a, layer_a, _ = ray_scene(args.case, camera(positions[0]))
        _, support_b, layer_b, _ = ray_scene(args.case, camera(positions[1]))
        supported = np.zeros(SHAPE, bool)
        for source_position, source_z, source_layer in zip(positions, (support_a,support_b),
                                                          (layer_a,layer_b)):
            delta = xyz - np.array([source_position,0,0])
            pixel = delta @ K.T
            col,row = np.rint(pixel[..., :2]/pixel[..., 2:]).astype(int).transpose(2,0,1)
            inside = (col >= 0) & (col < SHAPE[1]) & (row >= 0) & (row < SHAPE[0])
            yy,xx = row[inside],col[inside]
            sample = np.zeros(SHAPE, bool)
            sample[inside] = ((source_layer[yy,xx] == surface[inside])
                              & np.isclose(source_z[yy,xx],z[inside],rtol=.01))
            supported |= sample
        np.savez_compressed(gt_dir / f"{i:03d}.npz", rgb=rgb, camera_z=z.astype(np.float32),
                            surface_id=surface, world_xyz=xyz.astype(np.float32),
                            supported_by_either_input=supported)
        frames.append(dict(index=i, alpha=i/59, center=[float(position),0,0], K=K.tolist(),
                           world_to_camera=e.tolist()))
    path = args.out / "camera_path.json"
    vp0.write_json(path, {"grid_hw":list(SHAPE), "source_ids":source_ids, "frames":frames})
    vp0.write_json(args.out / "manifest.json", {"stage":"VP0", "status":"passed_synthetic_generation",
        "case":args.case, "relative_perturbation":args.perturbation, "views":inputs,
        "anchor_color_bias":{"view":0,"region":"wall y >= 0","rgb_delta":[args.anchor_color_bias,
                            -args.anchor_color_bias,args.anchor_color_bias]} if args.anchor_color_bias else None,
        "camera_path_sha256":vp0.sha256(path), "environment":vp0.runtime(),
        "code_sha256":vp0.sha256(__file__), "gt_role":"eval only except controlled input geometry",
        "near":vp0.NEAR})
    Image.fromarray(ray_scene(args.case, camera(0))[0]).save(args.out / "central_gt.png")


if __name__ == "__main__":
    main()
