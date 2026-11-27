"""Freeze a calibrated ETH3D split before running input-only inference."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from experiments.VP0_data import freeze_manifest as vp0


TRAIN = ("DSC_0697.JPG", "DSC_0698.JPG", "DSC_0699.JPG", "DSC_0701.JPG", "DSC_0702.JPG")
TEST = ("DSC_0700.JPG",)


def cameras(folder):
    files = [folder/"cameras.txt", folder/"images.txt"]
    pinhole = {}
    for line in files[0].read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        index, kind, w, h, *values = line.split()
        if kind != "PINHOLE":
            raise ValueError(f"Only undistorted PINHOLE calibrations are supported: {kind}")
        fx, fy, cx, cy = map(float, values)
        pinhole[int(index)] = (int(w), int(h)), [[fx,0,cx],[0,fy,cy],[0,0,1.]]
    lines = [line for line in files[1].read_text().splitlines() if not line.startswith("#")]
    poses = {}
    for line in lines[::2]:
        _, qw, qx, qy, qz, tx, ty, tz, index, rel_image = line.split()
        r = Rotation.from_quat(np.array([qx,qy,qz,qw],dtype=float)).as_matrix()
        e = np.column_stack((r, np.array([tx,ty,tz],dtype=float)))
        size, k = pinhole[int(index)]
        poses[Path(rel_image).name] = {"image_relative":rel_image, "image_wh":size, "K_colmap":k,
                                      "world_to_camera":e.tolist(), "center":vp0.center(e).tolist()}
    return poses, files


def make_contact_sheet(rows, dest):
    panel = Image.new("RGB", (312*3, 232*((len(rows)+2)//3)), "white")
    draw = ImageDraw.Draw(panel)
    for i, row in enumerate(sorted(rows, key=lambda r:r["id"])):
        with Image.open(row["rgb"]) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((312,208))
        left, top = (i%3)*312, (i//3)*232
        draw.text((left+5,top+4), f'{row["id"]}  |  {row["role"]}', fill="black")
        panel.paste(rgb,(left,top+24))
    panel.save(dest)


def covisible_split(poses, images_file):
    """Select five sources and three targets using only calibrated camera tracks."""
    lines = [line for line in images_file.read_text().splitlines() if not line.startswith("#")]
    tracks = {}
    for header, points in zip(lines[::2],lines[1::2]):
        name = Path(header.split()[-1]).name
        ids = frozenset(int(value) for value in points.split()[2::3] if value!="-1")
        if len(ids)>=100:
            tracks[name] = ids
    names = sorted(tracks)
    shared = {a:{b:tracks[a]&tracks[b] for b in names if a!=b} for a in names}
    clusters = set()
    for a in names:
        same_size = [b for b in shared[a] if poses[b]["image_wh"]==poses[a]["image_wh"]]
        if len(same_size)<7:
            continue
        forward = np.array(poses[a]["world_to_camera"])[2,:3]
        def affinity(b):
            overlap = len(shared[a][b])/np.sqrt(len(tracks[a])*len(tracks[b]))
            direction = forward @ np.array(poses[b]["world_to_camera"])[2,:3]
            return -overlap*max(0.,float(direction)),b
        nearest = sorted(same_size,key=affinity)[:7]
        clusters.add(tuple(sorted((a,*nearest))))

    best = None
    for cluster in sorted(clusters):
        for test in combinations(cluster,3):
            train = tuple(name for name in cluster if name not in test)
            supported = frozenset().union(*(shared[a][b] for a,b in combinations(train,2)))
            counts = {name:len(tracks[name]&supported) for name in test}
            fractions = {name:counts[name]/len(tracks[name]) for name in test}
            key = (min(fractions.values()),sum(fractions.values()),sum(counts.values()))
            if best is None or key>best[0]:
                best = (key,train,test,counts,fractions)
    if best is None:
        raise ValueError("Need at least eight calibrated images at one resolution")
    _, train, test, counts, fractions = best
    if min(counts.values())<100:
        raise ValueError("Fewer than 100 target tracks are shared by at least two source views")
    return train,test,{
        "selection_rule":"calibration tracks only; eight-image clusters ranked by shared track and forward axis; "
                         "maximize the minimum target track fraction supported by at least two of five sources",
        "target_tracks_supported_by_at_least_two_inputs":counts,
        "target_track_support_fraction":fractions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", help="Use a track-based 5+3 split under this scene ID")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    poses, files = cameras(dataset/"dslr_calibration_undistorted")
    if args.scene:
        train,test,selection = covisible_split(poses,files[1])
        files.append(files[1].with_name("points3D.txt"))
        scene = prefix = args.scene
    else:
        train,test = TRAIN,TEST
        scene,prefix = "delivery_area_corridor","delivery"
        a, b, p = (np.array(poses[f"DSC_{i}.JPG"]["center"]) for i in ("0699","0701","0700"))
        baseline_fraction = float(((p-a)@(b-a))/np.dot(b-a,b-a))
        if not 0 < baseline_fraction < 1:
            raise ValueError("Holdout no longer lies between its bracketing inputs")
        selection = {"test_bracketing_inputs":["DSC_0699.JPG","DSC_0701.JPG"],
                     "test_baseline_projection_fraction":baseline_fraction,
                     "test_perpendicular_distance_world":float(np.linalg.norm(p-(a+baseline_fraction*(b-a)))),
                     "selection_rule":"same corridor direction, intermediate calibrated center, five overlapping input candidates"}
    rows = []
    for images, role in ((train,"input"),(test,"holdout")):
        for name in images:
            pose = poses[name]
            path = dataset/"images"/pose["image_relative"]
            with Image.open(path) as image:
                if image.size != tuple(pose["image_wh"]):
                    raise ValueError(f"Calibration and image dimensions disagree: {path}")
            rows.append({"id":f"{prefix}_{path.stem}", "scene":scene,
                         "rgb":str(path), "rgb_sha256":vp0.sha256(path), "role":role, **pose})
    args.out.mkdir(parents=True, exist_ok=False)
    frames = [{k:r[k] for k in ("id","scene","rgb")} for r in rows if r["role"]=="input"]
    vp0.write_json(args.out/"input_frames.json", frames)
    make_contact_sheet(rows, args.out/"split_contact_sheet.png")
    vp0.write_json(args.out/"manifest.json",{"stage":"VP0", "status":"split_frozen", "rows":rows,
        **selection,
        "calibration_files":{str(f):vp0.sha256(f) for f in files},
        "input_frames_sha256":vp0.sha256(args.out/"input_frames.json"),
        "environment":vp0.runtime(),"code_sha256":vp0.sha256(__file__)})


if __name__ == "__main__":
    main()
