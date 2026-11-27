"""Time B4 on the same C++ path before and after changing patch intersections."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches
from experiments.VP4_cpp_renderer import verify


METHODS = ("point","footprint")


def assert_same_samples(a,b):
    ai,bi = (np.lexsort((p["source_pixel"],p["source_frame"])) for p in (a,b))
    for key in ("source_frame","source_pixel","rgb","world_xyz","source_depth","local_patch_id"):
        np.testing.assert_array_equal(a[key][ai],b[key][bi])


def path_coverage(output, path, piece_count):
    size = int(np.prod(path["grid_hw"]))
    coverage = []
    for i in range(len(path["frames"])):
        with Path(f"{output}_{i}.bin").open("rb") as file:
            file.seek(piece_count*np.dtype("<i4").itemsize)
            ids = np.fromfile(file,"<i4",size)
        if len(ids)!=size:
            raise ValueError("Unexpected native winner buffer size")
        coverage.append(float((ids>=0).mean()))
    return coverage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("binary","point","footprint","path","out"):
        parser.add_argument("--"+opt,required=True,type=Path)
    parser.add_argument("--screen",action="store_true")
    args=parser.parse_args()
    binary=args.binary.resolve()
    stores={method:getattr(args,method) for method in METHODS}
    manifests={k:json.loads((v/"manifest.json").read_text()) for k,v in stores.items()}
    if manifests["footprint"].get("intersection")!="footprint":
        raise ValueError("Expected a native-footprint intersection store")
    if manifests["point"].get("intersection","point")!="point":
        raise ValueError("Expected a point-based intersection store")
    if (manifests["point"]["vp0_manifest_sha256"]!=manifests["footprint"]["vp0_manifest_sha256"]
        or manifests["point"]["anchor_order"]!=manifests["footprint"]["anchor_order"]):
        raise ValueError("Expected identical source cameras and anchor order")
    vp0_file=Path(manifests["point"]["vp0_manifest"])
    if vp0.sha256(vp0_file)!=manifests["point"]["vp0_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    source=json.loads(vp0_file.read_text())
    path,digest=vp0.checked_camera_path(args.path,source)
    packed={k:render_patches.checked_tables(stores[k],manifests[k]) for k in METHODS}
    assert_same_samples(packed["point"][0],packed["footprint"][0])
    args.out.mkdir(parents=True,exist_ok=False)
    destinations={k:args.out/f"VP4_{k}" for k in METHODS}
    centers=np.array([v["center"] for v in source["views"]])
    reports={}
    for mode in METHODS:
        out=destinations[mode]
        out.mkdir()
        p,o,c=packed[mode]
        count=len(c["piece_id"])
        verify.export_scene(out/"B4.scene",path,p,o,count,centers,False)
        reports[mode]={"points":len(p["world_xyz"]),"pieces":count,"observations":len(o["count"]),
                       "bvh_scene_sha256":vp0.sha256(out/"B4.scene")}
        if not args.screen:
            capture=out/"capture"
            subprocess.run([binary,out/"B4.scene","validate",capture],check=True)
            coverage=path_coverage(capture,path,count)
            central=[cover for cover,frame in zip(coverage,path["frames"]) if .1<=frame["alpha"]<=.9]
            reports[mode].update(endpoint_coverage=[coverage[0],coverage[-1]],
                                 central_coverage_mean=float(np.mean(central)))
    mode="screen_bench" if args.screen else "bench"
    runs=["point","footprint","footprint","point"]
    timings={k:[] for k in METHODS}
    for i, key in enumerate(runs):
        out=destinations[key]
        prefix=out/f"{mode}_{i}"
        subprocess.run([binary,out/"B4.scene",mode,prefix],check=True)
        with prefix.with_suffix(".csv").open(newline="") as handle:
            timings[key].extend(csv.DictReader(handle))
    for k,data in timings.items():
        if len(data)!=10*len(path["frames"]):
            raise RuntimeError("Unexpected number of measured B4 frames")
        reports[k].update(verify.summary(data),submitted_mean=float(np.mean([int(r["submitted"]) for r in data])))
    vp0.write_json(args.out/"summary.json",reports)
    cpu=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
              if line.startswith("model name")),None)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP4","status":"passed","method":"C++ B4, BVH, normals enabled",
        "frame_count":len(path["frames"]),"grid_hw":path["grid_hw"],"source_samples_identical":True,
        "camera_path_sha256":digest,"renderer_sha256":vp0.sha256(binary),"cpu":cpu,
        "measured_order":runs,"warmup_laps_per_run":1,"timed_laps_per_run":5,
        "timing_scope":"frame with X11 presentation and XSync" if args.screen else "CPU render, no screen or disk I/O",
        "patch_generation_and_bvh_build_excluded":True,"display":os.getenv("DISPLAY") if args.screen else None,
        "patch_manifest_sha256":{k:vp0.sha256(v/"manifest.json") for k,v in stores.items()},
        "code_sha256":vp0.sha256(__file__)})
    print(json.dumps(reports,indent=2))


if __name__=="__main__":
    main()
