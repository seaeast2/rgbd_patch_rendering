"""Compare linear and BVH frustum search using identical C++ scenes and poses."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as patches
from experiments.VP4_cpp_renderer import verify


def measure(binary, scene, out, screen):
    run_mode="screen_bench" if screen else "bench"
    results={"linear":[], "bvh":[]}
    for i,name in enumerate(("linear","bvh","bvh","linear")):
        prefix=out/f"{run_mode}_{i}_{name}"
        options=["--linear-scan"] if name=="linear" else []
        subprocess.run([binary,scene,run_mode,prefix,*options],check=True)
        with prefix.with_suffix(".csv").open(newline="") as handle:
            results[name].extend(csv.DictReader(handle))
    report={}
    for method,rows in results.items():
        report[method]=verify.summary(rows)
        report[method].update({k+"_mean":float(np.mean([int(r[k]) for r in rows]))
                               for k in ("box_tests","visited_observations")})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("binary","patches","path","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--alternate-path-manifest",type=Path)
    parser.add_argument("--screen",action="store_true")
    args=parser.parse_args()
    source=args.patches/"manifest.json"
    manifest=json.loads(source.read_text())
    vp0_manifest=Path(manifest["vp0_manifest"])
    if vp0.sha256(vp0_manifest)!=manifest["vp0_manifest_sha256"]:
        raise ValueError("Patch source manifest changed")
    origin=json.loads(vp0_manifest.read_text())
    path,digest=vp0.checked_camera_path(args.path,origin,args.alternate_path_manifest)
    pts,obs,pieces=patches.checked_tables(args.patches,manifest)
    centers=np.array([v["center"] for v in origin["views"]])
    args.out.mkdir(parents=True,exist_ok=False)
    binary=args.binary.resolve()
    scene=args.out/"B4.scene"
    verify.export_scene(scene,path,pts,obs,len(pieces["piece_id"]),centers,False)
    certificate=args.out/"parity.txt"
    subprocess.run([binary,scene,"check_index",certificate],check=True)
    result=measure(binary,scene,args.out,args.screen)
    vp0.write_json(args.out/"summary.json",result)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP4","status":"passed",
        "verified_frames":len(path["frames"]),"pieces":len(pieces["piece_id"]),
        "observations":len(obs["count"]),"points":len(pts["world_xyz"]),
        "grid_hw":path["grid_hw"],"scene_sha256":vp0.sha256(scene),"path_sha256":digest,
        "patch_manifest_sha256":vp0.sha256(source),"binary_sha256":vp0.sha256(binary),
        "code_sha256":{f.name:vp0.sha256(f) for f in (Path(__file__),Path(__file__).with_name("main.cpp"))},
        "timing_scope":"includes X11 XPutImage and XSync" if args.screen else "CPU per frame; no I/O, BVH build or screen presentation",
        "order":["linear","bvh","bvh","linear"],"warmup_laps_per_run":1,"timed_laps_per_run":5,
        "environment":{**vp0.runtime(),**({"execution_context":"X11 window benchmark",
                          "display":os.getenv("DISPLAY")} if args.screen else {})}})
    print(certificate.read_text().strip())
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
