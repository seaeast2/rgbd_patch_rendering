"""Replay thesis comparisons from the frozen camera/depth inputs. Run from repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

RESULTS = Path("results")
OLD = "20261127-001"
TAG = os.environ.get("REPLAY_TAG", OLD)
LOG = RESULTS / f"VP3_footprint-rerun-{TAG}"
POLICY = Path("../vggt_omega_adop/results/single_view_grouping/sg-comparison-20261126-001")
CODE = Path("../vggt_omega_adop/experiments/single_view_grouping")
BINARY = Path(os.environ.get("VP4_RENDERER", "/tmp/rgbd-vp4-build/vp4_renderer"))
PHOTO = ["corridor-holdout","office-diverse","pipes-diverse","terrace-diverse","meadow-diverse"]
SYN = [p.name[4:-len(OLD)-1] for p in sorted(RESULTS.glob(f"VP0_synthetic-*-{OLD}"))]
CORE = ["corridor", *PHOTO, *SYN, "office", "kitti", "corridor-floor-near", "corridor-floor-wide"]

ROUTES = ["corridor-forward", "corridor-forward-halfsec", "corridor-actual-endpoints-halfsec",
          "corridor-side_step", "corridor-outside_support", "corridor-saved-viewer"]
GAUSSIAN = [*PHOTO, "synthetic-aligned", "synthetic-angled", "synthetic-crossed",
            "synthetic-crossed-biased-selection-granularity", "synthetic-duplicate", "corridor-forward"]


def result(stage, name):
    return RESULTS / f"VP{stage}_{name}-replay-{TAG}"

def input_dir(name):
    return RESULTS / f"VP0_{name}{'-aligned' if name in PHOTO else ''}-{OLD}"

def run(module, out, *args):
    ok = LOG / (out.name+".done")
    if ok.exists() and out.is_dir():
        return
    command = [sys.executable, "-m", "experiments."+module, *map(str,args), "--out", str(out)]
    with (LOG/(out.name+".log")).open("a") as log:
        print(json.dumps(command),file=log,flush=True)
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    ok.touch()

def prepare(name):
    v=input_dir(name)
    patch=result(1,name)
    options=[]
    if name in PHOTO:
        options=["--grouping-code",CODE,"--graph-policy",POLICY]
    elif not name.startswith("synthetic"):
        previous=sorted(RESULTS.glob(f"VP1_{name}-{OLD}/manifest.json"))[0]
        options=["--grouping",Path(json.loads(previous.read_text())["labels"]["summary"]).parent]
    run("VP1_patches.build_patches",patch,"--manifest",v/"manifest.json","--intersection","footprint",*options)
    assert json.loads((patch/"manifest.json").read_text())["intersection"]=="footprint"

def render(name):
    floor=name.startswith("corridor-floor")
    base="corridor" if name.startswith("corridor-") and not floor and name not in PHOTO else name
    v=input_dir(name)
    extra=["--alternate-path-manifest",v/"manifest.json"] if name!=base else []
    run("VP2_render.render_patches",result(2,name),"--patches",result(1,base),"--path",v/"camera_path.json",*extra)

def controls(name):
    v=input_dir(name)
    run("VP2_render.render_controls",result(2,name+"-controls"),"--path",v/"camera_path.json","--manifest",v/"manifest.json","--frozen-voxel",RESULTS/f"VP2_corridor-baselines-{OLD}/manifest.json")
    if name.startswith("synthetic") or name in PHOTO:
        real=name in PHOTO
        run("VP3_evaluation."+("evaluate_real" if real else "evaluate"),result(3,name+"-six"),"--rendered",result(2,name),"--rendered",result(2,name+"-controls"),"--references",v/"manifest.json")

def gpu(name):
    v=input_dir(name)
    patch=result(1,"corridor" if name=="corridor-forward" else name)
    assert json.loads((patch/"manifest.json").read_text())["intersection"]=="footprint"
    for method in ("B3","B4"):
        extra=["--evaluation-reference",v/"manifest.json"] if name.startswith("synthetic") else []
        run("VP5_gaussian_render.render_gaussians",result(5,name+"-"+method),"--method",method,"--patches",patch,"--path",v/"camera_path.json","--point-render",result(2,name),"--footprint","source-pixel","--scale","1.5",*extra)
    ref=[] if name=="corridor-forward" else ["--reference",v/"manifest.json"]
    run("VP3_evaluation.selection_granularity",result(3,name+"-paired"),"--point",result(2,name),"--b3",result(5,name+"-B3"),"--b4",result(5,name+"-B4"),"--path",v/"camera_path.json",*ref)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["prepare","render","controls","gpu"])
    parser.add_argument("names",nargs="*")
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    LOG.mkdir(exist_ok=True)
    point_paths = [n for n in CORE if not n.startswith("corridor-floor")] + ROUTES
    defaults = {"prepare": CORE, "render": point_paths, "controls": point_paths, "gpu": GAUSSIAN}
    operations = {"prepare": prepare, "render": render, "controls": controls, "gpu": gpu}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(operations[args.operation], args.names or defaults[args.operation]))
