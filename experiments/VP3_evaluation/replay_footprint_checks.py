"""Run each named sensitivity or secondary experiment after replaying its inputs."""
import json
import sys
from pathlib import Path

from experiments.VP3_evaluation.replay_footprint import (
    BINARY, CODE, OLD, PHOTO, POLICY, RESULTS, input_dir, result, run,
)
from concurrent.futures import ThreadPoolExecutor
def work(name):
    patch=result(1,"corridor")
    v=input_dir("corridor")
    base=["--patches",patch,"--path",v/"camera_path.json"]
    if name.startswith("floor-"):
        n="corridor-"+name
        obs=input_dir(n)/"manifest.json"
        group=Path(json.loads((result(1,n)/"manifest.json").read_text())["labels"]["summary"]).parent
        run("VP1_patches.build_patches",result(1,n+"-point-control"),"--manifest",obs,"--grouping",group,"--intersection","point")
        run("VP3_evaluation.floor_footprint_compare",result(3,n),"--point",result(1,n+"-point-control"),"--footprint",result(1,n))
        run("VP3_evaluation.floor_color_ablation",result(3,n+"-color"),"--manifest",obs,"--grouping",group,"--policy",POLICY,"--grouping-code",CODE,"--intersection","footprint")
    elif name in ("overhead","normal-turn"):
        run("VP4_cpp_renderer."+("overhead_test" if name=="overhead" else "normal_turn_test"),result(4,name),"--binary",BINARY,*base)
    elif name in ("reverse-anchor","depth3pct","point-control"):
        p=result(1,"corridor-"+name)
        group=Path(json.loads((patch/"manifest.json").read_text())["labels"]["summary"]).parent
        opts={"reverse-anchor":["--reverse-anchors"],"depth3pct":["--depth-threshold",".03"],"point-control":[]}[name]
        run("VP1_patches.build_patches",p,"--manifest",v/"manifest.json","--grouping",group,"--intersection","point" if name=="point-control" else "footprint",*opts)
        if name!="point-control":
            run("VP2_render.render_patches",result(2,"corridor-"+name),"--patches",p,"--path",v/"camera_path.json")
    elif name in ("angle","combined","hysteresis","hysteresis-reverse","no-normals"):
        opts={"angle":["--b4-score","angle"],"combined":["--b4-score","combined"],"no-normals":["--no-normals"],"hysteresis":["--hysteresis",".05"],"hysteresis-reverse":["--hysteresis",".05","--reverse"]}[name]
        run("VP2_render.render_patches",result(2,"corridor-"+name),*base,*opts)
    elif name=="b0":
        run("VP2_render.render",result(2,name),"--manifest",v/"manifest.json","--path",v/"camera_path.json")
    elif name.startswith("2x2-"):
        n=name[4:]
        v=input_dir(n)
        patch=result(1,"corridor" if n=="corridor-forward" else n)
        extra=["--alternate-path-manifest",v/"manifest.json"] if n=="corridor-forward" else []
        run("VP2_render.render_patches",result(2,name),"--patches",patch,"--path",v/"camera_path.json","--footprint","2x2",*extra)
        if not extra:
            run("VP2_render.render_controls",result(2,name+"-controls"),"--manifest",v/"manifest.json","--path",v/"camera_path.json","--frozen-voxel",RESULTS/f"VP2_corridor-baselines-{OLD}/manifest.json","--footprint","2x2")
            if n!="corridor":
                run("VP3_evaluation."+("evaluate_real" if n in PHOTO else "evaluate"),result(3,name),"--references",v/"manifest.json","--rendered",result(2,name),"--rendered",result(2,name+"-controls"))
    elif name.startswith("geometry-"):
        n=name[9:]
        run("VP3_evaluation.geometry_diagnostics",result(3,name),"--reference",input_dir(n)/"manifest.json","--patches",result(1,n),"--rendered",result(2,n))
    elif name=="priority":
        stats=result(1,"corridor-statistics")
        run("VP1_patches.patch_statistics",stats,"--patches",patch)
        n="corridor-actual-endpoints-halfsec"
        run("VP2_render.render_patch_priority",result(2,name),"--patches",patch,"--statistics",stats,"--path",input_dir(n)/"camera_path.json","--path-manifest",input_dir(n)/"manifest.json","--baseline",result(2,n))
    elif name=="aggregate":
        args=[]
        for n in PHOTO:
            args.extend(["--case",n.split("-")[0],input_dir(n)/"manifest.json",result(3,n+"-paired")])
        run("VP3_evaluation.diverse_holdouts",result(3,"eth3d-13"),*args)
    elif name=="verify":
        run("VP4_cpp_renderer.verify",result(4,"parity"),*base,"--binary",BINARY,"--reference-b0",result(2,"b0"),"--reference-b4",result(2,"corridor")/"VP2_B4")
    elif name=="benchmark":
        run("VP4_cpp_renderer.benchmark_intersection",result(4,"partition-time"),"--binary",BINARY,"--point",result(1,"corridor-point-control"),"--footprint",patch,"--path",v/"camera_path.json")
        for n in ("corridor","office"):
            run("VP4_cpp_renderer.benchmark_bvh",result(4,n+"-bvh"),"--binary",BINARY,"--patches",result(1,n),"--path",input_dir(n)/"camera_path.json")
    else:raise ValueError(name)
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=int(sys.argv[1])) as pool:list(pool.map(work,sys.argv[2:]))
