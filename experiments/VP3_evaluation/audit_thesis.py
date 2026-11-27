"""Check thesis deliverables against raw result arrays and recompute report tables."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0


CORRIDOR="20261127-001"
CASES=("aligned","angled","crossed","disocclusion","duplicate","duplicate-neg10",
       "duplicate-neg5","duplicate-pos10","duplicate-zero")


def check(condition,message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def central(items, field, alpha="alpha"):
    return float(np.mean([float(r[field]) for r in items if .1<=float(r[alpha])<=.9]))


def check_patch_store(root):
    a,b=[root/f"VP1_corridor-20261127-{i}" for i in ("003","004")]
    for label in ("points","observations","pieces","relations"):
        key=f"{label}.npz"
        check(vp0.sha256(a/key)==vp0.sha256(b/key)==read(a/"manifest.json")["output_sha256"][key],
              f"Nondeterministic VP1 artifact: {label}")
    with np.load(a/"points.npz") as p, np.load(a/"observations.npz") as o, np.load(a/"pieces.npz") as c:
        n=416*624
        keys=p["source_frame"].astype(np.int64)*n+p["source_pixel"]
        np.testing.assert_array_equal(np.sort(keys),np.arange(2*n))
        np.testing.assert_array_equal(o["first"],np.r_[0,np.cumsum(o["count"][:-1])])
        np.testing.assert_array_equal(np.repeat(o["view_id"],o["count"]),p["source_frame"])
        np.testing.assert_array_equal(np.repeat(o["local_patch_id"],o["count"]),p["local_patch_id"])
        np.testing.assert_array_equal(np.repeat(c["piece_id"],c["candidate_count"]),o["piece_id"])
    with np.load(a/"relations.npz") as relation:
        status=relation["v0_v1_candidate_status"]
        counts=np.bincount(status,minlength=4)
        kept=status==0
        np.testing.assert_array_equal(relation["v0_v1_candidate_pixel_a"][kept],relation["v0_v1_pixel_a"])
        np.testing.assert_array_equal(relation["v0_v1_candidate_pixel_b"][kept],relation["v0_v1_pixel_b"])
    result=read(a/"summary.json")
    candidate=result["matches"]["v0_v1"]
    check(counts.tolist()==[candidate[k] for k in ("accepted","lost_reciprocal_visibility",
                                                  "failed_depth_agreement","failed_round_trip")],
          "Pairwise audit counts disagree")
    return dict(candidate_counts=counts.tolist(),**result)


def verify_buffers(root):
    actual=root/"VP2_corridor-buffers-20261127-001"
    base=root/"VP2_corridor-distance-20261127-001"
    verified=0
    for method in ("B3","B4"):
        for index in range(60):
            for_path=Path(f"VP2_{method}")/"VP2_buffers"/f"{index:03}.npz"
            with np.load(actual/for_path) as x,np.load(base/for_path) as earlier:
                mask=x["valid"]
                check(np.all(x["candidate_depth_span"][mask]>=0),"Invalid depth span")
                check(np.isnan(x["candidate_depth_span"][~mask]).all(),"Background depth span must be NaN")
                check((x["candidate_depth_span"][x["candidate_count"]==1]==0).all(),"One candidate cannot span depth")
                check((x["local_patch_id"][mask]>0).all(),"Lost local patch identity")
                for k in ("winner","selected_observation","camera_z","candidate_count"):
                    np.testing.assert_array_equal(x[k],earlier[k])
            verified+=1
    return verified


def real_table(root):
    evaluation=root/"VP3_corridor-holdout-20261127-001"
    data=rows(evaluation/"metrics.csv")
    check([d["method"] for d in data]==[f"B{i}" for i in range(6)],"Missing real comparison method")
    ref=root/"VP0_corridor-holdout-aligned-20261127-001"
    aligned=read(ref/"manifest.json")
    split=read(root/"VP0_corridor-holdout-split-20261127-001"/"manifest.json")
    check(aligned["status"]=="passed_real_holdout" and aligned["split_sha256"]==
          vp0.sha256(root/"VP0_corridor-holdout-split-20261127-001"/"manifest.json"),"Calibration provenance failed")
    train={v["id"] for v in aligned["views"]}
    target={v["id"] for v in aligned["targets"]}
    check(len(train)==5 and len(target)==1 and not train&target,"Holdout input exclusion failed")
    inference=root/"VP0_corridor-holdout-inference-20261127-001"
    check(vp0.sha256(inference/"frames.json")==split["input_frames_sha256"]
          and {v["id"] for v in read(inference/"frames.json")}==train,"Inference list does not match split")
    check(vp0.sha256(ref/"VP0_gt"/"000.png")==aligned["targets"][0]["rgb_sha256"],"Holdout RGB changed")
    return data


def synthetic_tables(root):
    tables={}
    for label in CASES:
        run=root/f"VP3_synthetic-{label}-all-20261127-002"
        if label.startswith("duplicate-"):
            run=root/f"VP3_synthetic-{label}-20261127-001"
        result=read(run/"summary.json")
        frames=rows(run/"frames.csv")
        trans=rows(run/"transitions.csv")
        check(len(frames)==360 and len(trans)==354,f"Missing 60 frames or transitions: {label}")
        for method in (f"B{i}" for i in range(6)):
            data=[r for r in frames if r["method"]==method]
            check(len(data)==60 and np.isclose(central(data,"roi_mae"),result[method]["roi_mae"]),
                  f"Cannot recompute ROI error for {label} {method}")
        tables[label]={"methods":{m:result[m] for m in (f"B{i}" for i in range(6))},
                       "B4_vs_B3":result["B4_vs_B3"]}
    check(tables["aligned"]["B4_vs_B3"]["frames_with_selection_change"]==0,"Aligned case failed")
    check(tables["crossed"]["B4_vs_B3"]["frames_with_selection_change"]==30,"Crossed case failed")
    return tables


def verify_vp4(root):
    cpu=root/"VP4_corridor-cpu-20261127-002"
    meta=read(cpu/"manifest.json")
    check(meta["status"]=="parity_and_benchmark_passed","VP4 final CPU parity is missing")
    for name in ("B0","B4"):
        difference=rows(cpu/f"VP4_{name}"/"output.parity.csv")
        check(len(difference)==60 and all(int(v)==0 for r in difference for k,v in r.items() if k!="frame"),
              f"VP4 fidelity mismatch for {name}")
    ui=read(root/"VP4_corridor-viewer-20261127-002"/"manifest.json")
    screen=read(root/"VP4_corridor-screen-20261127-002"/"manifest.json")
    check(ui["status"]==screen["status"]=="passed" and ui["binary_sha256"]==screen["binary_sha256"]==
          meta["binary_sha256"],"VP4 screen is not tied to the validated binary")
    return dict(cpu=read(cpu/"performance.json"),screen=screen["metrics"])


def verify_vp5(root):
    manifests={"corridor":60,"corridor-holdout":1,"synthetic-angled":60,"synthetic-duplicate":60}
    for name,n in manifests.items():
        folder=root/f"VP5_{name}-fixed-20261127-001"
        manifest=read(folder/"manifest.json")
        trace=manifest["point_buffer_sha256"]
        check(len(trace)==n and len(list((folder/"VP5_buffers").glob("*.npz")))==n and manifest["status"]=="passed",
              f"Missing VP5 output: {name}")
    train=root/"VP5_corridor-holdout-optimized-20261127-001"
    meta=read(train/"manifest.json")
    history=rows(train/"training.csv")
    check(len(history)==100 and {r["source"] for r in history}==set(meta["train_ids"]) and
          set(meta["train_ids"]).isdisjoint(meta["evaluation_ids"]),"VP5 optimization leaks held-out RGB")
    check(meta["checkpoint_sha256"]==vp0.sha256(train/"optimized_gaussians.npz"),"VP5 checkpoint changed")
    for name,expected in (("corridor-holdout",2),("synthetic-angled",60),("synthetic-duplicate",60)):
        m=read(root/f"VP5_{name}-evaluation-20261127-001"/"manifest.json")
        check(m["selection_arrays_exact"]==expected,f"VP5 observation mismatch: {name}")
    return read(root/"VP5_corridor-holdout-evaluation-20261127-001"/"summary.json")


def replay_verification(root):
    for scene in ("corridor","office","kitti"):
        folder=root/f"VP3_{scene}-replay-20261127-001"
        with Image.open(folder/"path_replay.apng") as video:
            check(video.n_frames==60,f"Missing replay frames: {scene}")
    folder=root/"VP5_corridor-replay-20261127-001"
    with Image.open(folder/"path_replay.apng") as video:
        check(video.n_frames==60,"Missing point and Gaussian comparison frames")


def supplementary_checks(root):
    scenes={}
    for label in ("office","kitti","corridor-side_step","corridor-outside_support"):
        lookups={}
        for kind in ("B3B4","controls"):
            run=root/f"VP2_{label}-{kind}-20261127-001"
            manifest=read(run/"manifest.json")
            check(manifest["status"]=="passed",f"Incomplete route: {run}")
            lookups[kind]=(run,manifest)
        check(lookups["B3B4"][1]["camera_path_sha256"]==lookups["controls"][1]["camera_path_sha256"],
              f"Method paths differ: {label}")
        scenes[label]={}
        for kind,(run,manifest) in lookups.items():
            for method in manifest["methods"]:
                file=run/f"{method}_metrics.csv" if kind=="B3B4" else run/f"VP2_{method}"/"metrics.csv"
                data=rows(file)
                check(len(data)==60,f"Missing frames: {run} {method}")
                scenes[label][method]=central(data,"coverage")
    footprints={}
    for label in ("corridor","corridor-holdout","synthetic-duplicate-neg10"):
        a,b=[root/f"VP2_{label}-2x2-{kind}-20261127-001" for kind in ("patches","controls")]
        x,y=[read(p/"manifest.json") for p in (a,b)]
        check(x["status"]==y["status"]=="passed" and x["footprint"]==y["footprint"]=="2x2" and
              x["camera_path_sha256"]==y["camera_path_sha256"] and
              set(x["methods"]+y["methods"])=={f"B{i}" for i in range(6)},f"Invalid footprint comparison: {label}")
        footprints[label]={m:v["coverage"] for p in (a,b) for m,v in read(p/"summary.json").items()
                           if m in {f"B{i}" for i in range(6)}}
    for name in ("holdout_0700_failure_crop.png","patch_method.pdf","path_metrics.pdf"):
        fig=root/"VP3_thesis-figures-20261127-001"
        check(vp0.sha256(fig/name)==read(fig/"manifest.json")["output_sha256"][name],f"Invalid figure: {name}")
    return dict(routes=scenes,footprint_2x2=footprints)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    result=dict(patch_store=check_patch_store(root),detailed_frames=verify_buffers(root),
                real_holdout=real_table(root),synthetic=synthetic_tables(root),
                native=verify_vp4(root),gaussians=verify_vp5(root),supplementary=supplementary_checks(root))
    replay_verification(root)
    args.out.mkdir(parents=True,exist_ok=False)
    vp0.write_json(args.out/"audit.json",{"status":"passed","code_sha256":vp0.sha256(__file__),
                                        "replays_verified":4,**result})
    print("VP1 provenance, 120 point buffers, real holdout exclusion, nine synthetic evaluations, "
          "VP4 parity and screen validation, VP5 selection and training provenance, and four replays verified.")


if __name__=="__main__":
    main()
