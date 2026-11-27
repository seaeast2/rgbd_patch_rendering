"""Compare point and Gaussian colors on controlled and real holdout targets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP3_evaluation import evaluate as evaluation


def load_frame(root, stem, kind):
    prefix=f"VP{kind}"
    with Image.open(root/f"{prefix}_rgb"/f"{stem}.png") as image:
        rgb=np.array(image)
    with np.load(root/f"{prefix}_buffers"/f"{stem}.npz",allow_pickle=False) as arrays:
        return rgb,dict(arrays)


def targets(ref_folder, ref, stem, index):
    if ref["status"]=="passed_real_holdout":
        target=ref_folder/"VP0_gt"/f"{stem}.png"
        if vp0.sha256(target)!=ref["targets"][index]["rgb_sha256"]:
            raise ValueError("Changed holdout image")
        with Image.open(target) as image:
            return {"rgb":np.array(image)}
    with np.load(ref_folder/"VP0_gt"/f"{stem}.npz",allow_pickle=False) as arrays:
        return dict(arrays)


def real_measure(rgb,valid,ref,common):
    delta=abs(rgb.astype(float)-ref["rgb"])
    delta[~valid]=255
    return {"coverage":float(valid.mean()),"roi_mae":float(delta.mean()),
            "common_mae":float(delta[common].mean()),"common_mse":float((delta[common]**2).mean())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("point","fixed","reference","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--optimized",type=Path)
    args=parser.parse_args()
    reference=json.loads(args.reference.read_text())
    ref_folder=args.reference.parent
    path_file=ref_folder/"camera_path.json"
    path_hash=vp0.sha256(path_file)
    if path_hash!=reference["camera_path_sha256"]:
        raise ValueError("Reference camera path has changed")
    path=json.loads(path_file.read_text())
    scene_is_synthetic=reference["status"]=="passed_synthetic_generation"
    if not scene_is_synthetic and reference["status"]!="passed_real_holdout":
        raise ValueError("Expected a verified reference")
    fixed_manifest=args.fixed/"manifest.json"
    optimized_manifest=args.optimized/"manifest.json" if args.optimized else None
    manifests=[args.point/"manifest.json",fixed_manifest]
    if optimized_manifest:
        manifests.append(optimized_manifest)
    for file in manifests:
        data=json.loads(file.read_text())
        if data["status"]!="passed" or data["camera_path_sha256"]!=path_hash:
            raise ValueError(f"Incompatible render: {file}")
        if file!=manifests[0] and data["point_render_manifest_sha256"]!=vp0.sha256(manifests[0]):
            raise ValueError(f"Gaussian render used different point selections: {file}")
    methods={"point_B4":(args.point/"VP2_B4",2),"fixed_3DGS":(args.fixed,5)}
    if args.optimized:
        methods["optimized_3DGS"]=(args.optimized,5)
    if scene_is_synthetic:
        labels=[]
        for v in reference["views"]:
            with np.load(v["prediction"],allow_pickle=False) as arrays:
                labels.append(arrays["surface_id"].ravel())
        labels=np.stack(labels)

    args.out.mkdir(parents=True,exist_ok=False)
    previous=previous_gt=None
    traces=[]
    rows=[]
    selections=0
    for i, frame in enumerate(path["frames"]):
        stem=f'{frame["index"]:03d}'
        reference_frame=targets(ref_folder,reference,stem,i)
        data={name:load_frame(root,stem,kind) for name,(root,kind) in methods.items()}
        point_rgb, point=data["point_B4"]
        for name, (_,values) in data.items():
            if name!="point_B4":
                np.testing.assert_array_equal(values["selected_observation"],point["selected_observation"])
                selections+=1
        common=np.logical_and.reduce([buf["valid"] for _,buf in data.values()])
        if not common.any():
            raise ValueError("No common visible pixels for Gaussian comparison")
        for name,(rgb,buf) in data.items():
            valid=buf["valid"]
            if scene_is_synthetic:
                surface=buf["surface_id"] if "surface_id" in buf else np.full(valid.shape,-1,np.int16)
                if name=="point_B4":
                    surface[valid]=labels[buf["source_id"][valid],buf["source_pixel"][valid]]
                values=evaluation.measure(rgb,valid,surface,reference_frame,common)
            else:
                values=real_measure(rgb,valid,reference_frame,common)
            rows.append(dict(method=name,frame=i,alpha=frame["alpha"],common_fraction=float(common.mean()),**values))
        if previous is not None and scene_is_synthetic:
            start,dest=evaluation.track_surface(previous_gt,reference_frame,frame)
            for name in data:
                traces.append(dict(method=name,frame=i,**evaluation.transition(
                    previous[name],data[name],start,dest,previous_gt,reference_frame)))
        previous,previous_gt=data,reference_frame
        if i in (len(path["frames"])//2,):
            images=[("reference RGB",reference_frame["rgb"]),*((name,rgb) for name,(rgb,_) in data.items())]
            panel=Image.new("RGB",(312*len(images),232),"white")
            draw=ImageDraw.Draw(panel)
            for j,(name,rgb) in enumerate(images):
                draw.text((312*j+6,5),name,fill="black")
                panel.paste(Image.fromarray(rgb).resize((312,208)),(312*j,24))
            panel.save(args.out/"comparison.png")
    for file,data in (("metrics.csv",rows),("transitions.csv",traces)):
        if data:
            with (args.out/file).open("w",newline="") as handle:
                writer=csv.DictWriter(handle,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    summary={name:evaluation.average([r for r in rows if r["method"]==name and .1<=r["alpha"]<=.9])
             for name in methods}
    if traces:
        summary["temporal"]={name:evaluation.temporal_summary([r for r in traces if r["method"]==name])
                             for name in methods}
    vp0.write_json(args.out/"summary.json",summary)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP5","status":"passed",
        "reference_sha256":vp0.sha256(args.reference),"camera_path_sha256":path_hash,
        "render_sha256":{str(p):vp0.sha256(p) for p in manifests},"selection_arrays_exact":selections,
        "coverage":"nearest-pixel validity for point, alpha >= 0.5 for 3DGS","code_sha256":vp0.sha256(__file__)})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
