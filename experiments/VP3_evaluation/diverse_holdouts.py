"""Summarize paired B3/B4 holdout results with equal weight for each scene."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0


BACKENDS = ("point", "gaussian")
METRICS = ("common_mae", "full_mae", "reference_rgb_edge_mae")


def read_case(name, reference_path, evaluation):
    reference = json.loads(reference_path.read_text())
    meta_path = evaluation/"manifest.json"
    metadata = json.loads(meta_path.read_text())
    if (reference["status"]!="passed_real_holdout" or metadata["status"]!="passed"
            or metadata["reference_kind"]!=reference["status"]
            or metadata["camera_path_sha256"]!=reference["camera_path_sha256"]
            or vp0.sha256(reference_path) not in metadata["inputs"].values()):
        raise ValueError(f"Invalid paired holdout provenance for {name}")
    inputs = [Path(p) for p in metadata["inputs"]]
    for path, digest in metadata["inputs"].items():
        if vp0.sha256(path)!=digest:
            raise ValueError(f"Changed input manifest {path}")
    gaussian = [p for p in inputs if p.parent.name.startswith("VP5_")]
    if len(gaussian)!=2:
        raise ValueError("Expected B3 and B4 Gaussian manifests")
    for path in gaussian:
        params = json.loads(path.read_text())
        if (params["tangent_footprint"]!="source-pixel" or params["tangent_scale_multiplier"]!=1.5
                or params["coverage_alpha_threshold"]!=.5 or params["opacity"]!=.9 or params["eps2d"]!=.3):
            raise ValueError(f"Gaussian settings differ from the frozen comparison: {path}")
    paths = [meta_path, reference_path, *inputs]
    rows = []
    for backend in BACKENDS:
        metric_path = evaluation/f"{backend}.csv"
        paths.append(metric_path)
        with metric_path.open(newline="") as stream:
            metrics = list(csv.DictReader(stream))
        if [int(row["frame"]) for row in metrics]!=list(range(len(reference["targets"]))):
            raise ValueError(f"Evaluation targets differ from the frozen set in {name}")
        for target, row in zip(reference["targets"],metrics):
            b3,b4 = (float(row[f"coverage_{method}"])*100 for method in ("B3","B4"))
            record = {"scene":name,"target":target["id"],"frame":int(row["frame"]),"backend":backend,
                      "track_p95_px":target["calibration_track_p95_px"],"coverage_B3_pct":b3,
                      "coverage_B4_pct":b4,"coverage_delta_pp":b4-b3,
                      "common_fraction":float(row["common_fraction"])}
            for metric in METRICS:
                first,second = (float(row[f"{metric}_{method}"]) for method in ("B3","B4"))
                record.update({f"{metric}_B3":first, f"{metric}_B4":second,
                               f"{metric}_reduction_pct":100*(first-second)/first})
            rows.append(record)
    return rows,{str(p):vp0.sha256(p) for p in paths},reference,gaussian[0].parent,gaussian[1].parent


def contact_sheet(cases, out):
    width,height = 276,184
    cases = list(cases)
    sheet = Image.new("RGB",(width*3,(height+28)*len(cases)),"#191e23")
    draw = ImageDraw.Draw(sheet)
    for i,(scene,reference,b3,b4) in enumerate(cases):
        y = i*(height+28)
        target = json.loads(reference.read_text())["targets"][0]["id"]
        images = [("Reference",reference.parent/"VP0_gt"/"000.png"),
                  ("B3 3DGS",b3/"VP5_rgb"/"000.png"),
                  ("B4 3DGS",b4/"VP5_rgb"/"000.png")]
        for j,(label,path) in enumerate(images):
            x = j*width
            draw.text((x+5,y+8),f"{scene} {target.rsplit('_',1)[-1]} | {label}",fill="white")
            with Image.open(path) as image:
                image.thumbnail((width,height), Image.Resampling.LANCZOS)
                sheet.paste(image,(x+(width-image.width)//2,y+28))
    sheet.save(out/"comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",nargs=3,action="append",required=True,metavar=("SCENE","REFERENCE","EVALUATION"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if len({case[0] for case in args.case})!=len(args.case):
        parser.error("Each scene must occur once")
    records, dependencies, scenes, panels = [], {}, {}, []
    for name, reference, evaluation in args.case:
        ref_path = Path(reference)
        rows,inputs,ref,gaussian_a,gaussian_b = read_case(name,ref_path,Path(evaluation))
        by_method = {json.loads((path/"manifest.json").read_text())["method"]:path
                     for path in (gaussian_a,gaussian_b)}
        panels.append((name,ref_path,by_method["B3"],by_method["B4"]))
        records.extend(rows)
        dependencies.update(inputs)
        summary = {"targets":len(ref["targets"]),"input_cameras":len(ref["views"]),
                   "target_ids":[target["id"] for target in ref["targets"]],
                   "max_track_p95_px":max(target["calibration_track_p95_px"] for target in ref["targets"]),
                   "evaluation_dir":evaluation}
        for backend in BACKENDS:
            subset = [row for row in rows if row["backend"]==backend]
            keys = ["coverage_delta_pp",*(f"{m}_reduction_pct" for m in METRICS)]
            summary[backend] = {key:mean(row[key] for row in subset) for key in keys}
        scenes[name] = summary
    results = {"scenes":scenes,"total_targets":sum(s["targets"] for s in scenes.values()),
               "relative_reduction_sign":"positive values favor B4"}
    for backend in BACKENDS:
        subset = [row for row in records if row["backend"]==backend]
        improvements = [r["common_mae_reduction_pct"] for r in subset]
        results[backend] = {
            "scene_balanced_means":{key:mean(s[backend][key] for s in scenes.values())
                                    for key in next(iter(scenes.values()))[backend]},
            "targets_common_mae_decreased":sum(value>0 for value in improvements),
            "targets_common_mae_reduction_at_least_5pct_with_coverage_loss_at_most_2pp":sum(
                row["common_mae_reduction_pct"]>=5 and row["coverage_delta_pp"]>=-2 for row in subset),
            "target_common_mae_reduction_range_pct":[min(improvements),max(improvements)],
        }
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"per_target.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    contact_sheet(panels,args.out)
    vp0.write_json(args.out/"summary.json",results)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP3","status":"passed","inputs":dependencies,
        "aggregation":"paired relative RGB error reduction averaged within each scene, then equally across scenes",
        "preview":"first frozen target per scene","code_sha256":vp0.sha256(__file__)})
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
