"""Compare parent and intersection-piece selection with fixed point and Gaussian renderers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP3_evaluation.evaluate import boundary_metrics
from experiments.VP5_gaussian_render.evaluate_gaussians import load_frame, targets


def comparable_inputs(args):
    paths = {"point":args.point/"manifest.json", "B3":args.b3/"manifest.json",
             "B4":args.b4/"manifest.json"}
    manifests = {name:json.loads(path.read_text()) for name,path in paths.items()}
    path_hash = vp0.sha256(args.path)
    point = manifests["point"]
    if (point["methods"]!=["B3","B4"] or not point["normal_checks"] or point["B4_score"]!="distance"
            or point["B4_hysteresis"]!=0 or point["footprint"]!="nearest" or point["reverse"]):
        raise ValueError("Expected identical nearest-point, distance and visibility settings")
    for name, manifest in manifests.items():
        if (manifest["status"]!="passed" or manifest["camera_path_sha256"]!=path_hash
                or manifest["patch_manifest_sha256"]!=point["patch_manifest_sha256"]):
            raise ValueError(f"Incompatible render input: {paths[name]}")
    for method in ("B3","B4"):
        manifest = manifests[method]
        if manifest["method"]!=method or manifest["point_render_manifest_sha256"]!=vp0.sha256(paths["point"]):
            raise ValueError(f"Wrong Gaussian selections for {method}")
    settings = ("scales_in_input_pixel_widths","tangent_footprint","tangent_scale_multiplier","opacity",
                "eps2d","coverage_alpha_threshold","background","geometry_code_sha256","code_sha256")
    if any(manifests["B3"][key]!=manifests["B4"][key] for key in settings):
        raise ValueError("Gaussian settings differ between B3 and B4")
    patch_path = Path(point["patch_manifest"])
    if vp0.sha256(patch_path)!=point["patch_manifest_sha256"]:
        raise ValueError("Patch manifest changed")
    patch = json.loads(patch_path.read_text())
    for name in ("pieces.npz","observations.npz"):
        if vp0.sha256(patch_path.parent/name)!=patch["output_sha256"][name]:
            raise ValueError("Patch table changed")
    with np.load(patch_path.parent/"pieces.npz",allow_pickle=False) as buf:
        parent = buf["parent_id"]
    with np.load(patch_path.parent/"observations.npz",allow_pickle=False) as buf:
        obs_view = buf["view_id"]
    if args.reference:
        paths["reference"] = args.reference
        reference = json.loads(args.reference.read_text())
        if reference["camera_path_sha256"]!=path_hash or reference["status"] not in (
                "passed_synthetic_generation","passed_real_holdout"):
            raise ValueError("Reference does not match the rendered path")
    else:
        reference = None
    return paths, manifests, parent, obs_view, reference


def measure_pair(a, b, truth, source_surfaces, edge_band):
    rgb3, d3 = a
    rgb4, d4 = b
    v3, v4 = d3["valid"], d4["valid"]
    both = v3 & v4
    changed_source = both & (d3["source_id"]!=d4["source_id"])
    color_delta = np.abs(rgb4.astype(float)-rgb3).mean(axis=2)
    row = dict(coverage_B3=float(v3.mean()), coverage_B4=float(v4.mean()),
               B3_only_fraction=float((v3 & ~v4).mean()), B4_only_fraction=float((v4 & ~v3).mean()),
               common_fraction=float(both.mean()), source_changed_pixels=int(changed_source.sum()),
               different_rgb_pixels=int((color_delta>0).sum()),
               B3_B4_rgb_difference_on_common=float(color_delta[both].mean()) if both.any() else None)
    if truth is not None:
        for label,rgb,buf in (("B3",rgb3,d3),("B4",rgb4,d4)):
            valid = buf["valid"]
            errors = abs(rgb.astype(float)-truth["rgb"])
            row["common_mae_"+label] = float(errors[both].mean()) if both.any() else None
            row["source_changed_mae_"+label] = float(errors[changed_source].mean()) if changed_source.any() else None
            row["reference_rgb_edge_mae_"+label] = float(errors[both & edge_band].mean()) if (both & edge_band).any() else None
            errors[~valid] = 255.
            row["full_mae_"+label] = float(errors.mean())
            if "surface_id" in truth:
                # The area of the injected RGB bias was fixed by world Y before rendering.
                lower = truth["world_xyz"][:,:,1]>=0
                row["lower_half_mae_"+label] = float(errors[lower].mean())
                row["upper_half_mae_"+label] = float(errors[~lower].mean())
                if "surface_id" in buf:
                    surface = buf["surface_id"]
                else:
                    surface = np.full(valid.shape,-1,np.int16)
                    surface[valid] = source_surfaces[buf["source_id"][valid],buf["source_pixel"][valid]]
                row["surface_boundary_f1_"+label], _ = boundary_metrics(surface,truth["surface_id"],valid)
    return row


def save_panel(out, frame, points, gaussians, truth):
    width = min(max(points["B3"][0].shape[1],312),624)
    height = round(width*points["B3"][0].shape[0]/points["B3"][0].shape[1])
    labels = [("B3 original patch", "B4 intersection piece")]
    if truth is not None:
        labels.append(("Reference RGB","Green: B4 lower error | Orange: B3 lower error"))
    panel = Image.new("RGB",(2*width,len(labels)*(height+24)+height+24),"#171c21")
    draw = ImageDraw.Draw(panel)
    rows = [("Point",points),("3DGS",gaussians)]
    for y,(kind,data) in enumerate(rows):
        for x,(method, label) in enumerate(zip(("B3","B4"),labels[0])):
            rgb, buf = data[method]
            header = f"{kind} {label} | coverage {buf['valid'].mean():.2%}"
            draw.text((x*width+6,y*(height+24)+5),header,fill="white")
            panel.paste(Image.fromarray(rgb).resize((width,height)),(x*width,y*(height+24)+24))
    if truth is not None:
        gt = truth["rgb"]
        rgb3,d3 = gaussians["B3"]
        rgb4,d4 = gaussians["B4"]
        delta = abs(rgb3.astype(float)-gt).mean(axis=2) - abs(rgb4.astype(float)-gt).mean(axis=2)
        delta[~(d3["valid"] & d4["valid"])] = 0
        heat = np.zeros_like(gt)
        heat[delta>1] = [62,205,129]
        heat[delta<-1] = [248,149,61]
        for x,(rgb,label) in enumerate(zip((gt,heat),labels[-1])):
            draw.text((x*width+6,2*(height+24)+5),label,fill="white")
            panel.paste(Image.fromarray(rgb).resize((width,height)),(x*width,2*(height+24)+24))
    panel.save(out/f"comparison_{frame:03d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("path","point","b3","b4","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    args = parser.parse_args()
    paths, manifests, parent, obs_view, reference = comparable_inputs(args)
    path = json.loads(args.path.read_text())
    source_surfaces = None
    if reference and reference["status"]=="passed_synthetic_generation":
        surfaces = []
        for view in reference["views"]:
            if vp0.sha256(view["prediction"])!=view["prediction_sha256"]:
                raise ValueError("Changed source surface labels")
            with np.load(view["prediction"],allow_pickle=False) as data:
                surfaces.append(data["surface_id"].ravel())
        source_surfaces = np.stack(surfaces)
    args.out.mkdir(parents=True,exist_ok=False)
    records, metrics = [], {"point":[],"gaussian":[]}
    samples = {0, len(path["frames"])//2, len(path["frames"])-1}
    for offset,frame in enumerate(path["frames"]):
        index = frame["index"]
        stem = f"{index:03d}"
        points = {method:load_frame(args.point/f"VP2_{method}",stem,2) for method in ("B3","B4")}
        gaussians = {method:load_frame(folder,stem,5) for method,folder in (("B3",args.b3),("B4",args.b4))}
        for method in ("B3","B4"):
            selection_file = args.point/f"VP2_{method}"/"VP2_buffers"/f"{stem}.npz"
            if vp0.sha256(selection_file)!=manifests[method]["point_buffer_sha256"][selection_file.name]:
                raise ValueError("Changed point selection buffer")
            np.testing.assert_array_equal(gaussians[method][1]["selected_observation"],
                                          points[method][1]["selected_observation"])
        p3,p4 = (points[method][1] for method in ("B3","B4"))
        np.testing.assert_array_equal(p3["available_observation"],p4["available_observation"])
        s3,s4 = p3["selected_observation"],p4["selected_observation"]
        switched = (s3>=0) & (s4>=0) & (s3!=s4)
        replaced = switched & p3["fallback"]
        added = (s3<0) & (s4>=0)
        if (np.any(switched & ~replaced) or np.any((s3>=0) & (s4<0))
                or np.any(p4["fallback"])):
            raise RuntimeError(f"Unexpected B3/B4 selection relationship at frame {index}")
        records.append(dict(frame=index, alpha=frame["alpha"], selected_B3=int((s3>=0).sum()),
                            selected_B4=int((s4>=0).sum()), B3_fallback=int(p3["fallback"].sum()),
                            changed_pieces=int((s3!=s4).sum()), changed_parents=len(np.unique(parent[s3!=s4])),
                            switched_source=int((obs_view[s3[switched]]!=obs_view[s4[switched]]).sum()),
                            B3_fallback_replaced=int(replaced.sum()), B4_newly_selected=int(added.sum())))
        truth = targets(args.reference.parent,reference,stem,offset) if reference else None
        edge_band = None
        if truth is not None:
            gray = truth["rgb"] @ np.array([.2126,.7152,.0722])
            strength = np.hypot(*np.gradient(gray))
            edge_band = binary_dilation((strength>=np.percentile(strength,90)) & (strength>0),iterations=2)
        for name,data in (("point",points),("gaussian",gaussians)):
            metrics[name].append(dict(frame=index, alpha=frame["alpha"],
                                      **measure_pair(data["B3"],data["B4"],truth,source_surfaces,edge_band)))
        if offset in samples:
            save_panel(args.out,index,points,gaussians,truth)
    summary = {"frames":len(records), "frames_with_changed_selection":sum(r["changed_pieces"]>0 for r in records),
               "total_fallback_replacements":sum(r["B3_fallback_replaced"] for r in records),
               "total_new_pieces":sum(r["B4_newly_selected"] for r in records),
               "total_cross_camera_switches":sum(r["switched_source"] for r in records),
               "selection_parity_point_and_gaussian":"exact"}
    for name,rows in (("selection",records),*metrics.items()):
        with (args.out/f"{name}.csv").open("w",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if name!="selection":
            central = [r for r in rows if .1<=r["alpha"]<=.9]
            means = {}
            for key in rows[0].keys()-{"frame","alpha"}:
                values = [row[key] for row in central if row[key] is not None]
                means[key] = float(np.mean(values)) if values else None
            summary[name] = dict(sorted(means.items()))
            summary[name]["frames_with_different_rgb"] = sum(r["different_rgb_pixels"]>0 for r in rows)
    vp0.write_json(args.out/"summary.json",summary)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP3","status":"passed",
        "reference_kind":reference["status"] if reference else "none",
        "metric_scope":"mean over central frames with 0.1 <= path alpha <= 0.9; source-change MAE conditional",
        "rgb_mae":"8-bit channel average; common mask per backend; full-raster missing pixels penalized 255",
        "reference_rgb_edge_band":"top 10% GT luminance gradients dilated by 2 pixels; common-valid only",
        "coverage":"point winner or Gaussian alpha >= 0.5",
        "camera_path_sha256":vp0.sha256(args.path),
        "inputs":{str(p):vp0.sha256(p) for p in paths.values()},"code_sha256":vp0.sha256(__file__)})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
