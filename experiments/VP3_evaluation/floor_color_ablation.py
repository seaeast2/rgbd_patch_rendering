"""Disable RGB graph costs while holding the floor correspondence geometry fixed."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP1_patches import build_patches as vp1
from experiments.VP3_evaluation.floor_fragmentation import FLOOR, color_map, stats


def statistics(roi, labels, other):
    hits = dict(edges=0, support_only=0, anchor_only=0, other_only=0, multiple_causes=0)
    for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:, :], np.s_[:-1, :])):
        inside = roi[a] & roi[b]
        changes = np.stack(((other[a] >= 0) != (other[b] >= 0),
                            labels[a] != labels[b],
                            (other[a] >= 0) & (other[b] >= 0) & (other[a] != other[b])))
        n = changes.sum(axis=0)
        hits["edges"] += int((inside & (n > 0)).sum())
        for i, label in enumerate(("support_only", "anchor_only", "other_only")):
            hits[label] += int((inside & changes[i] & (n == 1)).sum())
        hits["multiple_causes"] += int((inside & (n > 1)).sum())
    return hits


def evaluate(args):
    sys.path.insert(0, str(args.grouping_code.resolve()))
    from grouping import Frame, Graph

    library = args.policy / "graph.so"
    config = args.policy / "config.json"
    parameters = json.loads(config.read_text())["graph"]["rgbd"]["64"]
    manifest = json.loads(args.manifest.read_text())
    inputs, provenance = vp1.read_views(manifest, args.grouping.resolve())
    if [v["id"] for v in inputs[:1]] != ["delivery_DSC_0702"] or len(inputs) != 2:
        raise ValueError("Use the two-frame corridor VP0 selection anchored at 0702")
    if provenance["graph_sha256"] != vp0.sha256(library) or provenance["config_sha256"] != vp0.sha256(config):
        raise ValueError("The graph policy must be identical to the cached RGB+D run")
    shape = inputs[0]["depth"].shape
    region = Image.new("1", shape[::-1])
    ImageDraw.Draw(region).polygon(FLOOR, fill=1)
    roi = np.asarray(region)
    labeled = {"rgbd": [], "depth_only": []}
    for view, entry in zip(inputs, manifest["views"]):
        graph = Graph(library, Frame(Path(entry["prediction"]).parent))
        rgbd = graph.run("rgbd", *parameters).ravel()
        np.testing.assert_array_equal(rgbd, view["labels"])
        labeled["rgbd"].append(view)
        depth_only = graph.run("d", *parameters).ravel()
        labeled["depth_only"].append({**view, "labels": depth_only})

    pair = {}
    maps = {}
    original = None
    for label, views in labeled.items():
        pieces, _, relations, counts, _ = vp1.make_pieces(views, .05, intersection=args.intersection)
        if args.intersection == "footprint":
            prefix = "v1_projected_to_v0"
            a = relations[prefix+"_target_pixel"]
            b = relations[prefix+"_source_pixel"]
            shifted = relations[prefix+"_native_patch_label"].ravel()
            correspondence = counts[prefix]
        else:
            a, b = relations["v0_v1_pixel_a"], relations["v0_v1_pixel_b"]
            shifted = np.full(np.prod(shape), -1, np.int32)
            shifted[a] = views[1]["labels"][b]
            correspondence = counts["v0_v1"]
        if original is None:
            original = a.copy(), b.copy()
        else:
            same_pairs = np.array_equal(a,original[0]) and np.array_equal(b,original[1])
            if args.intersection == "point" and not same_pairs:
                raise ValueError("Point correspondences changed")
        anchor = views[0]["labels"].reshape(shape)
        supported = shifted.reshape(shape) >= 0
        floor = pieces[0].reshape(shape)
        maps[label] = (anchor, floor)
        pair[label] = {"native": stats(anchor, roi), "pieces": stats(floor, roi),
                       "shared": stats(floor, roi & supported),
                       "single": stats(floor, roi & ~supported),
                       "internal_floor_edges": statistics(roi, anchor, shifted.reshape(shape)),
                       "correspondence":correspondence}
    a,b = original
    luma = np.array([.2126,.7152,.0722])
    ya = inputs[0]["rgb"].reshape(-1,3)[a] @ luma
    yb = inputs[1]["rgb"].reshape(-1,3)[b] @ luma
    matched_floor = roi.ravel()[a]
    difference = (yb-ya)[matched_floor]
    median = float(np.median(difference))
    residual = abs(difference-median)
    result = {"stage":"VP3","status":"passed","anchor":inputs[0]["id"],"other":inputs[1]["id"],
              "comparison":pair,"matched_floor_pixels":int(matched_floor.sum()),
              "floor_roi_pixels":int(roi.sum()),"same_pixel_correspondences":same_pairs, "intersection":args.intersection,
              "luma_sample_unit":"RGB+D matched source sample",
              "luma_median_shift_8bit":median,
              "luma_median_centered_abs_p50_p90_p95_8bit":np.percentile(residual,[50,90,95]).tolist(),
              "luma_diagnostic":"Paired projected RGB; subtract one median brightness shift. Cannot isolate reflection from exposure or misalignment.",
              "provenance":{str(p):vp0.sha256(p) for p in (args.manifest,args.grouping/"summary.json",library,
                             config,args.grouping_code/"grouping.py",Path(__file__))}}
    return result, maps, roi, inputs[0]["rgb"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intersection", choices=("footprint", "point"), default="point")
    for option in ("manifest","grouping","policy","grouping-code","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args=parser.parse_args()
    result,maps,roi,rgb=evaluate(args)
    args.out.mkdir(parents=True,exist_ok=False)
    crop=(65,220,624,416)
    w,h=crop[2]-crop[0],crop[3]-crop[1]
    panel=Image.new("RGB",(2*w,2*(h+24)),"white")
    draw=ImageDraw.Draw(panel)
    for row,(mode, grids) in enumerate(maps.items()):
        for col,(kind, image) in enumerate(zip(("native","B4 pieces"),grids)):
            draw.text((col*w+7,row*(h+24)+5),f"{mode} | {kind}",fill="black")
            panel.paste(Image.fromarray(color_map(rgb,image,roi)).crop(crop),(col*w,row*(h+24)+24))
    panel.save(args.out/"comparison.png")
    vp0.write_json(args.out/"manifest.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
