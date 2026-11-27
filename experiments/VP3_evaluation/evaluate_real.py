"""Compare renders with held-out RGB on the calibrated raster."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rendered", type=Path, action="append", required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.references.read_text())
    if reference["status"] != "passed_real_holdout":
        raise ValueError("Expected a passing calibrated holdout")
    roots, dependencies = {}, {}
    for root in args.rendered:
        manifest_path = root/"manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "passed" or manifest["camera_path_sha256"] != reference["camera_path_sha256"]:
            raise ValueError(f"Wrong camera path in {root}")
        dependencies[str(manifest_path)] = vp0.sha256(manifest_path)
        for method in manifest["methods"]:
            if method in roots:
                raise ValueError(f"Duplicate {method}")
            roots[method] = root/f"VP2_{method}"
    if set(roots) != {f"B{i}" for i in range(6)}:
        raise ValueError("The holdout comparison requires B0 through B5")

    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    for index, target in enumerate(reference["targets"]):
        stem = f"{index:03d}"
        path = args.references.parent/"VP0_gt"/f"{stem}.png"
        if vp0.sha256(path) != target["rgb_sha256"]:
            raise ValueError("Changed evaluation RGB")
        with Image.open(path) as image:
            ground_truth = np.array(image)
        renders, masks = {}, {}
        for method, folder in roots.items():
            with Image.open(folder/"VP2_rgb"/f"{stem}.png") as image:
                renders[method] = np.array(image)
            with np.load(folder/"VP2_buffers"/f"{stem}.npz",allow_pickle=False) as data:
                masks[method] = data["valid"]
            if renders[method].shape != ground_truth.shape or masks[method].shape != ground_truth.shape[:2]:
                raise ValueError("Evaluation and rendered raster differ")
        common = np.logical_and.reduce(list(masks.values()))
        if not common.any():
            raise RuntimeError("No jointly valid evaluation region")
        panel = Image.new("RGB",(4*312,2*232),"white")
        draw = ImageDraw.Draw(panel)
        for i,(label,image) in enumerate([("GT RGB",ground_truth),*sorted(renders.items())]):
            x,y=(i%4)*312,(i//4)*232
            draw.text((x+6,y+5),label if i==0 else f"{label} | coverage {masks[label].mean():.1%}",fill="black")
            panel.paste(Image.fromarray(image).resize((312,208)),(x,y+24))
        panel.save(out/f"comparison_{stem}.png")
        Image.fromarray(common.astype(np.uint8)*255).save(out/f"common_{stem}.png")
        for method in sorted(roots):
            error = abs(renders[method].astype(np.float64)-ground_truth)
            mse = float((error[common]**2).mean())
            error[~masks[method]]=255
            rows.append({"target":target["id"],"method":method,"coverage":float(masks[method].mean()),
                "common_all_methods_fraction":float(common.mean()),"common_mae":float(error[common].mean()),
                "common_psnr_db":float(10*np.log10(255**2/mse)) if mse else None,
                "full_roi_mae_missing_penalty":float(error.mean())})
    with (out/"metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    vp0.write_json(out/"summary.json",rows)
    vp0.write_json(out/"manifest.json",{"stage":"VP3","status":"passed","target_kind":"calibrated RGB",
        "score_basis":{"psnr_mae":"all-method mask intersection on 8-bit RGB",
                       "full_roi_mae":"full raster, 255 per missing channel"},
        "reference_manifest_sha256":vp0.sha256(args.references),"render_manifest_sha256":dependencies,
        "camera_path_sha256":reference["camera_path_sha256"],"code_sha256":vp0.sha256(__file__),
        "environment":vp0.runtime()})
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
