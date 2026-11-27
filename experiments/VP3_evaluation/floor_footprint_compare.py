"""Compare point-hit and native-footprint intersections on the same floor ROI."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP3_evaluation.floor_fragmentation import FLOOR,read_grid,stats,color_map


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("point","footprint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    manifests=[r/"manifest.json" for r in (args.point,args.footprint)]
    meta=[json.loads(p.read_text()) for p in manifests]
    if meta[0]["vp0_manifest_sha256"]!=meta[1]["vp0_manifest_sha256"]:
        raise ValueError("Both runs must use the same upstream camera manifest")
    upstream=Path(meta[0]["vp0_manifest"])
    if vp0.sha256(upstream)!=meta[0]["vp0_manifest_sha256"]:
        raise ValueError("Upstream manifest changed")
    src=json.loads(upstream.read_text())["views"][0]
    rgb,*_=vp0.load_prediction(src["prediction"])
    shape=rgb.shape[:2]
    native,old,shared_old,_=read_grid(args.point,shape)
    native_again,new,shared_new,_=read_grid(args.footprint,shape)
    np.testing.assert_array_equal(native,native_again)
    relations=args.footprint/"relations.npz"
    if vp0.sha256(relations)!=meta[1]["output_sha256"]["relations.npz"]:
        raise ValueError("Footprint labels changed")
    with np.load(relations,allow_pickle=False) as z:
        projected=z["v1_projected_to_v0_native_patch_label"]
    roi=Image.new("1",shape[::-1])
    ImageDraw.Draw(roi).polygon(FLOOR,fill=1)
    mask=np.asarray(roi)
    assert (old[mask]>=0).all() and (new[mask]>=0).all()
    images=[("0702 native patches",native,mask),("Other native patch footprints on 0702",projected,mask),
            ("Previous point-hit intersection",old,mask),("New native-footprint intersection",new,mask)]
    crop=(65,220,624,416)
    w,h=crop[2]-crop[0],crop[3]-crop[1]
    panel=Image.new("RGB",(2*w,2*(h+24)),"white")
    draw=ImageDraw.Draw(panel)
    for i,(title,info,zone) in enumerate(images):
        x,y=(i%2)*w,(i//2)*(h+24)
        draw.text((x+8,y+6),title,fill="black")
        panel.paste(Image.fromarray(color_map(rgb,info,zone & (info>=0))).crop(crop),(x,y+24))
    args.out.mkdir(parents=True,exist_ok=False)
    panel.save(args.out/"comparison.png")
    result={"stage":"VP3","status":"passed","source_ids":[v["id"] for v in json.loads(upstream.read_text())["views"]],
            "roi_pixels":int(mask.sum()),"native":stats(native,mask),
            "point":stats(old,mask),"footprint":stats(new,mask),
            "point_shared_piece_fraction":float(shared_old[mask].mean()),
            "footprint_shared_piece_fraction":float(shared_new[mask].mean()),
            "projected_native_support_fraction":float((projected[mask]>=0).mean()),
            "provenance":{str(p):vp0.sha256(p) for p in (*manifests,relations,Path(__file__))}}
    vp0.write_json(args.out/"manifest.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
