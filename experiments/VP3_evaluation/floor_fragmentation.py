"""Compare patch fragmentation on the same hand-marked floor pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP0_data.prepare_holdout import cameras


ANCHOR = "delivery_DSC_0702"
FLOOR = [(95,402),(596,402),(580,274),(495,238),(356,239),(236,288)]
SMALL = 25


def read_grid(run, shape):
    manifest = json.loads((run/"manifest.json").read_text())
    if manifest["status"] != "passed" or manifest["anchor_order"][0] != ANCHOR:
        raise ValueError(f"Expected a passed patch store anchored at {ANCHOR}")
    for key in ("points.npz","observations.npz","pieces.npz"):
        if vp0.sha256(run/key) != manifest["output_sha256"][key]:
            raise ValueError(f"Changed patch data: {key}")
    with np.load(run/"points.npz") as p, np.load(run/"observations.npz") as o, np.load(run/"pieces.npz") as parts:
        anchor = p["source_frame"] == 0
        idx = p["source_pixel"][anchor]
        piece_at_point = np.repeat(o["piece_id"],o["count"])[anchor]
        labels, pieces = (np.full(np.prod(shape),-1,np.int32) for _ in range(2))
        labels[idx] = p["local_patch_id"][anchor]
        pieces[idx] = piece_at_point
        shared = np.zeros(np.prod(shape),bool)
        shared[idx] = parts["candidate_count"][piece_at_point] > 1
    return labels.reshape(shape),pieces.reshape(shape),shared.reshape(shape),manifest


def stats(labels, mask):
    ids, count=np.unique(labels[mask],return_counts=True)
    if not len(ids):
        return {"pieces":0,"pixels":0,"median_piece_pixels":None,
                "pieces_under_25":0,"pixels_in_pieces_under_25":0.}
    return {"pieces":len(ids),"pixels":int(count.sum()),"median_piece_pixels":float(np.median(count)),
            "pieces_under_25":int((count<SMALL).sum()),
            "pixels_in_pieces_under_25":float(count[count<SMALL].sum()/count.sum()),
            "largest_piece_fraction":float(count.max()/count.sum())}


def color_map(rgb,labels,roi):
    shown=np.rint(rgb*.35).astype(np.uint8)
    ids=labels[roi].astype(np.uint32)
    code=(ids+1)*np.uint32(0x9e3779)
    shown[roi]=np.column_stack((code>>16,code>>8,code)).astype(np.uint8)
    return shown


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("near","wide","observation","calibration","out"):
        parser.add_argument("--"+flag,required=True,type=Path)
    args=parser.parse_args()
    rgb,*_=vp0.load_prediction(args.observation)
    shape=rgb.shape[:2]
    if shape!=(416,624):
        raise ValueError("Floor ROI was defined for corridor 0702 at 624x416")
    stencil=Image.new("1",shape[::-1])
    ImageDraw.Draw(stencil).polygon(FLOOR,fill=1)
    roi=np.asarray(stencil)
    native,near,nshared,nmeta=read_grid(args.near,shape)
    other_native,wide,wshared,wmeta=read_grid(args.wide,shape)
    np.testing.assert_array_equal(native,other_native)
    if (native[roi]<0).any() or (near[roi]<0).any() or (wide[roi]<0).any():
        raise RuntimeError("Floor ROI contains unassigned pixels")
    reference_hash=vp0.sha256(args.observation)
    for m in (nmeta,wmeta):
        vp0_path=Path(m["vp0_manifest"])
        if vp0.sha256(vp0_path)!=m["vp0_manifest_sha256"]:
            raise RuntimeError("Upstream manifest changed")
        origin=json.loads(vp0_path.read_text())["views"][0]
        if origin["id"]!=ANCHOR or origin["prediction_sha256"]!=reference_hash:
            raise RuntimeError("Patch store used different anchor data")
    poses,files=cameras(args.calibration)

    def separation(other):
        key="DSC_"+other.split("_")[-1]+".JPG"
        a,b=poses["DSC_0702.JPG"],poses[key]
        center_dist=np.linalg.norm(np.array(a["center"])-b["center"])
        fwd_a,fwd_b=np.array(a["world_to_camera"])[2,:3],np.array(b["world_to_camera"])[2,:3]
        return {"center_distance_calibration_units":float(center_dist),
                "view_axis_angle_deg":float(np.rad2deg(np.arccos(np.clip(fwd_a@fwd_b,-1,1))))}

    def pair_result(labels,shared,meta):
        other=meta["anchor_order"][1]
        return {"other_frame":other,**separation(other),"all":stats(labels,roi),
                "shared_fraction":float(shared[roi].mean()),
                "shared":stats(labels,roi & shared),"single":stats(labels,roi & ~shared)}

    args.out.mkdir(parents=True,exist_ok=False)
    base=Image.fromarray(rgb.copy())
    ImageDraw.Draw(base).line(FLOOR+[FLOOR[0]],fill="yellow",width=3)
    images=[("RGB | floor ROI",base),
            ("Native RGB+D patch",Image.fromarray(color_map(rgb,native,roi))),
            ("Near | 0701 + 0702",Image.fromarray(color_map(rgb,near,roi))),
            ("Wide | 0699 + 0702",Image.fromarray(color_map(rgb,wide,roi)))]
    crop=(65,220,624,416)
    w,h=crop[2]-crop[0],crop[3]-crop[1]
    sheet=Image.new("RGB",(2*w,2*(h+24)),"white")
    pen=ImageDraw.Draw(sheet)
    for i,(label,im) in enumerate(images):
        x,y=(i%2)*w,(i//2)*(h+24)
        pen.text((x+8,y+5),label,fill="black")
        sheet.paste(im.crop(crop),(x,y+24))
    sheet.save(args.out/"comparison.png")

    result={"stage":"VP3","status":"passed","anchor":ANCHOR,"floor_roi_polygon":FLOOR,
            "floor_roi_pixels":int(roi.sum()),"small_threshold_pixels":SMALL,
            "source_native":stats(native,roi),"near":pair_result(near,nshared,nmeta),
            "wide":pair_result(wide,wshared,wmeta),
            "provenance":{str(p):vp0.sha256(p) for p in [args.near/"manifest.json",
                          args.wide/"manifest.json",args.observation,*files,Path(__file__)]}}
    vp0.write_json(args.out/"manifest.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
