"""Inspect patch identity from elevated cameras above a recorded corridor pose."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches
from experiments.VP2_render.render import raster_footprint
from experiments.VP3_evaluation.floor_fragmentation import FLOOR
from experiments.VP4_cpp_renderer.normal_turn_test import load_render
from experiments.VP4_cpp_renderer.verify import export_scene


PITCH_DEGREES = (30, 55, 80, 90)


def floor_frame(view):
    rgb, depth, _, e = vp0.load_prediction(view["prediction"])
    xyz, ids, _ = vp0.unproject(depth,np.array(view["K"]),e)
    size = rgb.shape[:2]
    if size != (416,624) or view["id"] != "delivery_DSC_0702":
        raise ValueError("The floor polygon is defined for the corridor 0702 image")
    roi=Image.new("1",size[::-1])
    ImageDraw.Draw(roi).polygon(FLOOR,fill=1)
    floor=xyz[np.asarray(roi).ravel()[ids]]
    anchor=np.array(view["center"])
    center=floor.mean(axis=0)
    _,axes=np.linalg.eigh(np.cov(floor.T))
    up=axes[:,0]
    if up@(anchor-center)<0:
        up=-up
    clearance=float((anchor-center)@up)
    if clearance<=0:
        raise ValueError("Expected the source camera above the fitted floor")
    error=floor@up-center@up
    return up,clearance,float(np.sqrt(np.mean(error**2)))


def pose_sequence(path, view, up, clearance):
    source_r=np.array(view["world_to_camera"])[:,:3]
    anchor=np.array(view["center"])
    raised=anchor+clearance*up
    forward=source_r[2]-(source_r[2]@up)*up
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,up)
    poses=[{"index":0,"label":"Captured 0702","center":anchor.tolist(),"K":view["K"],
            "world_to_camera":view["world_to_camera"]}]
    for i,pitch in enumerate(PITCH_DEGREES,1):
        angle=np.deg2rad(pitch)
        look=np.cos(angle)*forward-np.sin(angle)*up
        down=np.cross(look,right)
        r=np.stack((right,down,look))
        np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(r),1,atol=1e-12)
        poses.append({"index":i,"label":f"Above 0702 | {pitch} deg down","pitch_degrees":pitch,
                      "center":raised.tolist(),"K":view["K"],
                      "world_to_camera":np.column_stack((r,-r@raised)).tolist()})
    np.testing.assert_allclose(np.array(poses[-1]["world_to_camera"])[2,:3],-up,atol=1e-12)
    return {**path,"frames":poses}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("binary","patches","path","out"):
        parser.add_argument("--"+opt,type=Path,required=True)
    args=parser.parse_args()
    p_manifest=args.patches/"manifest.json"
    m=json.loads(p_manifest.read_text())
    vp0_file=Path(m["vp0_manifest"])
    if vp0.sha256(vp0_file)!=m["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest changed")
    source=json.loads(vp0_file.read_text())
    path,digest=vp0.checked_camera_path(args.path,source)
    view=source["views"][-1]
    if vp0.sha256(view["prediction"])!=view["prediction_sha256"]:
        raise ValueError("Source prediction changed")
    up,clearance,error=floor_frame(view)
    poses=pose_sequence(path,view,up,clearance)
    points,observations,pieces=render_patches.checked_tables(args.patches,m)
    point_piece=np.repeat(observations["piece_id"],observations["count"])
    count=len(pieces["piece_id"])
    shape=tuple(path["grid_hw"])
    args.out.mkdir(parents=True,exist_ok=False)
    dest=args.out/"camera_path.json"
    vp0.write_json(dest,poses)
    scene=args.out/"overhead.scene"
    export_scene(scene,poses,points,observations,count,np.array([v["center"] for v in source["views"]]),False)
    prefix=args.out/"b4"
    subprocess.run([args.binary.resolve(),scene,"validate",prefix],check=True)
    no_normals=args.out/"VP4_normals_off"
    no_normals.mkdir()
    subprocess.run([args.binary.resolve(),scene,"validate",no_normals/"b4","--no-normals"],check=True)
    h,w=shape
    gallery=Image.new("RGB",(2*w,len(poses["frames"])*(h+24)),"white")
    metrics=[]
    origin=None
    for pose in poses["frames"]:
        i=pose["index"]
        _,winner,rgb=load_render(args.out/f"b4_{i}.bin",shape,count)
        _,unculled,_=load_render(no_normals/f"b4_{i}.bin",shape,count)
        projected,_,_=vp0.project(points["world_xyz"].astype(float),np.array(pose["K"]),
                                    np.array(pose["world_to_camera"]))
        _,all_pixels=raster_footprint(projected,shape,"nearest")
        valid=winner>=0
        ids=point_piece[winner[valid]].astype(np.uint32)
        visible=np.unique(ids)
        if origin is None:
            origin=visible
        coverage=float(valid.mean())
        code=(ids+1)*np.uint32(0x9e3779)
        color=np.zeros((*shape,3),np.uint8)
        color[valid]=np.column_stack((code>>16,code>>8,code)).astype(np.uint8)
        panel=Image.new("RGB",(2*w,h+24),"white")
        text=ImageDraw.Draw(panel)
        panel.paste(Image.fromarray(rgb),(0,24))
        panel.paste(Image.fromarray(color),(w,24))
        text.text((8,5),f"{pose['label']} | B4 RGB | coverage {coverage:.1%}",fill="black")
        text.text((w+8,5),f"Common patch colors | {len(visible):,} visible pieces",fill="black")
        panel.save(args.out/f"frame_{i:02d}.png")
        gallery.paste(panel,(0,i*(h+24)))
        metrics.append({"frame":i,"pitch_degrees":pose.get("pitch_degrees"),
                        "coverage":coverage,"visible_common_pieces":len(visible),
                        "visible_pieces_also_seen_from_0702":len(np.intersect1d(origin,visible)),
                        "coverage_normals_off":float((unculled>=0).mean()),
                        "coverage_all_input_samples_before_patch_selection":len(np.unique(all_pixels))/int(np.prod(shape))})
    if metrics[0]["coverage"]!=1:
        raise RuntimeError("Expected a complete source frame")
    gallery.save(args.out/"comparison.png")
    vp0.write_json(args.out/"manifest.json",{"stage":"VP4","status":"passed","method":"C++ B4, BVH, normals enabled",
        "elevation_world_units":clearance,"estimated_0702_floor_clearance_world_units":clearance,
        "fitted_floor_normal":up.tolist(),"floor_fit_rmse_world_units":error,"floor_roi_polygon":FLOOR,
        "metrics":metrics,"has_ground_truth_for_elevated_views":False,
        "source_path_sha256":digest,"camera_path_sha256":vp0.sha256(dest),
        "patch_manifest_sha256":vp0.sha256(p_manifest),"renderer_sha256":vp0.sha256(args.binary),
        "code_sha256":vp0.sha256(__file__)})
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
