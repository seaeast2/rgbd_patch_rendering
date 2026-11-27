"""Compare C++ back-face culling before and after a forward move and 180-degree turn."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches
from experiments.VP4_cpp_renderer.verify import export_scene


def load_render(file, shape, num_pieces):
    n = int(np.prod(shape))
    with file.open("rb") as stream:
        chosen = np.fromfile(stream, "<i4", num_pieces)
        winner = np.fromfile(stream, "<i4", n).reshape(shape)
        depth = np.fromfile(stream, "<f4", n).reshape(shape)
        rgb = np.fromfile(stream, "u1", n*3).reshape(*shape,3)
        if len(chosen) != num_pieces or stream.read(1):
            raise ValueError(f"Unexpected C++ output size: {file}")
    np.testing.assert_array_equal(np.isfinite(depth), winner>=0)
    return chosen,winner,rgb


def turned_path(base, forward_baselines):
    start = base["frames"][len(base["frames"])//2]
    span = np.linalg.norm(np.array(base["frames"][-1]["center"])-base["frames"][0]["center"])
    if span<=0:
        raise ValueError("Need two distinct camera centers")
    displacement = forward_baselines*span
    start_center = np.array(start["center"])
    rotation = np.array(start["world_to_camera"])[:,:3]
    far = start_center+rotation[2]*displacement
    # Rotate around camera Y without changing the position or intrinsics.
    reverse = np.diag([-1.,1.,-1.])@rotation
    np.testing.assert_array_equal(reverse[2],-rotation[2])
    frames = []
    for i,(label,c,r) in enumerate((("start",start_center,rotation),
                                   ("far_forward",far,rotation),("far_turned_back",far,reverse))):
        frames.append({"index":i,"label":label,"center":c.tolist(),"K":start["K"],
                       "world_to_camera":np.column_stack((r,-r@c)).tolist()})
    return {**base,"frames":frames},float(displacement)


def describe(chosen, winner, observation_at, normal_valid, back):
    valid = winner>=0
    obs_ids = observation_at[winner[valid]]
    used = chosen[chosen>=0]
    return {"coverage":float(valid.mean()),"selected_observations":len(used),
            "selected_backface_observations":int(back[used].sum()),
            "winning_backface_pixels":int(back[obs_ids].sum()),
            "winning_backface_observations":len(np.unique(obs_ids[back[obs_ids]])),
            "winning_pixels_with_unknown_normal":int((~normal_valid[obs_ids]).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary","patches","path","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--forward-baselines",type=float,default=24.)
    args=parser.parse_args()
    if not np.isfinite(args.forward_baselines) or args.forward_baselines <= 0:
        parser.error("--forward-baselines must be positive")
    p_manifest=args.patches/"manifest.json"
    m=json.loads(p_manifest.read_text())
    vp0_file=Path(m["vp0_manifest"])
    if vp0.sha256(vp0_file)!=m["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest changed")
    source=json.loads(vp0_file.read_text())
    path,path_hash=vp0.checked_camera_path(args.path,source)
    poses,distance=turned_path(path,args.forward_baselines)
    points,obs,pieces=render_patches.checked_tables(args.patches,m)
    num_pieces=len(pieces["piece_id"])
    observation_at=np.repeat(np.arange(len(obs["count"])),obs["count"])
    shape=tuple(poses["grid_hw"])
    args.out.mkdir(parents=True,exist_ok=False)
    scene=args.out/"turn.scene"
    vp0.write_json(args.out/"camera_path.json",poses)
    export_scene(scene,poses,points,obs,num_pieces,np.array([v["center"] for v in source["views"]]),False)
    folders={}
    for label in ("normals_on","normals_off"):
        dir_=args.out/("VP4_"+label)
        dir_.mkdir()
        folders[label]=dir_
        flags=["--no-normals"] if label=="normals_off" else []
        subprocess.run([args.binary.resolve(),scene,"validate",dir_/"buffer",*flags],check=True)

    h,w=shape
    panel=Image.new("RGB",(3*w,3*(h+26)),"white")
    metrics={}
    for i,pose in enumerate(poses["frames"]):
        c=np.array(pose["center"])
        back=obs["normal_valid"] & (np.sum(obs["normal"]*(c-obs["center"]),axis=1)<0)
        rendered={}
        row={}
        for label,folder in folders.items():
            chosen,winner,rgb=load_render(folder/f"buffer_{i}.bin",shape,num_pieces)
            rendered[label]=(winner,rgb)
            row[label]=describe(chosen,winner,observation_at,obs["normal_valid"],back)
            Image.fromarray(rgb).save(folder/f"{i:02d}.png")
        for k in ("selected_backface_observations","winning_backface_pixels"):
            if row["normals_on"][k] != 0:
                raise RuntimeError(f"Back-face culling failed at {pose['label']}: {k}")
        w_off,rgb_off=rendered["normals_off"]
        w_on,rgb_on=rendered["normals_on"]
        observed_back=(w_off>=0)&back[observation_at[w_off]]
        row["changed_winners"]=int((w_off!=w_on).sum())
        row["off_backface_pixels_that_became_empty"]=int((observed_back & (w_on<0)).sum())
        row["off_backface_pixels_replaced_by_other_observations"]=int((observed_back & (w_on>=0)).sum())
        highlighted=np.rint(rgb_off*.35).astype(np.uint8)
        highlighted[observed_back]=[244,30,124]
        exact=[rgb_off,rgb_on,highlighted]
        comparison=Image.new("RGB",(3*w,h+26),"white")
        text=ImageDraw.Draw(comparison)
        for j,(image,title) in enumerate(zip(exact,("Normals OFF","Normals ON","Pink = OFF back-face winners"))):
            comparison.paste(Image.fromarray(image),(j*w,26))
            text.text((j*w+8,7),f"{pose['label']} | {title}",fill="black")
        comparison.save(args.out/f"{pose['label']}_comparison.png")
        panel.paste(comparison,(0,i*(h+26)))
        metrics[pose["label"]]=row
    if metrics["far_turned_back"]["normals_off"]["winning_backface_pixels"]==0:
        raise RuntimeError("Turned scene did not exercise visible back faces")
    panel.save(args.out/"all_poses.png")
    vp0.write_json(args.out/"manifest.json",{"stage":"VP4","status":"passed",
        "same_camera_for_normals_on_off":True,"forward_camera_separations":args.forward_baselines,
        "forward_distance_prediction_world_units":distance,"turn_yaw_degrees":180,
        "normal_policy":"C++ B4 valid observation normals; dot(normal,camera-center)<0 suppresses observation",
        "metrics":metrics,"base_camera_path_sha256":path_hash,
        "patch_manifest_sha256":vp0.sha256(p_manifest),"scene_sha256":vp0.sha256(scene),
        "renderer_sha256":vp0.sha256(args.binary),"code_sha256":vp0.sha256(__file__)})
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
