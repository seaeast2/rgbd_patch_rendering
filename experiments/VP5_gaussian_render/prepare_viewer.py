"""Export a native patch scene and matching initial Gaussians for the viewport."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches
from experiments.VP4_cpp_renderer.verify import export_scene
from experiments.VP5_gaussian_render.gaussian_geometry import gaussian_arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("patches","path","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--alternate-path-manifest",type=Path)
    parser.add_argument("--scale",type=float,default=1.5,help="Multiplier on tangent-plane Gaussian scales")
    parser.add_argument("--footprint",choices=("source-pixel","uniform"),default="source-pixel",
                        help="Adjust tangent scales for the source pixel's angle to the patch")
    args=parser.parse_args()
    if not np.isfinite(args.scale) or args.scale<=0:
        parser.error("--scale must be positive and finite")
    patch_file=args.patches/"manifest.json"
    metadata=json.loads(patch_file.read_text())
    vp0_file=Path(metadata["vp0_manifest"])
    if vp0.sha256(vp0_file)!=metadata["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest changed")
    source=json.loads(vp0_file.read_text())
    path,digest=vp0.checked_camera_path(args.path,source,args.alternate_path_manifest)
    points,obs,pieces=render_patches.checked_tables(args.patches,metadata)
    views=source["views"]
    arrays=gaussian_arrays(points,obs,views,scale=args.scale,source_footprint=args.footprint=="source-pixel")
    args.out.mkdir(parents=True,exist_ok=False)
    scene=args.out/"B4.scene"
    export_scene(scene,path,points,obs,len(pieces["piece_id"]),np.array([v["center"] for v in views]),False)
    scene_hash=vp0.sha256(scene)
    bundle=args.out/"gaussians.npz"
    fields=("means","quats","scales","opacity","rgb")
    np.savez(bundle,**{k:np.asarray(v,np.float32) for k,v in zip(fields,arrays)},
             observation_counts=obs["count"].astype(np.int64),piece_id=obs["piece_id"].astype(np.int64),
             width=path["grid_hw"][1],height=path["grid_hw"][0],piece_count=len(pieces["piece_id"]),
             scene_sha256=scene_hash)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP5","status":"prepared","camera_path_sha256":digest,
        "patch_manifest_sha256":vp0.sha256(patch_file),"scene_sha256":scene_hash,
        "bundle_sha256":vp0.sha256(bundle),"tangent_scale_multiplier":args.scale,"footprint":args.footprint,
        "geometry_code_sha256":vp0.sha256(gaussian_arrays.__code__.co_filename),
        "code_sha256":vp0.sha256(__file__)})


if __name__=="__main__":
    main()
