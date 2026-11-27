"""Build predefined side-step/rotation and out-of-support camera paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.VP0_data import freeze_manifest as vp0


PROFILES={"side_step":(.25,12.),"outside_support":(1.5,35.)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    variant=parser.add_mutually_exclusive_group(required=True)
    variant.add_argument("--profile",choices=(*PROFILES,"forward"))
    variant.add_argument("--from-camera",type=Path)
    parser.add_argument("--forward-baselines",type=float,default=6.)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base_path=args.base/"camera_path.json"
    base_manifest=json.loads((args.base/"manifest.json").read_text())
    base,digest=vp0.checked_camera_path(base_path,base_manifest)
    frames=base["frames"]
    if args.from_camera:
        saved=json.loads(args.from_camera.read_text())
        center,k,e=(np.array(saved[name],dtype=float) for name in
                    ("center","K","world_to_camera"))
        if (center.shape!=(3,) or k.shape!=(3,3) or e.shape!=(3,4)
                or not all(np.isfinite(a).all() for a in (center,k,e))
                or not np.allclose(vp0.center(e),center) or not np.allclose(e[:,:3]@e[:,:3].T,np.eye(3),atol=1e-6)):
            raise ValueError("Invalid saved viewer camera")
        args.out.mkdir(parents=True,exist_ok=False)
        dest=args.out/"camera_path.json"
        vp0.write_json(dest,{**base,"frames":[{"index":0,"alpha":0.5,"center":center.tolist(),
            "K":k.tolist(),"world_to_camera":e.tolist()}],"stress_profile":"saved_viewer_camera"})
        vp0.write_json(args.out/"manifest.json",{"stage":"VP0","status":"passed",
            "base_camera_path_sha256":digest,"camera_path_sha256":vp0.sha256(dest),
            "saved_camera_sha256":vp0.sha256(args.from_camera),"profile":"saved_viewer_camera",
            "code_sha256":vp0.sha256(__file__),"environment":vp0.runtime()})
        return
    span=np.linalg.norm(np.array(frames[0]["center"])-frames[-1]["center"])
    if span<=0:
        raise ValueError("Need a translated base path")
    if args.profile=="forward":
        if not np.isfinite(args.forward_baselines) or args.forward_baselines<=0:
            parser.error("--forward-baselines must be positive and finite")
        midpoint=frames[len(frames)//2]
        rotation=np.array(midpoint["world_to_camera"])[:,:3]
        start=np.array(midpoint["center"])
        distance=args.forward_baselines*span
        positions=[]
        for frame in frames:
            center=start+frame["alpha"]*distance*rotation[2]
            positions.append({**midpoint,"index":frame["index"],"alpha":frame["alpha"],
                              "center":center.tolist(),
                              "world_to_camera":np.column_stack((rotation,-rotation@center)).tolist()})
        args.out.mkdir(parents=True,exist_ok=False)
        dest=args.out/"camera_path.json"
        vp0.write_json(dest,{**base,"frames":positions,"stress_profile":"forward"})
        vp0.write_json(args.out/"manifest.json",{"stage":"VP0","status":"passed",
            "base_camera_path_sha256":digest,"camera_path_sha256":vp0.sha256(dest),
            "code_sha256":vp0.sha256(__file__),"environment":vp0.runtime(),"profile":"forward",
            "start_frame_index":midpoint["index"],"travel_prediction_world_units":distance,
            "forward_baselines":args.forward_baselines,"world_forward":rotation[2].tolist(),
            "intended_scope":"forward view coverage demonstration"})
        return
    fraction,angle=PROFILES[args.profile]
    positions=[]
    for frame in frames:
        alpha=frame["alpha"]
        ramp=np.sin(np.pi*alpha) if args.profile=="side_step" else alpha
        center=np.array(frame["center"])
        r=np.array(frame["world_to_camera"])[:,:3]
        center=center+r[0]*span*fraction*ramp
        r=Rotation.from_rotvec([0,np.deg2rad(angle*ramp),0]).as_matrix()@r
        positions.append({**frame,"center":center.tolist(),"world_to_camera":np.column_stack((r,-r@center)).tolist()})
    args.out.mkdir(parents=True,exist_ok=False)
    dest=args.out/"camera_path.json"
    vp0.write_json(dest,{**base,"frames":positions,"stress_profile":args.profile})
    vp0.write_json(args.out/"manifest.json",{"stage":"VP0","status":"passed",
        "base_camera_path_sha256":digest,"camera_path_sha256":vp0.sha256(dest),
        "code_sha256":vp0.sha256(__file__),"environment":vp0.runtime(),
        "profile":args.profile,"max_offset_relative_to_baseline":fraction,"max_yaw_degrees":angle,
        "intended_scope":"stress only, separate from fixed-path quality results"})


if __name__=="__main__":
    main()
