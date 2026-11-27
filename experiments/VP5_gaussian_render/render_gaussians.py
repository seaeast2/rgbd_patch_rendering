"""Rasterize fixed VP1 point Gaussians with exactly the saved B3 or B4 selection."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import gsplat
import numpy as np
from PIL import Image, ImageDraw
import torch

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as vp2
from experiments.VP5_gaussian_render.gaussian_geometry import gaussian_arrays


def tensor(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32)


def camera(frame):
    viewmat = np.eye(4)
    viewmat[:3] = frame["world_to_camera"]
    k = np.array(frame["K"], dtype=float)
    # gsplat evaluates pixels at (column+.5,row+.5); VP0 uses integer centers.
    k[:2, 2] += .5
    return tensor(viewmat[None]), tensor(k[None])


def rasterize(parameters, features, frame, shape):
    viewmat, intrinsics = camera(frame)
    h,w = shape
    return gsplat.rasterization(*parameters, features, viewmat, intrinsics, w, h,
         near_plane=vp0.NEAR, render_mode="RGB+ED", packed=True, eps2d=.3)


def witness():
    """Verify coordinate convention and depth with an isolated red Gaussian."""
    f = {"K":[[18,0,4],[0,18,4],[0,0,1]],"world_to_camera":np.eye(4)[:3].tolist()}
    params = tuple(map(tensor,([[0.,0.,2.]],[[1.,0.,0.,0.]],[[.14,.14,.14]],[.9])))
    out, alpha, _ = rasterize(params,tensor([[1.,0.,0.]]),f,(9,9))
    rgbz, opacity = out[0].cpu().numpy(),alpha[0,:,:,0].cpu().numpy()
    if (np.unravel_index(opacity.argmax(),opacity.shape)!=(4,4)
            or abs(opacity[4,4]-.9)>1e-4 or abs(rgbz[4,4,3]-2.)>1e-5
            or rgbz[4,4,1:3].any()):
        raise RuntimeError("Gaussian projection, opacity, or depth witness failed")


def synthetic_surfaces(reference, points):
    ids = []
    for view in reference["views"]:
        with np.load(view["prediction"],allow_pickle=False) as scene:
            ids.append(scene["surface_id"].ravel())
    labels = np.stack(ids)[points["source_frame"],points["source_pixel"]]
    return np.eye(int(labels.max())+1,dtype=np.float32)[labels]


def render_active(params, features, frame, shape, indices):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    ids = torch.as_tensor(indices,device="cuda",dtype=torch.long)
    rgbd, alpha, _ = rasterize(tuple(v[ids] for v in params),features[ids],frame,shape)
    end.record()
    torch.cuda.synchronize()
    return rgbd[0].cpu().numpy(),alpha[0,:,:,0].cpu().numpy(),start.elapsed_time(end)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("patches","path","point-render","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--evaluation-reference",type=Path)
    parser.add_argument("--method",choices=["B3","B4"],default="B4")
    parser.add_argument("--footprint",choices=("source-pixel","uniform"),default="uniform")
    parser.add_argument("--scale",type=float,default=1.)
    args=parser.parse_args()
    if not np.isfinite(args.scale) or args.scale<=0:
        parser.error("--scale must be positive and finite")
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the host GPU")
    patch_manifest = args.patches/"manifest.json"
    patch_meta = json.loads(patch_manifest.read_text())
    points,obs,pieces = vp2.checked_tables(args.patches,patch_meta)
    ref_render_manifest = args.point_render/"manifest.json"
    point_render = json.loads(ref_render_manifest.read_text())
    path_hash = vp0.sha256(args.path)
    if (point_render["status"]!="passed" or point_render["camera_path_sha256"]!=path_hash
            or point_render["patch_manifest_sha256"]!=vp0.sha256(patch_manifest)):
        raise ValueError("Point renderer used different patches or camera path")
    path = json.loads(args.path.read_text())
    shape = tuple(path["grid_hw"])
    views = json.loads((args.patches/"views.json").read_text())
    n_views = len(views)
    world,quats,scales,opacity,rgb = gaussian_arrays(
        points,obs,views,scale=args.scale,source_footprint=args.footprint=="source-pixel")
    params = tuple(map(tensor,(world,quats,scales,opacity)))
    extras = [np.eye(n_views,dtype=np.float32)[points["source_frame"]]]
    if args.evaluation_reference:
        reference = json.loads(args.evaluation_reference.read_text())
        if reference["status"]!="passed_synthetic_generation" or reference["camera_path_sha256"]!=path_hash:
            raise ValueError("Synthetic surface features require the same VP0 path")
        extras.append(synthetic_surfaces(reference,points))
    features = tensor(np.column_stack([rgb,*extras]))
    witness()
    args.out.mkdir(parents=True,exist_ok=False)
    rgb_folder,buff_folder = args.out/"VP5_rgb",args.out/"VP5_buffers"
    rgb_folder.mkdir()
    buff_folder.mkdir()
    execution_context = "host GPU outside filesystem sandbox"
    environment = {**vp0.runtime(), "execution_context":execution_context}
    meta = {"stage":"VP5","status":"started","method":args.method,"backend":"gsplat rasterization",
            "variant":"fixed point centers, RGB, opacity and scales","camera_path_sha256":path_hash,
            "patch_manifest_sha256":vp0.sha256(patch_manifest),"point_render_manifest_sha256":vp0.sha256(ref_render_manifest),
            "torch":torch.__version__,"gsplat":gsplat.__version__,"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(),"capability":list(torch.cuda.get_device_capability()),
            "cuda_arch_list":os.getenv("TORCH_CUDA_ARCH_LIST"),"environment":environment,
            "execution_context":execution_context,
            "scales_in_input_pixel_widths":[.55*args.scale,.55*args.scale,.18],
            "tangent_footprint":args.footprint,"tangent_scale_multiplier":args.scale,"opacity":.9,"eps2d":.3,
            "coverage_alpha_threshold":.5,"background":"black","source_label":"largest composited source contribution",
            "code_sha256":vp0.sha256(__file__),"geometry_code_sha256":vp0.sha256(gaussian_arrays.__code__.co_filename),
            "single_gaussian_witness":"passed"}
    vp0.write_json(args.out/"manifest.json",meta)
    folder=args.point_render/f"VP2_{args.method}"
    timing=[]
    preview=[]
    trace={}
    torch.cuda.reset_peak_memory_stats()
    for i,frame in enumerate(path["frames"]):
        stem=f'{frame["index"]:03d}'
        source_path=folder/"VP2_buffers"/f"{stem}.npz"
        trace[source_path.name]=vp0.sha256(source_path)
        start=perf_counter()
        with np.load(source_path,allow_pickle=False) as buf:
            selected,available,point_valid=buf["selected_observation"],buf["available_observation"],buf["valid"]
        chosen=selected[selected>=0]
        if (len(selected)!=len(pieces["piece_id"]) or not available[chosen].all()
                or not np.array_equal(obs["piece_id"][chosen],np.flatnonzero(selected>=0))):
            raise RuntimeError("Invalid saved B4/B3 observation selection")
        active=np.zeros(len(obs["count"]),bool)
        active[chosen]=True
        indices=np.flatnonzero(np.repeat(active,obs["count"]))
        if not len(indices):
            raise RuntimeError("No Gaussians selected")
        if i==0:
            render_active(params,features,frame,shape,indices)
        rgbd,alpha,gpu_ms=render_active(params,features,frame,shape,indices)
        inference_ms=(perf_counter()-start)*1000
        valid=alpha>=.5
        z=np.where(valid,rgbd[:,:,-1],np.nan).astype(np.float32)
        output=np.rint(np.clip(rgbd[:,:,:3],0,1)*255).astype(np.uint8)
        weights=rgbd[:,:,3:3+n_views]
        source=np.where(valid,np.argmax(weights,axis=2),-1).astype(np.int16)
        buffers=dict(alpha=alpha,camera_z=z,valid=valid,source_id=source,source_weights=weights,
                     selected_observation=selected,submitted_count=len(indices))
        if args.evaluation_reference:
            surface=rgbd[:,:,3+n_views:-1]
            buffers["surface_id"]=np.where(valid,np.argmax(surface,axis=2),-1).astype(np.int16)
        gaussian_rgb=Image.fromarray(output)
        gaussian_rgb.save(rgb_folder/f"{stem}.png")
        np.savez_compressed(buff_folder/f"{stem}.npz",**buffers)
        with Image.open(folder/"VP2_rgb"/f"{stem}.png") as rgb_image:
            point_rgb=np.array(rgb_image)
        intersection=valid & point_valid
        common_mae=float(abs(output[intersection].astype(float)-point_rgb[intersection]).mean()) if intersection.any() else None
        prev_comparison=dict(frame=frame["index"],alpha_path=frame["alpha"],
                             selected_observations=len(chosen),submitted_points=len(indices),
                             gaussian_coverage=float(valid.mean()),point_coverage=float(point_valid.mean()),
                             point_gaussian_common_rgb_mae=common_mae,gpu_ms=gpu_ms,read_select_render_ms=inference_ms)
        timing.append(prev_comparison)
        if i in (0,15,29,30,44,len(path["frames"])-1):
            preview.append((stem,Image.fromarray(point_rgb).resize((312,208)),gaussian_rgb.resize((312,208))))
    panel=Image.new("RGB",(312*len(preview),2*232),"white")
    draw=ImageDraw.Draw(panel)
    for i,(stem,a,b) in enumerate(preview):
        for row,name,im in ((0,"point",a),(1,"3DGS",b)):
            draw.text((312*i+6,232*row+5),f"{args.method} {name} | {stem}",fill="black")
            panel.paste(im,(312*i,232*row+24))
    panel.save(args.out/"comparison.png")
    with (args.out/"metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(timing[0]))
        writer.writeheader()
        writer.writerows(timing)
    central=[r for r in timing if .1<=r["alpha_path"]<=.9]
    measured=timing[1:] if len(timing)>1 else timing
    summary={key:float(np.mean([r[key] for r in central])) for key in ("point_coverage","gaussian_coverage","submitted_points")}
    summary.update(frames=len(timing),gpu_ms_p50_p95=np.percentile([r["gpu_ms"] for r in measured],[50,95]).tolist(),
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),observation_selection_identical=True)
    vp0.write_json(args.out/"summary.json",summary)
    meta.update(status="passed",point_buffer_sha256=trace)
    vp0.write_json(args.out/"manifest.json",meta)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
