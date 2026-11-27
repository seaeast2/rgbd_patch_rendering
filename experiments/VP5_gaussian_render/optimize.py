"""Refine fixed-topology patch Gaussians using only frozen input RGB."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import gsplat
import numpy as np
from PIL import Image
import torch

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as vp2
from experiments.VP5_gaussian_render import render_gaussians as gs


EPOCHS = 20
RATES = {"position":.025,"scale":.02,"opacity":.03,"color":.02}


def param(shape):
    return torch.nn.Parameter(torch.zeros(shape,device="cuda"))


def selection(points, obs, pieces, centers, frame, shape):
    world = points["world_xyz"].astype(np.float64)
    k,e,center = (np.array(frame[key]) for key in ("K","world_to_camera","center"))
    eligible,*_ = vp2.point_visibility(world,center,k,e,shape,obs,True)
    selected,_ = vp2.select("B4",obs,pieces,eligible,np.linalg.norm(centers-center,axis=1))
    return selected


def active_ids(obs, chosen):
    active = np.zeros(len(obs["count"]),bool)
    active[chosen[chosen>=0]] = True
    return torch.as_tensor(np.flatnonzero(np.repeat(active,obs["count"])),device="cuda")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("patches","reference","point-render","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the host GPU")
    meta_path=args.patches/"manifest.json"
    patch_meta=json.loads(meta_path.read_text())
    references=json.loads(args.reference.read_text())
    baseline_path=args.point_render/"manifest.json"
    baseline=json.loads(baseline_path.read_text())
    if (references["status"]!="passed_real_holdout"
            or vp0.sha256(args.reference)!=patch_meta["vp0_manifest_sha256"]
            or vp0.sha256(meta_path)!=baseline["patch_manifest_sha256"]
            or references["camera_path_sha256"]!=baseline["camera_path_sha256"]):
        raise ValueError("Expected one frozen holdout and its matching B4 render")
    views=references["views"]
    train_ids=[v["id"] for v in views]
    evaluation_ids=[t["id"] for t in references["targets"]]
    if train_ids!=references["joint_input_order"] or set(train_ids)&set(evaluation_ids):
        raise ValueError("Training IDs differ from the inference list or contain evaluation RGB")
    points,obs,pieces=vp2.checked_tables(args.patches,patch_meta)
    shape=tuple(views[0]["grid_hw"])
    centers=np.array([v["center"] for v in views])
    train=[]
    for view in views:
        cache=view["prediction"]
        if vp0.sha256(cache)!=view["prediction_sha256"]:
            raise ValueError(f"Changed training image cache: {cache}")
        rgb,*_=vp0.load_prediction(cache)
        chosen=selection(points,obs,pieces,centers,view,shape)
        train.append((view,active_ids(obs,chosen),gs.tensor(rgb.astype(np.float32)/255.)))
    path_file=args.reference.parent/"camera_path.json"
    if vp0.sha256(path_file)!=references["camera_path_sha256"]:
        raise ValueError("Holdout path changed")
    path=json.loads(path_file.read_text())
    if path["source_ids"]!=train_ids:
        raise ValueError("Target path and input order disagree")
    means,quat,scale,opacity,color=map(gs.tensor,gs.gaussian_arrays(points,obs,views))
    rgb_logits=torch.logit(color.clamp(.001,.999))
    scale0=scale.clone()
    offsets={"position":param(means.shape),"scale":param(scale.shape),
             "opacity":param(opacity.shape),"color":param(color.shape)}
    optimizer=torch.optim.Adam([{"params":[value],"lr":RATES[key]} for key,value in offsets.items()])
    opacity_logit=math.log(.9/.1)

    def state(ids):
        position_shift=.5*scale0[ids,:1]*torch.tanh(offsets["position"][ids])
        means_now=means[ids]+position_shift
        scale_now=scale0[ids]*torch.exp(math.log(2)*torch.tanh(offsets["scale"][ids]))
        opacity_now=torch.sigmoid(opacity_logit+offsets["opacity"][ids])
        colors=torch.sigmoid(rgb_logits[ids]+offsets["color"][ids])
        return (means_now,quat[ids],scale_now,opacity_now),colors

    gs.witness()
    args.out.mkdir(parents=True,exist_ok=False)
    rgb_dir=args.out/"VP5_rgb"
    buf_dir=args.out/"VP5_buffers"
    rgb_dir.mkdir()
    buf_dir.mkdir()
    manifest={"stage":"VP5","status":"started","topology":"unchanged; bounded centers and scales, optimized RGB/opacity",
              "optimizer":"Adam; fixed schedule, no holdout feedback","epochs":EPOCHS,"rates":RATES,
              "train_ids":train_ids,"evaluation_ids":evaluation_ids,"train_input_sha256":{
                  v["id"]:v["prediction_sha256"] for v in views},"camera_path_sha256":references["camera_path_sha256"],
              "patch_manifest_sha256":vp0.sha256(meta_path),"reference_manifest_sha256":vp0.sha256(args.reference),
              "point_render_manifest_sha256":vp0.sha256(baseline_path),
              "gpu":torch.cuda.get_device_name(),"cuda":torch.version.cuda,"torch":torch.__version__,
              "gsplat":gsplat.__version__,"code_sha256":{str(p):vp0.sha256(p) for p in (Path(__file__),Path(gs.__file__))},
              "environment":vp0.runtime(),"execution_context":"host GPU outside filesystem sandbox",
              "seed":0, "loss":"full-raster 8-bit RGB scaled to [0,1] L1 plus 0.001 mean squared positional offset in parameter space"}
    vp0.write_json(args.out/"manifest.json",manifest)
    torch.cuda.synchronize()
    started=perf_counter()
    log=[]
    for epoch in range(EPOCHS):
        for frame,ids,reference in train:
            optimizer.zero_grad(set_to_none=True)
            params,colors=state(ids)
            output,_,_=gs.rasterize(params,colors,frame,shape)
            mae=abs(output[0,:,:,:3]-reference).mean()
            loss=mae+.001*offsets["position"][ids].square().mean()
            loss.backward()
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training objective")
            optimizer.step()
            log.append({"epoch":epoch,"source":frame["id"],"mae":mae.item(),"loss":loss.item(),"active":len(ids)})
    torch.cuda.synchronize()
    elapsed=perf_counter()-started
    with (args.out/"training.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    with torch.no_grad():
        params, colors=state(torch.arange(len(means),device="cuda"))
        np.savez_compressed(args.out/"optimized_gaussians.npz",
            **dict(zip(("means","quats","scales","opacities","colors"),[t.cpu().numpy() for t in (*params,colors)])))
        one_hot=torch.nn.functional.one_hot(torch.as_tensor(points["source_frame"].astype(np.int64),device="cuda"),
                                            len(views)).float()
        result=[]
        for frame in path["frames"]:
            stem=f'{frame["index"]:03d}'
            with np.load(args.point_render/"VP2_B4"/"VP2_buffers"/f"{stem}.npz",allow_pickle=False) as data:
                chosen=data["selected_observation"]
            ids=active_ids(obs,chosen)
            gpu_params,gpu_color=state(ids)
            output,alpha,_=gs.rasterize(gpu_params,torch.cat([gpu_color,one_hot[ids]],dim=1),frame,shape)
            image=output[0].cpu().numpy()
            alpha=alpha[0,:,:,0].cpu().numpy()
            valid=alpha>=.5
            src=np.where(valid,np.argmax(image[:,:,3:-1],axis=2),-1).astype(np.int16)
            Image.fromarray(np.rint(np.clip(image[:,:,:3],0,1)*255).astype(np.uint8)).save(rgb_dir/f"{stem}.png")
            np.savez_compressed(buf_dir/f"{stem}.npz",alpha=alpha,camera_z=np.where(valid,image[:,:,-1],np.nan),
                                valid=valid,source_id=src,selected_observation=chosen,submitted_count=len(ids))
            result.append({"frame":frame["index"],"coverage":float(valid.mean()),"submitted_count":len(ids)})
    first=np.mean([row["mae"] for row in log if row["epoch"]==0])
    last=np.mean([row["mae"] for row in log if row["epoch"]==EPOCHS-1])
    metrics={"train_seconds":elapsed,"first_training_epoch_mean_mae":float(first),
             "last_training_epoch_mean_mae":float(last),"holdout_outputs":result,
             "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated()}
    vp0.write_json(args.out/"summary.json",metrics)
    manifest.update(status="passed",checkpoint_sha256=vp0.sha256(args.out/"optimized_gaussians.npz"))
    vp0.write_json(args.out/"manifest.json",manifest)
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
