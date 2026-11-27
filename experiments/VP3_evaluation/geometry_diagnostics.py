"""Measure same-surface depth competition and classify synthetic coverage gaps."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as vp2


def candidates(xyz,frame,shape):
    uv,z,positive=vp0.project(xyz,np.array(frame["K"]),np.array(frame["world_to_camera"]))
    u,v=np.rint(uv).astype(np.int64).T
    hit=(u>=0)&(u<shape[1])&(v>=0)&(v<shape[0])
    return np.flatnonzero(positive)[hit],v[hit]*shape[1]+u[hit],z[hit],uv[hit]


def competition(pixel,z,surface,source,n_surfaces):
    if not len(pixel):
        return dict(competing_pixel_surface_groups=0,candidate_count_median=None,camera_z_span_median=None,
                    camera_z_span_p95=None)
    index=pixel*n_surfaces+surface
    order=np.argsort(index,kind="stable")
    ids=index[order]
    offsets=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
    different_views=np.minimum.reduceat(source[order],offsets)!=np.maximum.reduceat(source[order],offsets)
    data=z[order]
    z_span=(np.maximum.reduceat(data,offsets)-np.minimum.reduceat(data,offsets))[different_views]
    count=np.diff(np.r_[offsets,len(order)])[different_views]
    return dict(competing_pixel_surface_groups=len(z_span),
                candidate_count_median=float(np.median(count)) if len(count) else None,
                camera_z_span_median=float(np.median(z_span)) if len(z_span) else None,
                camera_z_span_p95=float(np.percentile(z_span,95)) if len(z_span) else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("reference","patches","rendered","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args=parser.parse_args()
    ref=json.loads(args.reference.read_text())
    if ref["status"]!="passed_synthetic_generation":
        raise ValueError("Known surface IDs are required")
    path_file=args.reference.parent/"camera_path.json"
    path=json.loads(path_file.read_text())
    file=args.patches/"manifest.json"
    p_meta=json.loads(file.read_text())
    render_file=args.rendered/"manifest.json"
    r_meta=json.loads(render_file.read_text())
    if (r_meta["camera_path_sha256"]!=vp0.sha256(path_file)
           or r_meta["patch_manifest_sha256"]!=vp0.sha256(file)
           or p_meta["vp0_manifest_sha256"]!=vp0.sha256(args.reference)):
        raise ValueError("Inconsistent synthetic inputs")
    points,obs,_=vp2.checked_tables(args.patches,p_meta)
    source,pixel=points["source_frame"],points["source_pixel"]
    labels=[]
    gt_world=[]
    for view in ref["views"]:
        with np.load(view["prediction"],allow_pickle=False) as data:
            labels.append(data["surface_id"].ravel())
            gt_world.append(data["gt_world_xyz"].reshape(-1,3))
    surfaces=np.array(labels)[source,pixel]
    ideal=np.array(gt_world)[source,pixel]
    xyz=points["world_xyz"].astype(np.float64)
    shape=tuple(path["grid_hw"])
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for frame in path["frames"]:
        stem=f'{frame["index"]:03d}'
        projected,screen,z,uv=candidates(xyz,frame,shape)
        true_uv,_,_=vp0.project(ideal[projected],np.array(frame["K"]),np.array(frame["world_to_camera"]))
        displacement=np.linalg.norm(uv-true_uv,axis=1)
        with np.load(args.reference.parent/"VP0_gt"/f"{stem}.npz",allow_pickle=False) as raw:
            supported=raw["supported_by_either_input"].ravel()
        union=np.zeros(np.prod(shape),bool)
        union[screen]=True
        for method in ("B1","B3","B4"):
            if method=="B1":
                in_use=np.ones_like(z,bool)
                eligible,valid=union,union
            else:
                with np.load(args.rendered/f"VP2_{method}"/"VP2_buffers"/f"{stem}.npz",allow_pickle=False) as raw:
                    selected=raw["selected_observation"]
                    available=raw["available_observation"]
                    valid=raw["valid"].ravel()
                mask=np.zeros(len(obs["count"]),bool)
                mask[selected[selected>=0]]=True
                in_use=np.repeat(mask,obs["count"])[projected]
                eligible=np.zeros(union.shape,bool)
                eligible[screen[np.repeat(available,obs["count"])[projected]]]=True
            missing=~valid
            record=competition(screen[in_use],z[in_use],surfaces[projected[in_use]],source[projected[in_use]],
                               int(surfaces.max())+1)
            rows.append(dict(method=method,frame=frame["index"],alpha=frame["alpha"],
                missing_no_source_support=int((missing & ~supported).sum()),
                missing_pixel_sampling=int((missing & supported & ~union).sum()),
                missing_visibility_filter=int((missing & supported & union & ~eligible).sum()),
                missing_observation_selection=int((missing & supported & eligible).sum()),
                point_displacement_p95_px=float(np.percentile(displacement[in_use],95)) if in_use.any() else None,
                point_displacement_max_px=float(displacement[in_use].max()) if in_use.any() else None,**record))
    with (args.out/"metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for method in ("B1","B3","B4"):
        selected=[r for r in rows if r["method"]==method and .1<=r["alpha"]<=.9]
        measures={}
        for key in rows[0]:
            if key in ("method","frame","alpha"):
                continue
            data=[r[key] for r in selected if r[key] is not None]
            measures[key]=float(np.mean(data)) if data else None
        summary[method]=measures
    vp0.write_json(args.out/"summary.json",summary)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP3","status":"passed","case":ref["case"],
        "grouping":"same screen pixel and GT surface; at least two source cameras",
        "reference_sha256":vp0.sha256(args.reference),"patch_manifest_sha256":vp0.sha256(file),
        "render_manifest_sha256":vp0.sha256(render_file),"code_sha256":vp0.sha256(__file__)})


if __name__=="__main__":
    main()
