"""Experimental renderer with a single priority per original RGB-D patch."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render_patches as b4
from experiments.VP2_render.render import raster_footprint


def patch_score_components(table, camera, centers, baseline, incidence="target"):
    """Return the existing three costs without changing composition or culling.

    ``target`` is the historical normal-to-target-ray cost.  ``source`` is
    normal-to-capture-ray incidence and must be treated as a separate experiment.
    Missing confidence contributes .5; an invalid normal contributes no angle
    penalty, exactly as in the original exploratory renderer.
    """
    if incidence not in ("target", "source"):
        raise ValueError("incidence must be 'target' or 'source'")
    distance = np.linalg.norm(centers[table["view_id"]]-camera,axis=1)/baseline
    reliability = np.nan_to_num(table["mean_confidence_percentile"],nan=.5)
    origin = camera if incidence == "target" else centers[table["view_id"]]
    towards = origin-table["mean_world_xyz"]
    length = np.linalg.norm(towards,axis=1)
    cosine = np.divide(np.sum(towards * table["mean_normal_world"],axis=1), length,
                       out=np.ones_like(length),where=table["normal_valid"] & (length>0))
    facing = 1-np.clip(cosine,0,1)
    return {"distance":distance, "confidence":1-reliability, "incidence":facing}


def patch_score(table, camera, centers, baseline):
    cost = patch_score_components(table, camera, centers, baseline)
    return cost["distance"]+cost["confidence"]+.25*cost["incidence"]


def layer_ranks(depth, score, patch_ids, margin):
    """Separate depth groups at the patch level, then rank competing patches."""
    ordered = patch_ids[np.argsort(depth[patch_ids],kind="stable")]
    layers = np.zeros(len(depth),np.int32)
    if len(ordered):
        layer = 0
        start = depth[ordered[0]]
        for i in ordered:
            if depth[i] > start*(1+margin):
                layer += 1
                start = depth[i]
            layers[i] = layer
    ranks = np.full(len(depth),-1,np.int32)
    order = patch_ids[np.lexsort((patch_ids,score[patch_ids],layers[patch_ids]))]
    ranks[order] = np.arange(len(order))
    return ranks,layers


def compose(world, ids, point_patch, rgb, e, k, shape, score, depth, margin):
    uv,z,front = vp0.project(world[ids],k,e)
    hit,screen = raster_footprint(uv,shape,"nearest")
    ids,z = ids[front][hit],z[hit]
    patch = point_patch[ids]
    visible = np.unique(patch)
    rank_depth = depth.copy()
    n = len(depth)
    count = np.bincount(patch,minlength=n)
    mean_in_frame = np.divide(np.bincount(patch,weights=z,minlength=n),count,
                              out=np.full(n,np.nan),where=count>0)
    behind = visible[rank_depth[visible]<=vp0.NEAR]
    rank_depth[behind] = mean_in_frame[behind]
    rank,layers = layer_ranks(rank_depth,score,visible,margin)
    # Depth breaks ties inside a patch only; between patches the layer/rank is constant.
    order = np.lexsort((ids,z,rank[patch],screen))
    ordered = screen[order]
    take = order[np.r_[True,np.diff(ordered)!=0]] if len(order) else order
    winner = np.full(np.prod(shape),-1,np.int32)
    depth_buffer = np.full(np.prod(shape),np.nan,np.float32)
    out = np.zeros((np.prod(shape),3),np.uint8)
    winner[screen[take]] = ids[take]
    depth_buffer[screen[take]] = z[take]
    out[screen[take]] = rgb[ids[take]]
    return out.reshape(*shape,3),winner.reshape(shape),depth_buffer.reshape(shape),rank,layers,rank_depth


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("patches","statistics","path","path-manifest","baseline","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--similar-depth",type=float,default=.03)
    args=parser.parse_args()
    if not np.isfinite(args.similar_depth) or not 0 <= args.similar_depth < 1:
        parser.error("--similar-depth must be in [0,1)")
    p_manifest=args.patches/"manifest.json"
    meta=json.loads(p_manifest.read_text())
    stats_meta=json.loads((args.statistics/"manifest.json").read_text())
    stats_path=args.statistics/"patch_statistics.npz"
    if (stats_meta["patch_manifest_sha256"]!=vp0.sha256(p_manifest)
        or stats_meta["statistics_sha256"]!=vp0.sha256(stats_path)):
        raise ValueError("Patch statistics were generated for another store")
    with np.load(stats_path,allow_pickle=False) as f:
        table=dict(f)
    points,obs,pieces=b4.checked_tables(args.patches,meta)
    src=Path(meta["vp0_manifest"])
    if vp0.sha256(src)!=meta["vp0_manifest_sha256"]:
        raise ValueError("VP0 manifest changed")
    vp0_meta=json.loads(src.read_text())
    path,digest=vp0.checked_camera_path(args.path,vp0_meta,args.path_manifest)
    baseline_manifest=args.baseline/"manifest.json"
    ref=json.loads(baseline_manifest.read_text())
    if ref["camera_path_sha256"]!=digest or ref["patch_manifest_sha256"]!=vp0.sha256(p_manifest):
        raise ValueError("Baseline must match the same camera path and patch store")
    shape=tuple(path["grid_hw"])
    centers=np.array([v["center"] for v in vp0_meta["views"]])
    pairwise=np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    baseline=float(np.median(pairwise[pairwise>0]))
    if not np.isfinite(baseline):
        raise ValueError("Distinct cameras are required")
    patch=table["point_patch_id"]
    original=patch[obs["first"]]
    obs_for_culling={**obs,"normal_valid":table["normal_valid"][original],
                        "normal":table["mean_normal_world"][original],
                        "center":table["mean_world_xyz"][original]}
    world=points["world_xyz"].astype(float)
    rgb_dir=args.out/"VP2_rgb"
    buffers=args.out/"VP2_buffers"
    args.out.mkdir(parents=True,exist_ok=False)
    rgb_dir.mkdir()
    buffers.mkdir()
    previews=[]
    rows=[]
    for f in path["frames"]:
        camera,k,e=(np.array(f[key]) for key in ("center","K","world_to_camera"))
        score=patch_score(table,camera,centers,baseline)
        mean_depth=table["mean_world_xyz"]@e[2,:3]+e[2,3]
        eligible,*_=b4.point_visibility(world,camera,k,e,shape,obs_for_culling,True)
        chosen,_=b4.select("B4",obs,pieces,eligible,None,scores=score[original])
        active=np.zeros(len(obs["count"]),bool)
        active[chosen[chosen>=0]]=True
        ids=np.flatnonzero(np.repeat(active,obs["count"]))
        image,winner,z,ranks,band,viewport_depth=compose(
            world,ids,patch,points["rgb"],e,k,shape,score,mean_depth,args.similar_depth
        )
        valid=winner>=0
        origin=np.where(valid,points["source_frame"][winner],-1)
        patch_image=np.where(valid,patch[winner],-1)
        stem=f'{f["index"]:03d}'
        Image.fromarray(image).save(rgb_dir/f"{stem}.png")
        np.savez_compressed(buffers/f"{stem}.npz",valid=valid,winner=winner,source_id=origin,
                            patch_id=patch_image,camera_z=z,patch_rank=ranks,patch_depth_band=band,
                            patch_mean_viewport_depth=viewport_depth,patch_score=score,
                            selected_observation=chosen)
        base_dir=args.baseline/"VP2_B4"
        with np.load(base_dir/"VP2_buffers"/f"{stem}.npz") as raw:
            ref_mask,ref_source=raw["valid"],raw["source_id"]
        record=dict(frame=f["index"],coverage=float(valid.mean()),baseline_coverage=float(ref_mask.mean()),
                    source_changes_on_common=int((valid & ref_mask & (ref_source!=origin)).sum()),
                    visible_original_patches=len(np.unique(patch_image[valid])),
                    source_fractions=[float((origin[valid]==j).mean()) for j in range(len(centers))])
        matched_view=next((v for v in vp0_meta["views"]
                           if f["K"]==v["K"] and f["world_to_camera"]==v["world_to_camera"]),None)
        common=valid & ref_mask
        if matched_view is not None and common.any():
            reference,*_=vp0.load_prediction(matched_view["prediction"])
            record["capture_rgb_mae"]=float(abs(image[common].astype(float)-reference[common]).mean())
            with Image.open(base_dir/"VP2_rgb"/f"{stem}.png") as raw_rgb:
                record["baseline_capture_rgb_mae"]=float(abs(np.array(raw_rgb)[common].astype(float)-
                                                             reference[common]).mean())
        rows.append(record)
        if f["index"] in (0,len(path["frames"])//2,len(path["frames"])-1):
            with Image.open(base_dir/"VP2_rgb"/f"{stem}.png") as raw_rgb:
                previews.append((stem,raw_rgb.copy(),Image.fromarray(image)))
    panel=Image.new("RGB",(936,len(previews)*232),"white")
    pen=ImageDraw.Draw(panel)
    for j,(stem,reference,trial) in enumerate(previews):
        for i,(name,img) in enumerate((("B4 point depth",reference),("Patch priority",trial))):
            pen.text((i*468+8,j*232+5),f"{stem} | {name}",fill="black")
            img=img.copy()
            img.thumbnail((465,208))
            panel.paste(img,(i*468,j*232+24))
    panel.save(args.out/"comparison.png")
    vp0.write_json(args.out/"summary.json",rows)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP2","status":"passed","method":"B4 patch priority exploratory",
        "camera_path_sha256":digest,"patch_manifest_sha256":vp0.sha256(p_manifest),
        "patch_statistics_sha256":vp0.sha256(stats_path),"baseline_manifest_sha256":vp0.sha256(baseline_manifest),
        "mean_depth_band_relative_threshold":args.similar_depth,
        "patch_score":"normalized camera distance + (1 - mean within-image confidence percentile) + .25 * mean normal angle cost",
        "overlap":"one fixed priority per original patch; pixels outside overlap are preserved",
        "code_sha256":vp0.sha256(__file__),"environment":vp0.runtime()})
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
