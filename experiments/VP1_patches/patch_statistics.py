"""Aggregate confidence, normals and depth once per original source patch."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.voxel import normals_from_grid


def summarize(points, views):
    source, pixels, labels = (points[k] for k in ("source_frame","source_pixel","local_patch_id"))
    keys, point_patch = np.unique(np.column_stack((source,labels)), axis=0, return_inverse=True)
    result = {"view_id":keys[:,0], "local_patch_id":keys[:,1], "point_patch_id":point_patch,
              "point_count":np.bincount(point_patch)}
    xyz = points["world_xyz"].astype(float)
    n = len(keys)
    normal = np.full_like(xyz,np.nan)
    confidence = np.full(len(xyz),np.nan)
    percentile = confidence.copy()
    for j, view in enumerate(views):
        file = view["prediction"]
        if vp0.sha256(file) != view["prediction_sha256"]:
            raise ValueError(f"Changed source: {file}")
        at = np.flatnonzero(source==j)
        with np.load(file,allow_pickle=False) as a:
            if "confidence_raw" in a:
                q = a["confidence_raw"].ravel()
                finite = np.isfinite(q)
                ranks = np.full(len(q),np.nan)
                ranks[finite] = (rankdata(q[finite])-.5)/finite.sum()
                confidence[at],percentile[at] = q[pixels[at]],ranks[pixels[at]]
            local = normals_from_grid(xyz[at],pixels[at],a["depth_raw"])
        camera = np.array(view["center"])
        local[np.sum(local*(camera-xyz[at]),axis=1)<0] *= -1
        normal[at] = local
    def patch_mean(values, valid):
        count = np.bincount(point_patch[valid],minlength=n)
        total = np.bincount(point_patch[valid],weights=values[valid],minlength=n)
        return np.divide(total,count,out=np.full(n,np.nan),where=count>0),count
    all_points = np.ones(len(xyz),bool)
    valid_normal = np.isfinite(normal).all(axis=1)
    valid_confidence = np.isfinite(confidence)
    result["mean_source_depth"] = patch_mean(points["source_depth"],all_points)[0]
    result["mean_world_xyz"] = np.stack([patch_mean(xyz[:,i],all_points)[0] for i in range(3)],axis=1)
    result["mean_confidence"],result["confidence_count"] = patch_mean(confidence,valid_confidence)
    result["mean_confidence_percentile"] = patch_mean(percentile,valid_confidence)[0]
    avg = np.stack([patch_mean(normal[:,i],valid_normal)[0] for i in range(3)],axis=1)
    result["normal_count"] = np.bincount(point_patch[valid_normal],minlength=n)
    length = np.linalg.norm(avg,axis=1)
    result["normal_valid"] = (result["normal_count"]>=3) & (length>=.5)
    result["mean_normal_world"] = np.divide(avg,length[:,None],out=np.full_like(avg,np.nan),
                                            where=result["normal_valid"][:,None])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    src = args.patches/"manifest.json"
    point_path = args.patches/"points.npz"
    meta = json.loads(src.read_text())
    if meta["status"]!="passed" or vp0.sha256(point_path)!=meta["output_sha256"]["points.npz"]:
        raise ValueError("Patch store integrity check failed")
    with np.load(point_path,allow_pickle=False) as data:
        result = summarize(dict(data),json.loads((args.patches/"views.json").read_text()))
    args.out.mkdir(parents=True,exist_ok=False)
    dest = args.out/"patch_statistics.npz"
    np.savez_compressed(dest,**result)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP1","status":"passed","unit":"source view and local patch ID",
        "patch_manifest_sha256":vp0.sha256(src),"statistics_sha256":vp0.sha256(dest),
        "patch_count":len(result["point_count"]),"point_count":int(result["point_count"].sum()),
        "confidence":"arithmetic mean of valid raw confidence and within-view percentiles",
        "normals":"normalized mean of valid local normals, oriented toward source camera",
        "depth":"arithmetic mean along source camera Z, mean position also saved for viewport Z",
        "code_sha256":vp0.sha256(__file__)})


if __name__=="__main__":
    main()
