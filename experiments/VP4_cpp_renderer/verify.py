"""Export frozen inputs, verify native outputs, and benchmark equivalent CPU workloads."""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import render, render_patches as patches


OBS_INT = ("piece_id","view_id","local_patch_id","first","count","normal_valid")
OBS_VEC = ("center","normal","aabb_min","aabb_max")
DEPTH_ATOL, DEPTH_RTOL = 1e-6, 1e-6


def prepare_b0(vp0_manifest):
    fields, rows, offset = {}, [], 0
    for j, view in enumerate(vp0_manifest["views"]):
        path = view["prediction"]
        if vp0.sha256(path) != view["prediction_sha256"]:
            raise ValueError("Changed VP0 prediction")
        rgb, z, k, e = vp0.load_prediction(path)
        xyz, ids, _ = vp0.unproject(z,k,e)
        count = len(ids)
        rows.append(dict(zip(OBS_INT+OBS_VEC,(j,j,0,offset,count,False,xyz.mean(axis=0),
                                           [0,0,0],xyz.min(axis=0),xyz.max(axis=0)))))
        offset += count
        for key, values in (("world_xyz",xyz),("rgb",rgb.reshape(-1,3)[ids]),
                            ("source_frame",np.full(count,j)),("source_pixel",ids)):
            fields.setdefault(key,[]).append(values)
    return {k:np.concatenate(v) for k,v in fields.items()}, {
        k:np.array([r[k] for r in rows]) for k in OBS_INT+OBS_VEC}, len(rows)


def export_scene(dest, path, points, obs, piece_count, centers, single_view):
    h,w = path["grid_hw"]
    count = len(points["world_xyz"])
    records = np.empty(len(obs["count"]),dtype=[("ints","<i4",(6,)),("vecs","<f8",(4,3))])
    for i,key in enumerate(OBS_INT):
        records["ints"][:,i] = obs[key]
    for i,key in enumerate(OBS_VEC):
        records["vecs"][:,i] = obs[key]
    with dest.open("wb") as file:
        file.write(b"VP4POIN1")
        np.array([w,h,count,len(records),piece_count,len(centers),len(path["frames"]),single_view],
                 dtype="<i4").tofile(file)
        for key,dtype in (("world_xyz","<f8"),("rgb","u1"),("source_frame","<i4"),("source_pixel","<i4")):
            np.asarray(points[key],dtype=dtype).tofile(file)
        records.tofile(file)
        centers.astype("<f8").tofile(file)
        for frame in path["frames"]:
            e = np.asarray(frame["world_to_camera"])
            for value in (frame["center"],frame["K"],e[:,:3],e[:,3]):
                np.asarray(value,dtype="<f8").tofile(file)


def check_outputs(bin_prefix, refs, path, points, piece_count, b0):
    h,w = path["grid_hw"]
    source, pixel = points["source_frame"], points["source_pixel"]
    totals = {"frames":len(path["frames"]), "different_selection":0,"different_valid":0,
              "different_winners":0,"different_source_frame":0,"different_source_pixel":0,
              "different_rgb_pixels":0,"invalid_pattern_differences":0,"depth_outside_tolerance":0,
              "max_depth_abs_error":0.,"max_depth_rel_error":0.}
    per_frame = []
    for i, frame in enumerate(path["frames"]):
        with Path(f"{bin_prefix}_{i}.bin").open("rb") as file:
            selection = np.fromfile(file,"<i4",piece_count)
            winner = np.fromfile(file,"<i4",h*w).reshape(h,w)
            z = np.fromfile(file,"<f4",h*w).reshape(h,w)
            rgb = np.fromfile(file,"u1",h*w*3).reshape(h,w,3)
            if file.read(1):
                raise ValueError("Trailing bytes in native output")
        frame_id = frame["index"]
        with np.load(refs/"VP2_buffers"/f"{frame_id:03}.npz",allow_pickle=False) as data:
            ref = dict(data)
        with Image.open(refs/"VP2_rgb"/f"{frame_id:03}.png") as image:
            ref_rgb = np.array(image)
        valid, ref_valid = winner>=0, ref["valid"]
        both = valid & ref_valid
        actual_source, actual_pixel = np.where(valid,source[winner],-1), np.where(valid,pixel[winner],-1)
        if b0:
            target = int(ref["source_id"][ref_valid][0])
            ref_selection = np.where(np.arange(piece_count)==target,target,-1)
            ref_winner = np.empty_like(winner)
            ref_winner.fill(-1)
            ref_winner[ref_valid] = np.flatnonzero(source==target)[np.searchsorted(pixel[source==target],
                                                                                ref["source_pixel"][ref_valid])]
        else:
            ref_selection, ref_winner = ref["selected_observation"],ref["winner"]
        absolute = abs(z[both]-ref["camera_z"][both])
        row = dict(frame=frame_id,different_selection=int((selection!=ref_selection).sum()),
                   different_valid=int((valid!=ref_valid).sum()),different_winners=int((winner!=ref_winner).sum()),
                   different_source_frame=int((actual_source!=ref["source_id"]).sum()),
                   different_source_pixel=int((actual_pixel!=ref["source_pixel"]).sum()),
                   different_rgb_pixels=int(np.any(rgb!=ref_rgb,axis=-1).sum()),
                   invalid_pattern_differences=int((np.isfinite(z)!=np.isfinite(ref["camera_z"])).sum()),
                   depth_outside_tolerance=int((absolute>DEPTH_ATOL+DEPTH_RTOL*abs(ref["camera_z"][both])).sum()))
        for k,v in row.items():
            if k!="frame":
                totals[k]+=v
        totals["max_depth_abs_error"] = max(totals["max_depth_abs_error"],float(absolute.max(initial=0.)))
        totals["max_depth_rel_error"] = max(totals["max_depth_rel_error"],
            float((absolute/abs(ref["camera_z"][both])).max(initial=0.)))
        per_frame.append(row)
        if i==len(path["frames"])//2:
            Image.fromarray(rgb).save(bin_prefix.parent/f"{bin_prefix.name}_midpoint.png")
    with bin_prefix.with_suffix(".parity.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(per_frame[0]))
        writer.writeheader()
        writer.writerows(per_frame)
    totals["passed"] = not any(totals[k] for k in per_frame[0] if k!="frame")
    return totals


def benchmark_python(path, points, obs, pieces, centers, no_normals):
    xyz = points["world_xyz"].astype(np.float64)
    order = np.lexsort((points["source_pixel"],points["source_frame"]))
    ties = np.empty(len(order),np.int32)
    ties[order] = np.arange(len(order))
    rgb = points["rgb"][order]
    shape = tuple(path["grid_hw"])
    rows = []
    for lap in range(6):
        for frame in path["frames"]:
            cam, k, e = (np.array(frame[key]) for key in ("center","K","world_to_camera"))
            a = perf_counter()
            possible, *_ = patches.point_visibility(xyz,cam,k,e,shape,obs,not no_normals)
            b = perf_counter()
            chosen,_ = patches.select("B4",obs,pieces,possible,np.linalg.norm(centers-cam,axis=1))
            active = np.zeros(len(obs["count"]),bool)
            active[chosen[chosen>=0]] = True
            include = np.repeat(active,obs["count"])
            c = perf_counter()
            render.rasterize(xyz[include],ties[include],rgb,k,e,shape)
            d = perf_counter()
            if lap:
                rows.append(dict(repeat=lap-1,frame=frame["index"],visibility_ms=(b-a)*1000,
                                 selection_ms=(c-b)*1000,draw_ms=(d-c)*1000,
                                 presentation_ms=0.,total_ms=(d-a)*1000,submitted=int(include.sum())))
    return rows


def summary(rows):
    values = {key:np.percentile([float(r[key]) for r in rows],[50,95]).tolist()
              for key in ("visibility_ms","selection_ms","draw_ms","presentation_ms","total_ms","submitted")}
    return {**values,"measured_frames":len(rows),"throughput_fps":1000/np.mean([float(r["total_ms"]) for r in rows])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("binary","patches","path","reference-b0","reference-b4","out"):
        parser.add_argument("--"+flag,required=True,type=Path)
    parser.add_argument("--no-normals",action="store_true")
    args = parser.parse_args()
    patch_path = args.patches/"manifest.json"
    patch_meta = json.loads(patch_path.read_text())
    vp0_meta = json.loads(Path(patch_meta["vp0_manifest"]).read_text())
    path = json.loads(args.path.read_text())
    path_sha = vp0.sha256(args.path)
    if vp0_meta["camera_path_sha256"] != path_sha:
        raise ValueError("VP0 does not match the camera path")
    for refs in (args.reference_b0,args.reference_b4.parent):
        if json.loads((refs/"manifest.json").read_text())["camera_path_sha256"] != path_sha:
            raise ValueError("Python render does not match the camera path")
    points,obs,pieces = patches.checked_tables(args.patches,patch_meta)
    centers = np.array([v["center"] for v in vp0_meta["views"]])
    args.out.mkdir(parents=True,exist_ok=False)
    binary = args.binary.resolve()
    cmd_extra = ["--no-normals"] if args.no_normals else []
    validations = {}
    for name,ground in (("B0",args.reference_b0),("B4",args.reference_b4)):
        store = prepare_b0(vp0_meta) if name=="B0" else (points,obs,len(pieces["piece_id"]))
        packed = args.out/f"{name}.scene"
        export_scene(packed,path,*store,centers,name=="B0")
        result_folder = args.out/f"VP4_{name}"
        result_folder.mkdir()
        result = result_folder/"output"
        subprocess.run([binary,packed,"validate",result,*cmd_extra],check=True)
        validations[name] = check_outputs(result,ground,path,store[0],store[2],name=="B0")
    metadata = {"stage":"VP4","status":"parity_passed" if all(v["passed"] for v in validations.values()) else "failed",
                "execution_context":"CPU workspace sandbox","python":vp0.runtime(),
                "binary_sha256":vp0.sha256(binary),"code_sha256":{str(f):vp0.sha256(f) for f in
                   (Path(__file__),Path(__file__).with_name("main.cpp"),Path(__file__).with_name("CMakeLists.txt"))},
                "host_cpu":next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                if line.startswith("model name")),platform.processor()),
                "compiler":subprocess.check_output(["c++","--version"],text=True).splitlines()[0],
                "build":"CMake Release; -ffp-contract=off", "normal_checks":not args.no_normals,
                "path_sha256":path_sha,"patch_manifest_sha256":vp0.sha256(patch_path),
                "depth_atol":DEPTH_ATOL,"depth_rtol":DEPTH_RTOL,"parity":validations}
    vp0.write_json(args.out/"manifest.json",metadata)
    print(json.dumps(validations,indent=2),flush=True)
    if not all(v["passed"] for v in validations.values()):
        raise RuntimeError("Native parity gate failed")
    prefix = args.out/"cpp_bench"
    subprocess.run([binary,args.out/"B4.scene","bench",prefix,*cmd_extra],check=True)
    cpp = list(csv.DictReader(prefix.with_suffix(".csv").open()))
    py = benchmark_python(path,points,obs,pieces,centers,args.no_normals)
    with (args.out/"python_bench.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(py[0]))
        writer.writeheader()
        writer.writerows(py)
    np.testing.assert_array_equal([int(r["submitted"]) for r in cpp],[r["submitted"] for r in py])
    metrics = {"C++":summary(cpp),"Python":summary(py),"warmup_paths":1,
               "timing_scope":"CPU render only, single thread, excludes I/O and screen presentation"}
    vp0.write_json(args.out/"performance.json",metrics)
    metadata["status"]="parity_and_benchmark_passed"
    vp0.write_json(args.out/"manifest.json",metadata)
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
