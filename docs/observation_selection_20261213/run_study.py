"""Cell observation study. Read frozen VP1 stores. Write a fresh, portable result bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
repo = next((p for p in [Path.cwd(), *HERE.parents]
             if (p / "experiments/VP2_render/render_patches.py").is_file()), None)
if repo is None:
    raise SystemExit("저장소 루트에서 실행하세요. experiments/VP2_render/render_patches.py가 필요합니다.")
sys.path.insert(0, str(repo))
try:
    import numpy as np
    import PIL
    from PIL import Image
    import scipy
    from experiments.VP2_render import render, render_patches as renderer
    from experiments.VP1_patches import build_patches
    from experiments.VP0_data import freeze_manifest, synthetic
except ImportError as exc:
    raise SystemExit(f"{exc}\n기존 실험용 Python 환경에서 실행하세요. numpy, scipy, Pillow가 필요합니다.")

SCENES = ["corridor", "office", "pipes", "meadow", "terrace", "path"]
NAMES = ["fixed", "static", "parent", "camera_parent", "distance", "angle"]
SPECIAL = {"corridor": ["0700"], "office": ["0250","0255"], "terrace": ["0283"]}
STUDY_VERSION = "2026-12-13.v2"
REFERENCE = "VP3_eth3d-13-replay-20261127-001/per_target.csv"

def write_csv(file, rows):
    if not rows:
        return
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(file, obj):
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def camera_parent(obs, cells, possible, distances):
    # B3 chooses one (source frame, source patch) pair. Here only the frame
    # must match. If missing, try the anchor, exactly as in B3.
    piece = obs["piece_id"]
    parent = cells["parent_id"][piece]
    view = obs["view_id"]
    valid = np.flatnonzero(possible)
    take = renderer.choose_first(parent[valid], distances[view[valid]], view[valid],
                                 obs["local_patch_id"][valid])
    ids = valid[take]
    preferred = np.full(int(parent.max()) + 1, -1, np.int32)
    preferred[parent[ids]] = view[ids]
    eligible = np.flatnonzero(possible & (view == preferred[parent]))
    chosen = np.full(len(cells["piece_id"]), -1, np.int32)
    chosen[piece[eligible]] = eligible
    first = cells["candidate_first"]
    recover = (chosen < 0) & possible[first]
    chosen[recover] = first[recover]
    return chosen

class Store:
    def __init__(self, data):
        self.obs, self.cells = data["obs"], data["pieces"]
        self.centers = np.asarray(data["centers"], dtype=float)
        self.pts = data["points"]
        self.xyz = self.pts["world_xyz"].astype(float)
        order = np.lexsort((self.pts["source_pixel"], self.pts["source_frame"]))
        self.order = order
        self.tie = np.empty(len(order), dtype=np.int32)
        self.tie[order] = np.arange(len(order))
        self.colors = self.pts["rgb"][order]
        self.score = -self.obs["count"].astype(float)
        # Each cell is assigned to the largest original sample set in advance.
        self.fixed = renderer.select("B4", self.obs, self.cells, np.ones(len(self.score), bool),
                                     np.zeros(len(self.centers)), scores=self.score)[0]
        if (self.fixed < 0).any() or sum(map(int, self.obs["count"])) != len(order):
            raise ValueError("Invalid VP1 store")
        self.obs_per_point = np.repeat(np.arange(len(self.score), dtype=np.int32), self.obs["count"])
        self.cell_per_point = self.obs["piece_id"][self.obs_per_point]

    def choose(self, f):
        obs, cells = self.obs, self.cells
        cam = f["camera"]
        possible = renderer.point_visibility(self.xyz, cam, f["k"], f["e"], f["shape"], obs, True)[0]
        d = np.linalg.norm(self.centers - cam, axis=1)
        a = renderer.view_scores("angle", obs, cells, self.centers, cam, d, 1.)
        def pick(method="B4", score=None):
            return renderer.select(method, obs, cells, possible, d, scores=score)[0]
        chosen = dict(fixed=np.where(possible[self.fixed], self.fixed, -1),
                      static=pick(score=self.score), parent=pick("B3"),
                      camera_parent=camera_parent(obs, cells, possible, d),
                      distance=pick(), angle=pick(score=a))
        eligible_count = np.bincount(obs["piece_id"][possible], minlength=len(self.fixed))
        for key, sel in chosen.items():
            use = sel >= 0
            if not possible[sel[use]].all() or not np.array_equal(obs["piece_id"][sel[use]],np.flatnonzero(use)):
                raise ValueError("Invalid selection: "+key)
            if key in ("distance", "static", "angle") and not np.array_equal(use, eligible_count > 0):
                raise ValueError("Missing eligible cell: "+key)
        return chosen, possible, eligible_count

    def points(self, f, sel):
        use = np.zeros(len(self.score), dtype=bool)
        use[sel[sel >= 0]] = True
        include = use[self.obs_per_point]
        rgb, _, tie, _ = render.rasterize(self.xyz[include], self.tie[include], self.colors,
                                         f["k"], f["e"], f["shape"])
        ok = tie >= 0
        win = np.full(tie.shape, -1, np.int32)
        win[ok] = self.order[tie[ok]]
        return {"rgb":rgb, "valid":ok, "winner":win, "choice":sel}

def pair_rows(scene, f, images, choices, backend):
    """Paired common masks. A coverage difference and a color error are distinct outcomes."""
    gt = f["rgb"]
    target = images["distance"]
    intersection = np.logical_and.reduce([im["valid"] for im in images.values()])
    for label, baseline in images.items():
        if label == "distance":
            continue
        base, cur = baseline["valid"], target["valid"]
        mask = base & cur
        m0, m1 = choices[label], choices["distance"]
        row = dict(scene=scene, frame=f["name"], backend=backend, baseline=label,
                   base_coverage_pct=100*base.mean(), distance_coverage_pct=100*cur.mean(),
                   delta_pp=100*(cur.mean()-base.mean()), common_pct=100*mask.mean(),
                   distance_only_pct=100*(cur & ~base).mean(), base_only_pct=100*(base & ~cur).mean(),
                   differing_cells=int((m0!=m1).sum()),
                   changed_with_both=int(((m0!=m1)&(m0>=0)&(m1>=0)).sum()),
                   base_mae=None, distance_mae=None, gain_mae=None, reduction_pct=None,
                   all_common_pct=100*intersection.mean(), gain_mae_all_common=None,
                   changed_winner_px=None, gain_mae_changed=None)
        if backend=="point":
            changed = mask & (baseline["winner"] != target["winner"])
            row["changed_winner_px"] = int(changed.sum())
        if gt is not None and mask.any():
            e0 = np.abs(baseline["rgb"].astype(float)-gt).mean(axis=-1)
            e1 = np.abs(target["rgb"].astype(float)-gt).mean(axis=-1)
            x, y = e0[mask].mean(), e1[mask].mean()
            row.update(base_mae=x,distance_mae=y,gain_mae=x-y,
                       reduction_pct=100*(x-y)/x if x>0 else None)
            if intersection.any():
                row["gain_mae_all_common"] = (e0[intersection]-e1[intersection]).mean()
            if backend=="point" and changed.any():
                row["gain_mae_changed"] = (e0[changed]-e1[changed]).mean()
        yield row

def fallback_result(scene, f, images, choices, backend):
    # Only the missing prior choices may change. Compare the images directly
    # because comparisons with distance generally have different common masks.
    a, b = choices["fixed"], choices["static"]
    if np.any((a >= 0) & (a != b)):
        raise ValueError("Static ranking replaced an available fixed observation")
    fixed, static = images["fixed"], images["static"]
    fa, sb = fixed["valid"], static["valid"]
    new, common = sb & ~fa, fa & sb
    record = dict(scene=scene,frame=f["name"],backend=backend,
                  recovered_cells=int(((a < 0) & (b >= 0)).sum()),
                  fixed_coverage_pct=100*fa.mean(),static_coverage_pct=100*sb.mean(),
                  delta_pp=100*(sb.mean()-fa.mean()),new_px=int(new.sum()),
                  lost_px=int((fa & ~sb).sum()),common_px=int(common.sum()),
                  fixed_common_mae=None,static_common_mae=None,gain_mae=None,static_new_mae=None)
    if f["rgb"] is not None:
        err = np.abs(static["rgb"].astype(float)-f["rgb"]).mean(axis=-1)
        if common.any():
            x = np.abs(fixed["rgb"][common].astype(float)-f["rgb"][common]).mean(axis=-1).mean()
            y = err[common].mean()
            record.update(fixed_common_mae=x,static_common_mae=y,gain_mae=x-y)
        if new.any():
            record["static_new_mae"] = err[new].mean()
    return record


def scene_summary(pairs):
    all_rows=[]
    fields=("base_coverage_pct","distance_coverage_pct","delta_pp","common_pct","gain_mae",
            "reduction_pct","all_common_pct","gain_mae_all_common")
    for backend,label in sorted({(x["backend"],x["baseline"]) for x in pairs}):
        group=[x for x in pairs if x["baseline"]==label and x["backend"]==backend
               and x["base_mae"] is not None and x["scene"] in SCENES[:5]]
        scenes=[]
        for scene in SCENES[:5]:
            rows=[x for x in group if x["scene"]==scene]
            if not rows:
                continue
            result=dict(backend=backend,baseline=label,scene=scene,n_frames=len(rows),
                        n_mae_improved=sum(int(x["gain_mae"]>0) for x in rows))
            for key in fields:
                values=[float(x[key]) for x in rows if x[key] is not None]
                result[key]=mean(values) if len(values)==len(rows) else None
            scenes.append(result)
        all_rows.extend(scenes)
        if len(group)==13 and len(scenes)==5:
            result=dict(backend=backend, baseline=label,scene="equal_weight_5",n_frames=13,
                        n_mae_improved=sum(x["n_mae_improved"] for x in scenes))
            for key in fields:
                result[key]=mean(x[key] for x in scenes) if all(x[key] is not None for x in scenes) else None
            all_rows.append(result)
    return all_rows

def check_old(pairs,results):
    file=results/REFERENCE
    if not file.is_file():
        file=repo/"results"/REFERENCE
    if not file.is_file():
        return [{"status":"MISSING_REFERENCE_CSV"}]
    with file.open(encoding="utf-8-sig") as fp:
        old={(x['scene'],x['target'][-4:],x['backend']):x for x in csv.DictReader(fp)}
    records=[]
    for cur in pairs:
        if cur["baseline"]!="parent" or cur["scene"] not in SCENES[:5]:
            continue
        key=(cur["scene"],cur["frame"],cur["backend"])
        ref=old.get(key)
        delta={}
        for a,b in [('base_coverage_pct','coverage_B3_pct'),('distance_coverage_pct','coverage_B4_pct'),
                    ('base_mae','common_mae_B3'),('distance_mae','common_mae_B4')]:
            delta[a+"_absdiff"]=abs(cur[a]-float(ref[b])) if ref and cur[a] is not None else None
        eps=1e-6 if key[2]=="point" else .01
        records.append(dict(scene=key[0],frame=key[1],backend=key[2],
                            status="OK" if all(v is not None and v<=eps for v in delta.values()) else "CHECK",**delta))
    return records


def demo():
    # Known two-view, flat-wall fixture. No ETH3D files or model weights required.
    vs, cams = [], []
    for i,x in enumerate((-.2,.2)):
        a=synthetic.input_observation("crossed",i,x,0,35)
        depth=a["depth_raw"].astype(float)
        k,e=a["intrinsics"],a["extrinsics"]
        world,ids,_=freeze_manifest.unproject(depth,k,e)
        vs.append(dict(world=world,ids=ids,k=k,e=e,depth=depth,rgb=a["rgb_processed"],
                       labels=a["local_patch_id"].ravel()))
        cams.append({"K":k.tolist(),"center":[x,0,0],"world_to_camera":e.tolist()})
    maps,anchors,*_=build_patches.make_pieces(vs,.05,[0,1],"footprint")
    points,obs,pieces=build_patches.materialize(vs,maps,anchors,[0,1])
    frames=[]
    for i,x in enumerate(np.linspace(-.2,.2,60)):
        e=synthetic.camera(x)
        frames.append(dict(name=f"{i:03d}",camera=np.array([x,0,0]),k=synthetic.K,
                           e=e,shape=synthetic.SHAPE,rgb=synthetic.ray_scene("crossed",e)[0]))
    return dict(points=points,obs=obs,pieces=pieces,centers=np.array([v["center"] for v in cams]),
                frames=frames,view_data=cams,source_ids=["A","B"],reference_sources=["synthetic"])

def take(scene,frame,all_photos):
    if scene=="demo":
        return frame in ("029","030")
    if scene=="path":
        return frame in ("000","015","028","029","030","031","032","044","059")
    return all_photos or frame in SPECIAL.get(scene,[])

def save_points(folder,scene,f,out,store,possible):
    from captures import export
    from cell_trace import export as export_trace
    folder.mkdir(parents=True,exist_ok=True)
    export(folder,scene,f,out,store.pts,store.obs,store.cells)
    if f["rgb"] is not None:
        export_trace(folder,scene,f,out,store.pts,store.obs,store.cells)
    np.savez_compressed(folder/"choices.npz",visible=possible,
                        **{key:x["choice"] for key,x in out.items()})
    cp=out["camera_parent"]
    Image.fromarray(cp["rgb"]).save(folder/"camera_parent_rgb.png")
    Image.fromarray(cp["valid"].astype(np.uint8)*255).save(folder/"camera_parent_coverage.png")

def process(data,scene,root,args,rows,metrics,backup,log):
    directory=root/scene
    directory.mkdir()
    store=Store(data)
    summary={"source_ids":data["source_ids"],"gt_origin":data["reference_sources"],
             "n_points":len(store.xyz),"n_cells":len(store.fixed),
             "n_shared":int(np.count_nonzero(store.cells["candidate_count"]>1)),
             "n_obs":len(store.score),"frames":[f["name"] for f in data["frames"]]}
    write_json(directory/"inputs.json",summary)
    prev={}
    for f in data["frames"]:
        name=f["name"]
        snap=take(scene,name,args.all_photos)
        choices,possible,counts=store.choose(f)
        out={key:store.points(f,sel) for key,sel in choices.items()}
        this=list(pair_rows(scene,f,out,choices,"point"))
        rows.extend(this)
        backup.append(fallback_result(scene,f,out,choices,"point"))
        for method,sel in choices.items():
            current=out[method]
            switches=continuous=None
            if scene in ("path","demo") and method in prev:
                both=(prev[method]>=0)&(sel>=0)
                switches=int(np.sum((prev[method]!=sel)&both))
                continuous=int(both.sum())
            prev[method]=sel
            metrics.append(dict(scene=scene,frame=name,method=method,
                           available=int(possible.sum()),multi_eligible=int((counts>1).sum()),
                           selected=int((sel>=0).sum()),submitted=int(store.obs["count"][sel[sel>=0]].sum()),
                           continuous=continuous,switches=switches,
                           coverage_pct=100*current["valid"].mean()))
        if snap:
            save_points(directory/name,scene,f,out,store,possible)
        if scene=="demo":
            if any(not z["valid"].all() for z in out.values()):
                raise RuntimeError("Synthetic wall not fully covered")
            n=int((out["parent"]["winner"][60:]!=out["distance"]["winner"][60:]).sum())
            if n!=(0 if int(name)<30 else 8820):
                raise RuntimeError(f"Synthetic wall changed {n} pixels at {name}")
        if args.gaussian and scene not in ("path","demo") and not log.get("gpu_error"):
            try:
                import gaussian_pass as gpu
                gaussian=gpu.render_selected(data,f,choices)
                rows.extend(list(pair_rows(scene,f,gaussian,choices,"gaussian")))
                backup.append(fallback_result(scene,f,gaussian,choices,"gaussian"))
                if snap:
                    gdir=directory/name/"gaussian"
                    gdir.mkdir()
                    for key,g in gaussian.items():
                        Image.fromarray(g["rgb"]).save(gdir/(key+"_rgb.png"))
                        Image.fromarray(g["valid"].astype(np.uint8)*255).save(gdir/(key+"_coverage.png"))
            except Exception as exc:
                log["gpu_error"]=f"{scene}/{name} {type(exc).__name__}: {exc}"
                print("GPU pass stopped. Point measurements continue.",log["gpu_error"])
        if snap or scene not in ("path","demo"):
            print(f"{scene}/{name}   point coverage {out['distance']['valid'].mean():.3%}",flush=True)

def reconcile_path(rows):
    result={}
    for method,expected in [("parent",149),("distance",556),("angle",556)]:
        path=[x for x in rows if x["scene"]=="path" and x["method"]==method]
        if path:
            total=sum(x["switches"] or 0 for x in path)
            mid=[x["switches"] for x in path if 29<=int(x["frame"])<=32]
            ok=len(path)==60 and total==expected
            if method=="distance":ok=ok and mid==[0,555,0,0]
            if method=="angle":ok=ok and mid==[31,365,135,24]
            result[method]={"frames":len(path),"switches":total,"mid_29_32":mid,"status":"OK" if ok else "CHECK"}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=repo/"results")
    p.add_argument("--images",type=Path,help="Root with original ETH3D undistorted images, only needed if VP0_gt is missing")
    p.add_argument("--out",type=Path,help="A NEW result directory, must not exist yet")
    p.add_argument("--scenes",nargs="+",choices=SCENES,default=SCENES)
    p.add_argument("--check",action="store_true",help="Verify files without rendering or writing")
    p.add_argument("--demo",action="store_true",help="Run only the synthetic check")
    p.add_argument("--all-photos",action="store_true",help="Save PNGs for all 13 real targets")
    p.add_argument("--gaussian",action="store_true",help="Also render the 13 real targets with the original VP5 CUDA backend")
    args=p.parse_args()
    if args.demo and (args.gaussian or args.check):
        p.error("--demo is an independent CPU smoke test")
    from scene_io import load_scene, preflight
    render.check_collision()
    cases=["demo"] if args.demo else list(dict.fromkeys(args.scenes))
    log={"version":STUDY_VERSION,"python":platform.python_version(),"numpy":np.__version__,
         "scipy":scipy.__version__,"Pillow":PIL.__version__,"requested":cases,
         "methods":NAMES,"gaussian_requested":args.gaussian, "errors":{}, "completed":[],
         "code_hashes":{f.name:digest(f) for f in [*HERE.glob("*.py"),Path(renderer.__file__),Path(render.__file__)]}}
    if args.gaussian:
        import gaussian_pass as gpu
        err=gpu.preflight()
        if err:
            log["gpu_error"]=" | ".join(err)
            print("GPU check:",log["gpu_error"])
        else:
            import torch,gsplat
            log["gpu"]={"torch":str(torch.__version__),"gsplat":str(getattr(gsplat,"__version__","unknown")),
                        "device":torch.cuda.get_device_name(),"cuda":str(torch.version.cuda)}
            print("VP5 GPU check OK")
    if args.check:
        errors=[]
        for scene in cases:
            issues=preflight(args.results,args.images,scene)
            print(scene,":",("\n".join(issues) if issues else "OK"),flush=True)
            errors.extend(issues)
        return int(bool(errors or log.get("gpu_error")))
    root=args.out or repo/("cell_demo_" if args.demo else "cell_results_")
    if args.out is None:
        root=root.with_name(root.name+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    archive=root.with_name(root.name+".zip")
    if root.exists() or archive.exists():
        p.error("Choose a new output folder. Existing results are not overwritten.")
    root.mkdir(parents=True)
    rows=[];metrics=[];backup=[]
    for scene in cases:
        try:
            dataset=demo() if scene=="demo" else load_scene(args.results,args.images,scene)
            process(dataset,scene,root,args,rows,metrics,backup,log)
            log["completed"].append(scene)
            del dataset
        except Exception as exc:
            log["errors"][scene]=f"{type(exc).__name__}: {exc}"
            print("ERROR",scene,log["errors"][scene],flush=True)
            traceback.print_exc()
        write_csv(root/"pairs.csv",rows)
        write_csv(root/"selection.csv",metrics)
        write_csv(root/"fallback.csv",backup)
        write_json(root/"run.json",log)
    # Partial scenes are kept for inspection but never enter the scene-level summary.
    eligible=[x for x in rows if x["scene"] in log["completed"] and
              (not log.get("gpu_error") or x["backend"]=="point")]
    write_csv(root/"summary.csv",scene_summary(eligible))
    old=[] if args.demo else check_old(eligible,args.results)
    write_csv(root/"baseline_check.csv",old)
    log["motion_check"]=reconcile_path(metrics)
    log["baseline_review_required"]=any(x["status"]!="OK" for x in old)
    review=(bool(log["errors"]) or bool(log.get("gpu_error")) or log["baseline_review_required"] or
            any(v["status"]!="OK" for v in log["motion_check"].values()))
    log["status"]="CHECK" if review else "OK"
    write_json(root/"run.json",log)
    with ZipFile(archive,mode="x",compression=ZIP_DEFLATED,compresslevel=4) as z:
        for file in sorted(root.rglob("*")):
            if file.is_file():
                z.write(file,file.relative_to(root))
    print(f"{log['status']} | {archive}",flush=True)
    return int(review)

if __name__=="__main__":
    raise SystemExit(main())

