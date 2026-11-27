"""Create thesis figures from frozen per-frame results, with no metric fitting."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def make_curves(root, out):
    baselines = root/"VP2_corridor-baselines-20261127-001"
    selection = root/"VP2_corridor-distance-20261127-001"
    methods = {
        "B0":root/"VP2_corridor-b0-20261127-001"/"metrics.csv",
        "B1":baselines/"VP2_B1"/"metrics.csv",
        "B2":baselines/"VP2_B2_size1"/"metrics.csv",
        "B3":selection/"B3_metrics.csv",
        "B4":selection/"B4_metrics.csv",
        "B5":root/"VP2_corridor-B5-20261127-001"/"VP2_B5"/"metrics.csv",
    }
    boundary = root/"VP3_synthetic-duplicate-neg10-20261127-001"/"frames.csv"
    variants = {v:root/f"VP2_corridor-{v}-20261127-001"/"B4_metrics.csv"
                for v in ("distance","angle","hysteresis","hysteresis-reverse")}
    colors=dict(zip(methods,["#8064a2","#222222","#bd5b15","#2a72ad","#13805e","#a53b5a"]))
    fig, axes=plt.subplots(3,1,figsize=(8.5,9.5),layout="constrained")
    axes[0].axvspan(.1,.9,color="#eeeeee",zorder=0)
    for method,path in methods.items():
        data=rows(path)
        axes[0].plot([float(r["alpha"]) for r in data],[100*float(r["coverage"]) for r in data],
                     label=method,color=colors[method],linestyle="--" if method=="B5" else "-")
    axes[0].set(xlabel="Normalized path position",ylabel="Coverage (%)",title="A. ETH3D corridor path")
    axes[0].legend(ncol=6,fontsize=8,loc="lower center")
    data=rows(boundary)
    for method in methods:
        selected=[r for r in data if r["method"]==method]
        axes[1].plot([int(r["frame"]) for r in selected],[float(r["surface_boundary_f1"]) for r in selected],
                     label=method,color=colors[method],linewidth=1.5 if method=="B4" else 1,
                     linestyle=":" if method in ("B4","B5") else "-")
    axes[1].set(xlabel="Frame (zero-based)",ylabel="Boundary F1 (2 px)",title="B. Synthetic foreground, −10% local depth perturbation")
    axes[1].legend(ncol=6,fontsize=8,loc="lower center")
    for variant,path in variants.items():
        data=sorted(rows(path),key=lambda r:int(r["frame"]))
        axes[2].step([int(r["frame"]) for r in data],[int(r["source_switch_pieces"]) for r in data],
                     where="mid",label=variant)
    axes[2].set(xlabel="Frame (zero-based)",ylabel="Switching pieces",title="C. Corridor B4 observation switches")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(out/"path_metrics.pdf")
    fig.savefig(out/"path_metrics.png",dpi=160)
    plt.close(fig)
    return {*methods.values(),boundary,*variants.values()}


def method_diagram(out):
    fig,ax=plt.subplots(figsize=(10.5,3.1),layout="constrained")
    ax.set(xlim=(0,10.4),ylim=(0,2.85))
    ax.axis("off")
    styles={"blue":"#8bc2e6","green":"#88cbb3","occlusion":"#f5e6c9"}
    origins=(.20,2.90,5.60,8.30)
    for x,title in zip(origins,("Observation A","Observation B","Common pieces","Viewport selection")):
        ax.text(x,2.55,title,fontsize=10,weight="bold")
    def block(i, x,y,w,h,style,tag):
        left=origins[i]+x
        ax.add_patch(Rectangle((left,y),w,h,facecolor=styles[style],edgecolor="#34454b"))
        ax.text(left+w/2,y+h/2,tag,ha="center",va="center",fontsize=9)
    block(0,0,.45,1.7,1.68,"blue","A1")
    block(1,0,1.29,1.7,.84,"green","B1")
    block(1,0,.45,1.12,.84,"green","B2")
    block(1,1.12,.45,.58,.84,"occlusion","gap")
    block(2,0,1.29,1.7,.84,"blue","A1 ∩ B1")
    block(2,0,.45,1.12,.84,"green","A1 ∩ B2")
    block(2,1.12,.45,.58,.84,"occlusion","A1 only")
    block(3,0,1.29,1.7,.84,"green","choose B1")
    block(3,0,.45,1.12,.84,"blue","choose A1")
    block(3,1.12,.45,.58,.84,"occlusion","A1")
    for x in (2.30,5.0,7.70):
        ax.annotate("",xy=(x+.35,1.29),xytext=(x-.25,1.29),
                    arrowprops={"arrowstyle":"->","color":"#34454b"})
    ax.text(5.60,.10,"Mutual reprojection and depth agreement define shared support.",fontsize=8)
    fig.savefig(out/"patch_method.pdf")
    fig.savefig(out/"patch_method.png",dpi=160)
    plt.close(fig)


def holdout_crop(root,out):
    paths={
        "Reference RGB":root/"VP0_corridor-holdout-aligned-20261127-001"/"VP0_gt"/"000.png",
        "B3":root/"VP2_corridor-holdout-B3B4-20261127-001"/"VP2_B3"/"VP2_rgb"/"000.png",
        "B4":root/"VP2_corridor-holdout-B3B4-20261127-001"/"VP2_B4"/"VP2_rgb"/"000.png",
        "Fixed 3DGS":root/"VP5_corridor-holdout-fixed-20261127-001"/"VP5_rgb"/"000.png",
        "Optimized 3DGS":root/"VP5_corridor-holdout-optimized-20261127-001"/"VP5_rgb"/"000.png",
    }
    crop=(325,105,609,336)
    sheet=Image.new("RGB",(len(paths)*284,255),"white")
    draw=ImageDraw.Draw(sheet)
    for i,(name,path) in enumerate(paths.items()):
        draw.text((i*284+5,4),name,fill="black")
        with Image.open(path) as image:
            sheet.paste(image.crop(crop),(i*284,24))
    sheet.save(out/"holdout_0700_failure_crop.png")
    return set(paths.values()), crop


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    metrics=make_curves(args.root,args.out)
    method_diagram(args.out)
    photos,crop=holdout_crop(args.root,args.out)
    vp0.write_json(args.out/"manifest.json",{"stage":"VP3","status":"passed",
        "inputs":{str(p):vp0.sha256(p) for p in sorted(metrics|photos)},
        "holdout_crop_xyxy":crop,"holdout_crop_role":"qualitative; selected for figures after evaluation",
        "code_sha256":vp0.sha256(__file__),
        "output_sha256":{p.name:vp0.sha256(p) for p in sorted(args.out.iterdir())}})


if __name__=="__main__":
    main()
