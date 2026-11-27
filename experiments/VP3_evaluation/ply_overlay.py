"""Export one native-RGB PLY and capture its visible points with a CPU depth buffer."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.VP0_data import freeze_manifest as vp0

VERTEX = np.dtype([(n,"<f4") for n in ("x","y","z")]+[(n,"u1") for n in ("red","green","blue")])


def capture(xyz, rgb, k, e, size, radius):
    cam=xyz@e[:,:3].T+e[:,3]
    front=np.flatnonzero(cam[:,2]>1e-5)
    q=cam[front]@k.T
    uv=np.rint(q[:,:2]/q[:,2,None]).astype(int)
    w,h=size
    order=np.argsort(cam[front,2],kind="stable")[::-1]
    # The nearest center wins every pixel of its square point footprint.
    depth=np.full(h*w,np.inf)
    out=np.full((h*w,3),28,np.uint8)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            u,v=uv[order].T
            x,y=u+dx,v+dy
            ok=(x>=0)&(x<w)&(y>=0)&(y<h)
            pix=y[ok]*w+x[ok]
            src=front[order[ok]]
            z=cam[src,2]
            np.minimum.at(depth,pix,z)
            keep=z==depth[pix]
            out[pix[keep]]=rgb[src[keep]]
    return Image.fromarray(out.reshape(h,w,3))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("patches","path","out"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    points=a.patches/"points.npz"
    meta=json.loads((a.patches/"manifest.json").read_text())
    assert meta["intersection"]=="footprint" and vp0.sha256(points)==meta["output_sha256"]["points.npz"]
    with np.load(points) as z:
        xyz,rgb=z["world_xyz"],z["rgb"]
        source=z["source_frame"].copy()
        views=np.unique(source,return_counts=True)[1]
    vertices=np.empty(len(xyz),dtype=VERTEX)
    for j,key in enumerate(("x","y","z")):vertices[key]=xyz[:,j]
    for j,key in enumerate(("red","green","blue")):vertices[key]=rgb[:,j]
    ply=a.out/"corridor_union.ply"
    header=("ply\nformat binary_little_endian 1.0\nelement vertex "+str(len(xyz))+"\n"+
            "".join(f"property float {n}\n" for n in ("x","y","z"))+
            "".join(f"property uchar {n}\n" for n in ("red","green","blue"))+"end_header\n").encode()
    with ply.open("wb") as f:f.write(header);vertices.tofile(f)
    restored=np.fromfile(ply,VERTEX,offset=len(header))
    np.testing.assert_array_equal(vertices,restored)
    xyz=np.column_stack([restored[n] for n in ("x","y","z")]).astype(float)
    rgb=np.column_stack([restored[n] for n in ("red","green","blue")])
    path=json.loads(a.path.read_text())
    frame=path["frames"][0]; e=np.array(frame["world_to_camera"]);k=np.array(frame["K"])
    view=capture(xyz,rgb,k,e,(624,416),0)
    view.save(a.out/"union_target.png")
    # Tilt the calibrated cloud into an oblique exterior view and fit its central extent.
    cam=xyz@e[:,:3].T+e[:,3]
    center=np.median(cam,axis=0)
    angle=np.deg2rad(59); tilt=np.deg2rad(-22)
    rot=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    rot=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]])@rot
    local=(cam-center)@rot.T; span=np.ptp(np.percentile(local,[1,99],axis=0),axis=0)
    local[:,2]+=max(span)*2.1
    ratio=local[:,:2]/np.maximum(local[:,2,None],.001)
    lo,hi=np.percentile(ratio,[.2,99.8],axis=0)
    scale=min(850/(hi-lo)[0],530/(hi-lo)[1])
    c=np.array([450,285])-(hi+lo)*scale/2
    overview=capture(local,rgb,np.array([[scale,0,c[0]],[0,scale,c[1]],[0,0,1]]),np.eye(4)[:3],(900,570),0)
    overview.save(a.out/"union_oblique.png")
    roi=(16,68,156,208)
    # Count distinct input cameras that project a sample to each ROI pixel.
    cam=xyz@e[:,:3].T+e[:,3]
    front=np.flatnonzero(cam[:,2]>1e-5)
    q=cam[front]@k.T
    x,y=np.rint(q[:,:2]/q[:,2,None]).astype(int).T
    inside=(x>=roi[0])&(x<roi[2])&(y>=roi[1])&(y<roi[3])
    width=roi[2]-roi[0]
    area=width*(roi[3]-roi[1])
    pix=(y[inside]-roi[1])*width+x[inside]-roi[0]
    visits=np.unique(source[front[inside]].astype(np.int64)*area+pix)
    counts=np.bincount(visits%area,minlength=area)
    crop=view.crop(roi).resize((288,288),Image.Resampling.NEAREST)
    sheet=Image.new("RGB",(1196,309),"white")
    sheet.paste(overview.resize((446,288),Image.Resampling.LANCZOS),(0,21))
    marked=view.copy();ImageDraw.Draw(marked).rectangle((roi[0],roi[1],roi[2]-1,roi[3]-1),outline="yellow",width=2)
    sheet.paste(marked.resize((432,288),Image.Resampling.LANCZOS),(461,21))
    sheet.paste(crop,(908,21))
    draw=ImageDraw.Draw(sheet)
    for x,label in [(0,"(a) Oblique view of the merged PLY"),(461,"(b) Raw point projection at camera 0700"),(908,"(c) Same pixels, enlarged")]:
        draw.text((x+1,2),label,fill="black")
    sheet.save(a.out/"comparison.png")
    vp0.write_json(a.out/"manifest.json",dict(ply_sha256=vp0.sha256(ply),source_sha256=vp0.sha256(points),path_sha256=vp0.sha256(a.path),source_samples=views.tolist(),vertices=len(xyz),roi_xyxy=roi,roi_pixels=area,roi_multiple_source_pixels=int((counts>=2).sum()),renderer="CPU nearest-point z-buffer; RGB and world XYZ reloaded from a single binary PLY",target=frame["target_id"],code_sha256=vp0.sha256(__file__)))

if __name__=="__main__": main()
