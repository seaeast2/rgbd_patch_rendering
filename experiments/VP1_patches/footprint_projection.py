"""Project original patch support without segmenting a reprojected point raster."""

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0


def native_triangles(view, rel):
    """Use only adjacent same-label pixels on the same local depth layer."""
    depth = view["depth"].ravel()
    labels = view["labels"]
    grid = np.arange(depth.size).reshape(view["depth"].shape)
    tl,tr,bl,br = grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]
    triangles = np.concatenate([np.stack((a,b,c),axis=-1).reshape(-1,3)
                                for a,b,c in ((tl,tr,br),(tl,br,bl))])
    z = depth[triangles]
    p = labels[triangles]
    valid = ((p[:,0]>0) & np.all(p==p[:,:1],axis=1)
             & np.all(np.isfinite(z) & (z>vp0.NEAR),axis=1)
             & (z.max(axis=1)<=z.min(axis=1)*(1+rel)))
    return triangles[valid]


def coordinates(source,target):
    size = target["depth"].size
    uv,z,valid = vp0.project(source["world"],target["k"],target["e"])
    grid_uv = np.full((size,2),np.nan)
    grid_z = np.full(size,np.nan)
    grid_uv[source["ids"][valid]] = uv
    grid_z[source["ids"][valid]] = z
    return grid_uv,grid_z


def rasterize_footprint(source,target,rel):
    """Rasterize the original patch triangles and test front depth against the target."""
    h,w = target["depth"].shape
    uv,z = coordinates(source,target)
    triangles = native_triangles(source,rel)
    triangles = triangles[np.isfinite(z[triangles]).all(axis=1)]
    xy = uv[triangles]
    clipped_min = np.maximum(xy.min(axis=1),[0,0])
    clipped_max = np.minimum(xy.max(axis=1),[w-1,h-1])
    inside = np.all(np.ceil(clipped_min)<=np.floor(clipped_max),axis=1)
    lower = np.ceil(clipped_min[inside]).astype(np.int64)
    upper = np.floor(clipped_max[inside]).astype(np.int64)
    triangles,xy = triangles[inside],xy[inside]
    span = upper-lower+1
    sizes = span[:,0]*span[:,1]
    prefix = np.r_[0,np.cumsum(sizes)]
    best_z = np.full(h*w,np.inf)
    best_label = np.full(h*w,-1,np.int32)
    # Bound the expanded triangle bounding boxes. Typical images test only a few
    # pixel centers per native triangle.
    start = 0
    while start<len(triangles):
        end = max(start+1,int(np.searchsorted(prefix,prefix[start]+1_000_000,side="right")-1))
        idx = np.repeat(np.arange(start,end),sizes[start:end])
        local = np.arange(len(idx))+prefix[start]-prefix[idx]
        row,col = np.divmod(local,span[idx,0])
        px,py = lower[idx,0]+col,lower[idx,1]+row
        a,b,c = xy[idx].transpose(1,0,2)
        p = np.column_stack((px,py))-a
        u,v = b-a,c-a
        det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
        nonzero = abs(det)>1e-12
        beta = np.divide(p[:,0]*v[:,1]-p[:,1]*v[:,0],det,out=np.zeros_like(det),where=nonzero)
        gamma = np.divide(u[:,0]*p[:,1]-u[:,1]*p[:,0],det,out=np.zeros_like(det),where=nonzero)
        inside_triangle=nonzero & (beta>=-1e-9) & (gamma>=-1e-9) & (beta+gamma<=1+1e-9)
        idx=idx[inside_triangle]
        beta,gamma=beta[inside_triangle],gamma[inside_triangle]
        t=triangles[idx]
        # Camera Z is perspective-correct via reciprocal depth interpolation.
        interp=1/((1-beta-gamma)/z[t[:,0]]+beta/z[t[:,1]]+gamma/z[t[:,2]])
        loc=py[inside_triangle]*w+px[inside_triangle]
        label=source["labels"][t[:,0]]
        order=np.lexsort((label,interp,loc))
        loc=loc[order]
        first=np.r_[True,np.diff(loc)!=0] if len(loc) else np.empty(0,bool)
        loc,depth,lab=loc[first],interp[order[first]],label[order[first]]
        keep=(depth<best_z[loc]) | ((depth==best_z[loc]) & (lab<best_label[loc]))
        best_z[loc[keep]],best_label[loc[keep]]=depth[keep],lab[keep]
        start=end

    target_depth=target["depth"].ravel()
    agreement=(np.isfinite(best_z) & np.isfinite(target_depth) & (target_depth>vp0.NEAR)
               & (best_z<=target_depth*(1+rel)) & (best_z*(1+rel)>=target_depth))
    best_label[~agreement]=-1
    best_z[~agreement]=np.nan
    return best_label,best_z,uv,z


def assign_samples(source,target,footprint,valid_anchor,available_source,rel):
    """Map existing source samples to a compatible intersection on the anchor grid."""
    label,z_raster,uv,z=footprint
    h,w=target["depth"].shape
    pixels=source["ids"][available_source[source["ids"]]&np.isfinite(z[source["ids"]])]
    x,y=np.rint(uv[pixels]).astype(np.int64).T
    visible=(x>=0)&(x<w)&(y>=0)&(y<h)
    pixels=pixels[visible]
    at=y[visible]*w+x[visible]
    target_z=target["depth"].ravel()[at]
    raster_z=z_raster[at]
    agree=(valid_anchor[at] & (label[at]==source["labels"][pixels])
           & (z[pixels]<=target_z*(1+rel)) & (z[pixels]*(1+rel)>=target_z)
           & (z[pixels]<=raster_z*(1+rel)) & (z[pixels]*(1+rel)>=raster_z))
    return pixels[agree],at[agree]
