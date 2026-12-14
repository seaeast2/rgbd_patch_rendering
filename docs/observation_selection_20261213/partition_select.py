"""Blind projection and region selection. All point indices use canonical source order."""
import numpy as np
from types import SimpleNamespace as NS
from run_study import render,freeze_manifest as vp
from selection_rules import score,decide
from partition_space import index


def projection(c,f):
    if set(f)!={'k','e','camera','shape'}:
        raise ValueError('Only camera geometry is accepted')
    uv,z,positive=vp.project(c.xyz,f['k'],f['e'])
    hits,px=render.raster_footprint(uv,f['shape'],'nearest')
    ids=np.flatnonzero(positive)[hits]
    z=z[hits]
    order=np.lexsort((ids,z,px))
    return NS(ids=ids[order].astype('i'),px=px[order].astype('i'),z=z[order],
              U=(np.bincount(px,minlength=np.prod(f['shape']))>0).reshape(f['shape']))


def distance(c,idx,f,possible):
    rank=np.argsort(np.linalg.norm(c.centers-f['camera'],axis=1),kind='stable')
    keys=(np.argsort(rank)[idx.view]*len(possible)+np.arange(len(possible)))
    best=np.full(idx.n,len(c.centers)*len(possible),'int64')
    np.minimum.at(best,idx.cell[possible],keys[possible])
    return np.where(best==len(c.centers)*len(possible),-1,best%len(possible)).astype('i')


def select(c,idx,f,pr,filtered=False):
    obs=idx.obs[pr.ids]
    pos=np.bincount(obs,minlength=len(idx.cell))>0
    assert pos[obs].all() and np.array_equal(np.bincount(pr.px[pos[obs]],minlength=pr.U.size)>0,pr.U.ravel())
    d=distance(c,idx,f,pos)
    k=np.bincount(idx.cell[pos],minlength=idx.n)
    data=dict(possible=pos,D=d,k=k)
    if not filtered:
        return data
    # Pixel runs already sorted by z and original ID. Keep the first per observation.
    keys=pr.px.astype('int64')*len(pos)+obs
    take=np.unique(keys,return_index=True)[1]
    pro=(obs[take],pr.px[take],pr.ids[take],pr.z[take])
    # Adapter for experiment 9. N/angle are unused, normals never affect visibility.
    zeros=np.zeros((len(pos),3))
    first=np.r_[0,np.cumsum(np.bincount(idx.cell))[:-1]]
    s=NS(centers=c.centers,pts={'rgb':c.rgb},cells=dict(parent_id=np.arange(idx.n),candidate_first=first),
         obs=dict(piece_id=idx.cell,view_id=idx.view,count=np.bincount(idx.obs),center=zeros,
                  normal_valid=np.zeros(len(pos),bool),normal=zeros,local_patch_id=np.zeros(len(pos),'i')))
    r=score(s,f,pos,k,pro,None)
    # Each region is independent. Only F and its exclusion masks are retained.
    decide(s,f,r,dict(distance=d,camera_parent=d,angle=d,static=d))
    data.update(F=r['sel_F'],reason=r['reason_F'],excluded=r['excluded_F'],usable=r['use_F'],
                restored=r['restored_F'],common=r['T'],hits=r['h'])
    return data


def winners(idx,pr,chosen):
    if chosen is None:
        take=np.arange(len(pr.ids))
    else:
        active=np.zeros(len(idx.cell),bool)
        active[chosen[chosen>=0]]=True
        take=np.flatnonzero(active[idx.obs[pr.ids]])
    first=take[np.flatnonzero(np.diff(pr.px[take],prepend=-1))]
    win=np.full(pr.U.shape,-1,'i')
    win.flat[pr.px[first]]=pr.ids[first]
    return win


def validate_render(c,idx,f,sel,win):
    # Reverse submission order to check the (source_frame, source_pixel) tie break.
    if sel is None:
        ids=np.arange(len(c.xyz))
    else:
        ids=np.flatnonzero(sel[idx.labels]==idx.obs)
    ids=ids[::-1]
    rgb,_,ref,_=render.rasterize(c.xyz[ids],ids,c.rgb,f['k'],f['e'],f['shape'])
    assert np.array_equal(ref,win)
    ok=win>=0
    assert np.array_equal(rgb[ok],c.rgb[win[ok]]) and not rgb[~ok].any()
