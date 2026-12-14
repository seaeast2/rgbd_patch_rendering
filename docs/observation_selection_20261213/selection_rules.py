"""Input-only observation selection. No target RGB, masks, file or evaluation API."""
from time import perf_counter
import numpy as np
from run_study import freeze_manifest, render, renderer

THRESHOLDS={'F':(.005,6,.70),'F-loose':(.010,12,.50),'F-strict':(.0025,3,.85)}
FILTERS={**{'F-'+x:x for x in ('G','C','H','GC','GH','CH')},**{x:'GCH' for x in THRESHOLDS}}
EPS=1e-9


def project(s,f,pos):
    # Same representative key as Domain.project, with cell-local grouping only.
    ids=np.flatnonzero(pos[s.obs_per_point])
    uv,z,positive=freeze_manifest.project(s.xyz[ids],f['k'],f['e'])
    hit,pix=render.raster_footprint(uv,f['shape'],'nearest')
    ids=ids[positive][hit]
    z=z[hit]
    obs=s.obs_per_point[ids]
    order=np.lexsort((s.tie[ids],z,pix,obs))
    keys=obs[order].astype('int64')*np.prod(f['shape'])+pix[order]
    i=order[np.flatnonzero(np.diff(keys,prepend=-1))]
    return obs[i],pix[i],ids[i],z[i]


def median_groups(groups,x,n):
    result=np.full(n,np.nan)
    if len(x):
        ix=np.lexsort((x,groups))
        count=np.bincount(groups,minlength=n)
        start=np.cumsum(count)-count
        mid=(2*start+count)[count>0]
        result[count>0]=(x[ix[mid//2]]+x[ix[(mid-1)//2]])*.5
    return result


def score(s,f,pos,k,projection,confidence):
    o,pix,point,z=projection
    cell=s.obs['piece_id']
    n,m=len(cell),len(k)
    h=np.bincount(o,minlength=n)
    assert np.array_equal(h>0,pos)
    cp=cell[o].astype('int64')*np.prod(f['shape'])+pix
    order=np.argsort(cp,kind='stable')
    start=np.flatnonzero(np.diff(cp[order],prepend=-1))
    length=np.diff(np.r_[start,len(cp)])
    c=cell[o[order[start]]]
    both=length==k[c]
    B=np.bincount(c,minlength=m)
    T=np.bincount(c[both],minlength=m)
    r=dict(possible=pos,k=k,h=h,T=T,B=B,cell=cell,view=s.obs['view_id'],
           G=np.full(n,np.nan),C=np.full(n,np.nan),
           H=np.divide(h,B[cell],where=pos,out=np.full(n,np.nan)))
    for size in range(3,int(k.max(initial=0))+1):
        slots=start[both & (length==size) & (T[c]>=4)]
        if not len(slots):
            continue
        idx=order[slots[:,None]+np.arange(size)]
        group=cell[o[idx[:,0]]]
        colors=s.pts['rgb'][point[idx]].astype('int16')
        unique,first=np.unique(group,return_index=True)
        which=o[idx[first]]
        r['G'][which]=0
        r['C'][which]=0
        for i in range(size):
            for j in range(i):
                x,y=z[idx[:,i]],z[idx[:,j]]
                g=np.maximum(x,y)/np.minimum(x,y)-1
                diff=np.abs(colors[:,i]-colors[:,j]).mean(1)
                for key,v in [('G',g),('C',diff)]:
                    val=median_groups(group,v,m)[unique]/(size-1)
                    r[key][which[:,i]]+=val
                    r[key][which[:,j]]+=val
    v=s.centers[r['view']]-s.obs['center']
    normal=s.obs['normal'].astype(float)
    length=np.linalg.norm(v,axis=1)
    good=s.obs['normal_valid'] & (length>0) & (np.linalg.norm(normal,axis=1)>0)
    cos=(normal*v).sum(1)/np.where(length>0,length,1)
    r['N']=np.where(good & pos & np.isfinite(cos),cos,np.nan)
    r['normal_valid']=s.obs['normal_valid'].copy()
    r['N_valid']=np.isfinite(r['N'])
    if confidence is not None:
        q=confidence[point].astype(float)
        r['Q']=median_groups(o,q,n)
        r['Q'][np.unique(o[~np.isfinite(q)])]=np.nan
        r['Q_valid']=np.isfinite(r['Q'])
    distance=np.linalg.norm(s.centers-f['camera'],axis=1)
    r['distance']=distance[r['view']]
    r['angle_score']=renderer.view_scores('angle',s.obs,s.cells,s.centers,f['camera'],distance,1.)
    r['point_count']=s.obs['count']
    return r


def parent_filter(s,f,r,excluded):
    # Enumerate every allowed preference, then use the P+ fallback per cell.
    pos,d=r['possible'],r['sel_D']
    parent=s.cells['parent_id']
    first=s.cells['candidate_first']
    fallback=np.where(pos[first],first,d)
    n=parent.max()+1
    distance=np.linalg.norm(s.centers-f['camera'],axis=1)
    best=np.full(n,len(d)+1)
    result=np.full_like(d,-1)
    preferred=np.full(n,-1)
    for view in np.argsort(distance,kind='stable'):
        ids=np.flatnonzero(pos & (r['view']==view))
        cells=r['cell'][ids]
        action=fallback.copy()
        action[cells]=ids
        available=np.bincount(parent[cells],minlength=n)>0
        penalty=np.bincount(parent[(action>=0)&excluded[action]],minlength=n)
        update=available & (penalty<best)
        best[update]=penalty[update]
        preferred[update]=view
        result[update[parent]]=action[update[parent]]
    return result,preferred


def decide(s,f,r,chosen):
    cell,pos,k=r['cell'],r['possible'],r['k']
    m=len(k)
    for key,old in [('D','distance'),('P','camera_parent'),('angle','angle'),('static','static')]:
        r['sel_'+key]=chosen[old].copy()
    d,p=r['sel_D'],r['sel_P']
    r['sel_P+']=np.where(p<0,d,p)
    ids=np.flatnonzero(pos)
    rank=ids[np.lexsort((ids,s.obs['local_patch_id'][ids],r['view'][ids],r['distance'][ids],cell[ids]))]
    r['rank_order']=rank

    def first(mask):
        cand=rank[mask[rank]]
        out=d.copy()
        ix=np.flatnonzero(np.diff(cell[cand],prepend=-1))
        out[cell[cand[ix]]]=cand[ix]
        return out

    assert np.array_equal(d,first(pos))
    for key in 'GCHNQ':
        if key not in r:
            continue
        val=r[key] if key in 'GC' else -r[key]
        valid=pos & np.isfinite(val)
        usable=(k>=2)&(np.bincount(cell[valid],minlength=m)==k)
        r['use_'+key]=usable
        best=np.full(m,np.inf)
        np.minimum.at(best,cell[valid],val[valid])
        r['sel_'+key]=first(valid & usable[cell] & (val<=best[cell]+EPS))
    for key in 'GC':
        valid=np.isfinite(r[key]) & pos
        med=median_groups(cell[valid],r[key][valid],m)
        r['delta_'+key]=r[key]-med[cell]
    mx=np.zeros(m,int)
    np.maximum.at(mx,cell,r['h'])
    r['max_h']=mx
    for name,rules in FILTERS.items():
        g,c,h=THRESHOLDS.get(name,THRESHOLDS['F'])
        reason=np.zeros(len(pos),'uint8')
        use=np.zeros(m,bool)
        for key,bit,flag in [('G',1,r['delta_G']>g),('C',2,r['delta_C']>c),('H',4,r['h']<h*mx[cell])]:
            if key in rules:
                eligible=r['use_'+key]
                if key=='H':
                    eligible=eligible & (mx>=4)
                use|=eligible
                reason[pos & eligible[cell] & flag]|=bit
        marked=reason!=0
        restored=(k>0)&(np.bincount(cell[marked],minlength=m)==k)
        final=marked & ~restored[cell]
        r['use_'+name]=use
        r['reason_'+name]=reason
        r['restored_'+name]=restored
        r['excluded_'+name]=final
        r['sel_'+name]=first(pos & ~final)
    pf0,_=parent_filter(s,f,r,np.zeros_like(pos))
    assert np.array_equal(pf0,r['sel_P+'])
    r['sel_PF'],r['preferred_PF']=parent_filter(s,f,r,r['excluded_F'])
    for key,a in r.items():
        if key.startswith('sel_'):
            use=a>=0
            assert pos[a[use]].all() and np.array_equal(cell[a[use]],np.flatnonzero(use))
            if key!='sel_P':
                assert np.array_equal(use,k>0)


def choose(s,f,confidence):
    if set(f)!={'camera','k','e','shape'}:
        raise ValueError('Only target camera geometry is allowed')
    t=perf_counter()
    chosen,pos,k=s.choose(f)
    t1=perf_counter()
    projection=project(s,f,pos)
    t2=perf_counter()
    r=score(s,f,pos,k,projection,confidence)
    t3=perf_counter()
    decide(s,f,r,chosen)
    return r,dict(visibility_baselines=t1-t,projection=t2-t1,score=t3-t2,selection=perf_counter()-t3)
