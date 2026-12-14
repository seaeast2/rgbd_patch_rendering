"""Pair metrics. All differences are distance minus the comparator."""
import numpy as np
from scipy.ndimage import binary_dilation

P, D = 'camera_parent','distance'
GROUPS = ['neither','base_only','distance_only','both']


def avg(x):
    return float(x.mean()) if x.size else None


def pairs(mask):
    h,w=mask.shape
    k=np.arange(mask.size).reshape(mask.shape)
    a=np.r_[k[:,:-1].ravel(),k[:-1].ravel()]
    b=np.r_[k[:,1:].ravel(),k[1:].ravel()]
    ok=mask.flat[a]&mask.flat[b]
    return a[ok],b[ok]


def jump(x,a,b):
    return np.abs(x[a]-x[b]).mean(1)


def measure(gt,base,dist,kind='full',radius=True):
    u,v=base['valid'],dist['valid']
    m=u&v
    a,b=pairs(m)
    total=len(a)
    truth=gt.reshape(-1,3).astype(float)
    keep=np.ones(total,bool)
    if kind=='smooth':
        keep &= jump(truth,a,b)<=5
        for im in (base,dist):
            x,y=im['z'].flat[a],im['z'].flat[b]
            keep &= (np.minimum(x,y)>0)&(np.maximum(x,y)<=1.02*np.minimum(x,y))
    if kind=='dominant':
        for im in (base,dist):
            q=im['mix'].max(2)
            keep &= (q.flat[a]>=.8)&(q.flat[b]>=.8)
    a,b=a[keep],b[keep]
    n=len(a)
    out=dict(common=int(m.sum()),common_pct=100*m.mean(),base_cov=100*u.mean(),
             distance_cov=100*v.mean(),delta_pp=100*(v.mean()-u.mean()),
             base_only_pct=100*(u&~v).mean(),distance_only_pct=100*(v&~u).mean(),
             omega=n,total_pairs=total,retained_pct=100*n/total if total else None)
    boundaries,ends,errors,maes=[],[],[],[]
    for name,im in [('base',base),('distance',dist)]:
        rgb=im['rgb'].reshape(-1,3).astype(float)
        residual=rgb-truth
        er=jump(residual,a,b)
        mae=np.abs(residual).mean(1).reshape(m.shape)
        errors.append(er)
        maes.append(mae)
        s=im['src'].ravel()
        edge=s[a]!=s[b]
        boundaries.append(edge)
        mark=np.zeros_like(m)
        mark.flat[a[edge]]=True
        mark.flat[b[edge]]=True
        ends.append(mark)
        j=er[edge]
        vals=dict(mae=avg(mae[m]),G=avg(er),edges=len(j),R=100*len(j)/n if n else None,
                  J=avg(j),median=float(np.median(j)) if len(j) else None,
                  p95=float(np.percentile(j,95)) if len(j) else None,
                  S=float(j.sum()/n) if n else None,
                  H=avg(np.maximum(0,jump(rgb,a[edge],b[edge])-jump(truth,a[edge],b[edge]))))
        if 'cell' in im:
            c=im['cell'].ravel()
            vals['cell_edges']=int((c[a]!=c[b]).sum())
        if 'mix' in im:
            q=im['mix'].reshape(m.size,-1)
            vals['mix_tv']=avg(.5*np.abs(q[a]-q[b]).sum(1))
        out.update({name+'_'+k:x for k,x in vals.items()})
    for key in ['mae','G','S','R','J','H','mix_tv']:
        x,y=[out.get(label+'_'+key) for label in ('base','distance')]
        out['delta_'+key]=y-x if None not in (x,y) else None

    def split(code,diff,target,prefix):
        rows=[]
        for i,label in enumerate(GROUPS):
            values=diff[code==i]
            part=float(values.sum()/diff.size) if diff.size else None
            rows.append(dict(group=label,count=values.size,denominator=diff.size,
                             mean_delta=avg(values),contribution=part))
            out[prefix+label]=part
        assert sum(r['count'] for r in rows)==diff.size
        if diff.size:
            assert abs(sum(r['contribution'] for r in rows)-target)<1e-9
        return rows
    edges=split(boundaries[0]+2*boundaries[1],errors[1]-errors[0],out['delta_G'],'edge_')
    pixels=[]
    diff=maes[1]-maes[0]
    for r in ([0,1,3] if radius else [0]):
        x,y=[binary_dilation(t,iterations=r,mask=m) if r else t for t in ends]
        codes=x+2*y
        if not r:
            image=np.where(m,codes,4)
        rows=split(codes[m],diff[m],out['delta_mae'],f'px{r}_')
        pixels.extend(dict(row,radius=r) for row in rows)
    return out,edges,pixels,image,np.where(m,diff,0)


def fit(n,links):
    # Minimum norm fixes the sum in each connected component, including singletons.
    mat=np.zeros((len(links),n))
    for k,(i,j,_) in enumerate(links):
        mat[k,i],mat[k,j]=1,-1
    logs=np.linalg.lstsq(mat,[t for _,_,t in links],rcond=None)[0]
    return logs,np.clip(np.exp(logs),.8,1.25)


def estimate(store,views):
    pts=store.pts
    frames=pts['source_frame']
    y=pts['rgb'].mean(1)
    tables=[]
    for i,v in enumerate(views):
        ids=np.flatnonzero(frames==i)
        table=np.full(np.prod(v['grid_hw']),-1,int)
        table[pts['source_pixel'][ids]]=ids
        tables.append((ids,table,np.array(v['K']),np.array(v['world_to_camera'])))
    links,rows=[],[]
    for i,(ids,_,ki,ei) in enumerate(tables):
        for j in range(i+1,len(views)):
            _,table,k,e=tables[j]
            h,w=views[j]['grid_hw']
            xyz=store.xyz[ids]@e[:,:3].T+e[:,3]
            ok=xyz[:,2]>0
            proj=xyz[ok]@k.T
            x,v=np.rint(proj[:,:2]/proj[:,2:]).astype(int).T
            inside=(x>=0)&(x<w)&(v>=0)&(v<h)
            bin_id=(v*w+x)[inside]
            z=xyz[ok,2][inside]
            order=np.lexsort((ids[ok][inside],z,bin_id))
            first=order[np.unique(bin_id[order],return_index=True)[1]]
            a,b=ids[ok][inside][first],table[bin_id[first]]
            good=b>=0
            a,b,z=a[good],b[good],z[first][good]
            other=pts['source_depth'][b]
            back=(store.xyz[b]@ei[:,:3].T+ei[:,3])@ki.T
            pix=pts['source_pixel'][a].astype(int)
            wi=views[i]['grid_hw'][1]
            target=np.c_[pix%wi,pix//wi]
            err=np.linalg.norm(back[:,:2]/np.maximum(back[:,2:],1e-12)-target,axis=1)
            ok=(back[:,2]>0)&(err<=1)&(np.maximum(z,other)<=1.02*np.minimum(z,other))
            for u in (a,b):
                ok &= (y[u]>=16)&(y[u]<=239)
            count=int(ok.sum())
            value=float(np.median(np.log(y[b[ok]])-np.log(y[a[ok]]))) if count>=500 else None
            if value is not None:
                links.append((i,j,value))
            rows.append(dict(i=i,j=j,count=count,log_ratio=value))
    logs,gains=fit(len(views),links)
    rgb=pts['rgb']*gains[frames,None]
    result=np.clip(np.rint(rgb),0,255).astype('uint8')
    for i,(ids,*_) in enumerate(tables):
        rows.append(dict(i=i,log_gain=logs[i],gain=gains[i],
                         isolated=int(not any(i in (u,v) for u,v,_ in links)),
                         clipped_pct=100*(np.rint(rgb[ids])>255).mean(),
                         saturated_pct=100*(result[ids]==255).mean()))
    return rows,result


def recolor(im,rgb):
    out=np.zeros_like(im['rgb'])
    ok=im['valid']
    out[ok]=rgb[im['winner'][ok]]
    return dict(im,rgb=out)
