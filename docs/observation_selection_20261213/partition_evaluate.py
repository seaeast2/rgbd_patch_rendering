"""Read frozen region and selection arrays before accessing references."""
from pathlib import Path
from functools import lru_cache
from time import perf_counter as clock
import json
import numpy as np
from partition_freeze import make_inputs,identifiers,usage
from partition_input import PRIMARY
from partition_space import index
from partition_select import projection,winners,validate_render
from partition_truth import reference,correspondence,retention,event
from partition_search import search,cost
from selection_pipeline import write,dump,read,sha
from oracle_core import compile_kernel,ae
from oracle_figures import save
from run_study import Store,digest
from run_seams import point_images
from seam_metrics import measure

kernel=lru_cache(maxsize=1)(compile_kernel)


def location(task):
    args,root,scene,delta=task
    folder=root/(scene+('_%+d'%delta if args.synthetic else ''))
    assert (folder/'freeze.json').exists()
    frozen=json.loads((folder/'freeze.json').read_text())
    assert frozen['identical'] and digest(folder/'arrays.json')==frozen['checks']
    hashes=json.loads((folder/'arrays.json').read_text())
    def load(key):
        with np.load(folder/key) as fp:
            a=dict(fp)
        assert {k:sha(v) for k,v in a.items()}==hashes[key]
        return a
    return folder,frozen,load


def structure(task):
    args,root,scene,delta=task
    folder,frozen,load=location(task)
    if (folder/'structure.ok').exists():
        return folder.name
    with np.load(folder/'evaluation_only.npz') as fp:
        t=reference(dict(fp))
    corr=[]; retained=[]
    ids=np.load(folder/'original_ids.npz')['view']
    for part in read(folder/'partition.csv'):
        name=part['method']
        labels=load(name+'.npz')['region']
        idx=index(labels,ids,3)
        base=dict(**identifiers(scene,delta),method=name,regions=idx.n,order=part['order'],
                  phase=part.get('phase'),h=part.get('h'),budget=part.get('budget'))
        corr.append(dict(base,**correspondence(t,labels)))
        for frame in frozen['frames']:
            if name=='ALL':
                keep=np.ones(len(ids),bool)
            else:
                chosen=load(frame+'/'+name+'.npz')['retained']
                keep=chosen[labels]==idx.obs
            row,r=retention(t.n,t.q,keep)
            if name=='ALL':
                assert np.array_equal(r,t.n)
            if name=='ONE':
                assert r.max()<=1
            retained.append(dict(base,frame=frame,rule='all' if name=='ALL' else 'D',**row))
            np.savez_compressed(folder/frame/(name+'_retention.npz'),key=t.keys,count=r.astype('uint8'))
    write(folder/'correspondence.csv',corr)
    write(folder/'retention.csv',retained)
    (folder/'structure.ok').write_text('true keys, unique per view, coordinate equality, retention balance OK\n')
    return folder.name


def ratio(a,b):
    return float(a)/b if b else None


def picture(c,win):
    ok=win>=0
    return dict(rgb=np.where(ok[...,None],c.rgb[win],0).astype('uint8'),valid=ok,
                src=np.where(ok,c.view[win],-1),winner=win)


def grid_edges(im,labels,gt):
    region=labels[im['winner']]
    res=im['rgb'].astype('int16')-gt.astype('int16')
    masks=[]; sources=[]; diffs=[]
    for axis in (0,1):
        a=np.take(im['valid'],range(im['valid'].shape[axis]-1),axis=axis)
        b=np.take(im['valid'],range(1,im['valid'].shape[axis]),axis=axis)
        masks.append(np.diff(region,axis=axis)[a&b]!=0)
        sources.append(np.diff(im['src'],axis=axis)[a&b]!=0)
        diffs.append(np.abs(np.diff(res,axis=axis)[a&b]).sum(1))
    reg,src,diff=map(np.concatenate,(masks,sources,diffs))
    row=dict(neighbors=len(reg),region_edges=int(reg.sum()),source_edges=int(src.sum()),
             joint_edges=int((reg&src).sum()))
    for key,mask in [('boundary',reg),('interior',~reg)]:
        x=diff[mask]
        row[key+'_sum3']=int(x.sum())
        row[key+'_jump']=ratio(x.sum(),3*len(x))
        event(row,key+'_nonzero',x!=0)
    return row


def pair(a,b,gt):
    # Same right/down residual difference as seam_metrics.measure, integer channel sums.
    valid=a['valid']&b['valid']
    row=dict(common=int(valid.sum()),common_pct=100*valid.mean(),total=valid.size,
             coverage_gain_pp=100*(b['valid'].mean()-a['valid'].mean()))
    for key,im in [('base',a),('S',b)]:
        residual=im['rgb'].astype('int16')-gt.astype('int16')
        for suffix,mask in [('common',valid),('only',im['valid']&~valid)]:
            v=int(np.abs(residual[mask]).sum())
            row[key+'_'+suffix]=int(mask.sum())
            row[key+'_'+suffix+'_sum3']=v
            row[key+'_'+suffix+'_mae']=ratio(v,3*int(mask.sum()))
        edge=error=n=0
        for sl,other in [((slice(None,-1),slice(None)),(slice(1,None),slice(None))),
                         ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))]:
            mask=valid[sl]&valid[other]
            boundary=mask&(im['src'][sl]!=im['src'][other])
            edge+=int(boundary.sum())
            n+=int(mask.sum())
            error+=int(np.abs(residual[sl][boundary]-residual[other][boundary]).sum())
        row['neighbors']=n
        row[key+'_edges']=edge
        row[key+'_edge_error3']=error
        row[key+'_source_edge_pct']=ratio(100*edge,n)
        row[key+'_edge_jump']=ratio(error,3*edge)
        row[key+'_seam_error']=ratio(error,3*n)
    for k in ('common_mae','source_edge_pct','edge_jump','seam_error'):
        x,y=row['base_'+k],row['S_'+k]
        row['gain_'+k]=None if None in (x,y) else x-y
    return row


def legacy(folder,data,f,gt,scene,frame,load):
    ref=read(
        Path(__file__).parent/'selection-20261214-001/real/full.csv')
    s=Store(data)
    x=load(frame+'/legacy.npz')
    pr=projection(s,f)
    U=np.unique(pr.px[x['possible'][s.obs_per_point[pr.ids]]]).size
    rows=[]
    for method in ('D','F'):
        im=s.points(f,x[method])
        m=im['valid']
        err=int(ae(im['rgb'][m],gt[m]).sum())
        row=dict(scene=scene,frame=frame,method='S',rule=method,mode='legacy',U=U,covered=int(m.sum()),
                 color_sum3=err,L64=(err+192*(U-int(m.sum())))/(3*U))
        prev=next(v for v in ref if (v['scene'],v['frame'],v['method'])==(scene,frame,method))
        assert all(row[k]==int(prev[k]) for k in ('U','covered','color_sum3'))
        assert abs(row['L64']-float(prev['L64']))<1e-6
        rows.append(dict(row,passed=1))
    write(folder/frame/'legacy.csv',rows)


def evaluate(task,oracle):
    args,root,scene,delta=task
    folder,frozen,load=location(task)
    stage='oracle' if oracle else 'render'
    if oracle and args.synthetic and delta not in (0,3,6) and scene!='Wbias':
        return folder.name
    c,src,data,cams,names,truth,inputs,cache=make_inputs(args,scene,delta)
    if not args.synthetic:
        assert frozen['inputs']==inputs
    else:
        assert all(sha(v)==frozen['inputs'][k] for k,v in vars(c).items())
    assert sha(truth['target'])==frozen['sidecar_trials'][0]['target']
    parts=read(folder/'partition.csv')
    for i,(frame,f) in enumerate(zip(names,cams)):
        dest=folder/frame
        if (dest/(stage+'.ok')).exists():
            continue
        gt=truth['target'][i]
        pr=projection(c,f)
        assert np.array_equal(pr.U,load(frame+'/common.npz')['U'])
        if not oracle:
            save(dest/'target.png',gt)
            save(dest/'U.png',pr.U)
            if not args.synthetic:
                legacy(folder,data,f,gt,scene,frame,load)
        ims={}; rows={}; traces=[]; wall=[]
        for part in parts:
            name=part['method']
            if oracle and name not in (*PRIMARY,'ONE'):
                continue
            labels=load(name+'.npz')['region']
            idx=index(labels,c.view,len(c.centers))
            a=load(frame+'/'+name+'.npz')
            base=dict(**identifiers(scene,delta),frame=frame,method=name,regions=idx.n,order=part['order'],
                      phase=part.get('phase'),h=part.get('h'),budget=part.get('budget'))
            rules=['O'] if oracle else (['D','F'] if 'F' in a else ['D'])
            for rule in rules:
                search_s=None
                tag=name+'_'+rule
                t=clock()
                if oracle:
                    sel,win,hist=search(kernel(),c,idx,pr,f,a,gt,name=='ONE')
                    search_s=clock()-t
                    traces.extend(dict(base,**r,rule='O') for r in hist)
                    t=clock()
                    assert np.array_equal(win,winners(idx,pr,sel))
                else:
                    sel=a[rule] if name!='ALL' else None
                    win=winners(idx,pr,sel)
                im=picture(c,win)
                duration=clock()-t
                if not oracle:
                    validate_render(c,idx,f,sel,win)
                ok=im['valid']
                assert not (ok&~pr.U).any()
                if sel is not None:
                    use=sel>=0
                    assert a['possible'][sel[use]].all() and np.array_equal(idx.cell[sel[use]],np.flatnonzero(use))
                else:
                    assert np.array_equal(ok,pr.U)
                # Keep canonical winner IDs. Original (view,pixel) arrays are stored once per scene.
                np.savez_compressed(dest/(tag+'_output.npz'),winner=win,selected=sel if sel is not None else np.empty(0,'i'))
                save(dest/(tag+'.png'),im['rgb'])
                save(dest/(tag+'_mask.png'),ok)
                if scene=='Wbias' and name!='ALL':
                    wall.append(dict(base,rule=rule,**grid_edges(im,labels,gt)))
                color=int(ae(im['rgb'][ok],gt[ok]).sum())
                U=int(pr.U.sum())
                holes=U-int(ok.sum())
                row=dict(base,rule=rule,U=U,total=ok.size,covered=int(ok.sum()),coverage_pct=100*ok.mean(),holes=holes,
                         outside_points=len(c.xyz)-len(pr.ids),color_sum3=color,filled_mae=ratio(color,3*int(ok.sum())),
                         color_term=ratio(color,3*U),render_s=duration,search_check_s=search_s,peak_mib=usage())
                for lam in (64,32,128):
                    row['L'+str(lam)]=(color+3*lam*holes)/(3*U)
                if rule=='F':
                    multi=a['k']>=2
                    event(row,'applicable',a['usable'][multi])
                    event(row,'changed',(a['D']!=a['F'])[multi])
                    event(row,'restored',a['restored'][multi])
                rows[name,rule]=row
                ims[name,rule]=im
        pairs=[]
        for rule in ('D','F','O'):
            if ('S',rule) not in ims:
                continue
            common=np.logical_and.reduce([ims[n,rule]['valid'] for n in PRIMARY])
            for n in PRIMARY:
                value=int(ae(ims[n,rule]['rgb'][common],gt[common]).sum())
                rows[n,rule].update(four=int(common.sum()),four_pct=100*common.mean(),four_sum3=value,
                                    four_mae=ratio(value,3*int(common.sum())))
            for (name,mode),im in ims.items():
                if name=='S' or (mode!=rule):
                    continue
                b=ims['S',rule]
                r=pair(im,b,gt)
                if name=='V' and not args.synthetic:
                    old=measure(gt,im,b,radius=False)[0]
                    for k,oldkey in [('base','base'),('S','distance')]:
                        for metric,tag in [('seam_error','S'),('source_edge_pct','R'),('edge_jump','J')]:
                            x,y=r[k+'_'+metric],old[oldkey+'_'+tag]
                            assert x==y or abs(x-y)<1e-9
                pairs.append(dict(**identifiers(scene,delta),frame=frame,method=name,rule=rule,
                                  regions=rows[name,mode]['regions'],phase=rows[name,mode]['phase'],order=rows[name,mode]['order'],
                                  **r,**{'gain_L'+str(l):rows[name,mode]['L'+str(l)]-rows['S',rule]['L'+str(l)] for l in (64,32,128)}))
        write(dest/(stage+'_metrics.csv'),list(rows.values()))
        write(dest/(stage+'_pairs.csv'),pairs)
        write(dest/(stage+'_wall.csv'),wall)
        write(dest/'oracle.csv',traces)
        (dest/(stage+'.ok')).write_text('re-rendered, common U and winner IDs checked\n')
    return folder.name


def renders(task):
    return evaluate(task,False)


def oracles(task):
    return evaluate(task,True)
