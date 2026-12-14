"""Create two independent blind decisions. Persist only the first and compare every array."""
from pathlib import Path
from itertools import permutations
import hashlib,json,resource
from time import perf_counter as clock
import numpy as np
from partition_input import (simulate,synthetic_cloud,footprint,real_data,PRIMARY,SHAPE)
from partition_space import dense,index,spatial
from partition_select import projection,select,distance
from selection_pipeline import dump,write,sha
from run_study import Store,digest
from selection_rules import choose

BUDGETS=(*PRIMARY,'Ahalf','Adouble','Vhalf','Vdouble')
BASE=('ALL','ONE',*BUDGETS)


def identifiers(scene,delta):
    return dict(scene=scene,delta=delta,color={'Bsame':'same','Bcolor':'contrast','Wbias':'bias'}.get(scene,'standard'))


def make_inputs(args,scene,delta):
    if args.synthetic:
        views,cams,truth=simulate(scene,delta)
        c=synthetic_cloud(views)
        return c,views,None,cams,['left','right'],truth,{},None
    c,s,p,cams,frames,data,hashes,sec=real_data(args,scene)
    if args.pilot:
        cams,frames=cams[:1],frames[:1]
    return c,(s,p),data,cams,[f['name'] for f in frames],dict(target=np.stack([f['rgb'] for f in frames])),hashes,sec


def partitions(c,source,synthetic,permute,rotate):
    if synthetic:
        orders=list(permutations(range(3))) if permute else [(0,1,2)]
        parts=footprint(source,c,orders)
        _,s,p,initial,link=next(parts)
    else:
        s,p=source
        initial=link=None
    s=dense(s)
    K=int(s.max())+1
    yield 'S',s,dict(initial_s=initial,correspondence_s=link,cache=int(not synthetic)),None
    yield 'P',dense(p),{},None
    yield 'ONE',np.zeros(len(s),'i'),{},None
    # ALL has no grouping decision. Singleton IDs are a bookkeeping control only.
    yield 'ALL',np.arange(len(s),dtype='i'),{},None
    spatial_parts,trace=spatial(c.xyz,K,rotate)
    for name,a,stat in spatial_parts:
        yield name,a,stat,trace if name=='V' else None
    if synthetic:
        for order,ids,_,_,duration in parts:
            yield 'S'+order,dense(ids),dict(correspondence_s=duration),None


def usage():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def run_blind(c,source,data,cams,names,synthetic,expanded,permute,rotate,folder,repeat):
    signatures={}
    def store(path,**a):
        signatures[str(path.relative_to(folder))]={k:sha(v) for k,v in a.items()}
        if not repeat:
            np.savez_compressed(path,**a)
    common=sum(x.nbytes for x in vars(c).values())
    stats=[]
    times=[]
    case={}
    for name,ids,info,trace in partitions(c,source,synthetic,permute,rotate):
        if name=='S':
            K=int(ids.max())+1
        if trace and not repeat:
            write(folder/'grid_search.csv',trace)
        store(folder/(name+'.npz'),region=ids)
        st=clock()
        idx=index(ids,c.view,len(c.centers))
        case[name]=idx
        cnt=np.bincount(ids)
        multi=np.bincount(idx.cell)>=2
        target=info.get('budget',1)*K
        stats.append(dict(method=name,order=name[1:] if name.startswith('S') and name!='S' else '012' if synthetic else '01234',
                          K=K,target=target if 'budget' in info else None,
                          matched10=int(abs(idx.n-target)<=target*.1) if 'budget' in info else None,
                          regions=idx.n,observations=len(idx.view),multi=int(multi.sum()),multi_points=int(cnt[multi].sum()),
                          multi_point_pct=100*cnt[multi].sum()/len(ids),points=len(ids),median=np.median(cnt),p95=np.percentile(cnt,95),
                          common_bytes=common,index_bytes=sum(v.nbytes for v in vars(idx).values() if isinstance(v,np.ndarray)),
                          index_s=clock()-st,**info))
    for frame,f in zip(names,cams):
        dest=folder/frame
        dest.mkdir(exist_ok=True)
        t=clock()
        pr=projection(c,f)
        elapsed=clock()-t
        store(dest/'common.npz',U=pr.U)
        for name,idx in case.items():
            t=clock()
            if name=='ALL':
                val=dict(D=np.empty(0,'i'),possible=np.isin(np.arange(len(c.view)),pr.ids))
                possible=len(pr.ids)
                selectable=0
            else:
                val=select(c,idx,f,pr,expanded and name in BUDGETS)
                possible=int((val['k']>0).sum())
                selectable=int((val['k']>1).sum())
                if synthetic:
                    val['retained']=distance(c,idx,f,np.ones(len(idx.view),bool))
            duration=clock()-t
            store(dest/(name+'.npz'),**val)
            times.append(dict(frame=frame,method=name,projection_shared_s=elapsed,selection_s=duration,
                              eligible=possible,selectable=selectable,worker_peak_mib=usage()))
        if not synthetic:
            # An isolated replay only. No legacy filtering is used in the primary comparisons.
            s=Store(data)
            result,_=choose(s,f,None)
            store(dest/'legacy.npz',D=result['sel_D'],F=result['sel_F'],possible=result['possible'])
    return signatures,stats,times


def freeze(task):
    args,root,scene,delta=task
    folder=root/(scene+('_%+d'%delta if args.synthetic else ''))
    folder.mkdir(exist_ok=True)
    if (folder/'freeze.json').is_file():
        return folder.name
    c,source,data,cams,names,truth,hashes,cache=make_inputs(args,scene,delta)
    flags=(args.synthetic,not args.synthetic or delta in (0,3,6) or scene=='Wbias',
           args.synthetic and delta in (0,3) and scene!='Wbias',scene=='Wbias')
    store=dict(view=c.view,pixel=c.pixel)
    np.savez_compressed(folder/'original_ids.npz',**store)
    if args.synthetic:
        np.savez_compressed(folder/'evaluation_only.npz',**truth)
        hashes.update({k:sha(a) for k,a in vars(c).items()})
    # The evaluation sidecar is deliberately absent from the function signature.
    altered={k:np.zeros_like(v) for k,v in truth.items()}
    if args.synthetic:
        altered['surface']=~truth['surface']
    else:
        altered['target']=np.random.default_rng(10).permutation(truth['target'].reshape(-1,3)).reshape(truth['target'].shape)
    trials=[]
    for j,sidecar in enumerate((truth,altered)):
        trial_hashes={k:sha(v) for k,v in sidecar.items()}
        signatures,part,times=run_blind(c,source,data,cams,names,*flags,folder,j)
        if j==0:
            before=signatures
            dump(folder/'arrays.json',before)
            write(folder/'partition.csv',[dict(**identifiers(scene,delta),**r,read_shared_cache_s=cache) for r in part])
            write(folder/'timing.csv',[dict(**identifiers(scene,delta),**r) for r in times])
        else:
            assert signatures==before
        trials.append(trial_hashes)
    assert trials[0]['target']!=trials[1]['target']
    if args.synthetic:
        assert trials[0]['surface']!=trials[1]['surface']
    dump(folder/'freeze.json',dict(inputs=hashes,methods=[r['method'] for r in part],frames=names,
        sidecar_trials=trials,identical=True,point_bijection=True,common_U=True,checks=digest(folder/'arrays.json')))
    return folder.name
