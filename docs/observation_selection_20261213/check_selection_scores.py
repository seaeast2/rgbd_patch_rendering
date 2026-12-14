"""Supplementary post-run check. Recompute scores from independently projected observations."""
from pathlib import Path
import argparse
import json
import numpy as np
from run_study import Store,repo
from scene_io import load_scene
from selection_inputs import load_q
from selection_pipeline import restore,geometry
from oracle_core import Domain


def examine(folder,s,f,q):
    saved=restore(folder)
    t=Domain(s,geometry(f),saved['possible'],saved['sel_P'],saved['sel_D'])
    idx=np.argsort(t.obs,kind='stable')
    offsets=np.r_[0,np.cumsum(t.count)]
    counts=dict(cells=0,consensus=0,observations=0,parents=0)
    delta=[]
    for k in range(2,6):
        for mask in (saved['T']==0,(saved['T']>=1)&(saved['T']<4),saved['T']>=4):
            # Deterministic sample across the original cell ordering.
            eligible=np.flatnonzero(mask & (t.count==k))
            sample=eligible[np.linspace(0,len(eligible)-1,min(15,len(eligible)),dtype=int)]
            for c in sample:
                ids=t.ids[offsets[c]:offsets[c+1]]
                counts['cells']+=1
                counts['observations']+=k
                maps=[]
                for o in ids:
                    hits=idx[t.reach[o]:t.reach[o+1]]
                    maps.append(dict(zip(t.px[hits],t.point[hits])))
                T=sorted(set.intersection(*(set(x) for x in maps)))
                B=set.union(*(set(x) for x in maps))
                assert len(T)==saved['T'][c] and len(B)==saved['B'][c]
                consensus=k>=3 and len(T)>=4
                counts['consensus']+=int(consensus)
                if consensus:
                    points=np.array([[x[p] for p in T] for x in maps])
                    z=s.xyz[points]@f['e'][2,:3]+f['e'][2,3]
                    rgb=s.pts['rgb'][points].astype(float)
                for i,o in enumerate(ids):
                    assert saved['h'][o]==len(maps[i])
                    scores={'H':len(maps[i])/len(B)}
                    if q is not None:
                        scores['Q']=np.median(q[list(maps[i].values())])
                    if s.obs['normal_valid'][o]:
                        v=s.centers[t.view[o]]-s.obs['center'][o]
                        scores['N']=np.dot(v/np.linalg.norm(v),s.obs['normal'][o])
                    if consensus:
                        scores['G']=sum(np.median(abs(z[i]-x)/np.minimum(z[i],x)) for x in z)/(k-1)
                        scores['C']=sum(np.median(np.abs(rgb[i]-x).mean(1)) for x in rgb)/(k-1)
                    else:
                        assert np.isnan(saved['G'][o]) and np.isnan(saved['C'][o])
                    for name,value in scores.items():
                        delta.append(abs(saved[name][o]-value))
    for cs,actions in t.blocks['P+']:
        penalty=saved['excluded_F'][actions].sum(1)
        chosen=penalty[np.all(actions==saved['sel_PF'][cs],axis=1)]
        assert len(chosen)==1 and chosen[0]==penalty.min()
        counts['parents']+=1
    assert max(delta)<1e-9
    return dict(**counts,max_abs_difference=max(delta))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--results',type=Path,default=repo/'results')
    p.add_argument('--images',type=Path)
    args=p.parse_args()
    out={}
    for name in json.loads((args.folder/'frozen.json').read_text()):
        data=load_scene(args.results,args.images,name)
        s=Store(data)
        q,_=load_q(args.results,name,data)
        for f in data['frames']:
            key=name+'/'+f['name']
            out[key]=examine(args.folder/key,s,f,q)
    print(json.dumps(out,indent=2))
