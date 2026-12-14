"""Independent readback of published measurements. Does not call selection."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from scene_io import load_scene
from run_study import Store,repo
from selection_pipeline import read,restore,choices,geometry
from selection_summary import DIMS


def audit_scene(task):
    args,root,scene=task
    data=load_scene(args.results,args.images,scene)
    s=Store(data)
    count=0
    for f in data['frames']:
        folder=root/scene/f['name']
        if not (folder/'evaluation.npz').exists():
            continue
        sel=choices(restore(folder))
        rows={r['method']:r for r in read(folder/'full.csv')}
        fixed={r['method']:r for r in read(folder/'fixed.csv') if r['region']=='M'}
        with np.load(folder/'evaluation.npz') as a:
            U,M=a['U'],a['M']
            errors={}
            masks={}
            for name,ids in sel.items():
                im=s.points(geometry(f),ids)
                assert np.array_equal(im['winner'],a['winner_'+name])
                assert np.array_equal(im['valid'],a['valid_'+name])
                with Image.open(folder/(name+'.png')) as png:
                    assert np.array_equal(im['rgb'],np.asarray(png))
                err=np.abs(im['rgb'].astype('int32')-f['rgb']).sum(-1)
                v=im['valid']
                masks[name]=v
                errors[name]=err
                row=rows[name]
                assert v.sum()==int(row['covered'])
                assert U.sum()==int(row['U'])
                for lam in (32,64,128):
                    value=(err[v].sum()+3*lam*(U&~v).sum())/(3*U.sum())
                    assert abs(value-float(row['L'+str(lam)]))<1e-10
                if name!='P':
                    assert err[M].sum()==int(fixed[name]['sum3'])
                    assert abs(float(fixed[name]['mae'])-err[M].mean()/3)<1e-10
                count+=1
            for row in read(folder/'pairs.csv'):
                left,right=row['baseline'],row['method']
                mask=masks[left]&masks[right]
                assert int(row['common'])==mask.sum()
                gain=(errors[left][mask]-errors[right][mask]).mean()/3
                assert abs(gain-float(row['gain']))<1e-10
    return scene,count


def audit_summary(root):
    # Recompute directly from CSV with NumPy, separately from the report generator.
    tables={}
    checked=0
    for row in read(root/'summary.csv'):
        table=row['table']
        if table not in tables:
            blocks=defaultdict(list)
            rows=read(root/(table+'.csv'))
            assert rows==[r for f in sorted(root.glob('*/*/'+table+'.csv')) for r in read(f)]
            for r in rows:
                blocks[tuple(r.get(k,'') for k in DIMS)].append(r)
            tables[table]=blocks
        scope=row['scope']
        metric=row['metric']
        raw=tables[table][tuple(row[k] for k in DIMS)]
        groups=defaultdict(list)
        for r in raw:
            if scope not in ('frames','partial','equal_weight_5',r['scene']) and not (
                    scope.startswith('without_') and scope!='without_'+r['scene']):
                continue
            keys=[metric] if metric!='recovery' else ['D_mae','mae','oracle_mae']
            if r.get(keys[0]):
                groups[r['scene']].append([float(r[key]) for key in keys])
        n=sum(map(len,groups.values()))
        assert n==int(row['n']) and len(groups)==int(row['scenes'])
        value=None
        if n:
            avg=(np.concatenate(list(groups.values())).mean(0) if scope=='frames' else
                 np.array([np.mean(x,axis=0) for x in groups.values()]).mean(0))
            if metric!='recovery':
                value=avg[0]
            elif abs(avg[0]-avg[2])>1e-12:
                value=100*(avg[0]-avg[1])/(avg[0]-avg[2])
        if value is None:
            assert not row['mean']
        else:
            assert np.isclose(value,float(row['mean']),atol=1e-8,rtol=1e-12),(row,value)
        checked+=1
    return checked


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--results',type=Path,default=repo/'results')
    p.add_argument('--images',type=Path)
    args=p.parse_args()
    for scene in sorted({r['scene'] for r in read(args.root/'full.csv')}):
        print(audit_scene((args,args.root,scene)))
    print('Summary rows:',audit_summary(args.root))
