"""Verify a complete 13-view export from the original inputs and recorded choices.

No oracle search or visibility re-selection. Independently reconstruct pixel
competition without per-observation depth compression.
"""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from run_study import repo,SCENES,Store,freeze_manifest,render
from scene_io import load_scene

METHODS=('P','P+','D','P-Oracle','P+-Oracle','D-Oracle')


def read(root,filename):
    with (root/(filename+'.csv')).open() as fp:
        return list(csv.DictReader(fp))


def audit(root,results,images):
    meta=json.loads((root/'run.json').read_text())
    assert meta['status']=='OK' and meta['scope']=='complete'
    support=read(root,'support')
    exact=read(root,'exact')
    full=read(root,'full')
    trace=read(root,'search_trace')
    repro=read(root,'reproduction')
    assert len(support)==len(repro)==13 and len(full)==234 and len(exact)==156
    assert all(r['status']=='OK' for r in repro)
    errors=[]
    views=0
    for scene in SCENES[:5]:
        data=load_scene(results,images,scene)
        store=Store(data)
        for f in data['frames']:
            frame=f['name']
            folder=root/scene/frame
            views+=1
            with np.load(folder/'exact.npz') as npz:
                fixed=dict(npz)
            gt=np.asarray(Image.open(folder/'GT.png'))
            assert np.array_equal(gt,f['rgb'])
            shape=f['shape']
            # Raw projected lists sorted by depth and tie globally, not by pixel.
            eligible=np.flatnonzero(fixed['possible'][store.obs_per_point])
            uv,z,ok=freeze_manifest.project(store.xyz[eligible],f['k'],f['e'])
            hit,pixel=render.raster_footprint(uv,shape,'nearest')
            point=eligible[ok][hit]
            order=np.lexsort((store.tie[point],z[hit]))
            point,pixel=point[order],pixel[order]
            obs=store.obs_per_point[point]
            cells=store.cell_per_point[point]
            n=np.prod(shape)
            owner=np.full(n,-1,int)
            owner[pixel[::-1]]=cells[::-1]
            other=cells!=owner[pixel]
            first_other=np.full(n,len(point))
            first_other[pixel[other][::-1]]=np.flatnonzero(other)[::-1]
            front=np.arange(len(point))<first_other[pixel]
            # Count distinct observations before the first competing cell.
            width=len(fixed['possible'])
            distinct=np.unique(pixel[front].astype('int64')*width+obs[front])
            count=np.bincount(distinct//width,minlength=n)
            expected=np.bincount(store.obs['piece_id'][fixed['possible']],minlength=len(store.fixed))
            union=owner>=0
            mask=union&(count==expected[owner])
            assert np.array_equal(union.reshape(shape),fixed['U'])
            assert np.array_equal(mask.reshape(shape),fixed['M'])
            assert np.array_equal((mask&(count>=2)).reshape(shape),fixed['M2'])
            assert np.array_equal(np.where(mask,owner,-1).reshape(shape),fixed['owner'])
            def current(rows):
                return [r for r in rows if r['scene']==scene and r['frame']==frame]
            for lam in (0,64,32,128):
                if lam:
                    with np.load(folder/f'full_{lam}.npz') as npz:
                        bundle=dict(npz)
                    rows=[r for r in current(full) if int(r['lambda'])==lam]
                    for key in ['M','M2','owner','U','possible']:
                        assert np.array_equal(bundle[key],fixed[key])
                    common=np.logical_and.reduce([bundle[m+'_valid'] for m in METHODS])
                    assert np.array_equal(common,bundle['all_common'])
                else:
                    bundle=fixed
                    rows=current(exact)
                for method in METHODS if lam else ('P+','D','P+-Oracle','D-Oracle'):
                    choice=bundle[method+'_choice']
                    active=np.zeros(width,bool)
                    used=choice>=0
                    active[choice[used]]=True
                    assert np.all(fixed['possible'][active])
                    assert np.array_equal(store.obs['piece_id'][choice[used]],np.flatnonzero(used))
                    keep=active[obs]
                    win=np.full(shape,-1,int)
                    win.ravel()[pixel[keep][::-1]]=point[keep][::-1]
                    valid=win>=0
                    assert np.array_equal(win,bundle[method+'_winner'])
                    assert np.array_equal(valid,bundle[method+'_valid'])
                    rgb=np.zeros_like(gt)
                    rgb[valid]=store.pts['rgb'][win[valid]]
                    if lam in (0,64):
                        stem=('B_' if lam==0 else 'C_')+method
                        assert np.array_equal(rgb,np.asarray(Image.open(folder/(stem+'_rgb.png'))))
                        assert np.array_equal(valid,np.asarray(Image.open(folder/(stem+'_mask.png')))>0)
                    err=np.abs(rgb.astype(int)-gt).sum(2)
                    for r in rows:
                        if r['method']!=method:
                            continue
                        area=bundle[{'multi_child_M2':'multiple_children'}.get(r['region'],r['region'])]
                        amount=err[valid&area].sum()+lam*3*(area&~valid).sum()
                        assert amount==int(r['sum3']) and int(r['denominator'])==area.sum()
                        if area.any():
                            errors.append(abs(amount/(3*area.sum())-float(r['L' if lam else 'mae'])))
                        if lam:
                            errors.append(abs(float(r['common_mae'])-err[common].mean()/3))
                            errors.append(abs(float(r['coverage_pct'])-valid.mean()*100))
                if lam:
                    paths=[r for r in current(trace) if int(r['lambda'])==lam]
                    ends=[r for r in paths if r['stop']]
                    assert len(ends)==8
                    for r in rows[3:]:
                        best=min((v for v in ends if v['method']==r['method']),key=lambda v:int(v['sum3']))
                        assert all(best[k]==r[k] for k in ('sum3','start','order'))
    assert views==13 and max(errors)<1e-9
    for r in read(root,'summary'):
        if r['mean']:
            assert np.isfinite(float(r['mean']))
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for k,v in json.loads(z.read('hashes.json')).items():
            assert hashlib.sha256(z.read(k)).hexdigest()==v
        files=len(z.namelist())
    return dict(status='OK',frames=views,independent_masks=views,
                independent_raw_winners=views*22,verified_full_costs=len(full),
                verified_exact_rows=len(exact),max_metric_difference=max(errors),zip_files=files,
                sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--results',type=Path,default=repo/'results')
    parser.add_argument('--images',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.folder,args.results,args.images),indent=2))
