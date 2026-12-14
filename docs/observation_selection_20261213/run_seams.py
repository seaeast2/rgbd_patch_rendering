"""Experiments 5-7. Run from repository root."""
import argparse,csv,json,hashlib,sys,shutil,subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
import numpy as np
import run_study as study
from scene_io import load_scene,_paths
from seam_metrics import P,D,measure,recolor,estimate
from seam_figures import figures,colors,save,synthetic

HERE=Path(__file__).resolve().parent
SCENES=study.SCENES[:5]
SPECIAL={'0700','0220','0250','0255','6541','0283'}
STAGES=['point','corrected','gaussian']
KEYS=['scene','frame','backend','baseline','mask']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(file,rows):
    if not rows:
        return
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in KEYS[2:])].append(r)
    for key,group in groups.items():
        scenes=sorted({r['scene'] for r in group})
        scopes={s:[s] for s in scenes}
        if len(group)==13 and len(scenes)==5:
            scopes.update(equal_weight_5=scenes,frames_13=scenes)
            scopes.update({'without_'+s:[u for u in scenes if u!=s] for s in scenes})
        for scope,place in scopes.items():
            subset=[r for r in group if r['scene'] in place]
            for metric in sorted(set().union(*(r.keys() for r in group))-set(KEYS)):
                buckets=defaultdict(list)
                for r in subset:
                    if r.get(metric) is not None:
                        buckets['all' if scope=='frames_13' else r['scene']].append(float(r[metric]))
                values=sum(buckets.values(),[])
                yield dict(zip(KEYS[2:],key),scope=scope,metric=metric,n=len(values),units=len(buckets),
                           value=mean(mean(v) for v in buckets.values()) if values else None,
                           negative=sum(x< -1e-10 for x in values),tie=sum(abs(x)<=1e-10 for x in values),
                           positive=sum(x>1e-10 for x in values))


def point_images(store,f,choices):
    images={}
    for key,sel in choices.items():
        im=store.points(f,sel)
        ok=im['valid']
        idx=im['winner'][ok]
        src=np.full(ok.shape,-1,int)
        cells=src.copy()
        z=np.zeros(ok.shape)
        src[ok]=store.pts['source_frame'][idx]
        cells[ok]=store.cell_per_point[idx]
        z[ok]=store.xyz[idx]@f['e'][2,:3]+f['e'][2,3]
        assert np.all(z[ok]>0) and np.array_equal(im['rgb'][ok],store.pts['rgb'][idx])
        images[key]=dict(im,src=src,cell=cells,z=z)
    return images


def real(args,root,log,tables):
    prior=sorted((args.results/'observation-selection-20261214-001').glob('cell_results_*/pairs.csv'))
    old={}
    if prior:
        log['prior_sha256']=sha(prior[0])
        with prior[0].open() as f:
            old={(r['scene'],r['frame'],r['baseline']):r for r in csv.DictReader(f) if r['backend']=='point'}
    raw={}
    for backend in STAGES:
        if backend=='corrected' and not args.correct or backend=='gaussian' and not args.gaussian:
            continue
        for scene in args.scenes:
            print(backend,scene,flush=True)
            try:
                data=load_scene(args.results,args.images,scene)
                vp0,vp1,_=_paths(args.results,scene)
                log['inputs'][scene]=dict(ids=data['source_ids'],gt=data['reference_sources'],
                    vp0=sha(vp0/'manifest.json'),vp1=sha(vp1/'manifest.json'),views=sha(vp1/'views.json'))
                store=study.Store(data)
                if backend=='corrected':
                    gains,rgb=estimate(store,data['view_data'])
                    tables['gains'].extend(dict(scene=scene,**r) for r in gains)
                for f in data['frames']:
                    name=f['name']
                    dest=root/scene/name
                    dest.mkdir(parents=True,exist_ok=True)
                    chosen=store.choose(f)[0]
                    choices={k:chosen[k] for k in ([P,D,'static','parent'] if backend=='point' else [P,D])}
                    gt=f['rgb']
                    if backend=='gaussian':
                        from seam_gpu import render_selected
                        import torch,gsplat
                        log['gpu']=dict(torch=str(torch.__version__),cuda=torch.version.cuda,
                                        gsplat=gsplat.__version__,device=torch.cuda.get_device_name())
                        ims=render_selected(data,f,choices)
                    else:
                        ims=point_images(store,f,choices)
                    arrays={}
                    for key,im in ims.items():
                        prefix=dest/(backend+'_'+key)
                        if backend=='gaussian':
                            arrays[key+'_mix']=im['mix']
                            arrays[key+'_alpha']=im['alpha']
                            log['alpha_max']=max(log['alpha_max'],im['alpha_error'])
                        else:
                            h=hashlib.sha256()
                            for a in [store.xyz,choices[key],im['winner'],im['src'],im['cell'],im['valid'],im['z']]:
                                h.update(a.tobytes())
                            signature=scene+'/'+name+'/'+key
                            if backend=='point':
                                log['geometry'][signature]=h.hexdigest()
                                arrays.update({key+'_'+k:im[k] for k in ['winner','src','cell','z']})
                            else:
                                assert log['geometry'][signature]==h.hexdigest()
                                ims[key]=recolor(im,rgb)
                                assert all(ims[key][k] is im[k] for k in im if k!='rgb')
                        save(str(prefix)+'.png',ims[key]['rgb'])
                        save(str(prefix)+'_mask.png',im['valid'].astype('uint8')*255)
                        if backend!='corrected':
                            save(str(prefix)+'_source.png',colors[im['src']])
                    if arrays:
                        np.savez_compressed(dest/(backend+'.npz'),**arrays)
                    if backend=='point':
                        save(dest/'reference.png',gt)
                    for base in choices:
                        if base==D:
                            continue
                        for mask in (['full','dominant'] if backend=='gaussian' else ['full','smooth']):
                            meta=dict(scene=scene,frame=name,backend=backend,baseline=base,mask=mask)
                            row,e,p,code,diff=measure(gt,ims[base],ims[D],mask,backend!='gaussian')
                            if backend=='gaussian' and mask=='full':
                                row={k:v for k,v in row.items() if k in ('common','omega','common_pct','delta_pp','base_cov','distance_cov','base_only_pct','distance_only_pct') or k.endswith(('_mae','_G','_mix_tv'))}
                            else:
                                tables['edge_groups'].extend(dict(meta,**r) for r in e)
                                tables['pixel_groups'].extend(dict(meta,**r) for r in p)
                            tables['per_target'].append(dict(meta,**row))
                            if base!=P:
                                continue
                            key=(scene,name,mask)
                            if backend=='point':
                                raw[key]=row
                                if mask=='full':
                                    figures(dest,gt,ims,code,diff)
                                    ref=old.get((scene,name,P))
                                    if ref:
                                        errors={a:abs(row[a]-float(ref[b])) for a,b in zip(
                                            ['base_cov','distance_cov','common_pct','base_mae','distance_mae'],
                                            ['base_coverage_pct','distance_coverage_pct','common_pct','base_mae','distance_mae'])}
                                        tables['reproduction'].append(dict(scene=scene,frame=name,**errors))
                                        assert max(errors.values())<=1e-6
                            elif backend=='corrected':
                                before=raw[key]
                                change={k:row[k]-x for k,x in before.items() if x is not None and row[k] is not None}
                                tables['correction'].append(dict(meta,**change))
                                if mask=='full':
                                    from PIL import Image
                                    originals={k:dict(im,rgb=np.array(Image.open(dest/('point_'+k+'.png')))) for k,im in ims.items()}
                                    before_diff=measure(gt,originals[P],originals[D],radius=False)[4]
                                    figures(dest,gt,originals,code,before_diff,ims)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                log['errors'].append([backend,scene,type(exc).__name__,str(exc).replace(str(study.repo),'REPO')])
            for k,rows in tables.items():
                write(root/(k+'.csv'),rows)
            (root/'run.json').write_text(json.dumps(log,indent=2))
    changes=[dict(r,backend='after_minus_before') for r in tables['correction']]
    summary=list(summarize(tables['per_target']+changes))
    write(root/'summary.csv',summary)
    log['reproduction']='paired' if old else 'partial'
    expected=sum(1 if s=='corridor' else 3 for s in args.scenes)
    for b,count in [('point',6),('corrected',2 if args.correct else 0),('gaussian',2 if args.gaussian else 0)]:
        if sum(r['backend']==b for r in tables['per_target'])!=expected*count:
            log['errors'].append([b,'incomplete'])
    if args.correct and len(tables['gains'])!=15*len(args.scenes):
        log['errors'].append(['gains','incomplete'])
    if len(args.scenes)==5:
        for backend,metric,target in [('point','delta_mae',.2793),('point','delta_pp',.5527),('gaussian','delta_mae',.5232)]:
            if backend=='gaussian' and not args.gaussian:
                continue
            val=[r['value'] for r in summary if (r['scope'],r['backend'],r['metric'],r['baseline'],r['mask'])==('equal_weight_5',backend,metric,P,'full')]
            if not val or abs(val[0]-target)>.0001:
                log['errors'].append([backend,metric,'reproduction',val])
        if old and len(tables['reproduction'])!=13:
            log['errors'].append(['missing prior rows'])
    return summary


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    for k in ['synthetic','real']:
        mode.add_argument('--'+k,action='store_true')
    for k in ['correct','gaussian']:
        ap.add_argument('--'+k,action='store_true')
    ap.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    ap.add_argument('--results',type=Path,default=study.repo/'results')
    ap.add_argument('--images',type=Path)
    ap.add_argument('--out',type=Path,default=study.repo/'results')
    args=ap.parse_args()
    args.scenes=list(dict.fromkeys(args.scenes))
    root=args.out/(('seam_demo_' if args.synthetic else 'seam_results_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True)
    print(root.name,flush=True)
    code=root/'code'
    code.mkdir()
    for path in [*HERE.glob('*.py'),HERE/'seam_study.md']:
        shutil.copyfile(path,code/path.name)
    cmd='python docs/observation_selection_20261213/run_seams.py '+(' --synthetic' if args.synthetic else '--real --scenes '+' '.join(args.scenes)+(' --correct' if args.correct else '')+(' --gaussian' if args.gaussian else ''))
    import scipy,PIL
    log=dict(command=cmd,scipy=scipy.__version__,pillow=PIL.__version__,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             python=sys.version.split()[0],numpy=np.__version__,inputs={},geometry={},alpha_max=0,errors=[],
             representative=sorted(SPECIAL),code={p.name:sha(p) for p in code.iterdir()},
             requested=[] if args.synthetic else args.scenes,correct=args.correct,gaussian=args.gaussian)
    log['dependencies']={str(f.relative_to(study.repo)):sha(f) for f in
                         (study.repo/'experiments').glob('VP*/*.py')}
    tables=defaultdict(list)
    if args.synthetic:
        tables['synthetic']=synthetic(root)
        write(root/'synthetic.csv',tables['synthetic'])
        summary=[]
    else:
        summary=real(args,root,log,tables)
    from seam_report import finish
    finish(root,log,tables,summary)

if __name__=='__main__':
    main()
