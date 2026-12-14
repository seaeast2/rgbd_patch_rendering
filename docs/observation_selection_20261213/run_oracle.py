"""Reproduce, freeze support and run experiments 8A/B/C in a fresh directory."""
import argparse,csv,hashlib,json,platform,shutil,subprocess,sys,traceback,zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import PIL,scipy
from run_study import Store,repo,SCENES
from run_seams import point_images,sha
from scene_io import load_scene,_paths
from oracle_core import P,D,Domain,compile_kernel
from oracle_demo import demo
from oracle_real import baseline,fixed,full
from oracle_report import report,summarize
from oracle_figures import charts

HERE=Path(__file__).resolve().parent
REAL=SCENES[:5]
REFERENCE=HERE/'seam-20261214-001/real/per_target.csv'


def dump(path,record):
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.item()))


def write(root,key,rows):
    if rows:
        with (root/(key+'.csv')).open('w',newline='') as fp:
            out=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)


def pack(root):
    files=sorted(f for f in root.rglob('*') if f.is_file())
    manifest={str(f.relative_to(root)):sha(f) for f in files}
    dump(root/'hashes.json',manifest)
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files+[root/'hashes.json']:
            z.write(f,f.relative_to(root))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'hashes.json'}
        for name,digest in manifest.items():
            data=z.read(name)
            assert hashlib.sha256(data).hexdigest()==digest
            if name.endswith(('.py','.json','.md','.log','.txt','.csv')):
                assert all(b'/' + k + b'/' not in data for k in (b'home',b'tmp'))
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    return archive


def study(args,root,log,check,rows,func,note):
    with REFERENCE.open() as fp:
        ref={(r['scene'],r['frame']):r for r in csv.DictReader(fp)
             if (r['backend'],r['baseline'],r['mask'])==('point','camera_parent','full')}
    assert len(ref)==13
    log['reference_sha256']=sha(REFERENCE)
    frames={}
    # Freeze visibility exactly once. Do not access reference colors until
    # the support and the candidate sets have been determined.
    for scene in args.scenes:
        note('reproduction',scene)
        log['stage']='reproduction '+scene
        vp0,vp1,_=_paths(args.results,scene)
        hashes={str(f.relative_to(args.results)):sha(f) for f in [
            vp0/'manifest.json',vp0/'camera_path.json',vp1/'views.json',vp1/'manifest.json',
            *(vp1/(k+'.npz') for k in ['points','pieces','observations'])] if f.exists()}
        log['inputs'][scene]=dict(files=hashes)
        data=load_scene(args.results,args.images,scene)
        log['inputs'][scene].update(ids=data['source_ids'],origin=data['reference_sources'],
            targets={f['name']:hashlib.sha256(f['rgb'].tobytes()).hexdigest() for f in data['frames']})
        store=Store(data)
        verified=True
        for f in data['frames']:
            frame=f['name']
            key=scene,frame
            chosen,possible,count=store.choose(f)
            domain=Domain(store,f,possible,chosen['camera_parent'],chosen['distance'])
            assert np.array_equal(count,domain.count)
            check['duplicate_cell_views'][scene+'/'+frame]=domain.duplicates
            ims=point_images(store,f,domain.base)
            rec=baseline(ims,f['rgb'],ref[key])
            rows['reproduction'].append(dict(scene=scene,frame=frame,method='P vs D',region='common',
                                              denominator=rec['common'],**rec))
            verified &= rec['status']=='OK'
            frames[key]=domain
            write(root,'reproduction',rows['reproduction'])
        if not verified:
            log['held'].append(scene)
            frames={k:v for k,v in frames.items() if k[0]!=scene}
    check['reproduction']=len(frames)
    check['max_absdiff']=max(v for r in rows['reproduction'] for k,v in r.items() if k.endswith('_absdiff'))
    check['P_recreated']=len(frames)
    dump(root/'run.json',log)
    for (scene,frame),t in frames.items():
        name=scene+'/'+frame
        folder=root/name
        folder.mkdir(parents=True)
        note('8B',name)
        log['stage']='8B '+name
        meta=dict(scene=scene,frame=frame)
        status=fixed(t,folder,rows,meta)
        check['fixed'][name]=dict(owner_and_cost=True,inequalities=True,valid_choices=True,
                                  M=status['M'],M2=status['M2'],renders=t.checks)
        log['completed'].append(log['stage'])
        for k in ('exact','support','parent_gains','actions'):
            write(root,k,rows[k])
        dump(root/'verification.json',check)
    for lam in args.lambdas:
        for (scene,frame),t in frames.items():
            name=scene+'/'+frame
            note('8C',lam,name)
            log['stage']=f'8C {lam} '+name
            before=t.checks
            sums=full(t,func,root/name,rows,dict(scene=scene,frame=frame),lam)
            assert t.checks-before==19
            check['full'][log['stage']]=dict(valid_choices=True,monotone=True,
                full_render_match=True,render_checks=t.checks-before,winning_sum3=sums)
            log['completed'].append(log['stage'])
            for k in ('full','pairs','search_trace'):
                write(root,k,rows[k])
            dump(root/'verification.json',check)
            dump(root/'run.json',log)
    usable=[s for s in args.scenes if s not in log['held']]
    if usable:
        rows['summary']=summarize(rows,usable)
        write(root,'summary',rows['summary'])
        charts(root,rows['summary'],usable,args.lambdas)
    if len(usable)==5:
        assert len(frames)==13
        for k,target in [('base_mae',17.5020),('distance_mae',17.7813)]:
            val=next(r['mean'] for r in rows['summary'] if r['table']=='reproduction' and
                     r['metric']==k and r['scope']=='equal_weight_5')
            assert abs(val-target)<.0001


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--synthetic',action='store_true')
    mode.add_argument('--real',action='store_true')
    p.add_argument('--out',type=Path,default=repo/'results')
    p.add_argument('--results',type=Path,default=repo/'results')
    p.add_argument('--images',type=Path)
    p.add_argument('--scenes',nargs='+',choices=REAL,default=REAL)
    p.add_argument('--lambdas',nargs='+',type=int,choices=[64,32,128],default=[64,32,128])
    args=p.parse_args()
    args.scenes=list(dict.fromkeys(args.scenes))
    args.lambdas=list(dict.fromkeys(args.lambdas))
    root=args.out/(('oracle_demo_' if args.synthetic else 'oracle_results_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True)
    def note(*values):
        line=' '.join(map(str,values))
        print(line,flush=True)
        with (root/'execution.log').open('a') as fp:
            print(datetime.now().isoformat(),line,file=fp)
    note(root.name)
    code=root/'code'
    code.mkdir()
    for path in [*HERE.glob('*.py'),HERE/'oracle_search.cpp',HERE/'oracle_study.md']:
        shutil.copyfile(path,code/path.name)
    command='python docs/observation_selection_20261213/run_oracle.py '+('--synthetic' if args.synthetic else
            '--real --scenes '+' '.join(args.scenes)+' --lambdas '+' '.join(map(str,args.lambdas)))
    note(command)
    log=dict(command=command,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,Pillow=PIL.__version__,
             platform=platform.system()+' '+platform.machine(),
             compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
             code={f.name:sha(f) for f in code.iterdir()},
             dependencies={str(f.relative_to(repo)):sha(f) for f in (repo/'experiments').glob('VP*/*.py')},
             scenes=[] if args.synthetic else args.scenes,lambdas=args.lambdas if args.real else [64,32,128],
             inputs={},completed=[],errors=[],held=[],stage='setup',status='RUNNING')
    check=dict(fixed={},full={},duplicate_cell_views={})
    rows=defaultdict(list)
    try:
        tests=subprocess.run([sys.executable,str(HERE/'test_oracle.py')],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (root/'tests.log').write_text(tests.stdout.replace(str(repo),'REPO'))
        tests.check_returncode()
        check['unit_tests']='OK'
        func=compile_kernel()
        if args.synthetic:
            log['stage']='8A'
            rows['synthetic'],check['exhaustive']=demo(func,root)
            write(root,'synthetic',rows['synthetic'])
            log['completed'].append('8A')
        else:
            study(args,root,log,check,rows,func,note)
        log['stage']='report'
        report(root,rows,log,check)
    except Exception as exc:
        traceback.print_exc()
        msg=str(exc).replace(str(repo),'REPO').replace(str(args.results),'INPUT')
        log['errors'].append([log['stage'],type(exc).__name__,msg[:500]])
    log['status']='CHECK' if log['errors'] or log['held'] else 'OK'
    log['scope']='synthetic' if args.synthetic else ('complete' if len(check['full'])==39 else 'partial')
    check.update(status=log['status'],rows={k:len(v) for k,v in rows.items()})
    dump(root/'run.json',log)
    dump(root/'verification.json',check)
    note(log['status'],log['scope'])
    archive=pack(root)
    print(log['status'],archive.name,flush=True)
    return int(log['status']!='OK')


if __name__=='__main__':
    raise SystemExit(main())
