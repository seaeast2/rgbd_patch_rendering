"""Experiment 10. Each stage records its inputs, outputs and checkpoint in a new run."""
import argparse,sys,os,platform,subprocess,shutil,json,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import numpy as np
import scipy,PIL,cv2
from run_study import repo,digest
from selection_pipeline import dump,write,read
from partition_input import CASES,DELTAS,REAL
from partition_freeze import freeze
from run_oracle import pack

HERE=Path(__file__).resolve().parent
PHASES=('freeze','structure','render','oracle','report')
REFERENCE=HERE/'selection-20261214-001/real/full.csv'


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--synthetic',action='store_true')
    mode.add_argument('--real',action='store_true')
    parser.add_argument('--results',type=Path,default=repo/'results')
    parser.add_argument('--images',type=Path)
    parser.add_argument('--out',type=Path,default=repo/'results')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--scenes',nargs='+',choices=REAL,default=REAL)
    parser.add_argument('--until',choices=PHASES,default='report')
    parser.add_argument('--resume',type=Path)
    a=parser.parse_args()
    if not __debug__:
        parser.error('Assertions are required')
    if a.pilot:
        a.scenes=['corridor','office']
    config=dict(synthetic=a.synthetic,scenes=[] if a.synthetic else a.scenes,pilot=a.pilot,workers=a.workers)
    name='partition_demo_' if a.synthetic else 'partition_results_'
    root=a.resume or a.out/(name+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if a.resume:
        meta=json.loads((root/'run.json').read_text())
        assert config==meta['config'] and not root.with_suffix('.zip').exists()
        assert all(digest(HERE/k)==v for k,v in meta['code'].items())
    else:
        root.mkdir(parents=True)
        meta=dict(commit=git('rev-parse','HEAD'),worktree=git('status','--short').splitlines(),
                  config=config,python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                  scipy=scipy.__version__,pillow=PIL.__version__,system=platform.system()+' '+platform.machine(),
                  compiler=git_compiler(),cpu=next((x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                     if x.startswith('model name')),'unknown'),reference=digest(REFERENCE),
                  constants=dict(footprint=.05,thresholds=[.005,6,.70],min_common=4,min_views=3,min_max_h=4,
                      lambdas=[64,32,128],depth_changes_pct=DELTAS,orders='012',phases=8,tree_depth=24),
                  dependencies={str(f.relative_to(repo)):digest(f) for f in (repo/'experiments').glob('VP*/*.py')},
                  commands=[],completed=[],failures=[],code={},inputs={})
    def note(*values):
        msg=' '.join(map(str,values))
        print(msg,flush=True)
        with (root/'execution.log').open('a') as fp:
            print(datetime.now().isoformat(),msg,file=fp)
    def save():
        dump(root/'run.json',meta)
    def snapshot():
        folder=root/'code'
        folder.mkdir(exist_ok=True)
        for f in [*HERE.glob('*.py'),HERE/'oracle_search.cpp',HERE/'partition_study.md']:
            if f.name not in meta['code']:
                shutil.copyfile(f,folder/f.name)
                meta['code'][f.name]=digest(f)
    snapshot()
    meta['commands'].append('python docs/observation_selection_20261213/run_partition.py '+
        ('--synthetic' if a.synthetic else '--real --scenes '+' '.join(a.scenes))+(' --pilot' if a.pilot else '')+
        ' --workers '+str(a.workers)+' --until '+a.until+(' --resume '+root.name if a.resume else ''))
    meta['status']='RUNNING'
    save()
    note(root.name,meta['commands'][-1])
    tasks=[(a,root,s,d) for d in DELTAS for s in CASES] if a.synthetic else [(a,root,s,None) for s in a.scenes]
    try:
        if not (root/'tests.log').exists():
            test=subprocess.run([sys.executable,str(HERE/'test_partition.py')],capture_output=True,text=True)
            test.check_returncode()
            (root/'tests.log').write_text((test.stdout+test.stderr).replace(str(repo),'REPO'))
            note('10A unit checks OK')
        for phase in PHASES:
            if phase in meta['completed']:
                continue
            snapshot()
            save()
            if phase=='freeze':
                worker=freeze
            elif phase=='structure':
                if not a.synthetic:
                    continue
                from partition_evaluate import structure as worker
            elif phase in ('render','oracle'):
                from partition_evaluate import renders,oracles
                worker=renders if phase=='render' else oracles
            else:
                from partition_report import report
                report(a,root,meta)
                meta['completed'].append(phase)
                break
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for sub in pool.map(worker,tasks):
                    note(phase,sub)
                    if phase=='freeze':
                        meta['inputs'][sub]=json.loads((root/sub/'freeze.json').read_text())['inputs']
            meta['completed'].append(phase)
            save()
            if phase==a.until:
                meta['status']='CHECKPOINT'
                save()
                return
        meta['status']='OK'
        save()
        note('All stages verified')
        print('ZIP OK',pack(root).name,flush=True)
    except Exception:
        meta['status']='FAILED'
        meta['failures'].append(traceback.format_exc().replace(str(repo),'REPO'))
        save()
        raise


def git_compiler():
    return subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()


if __name__=='__main__':
    main()
