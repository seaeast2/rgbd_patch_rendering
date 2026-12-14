"""Experiments 9A-9D. Run from the repository root with the VP0/VP1 interpreter."""
import argparse,platform,subprocess,sys,shutil,traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
import PIL,scipy
from run_study import repo,SCENES,digest
from run_oracle import pack
from selection_pipeline import HERE,PRIOR,dump,write,freeze,evaluate
from selection_rules import THRESHOLDS,EPS
from selection_inputs import EVIDENCE
from selection_summary import gather,aggregate
from selection_art import demo_panel
from audit_selection import audit_scene,audit_summary
from test_selection import examples

REAL=SCENES[:5]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--synthetic',action='store_true')
    group.add_argument('--real',action='store_true')
    parser.add_argument('--out',type=Path,default=repo/'results')
    parser.add_argument('--results',type=Path,default=repo/'results')
    parser.add_argument('--images',type=Path)
    parser.add_argument('--scenes',choices=REAL,nargs='+',default=REAL)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not __debug__:
        parser.error('Tests require Python assertions')
    args.scenes=list(dict.fromkeys(args.scenes))
    tag='selection_demo_' if args.synthetic else 'selection_results_'
    root=args.out/(tag+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True)
    start=perf_counter()
    def note(*values):
        msg=' '.join(map(str,values))
        print(msg,flush=True)
        with (root/'execution.log').open('a') as fp:
            print(datetime.now().isoformat(),msg,file=fp)
    code=root/'code'
    code.mkdir()
    for f in [*HERE.glob('*.py'),HERE/'selection_study.md',HERE/'oracle_search.cpp']:
        shutil.copyfile(f,code/f.name)
    command='python docs/observation_selection_20261213/run_selection.py '+(
        '--synthetic' if args.synthetic else '--real --scenes '+' '.join(args.scenes)+' --workers '+str(args.workers))
    note(root.name,command)
    def git(*args):
        return subprocess.check_output(['git',*args],text=True).strip()
    meta=dict(command=command,commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
              worktree=git('status','--short').splitlines(),status='RUNNING',errors=[],held=[],
              scenes=[] if args.synthetic else args.scenes,inputs={},thresholds=THRESHOLDS,
              score_tie=EPS,min_common=4,min_consensus=3,min_max_h=4,lambdas=[64,32,128],
              python=platform.python_version(),platform=platform.system()+' '+platform.machine(),
              cpu=next((x.split(':')[-1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                        if x.startswith('model name')),'unknown'),numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__,
              confidence=EVIDENCE,code={f.name:digest(f) for f in code.iterdir()},
              dependencies={str(f.relative_to(repo)):digest(f) for f in (repo/'experiments').glob('VP*/*.py')},
              reference={} if args.synthetic else {k:digest(PRIOR/k) for k in ['support.csv','exact.csv','full.csv']})
    check=dict(blind={},evaluation={},missing='Empty numeric fields indicate an empty denominator or unavailable method.',
               Q_not_run={},audit={})
    def checkpoint():
        dump(root/'run.json',meta)
        dump(root/'verification.json',check)
    checkpoint()
    try:
        tests=subprocess.run([sys.executable,str(HERE/'test_selection.py')],stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True)
        (root/'tests.log').write_text(tests.stdout.replace(str(repo),'REPO'))
        tests.check_returncode()
        rows=examples()
        write(root/'synthetic.csv',rows)
        check.update(synthetic=len(rows),unit_tests='passed')
        demo_panel(root)
        note('9A synthetic passed',len(rows))
        checkpoint()
        if args.synthetic:
            (root/'RESULTS.md').write_text('# 실험 9A · 합성 검산\n\n'
                f'[검산 {len(rows)}건](synthetic.csv) 모두 통과했다. [단위 검사](tests.log)도 통과했다.\n\n'
                '가까운 A의 밝기는 160, 나머지 B와 C는 128이다. F가 A를 제외해 B를 고른 결과, '
                '정답이 128이면 D보다 MAE가 32 줄고, 160이면 32 늘었다. 선택은 같았다.\n\n'
                '![정답만 바꾼 경우](synthetic.png)\n')
        else:
            tasks=[(args,root,s) for s in args.scenes]
            with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks))) as pool:
                note('Freeze all input-only selections and run three reference trials')
                for scene,inputs,outcome in pool.map(freeze,tasks):
                    meta['inputs'][scene]=inputs
                    if inputs['Q']!='verified':
                        check['Q_not_run'][scene]=inputs['Q']
                    check['blind'][scene]=outcome
                    note('frozen',scene,*outcome)
                    checkpoint()
                dump(root/'frozen.json',{k:{n:t['selection_sha256'] for n,t in v.items()} for k,v in check['blind'].items()})
                note('Freeze complete. Begin reproduction, fixed-domain scoring and full rendering')
                for scene,outcome in pool.map(evaluate,tasks):
                    check['evaluation'][scene]=outcome
                    for frame,v in outcome.items():
                        if v['status']!='OK':
                            meta['held'].append([scene,frame])
                        note('evaluation',scene,frame,v['status'])
                    checkpoint()
                for scene,count in pool.map(audit_scene,tasks):
                    check['audit'][scene]=count
                    note('independent renders',scene,count)
            t=perf_counter()
            data=gather(root)
            if data['full']:
                summary,scenes=aggregate(root,data)
                check['summary_rows_recomputed']=audit_summary(root)
                meta['aggregation_and_audit_s']=perf_counter()-t
                from selection_report import report
                report(root,data,summary,scenes,meta)
            else:
                (root/'RESULTS.md').write_text('# 전 시점 재현 보류\n\n[불일치 확인](reproduction.csv)\n')
        meta['status']='PARTIAL' if meta['held'] else 'OK'
        meta['seconds_before_zip']=perf_counter()-start
        note(meta['status'],'complete')
        checkpoint()
        archive=pack(root)
        print('Verified',archive.name,flush=True)
    except Exception as exc:
        meta['status']='FAILED'
        meta['errors'].append(traceback.format_exc().replace(str(repo),'REPO'))
        checkpoint()
        raise


if __name__=='__main__':
    main()
