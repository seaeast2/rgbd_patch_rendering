"""Persist the full blind decision for all views before scoring any test image."""
from collections import defaultdict
import csv, hashlib, json
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from run_study import Store, digest
from scene_io import load_scene
from run_seams import point_images
from selection_rules import choose
from selection_inputs import load_q

HERE=Path(__file__).resolve().parent
PRIOR=HERE/'oracle-20261214-001/real'
TRIALS=('original','zeros','shuffle9')


def dump(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


def write(path,rows):
    if rows:
        with path.open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def choices(r):
    return {k[4:]:v for k,v in r.items() if k.startswith('sel_')}


def geometry(frame):
    return {k:frame[k] for k in ('camera','k','e','shape')}


def blind_trial(s,frame,q,folder,trial):
    camera=geometry(frame)
    r,t=choose(s,camera,q)
    before=clock()
    hashes={key:sha(v) for key,v in r.items()}
    if trial==TRIALS[0]:
        np.savez_compressed(folder/'selection.npz',**r)
        dump(folder/'selection.sha256.json',dict(arrays=hashes,archive=digest(folder/'selection.npz')))
    t['save_scores']=clock()-before
    # Re-render every method even in the permuted-reference trials.
    outputs={}
    for name,sel in choices(r).items():
        im=s.points(camera,sel)
        outputs[name]=[sha(im[key]) for key in ('winner','valid','rgb')]
    return dict(arrays=hashes,outputs=outputs),t


def freeze(task):
    args,root,scene=task
    start=clock()
    data=load_scene(args.results,args.images,scene)
    s=Store(data)
    q,inputs=load_q(args.results,scene,data)
    elapsed=clock()-start
    report={}
    for f in data['frames']:
        folder=root/scene/f['name']
        folder.mkdir(parents=True)
        gt=f['rgb']
        check={}
        start=clock()
        for trial in TRIALS:
            if trial=='zeros':
                rgb=np.zeros_like(gt)
            elif trial=='shuffle9':
                rgb=np.random.default_rng(9).permutation(gt.reshape(-1,3)).reshape(gt.shape)
            else:
                rgb=gt
            outcome,t=blind_trial(s,dict(f,rgb=rgb),q,folder,trial)
            if trial=='original':
                original=outcome
                timing=t
            assert outcome==original
            check[trial]=dict(reference=sha(rgb),scores_flags_choices=hashlib.sha256(
                json.dumps(outcome['arrays'],sort_keys=True).encode()).hexdigest(),outputs=outcome['outputs'])
        assert len({v['reference'] for v in check.values()})==3
        timing.update(preprocess_scene=elapsed,three_trials_inclusive=clock()-start)
        report[f['name']]=dict(repeats=check,identical=True,valid_actions=True,PF_without_flags_equals_Pplus=True,
                               selection_sha256=digest(folder/'selection.npz'))
        dump(folder/'blind.json',report[f['name']])
        dump(folder/'timing.json',timing)
    return scene,inputs,report


def restore(folder):
    path=folder/'selection.npz'
    expected=json.loads((folder/'selection.sha256.json').read_text())
    assert digest(path)==expected['archive']
    with np.load(path) as fp:
        r=dict(fp)
    assert {k:sha(a) for k,a in r.items()}==expected['arrays']
    for v in r.values():
        v.flags.writeable=False
    return r


def evaluate(task):
    from oracle_core import Domain
    from selection_metrics import replay,classify,compare
    from selection_art import panels
    args,root,scene=task
    assert (root/'frozen.json').exists()
    data=load_scene(args.results,args.images,scene)
    s=Store(data)
    prior={k:read(PRIOR/(k+'.csv')) for k in ('support','exact','full')}
    status={}
    for f in data['frames']:
        frame=f['name']
        folder=root/scene/frame
        r=restore(folder)
        selected=choices(r)
        tables=defaultdict(list)
        def add(key,row):
            tables[key].append(dict(scene=scene,frame=frame,**row))
        timing=json.loads((folder/'timing.json').read_text())
        start=clock()
        t=Domain(s,f,r['possible'],selected['P'],selected['D'])
        assert np.array_equal(t.count,r['k']) and np.array_equal(np.diff(t.reach),r['h'])
        t.validate('P+',selected['PF'])
        assert not t.duplicates
        t.score()
        exact=t.exact()
        ref={k:[row for row in v if row['scene']==scene and row['frame']==frame] for k,v in prior.items()}
        rows=replay(t,exact,ref)
        for row in rows:
            add('reproduction',row)
        write(folder/'reproduction.csv',tables['reproduction'])
        failed=[row for row in rows if not row['passed']]
        if failed:
            status[frame]=dict(status='held',mismatches=failed)
            continue
        timing['reproduction']=clock()-start
        start=clock()
        evidence=classify(t,r,selected,exact,add)
        timing['evaluate_fixed']=clock()-start
        start=clock()
        ims=point_images(s,geometry(f),selected)
        timing['render_all']=clock()-start
        start=clock()
        before=json.loads((folder/'blind.json').read_text())['repeats']['original']['outputs']
        for name,im in ims.items():
            assert [sha(im[k]) for k in ('winner','valid','rgb')]==before[name]
            evidence['winner_'+name]=im['winner']
            evidence['valid_'+name]=im['valid']
            if name!='P':
                assert np.array_equal(im['cell'][t.M],t.owner[t.M])
        evidence['common4']=compare(t,ims,add)
        timing['evaluate_full']=clock()-start
        start=clock()
        panels(folder,t,ims,r)
        timing['figures_including_png']=clock()-start
        start=clock()
        np.savez_compressed(folder/'evaluation.npz',**evidence)
        for key,rr in tables.items():
            write(folder/(key+'.csv'),rr)
        timing['save_tables_npz']=clock()-start
        add('timing',dict(method='all',region='frame',**timing))
        write(folder/'timing.csv',tables['timing'])
        status[frame]=dict(status='OK',reproduction=len(rows),max_diff=max(row['abs_diff'] for row in rows),
                           fixed_balance=True,full_cost_balance=True,PF_legal=True,render_hashes=True,
                           methods=len(ims),no_duplicate_views=True,M_ownership=True)
    return scene,status
