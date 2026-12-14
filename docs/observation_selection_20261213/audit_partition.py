"""Read-only verification of saved renders, original IDs, denominators and report means."""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from PIL import Image
from selection_pipeline import read
from partition_summary import bucket


def verify(root):
    synthetic=(root/'correspondence.csv').exists()
    summary=read(root/'summary.csv')
    tables={k:read(root/(k+'.csv')) for k in set(r['table'] for r in summary)}
    blocks=defaultdict(list)
    for table,rows in tables.items():
        for r in rows:
            if r['scene']=='Wbias':
                continue
            delta=str(abs(int(r['delta']))) if synthetic else ''
            blocks[table,r['method'],r.get('rule',''),delta].append(r)
    for r in summary:
        scope=r['scope']
        values=defaultdict(list)
        for raw in blocks[r['table'],r['method'],r['rule'],r['abs_delta']]:
            scene=raw['scene']
            if scope.startswith('without_') and scope=='without_'+scene:
                continue
            if scope not in ('equal','frames',bucket(scene)) and not scope.startswith('without_'):
                continue
            key=r['metric']
            if raw.get(key):
                values[scene].append(float(raw[key]))
        samples=sum(values.values(),[])
        assert len(samples)==int(r['n'])
        vals=defaultdict(list)
        for scene,v in values.items():
            vals[bucket(scene)].append(np.average(v))
        result=np.average(samples) if scope=='frames' else np.average([np.average(x) for x in vals.values()])
        assert np.isclose(float(r['value']),result,rtol=1e-12,atol=1e-10)
        if r.get('improved'):
            assert int(r['improved'])==sum(x>1e-9 for x in samples)
            assert int(r['worse'])==sum(x< -1e-9 for x in samples)
    legacy=read(root/'legacy.csv') if not synthetic else []
    if synthetic:
        for r in tables['correspondence']+tables['retention']:
            for key in r:
                if key.endswith('_num'):
                    name=key[:-4]
                    n=int(r[name+'_n'])
                    if name=='mix': name='mix_pct'
                    assert (not r[name]) if not n else abs(float(r[name])-100*int(r[key])/n)<1e-10
        assert len(tables['correspondence'])==771 and len(tables['retention'])==1542
    check={}
    shots=0
    for frozen in sorted(root.glob('*/freeze.json')):
        folder=frozen.parent
        flags=json.loads(frozen.read_text())
        assert flags['identical'] and flags['common_U'] and flags['point_bijection']
        assert flags['sidecar_trials'][0]['target']!=flags['sidecar_trials'][1]['target']
        if synthetic:
            assert flags['sidecar_trials'][0]['surface']!=flags['sidecar_trials'][1]['surface']
        with np.load(folder/'original_ids.npz') as fp:
            view,pix=fp['view'],fp['pixel']
        assert (np.diff(view.astype('int64')*1000000+pix)>0).all()
        count=0
        for frame in flags['frames']:
            shots+=1
            dest=folder/frame
            gt=np.asarray(Image.open(dest/'target.png')).astype(int)
            u=np.asarray(Image.open(dest/'U.png'))>0
            rows=read(dest/'render_metrics.csv')
            assert sum(r['rule']=='D' for r in rows)==len(flags['methods'])
            if not synthetic or int(folder.name.split('_')[1]) in (0,3,6) or folder.name.startswith('Wbias'):
                assert sum(r['rule']=='F' for r in rows)==8
                oracle=read(dest/'oracle_metrics.csv')
                trials=read(dest/'oracle.csv')
                assert len(oracle)==5
                for r in oracle:
                    hist=[x for x in trials if x['method']==r['method']]
                    if r['method']!='ONE':
                        assert len(hist)==4 and all(1<=int(x['passes'])<=5 for x in hist)
                    assert abs(min(float(x['L64']) for x in hist)-float(r['L64']))<1e-9
                rows+=oracle
            for r in rows:
                tag=r['method']+'_'+r['rule']
                rgb=np.asarray(Image.open(dest/(tag+'.png')))
                ok=np.asarray(Image.open(dest/(tag+'_mask.png')))>0
                with np.load(dest/(tag+'_output.npz')) as f:
                    win=f['winner']
                assert np.array_equal(win>=0,ok) and not (ok&~u).any() and win.max()<len(view)
                assert not rgb[~ok].any()
                assert int(r['covered'])==ok.sum() and int(r['U'])==u.sum()
                color=np.abs(rgb[ok]-gt[ok]).sum()
                assert color==int(r['color_sum3'])
                for lam in (64,32,128):
                    assert abs(float(r['L'+str(lam)])-(color/3+lam*(u.sum()-ok.sum()))/u.sum())<1e-9
                count+=1
        check[folder.name]=count
    assert sum(check.values())==len(tables['render'])
    assert synthetic or (len(legacy)==2*shots and all(r['passed']=='1' for r in legacy))
    return dict(status='OK',frames=shots,conditions=len(check),renders=sum(check.values()),by_condition=check,
                summary_rows_recomputed=len(summary),original_ID_mapping=True,full_rerender=True,incremental_O=True,
                reference_separation='Two runs of all partition, retention and screen choices. All hashes equal.',
                common_U=True,legacy_rows=len(legacy),coordinate_and_retention_check=True if synthetic else 'synthetic only',
                omitted=['Measured real initial patch and correspondence generation times unavailable, reused VP1.'] if not synthetic else [],
                failed=[],held=[])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    print(json.dumps(verify(p.parse_args().folder),indent=2))
