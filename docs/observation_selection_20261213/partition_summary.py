"""Aggregate within scenes. The bias wall, legacy and sensitivity rows are separate."""
from collections import defaultdict
from statistics import mean
from itertools import product
from selection_pipeline import read,write
import numpy as np

SCORES={
 'partition':'regions observations multi multi_point_pct median p95 index_bytes index_s generate_s search_s tree_path_s initial_s correspondence_s',
 'correspondence':'match_rate all_together cross_error native_kept support_cut uniform_cut mix_pct',
 'retention':'unique_missing multi_duplicate multi_missing all_one all_missing unique_one two_one three_one',
 'render':'coverage_pct L64 L32 L128 four_mae four_pct filled_mae holes applicable changed render_s search_check_s',
 'pairs':'coverage_gain_pp gain_common_mae common_pct gain_L64 gain_L32 gain_L128 gain_source_edge_pct gain_edge_jump gain_seam_error base_only S_only base_only_mae S_only_mae',
 'timing':'selection_s projection_shared_s selectable eligible worker_peak_mib',
 'wall':'region_edges source_edges joint_edges boundary_jump interior_jump boundary_nonzero interior_nonzero'}
PHASES=['V']+['V'+s for s in ('001','010','011','100','101','110','111')]
ORDERS=['S','S021','S102','S120','S201','S210']


def gather(root):
    data={}
    for name in ('partition','timing','correspondence','retention','grid_search','render','pairs','oracle','legacy','wall'):
        if name in ('render','pairs','wall'):
            suffix='metrics' if name=='render' else name
            files=[f for stage in ('render','oracle') for f in sorted(root.glob('*/*/'+stage+'_'+suffix+'.csv'))]
        elif name in ('legacy','oracle'):
            files=sorted(root.glob('*/*/'+name+'.csv'))
        else:
            files=sorted(root.glob('*/'+name+'.csv'))
        rows=[]
        for f in files:
            for r in read(f):
                if name=='grid_search':
                    r=dict(case=f.parent.name,**r)
                if name=='oracle':
                    r['sweep']=r.pop('order')
                    r['order']='012' if '_' in f.parent.parent.name else '01234'
                rows.append(r)
        data[name]=rows
        write(root/(name+'.csv'),rows)
    return data


def bucket(scene):
    return 'B' if scene in ('Bcolor','Bsame') else scene


def metrics(data,synthetic):
    summary=[]; sensitivity=[]
    for name,keys in SCORES.items():
        rows=data[name]
        blocks=defaultdict(list)
        ranges=defaultdict(list)
        for r in rows:
            scene=r['scene']
            method=r['method']
            rule=r.get('rule','')
            delta=str(abs(int(r['delta']))) if synthetic else ''
            if rule in ('','D'):
                for kind,items in [('grid',PHASES),('anchor',ORDERS)]:
                    if method in items:
                        ranges[kind,scene,r['delta'],r.get('frame',''),rule].append(r)
            if scene!='Wbias' and method not in PHASES[1:]+ORDERS[1:]:
                blocks[method,rule,delta].append(r)
        for (kind,scene,d,frame,rule),block in ranges.items():
            if len(block)==1:
                continue
            assert len(block)==(8 if kind=='grid' else 5 if name=='pairs' else 6)
            for metric in keys.split():
                if metric.endswith('_s') or metric=='worker_peak_mib':
                    continue
                values=[float(r[metric]) for r in block if r.get(metric)]
                if values:
                    sensitivity.append(dict(kind=kind,scene=scene,delta=d,frame=frame,rule=rule,table=name,
                        metric=metric,n=len(values),mean=mean(values),minimum=min(values),maximum=max(values)))
        for (method,rule,d),block in blocks.items():
            groups=sorted({bucket(r['scene']) for r in block})
            scopes=[(g,[g]) for g in groups]+[('equal',groups)]
            if not synthetic:
                scopes+=[('frames',groups)]+[('without_'+g,[x for x in groups if x!=g]) for g in groups]
            for metric in keys.split():
                subset=[r for r in block if r.get(metric)]
                if not subset:
                    continue
                for scope,allowed in scopes:
                    by=defaultdict(lambda:defaultdict(list))
                    vals=[]
                    for r in subset:
                        scene=r['scene']
                        if bucket(scene) in allowed:
                            by[bucket(scene)][scene].append(float(r[metric]))
                            vals.append(float(r[metric]))
                    if not vals:
                        continue
                    result=mean(vals) if scope=='frames' else mean(mean(mean(x) for x in v.values()) for v in by.values())
                    # Independently recompute from the contributing raw records, using inverse group sizes.
                    check=sum(x/(len(by)*len(b)*len(items)) for b in by.values() for items in b.values() for x in items)
                    assert np.isclose(result,np.mean(vals) if scope=='frames' else check,atol=1e-10,rtol=1e-12)
                    counts={}
                    if name=='pairs' and 'gain' in metric:
                        counts=dict(improved=sum(v>1e-9 for v in vals),tie=sum(abs(v)<=1e-9 for v in vals),worse=sum(v< -1e-9 for v in vals))
                    summary.append(dict(table=name,method=method,rule=rule,abs_delta=d,scope=scope,metric=metric,
                                        value=result,n=len(vals),scenes=len(by),**counts))
    return summary,sensitivity


def summarize(root,synthetic):
    data=gather(root)
    summary,ranges=metrics(data,synthetic)
    write(root/'summary.csv',summary)
    write(root/'grid_sensitivity.csv',ranges)
    return data,summary,ranges
