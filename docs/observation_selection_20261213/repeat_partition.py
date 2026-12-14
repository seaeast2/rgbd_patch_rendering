"""Compare two full experiment 10 folders and the two-view pilot. Arguments: old new pilot output_json."""
import sys,json
from pathlib import Path
from selection_pipeline import read,dump
from run_study import digest
old,new,pilot,out=map(Path,sys.argv[1:])
def compare(root,other,subdirs):
    total=0; win=0; arrays=0; images=0
    out={}
    for d in subdirs:
        for p in (root/d).glob('*'):
            if p.suffix not in ('.npz','.png'): continue
            q=other/p.relative_to(root)
            assert digest(p)==digest(q),p
            total+=1
            if p.name.endswith('_output.npz'):win+=1
            if p.suffix=='.png':images+=1
        if '/' not in d:
            source=json.loads((root/d/'arrays.json').read_text())
            dest=json.loads((other/d/'arrays.json').read_text())
            for k,v in source.items():
                assert dest[k]==v
                arrays+=len(v)
    for n in ['render','pairs','oracle','legacy','partition']:
        if not (root/(n+'.csv')).exists():continue
        table=read(root/(n+'.csv'))
        second=read(other/(n+'.csv'))
        assert len(table)==len(second)
        for x,y in zip(table,second):
            for key,v in x.items():
                if not key.endswith('_s') and 'peak_mib' not in key:
                    assert v==y[key],(key,v,y[key])
        out[n]=len(table)
    return dict(total_npz_png=total,winners=win,images=images,identical_arrays=arrays,csv_rows_excluding_times_and_RSS=out)
scenes=['corridor','office','pipes','meadow','terrace']
sub=scenes+[str(p.parent.relative_to(old)) for p in sorted(old.glob('*/*/render.ok'))]
d=dict(baseline=old.name,final=new.name,pilot=pilot.name,full=compare(old,new,sub),pilot_match=compare(pilot,new,['corridor','office','corridor/0700','office/0220']))
dump(out,d)
print(d)
