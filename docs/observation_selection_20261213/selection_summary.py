"""Within-scene then equal-scene means. Blank numeric fields remain missing."""
from collections import defaultdict
from statistics import mean
from selection_pipeline import read,write
from run_study import SCENES

TABLES=('reproduction','availability','fixed','filter','by_candidate_count','full','pairs','timing')
DIMS=('method','baseline','region','stage','bucket')
METRICS={
'fixed':'mae D_mae oracle_mae excess gain saved_mae lost_mae changed_cell_pct changed_area_pct improved_cell tied_cell worse_cell pixels',
'availability':'usable_cell_pct usable_area_pct fallback_cell_pct fallback_area_pct changed_cell_pct changed_area_pct no_M_cells',
'by_candidate_count':'best_cell_pct best_area_pct distinct_best_cell_pct distinct_worst_cell_pct distinct_worst_area_pct usable_cell_pct usable_area_pct input_usable_pct changed_cell_pct den_cell den_area',
'filter':'lost_best_cell_pct lost_best_area_pct marked_cell_pct restored_cell_pct marked_kept_cell_pct changed_cell_pct dropped_cell_pct',
'full':'coverage_pct holes color_term filled_mae four_mae four_pct four L64 L32 L128 hole_term64 hole_term32 hole_term128',
'pairs':'common_pct base_common_mae test_common_mae gain coverage_change_pp gain_L64 gain_L32 gain_L128 base_only test_only base_only_mae test_only_mae base_R test_R base_J test_J base_S test_S delta_S delta_R delta_J',
'timing':'preprocess_scene visibility_baselines projection score selection render_all evaluate_full evaluate_fixed reproduction figures_including_png save_tables_npz save_scores three_trials_inclusive'}
POSITIVE={'gain','gain_L64','gain_L32','gain_L128','coverage_change_pp'}
NEGATIVE={'delta_S','delta_R','delta_J'}


def gather(root):
    data={}
    for name in TABLES:
        rows=[r for f in sorted(root.glob('*/*/'+name+'.csv')) for r in read(f)]
        write(root/(name+'.csv'),rows)
        data[name]=rows
    return data


def scopes(scenes):
    for scene in scenes:
        yield scene,[scene]
    if len(scenes)==5:
        yield 'equal_weight_5',scenes
    else:
        yield 'partial',scenes
    yield 'frames',scenes
    for scene in scenes:
        yield 'without_'+scene,[s for s in scenes if s!=scene]


def aggregate(root,data):
    scenes=[s for s in SCENES[:5] if any(r['scene']==s for r in data['full'])]
    summary=[]
    for table,metrics in METRICS.items():
        blocks=defaultdict(list)
        for r in data[table]:
            blocks[tuple(r.get(x,'') for x in DIMS)].append(r)
        for keys,rows in blocks.items():
            for scope,group in scopes(scenes):
                subset=[r for r in rows if r['scene'] in group]
                def emit(metric,value,n,ns,vals=()):
                    direction=1 if metric in POSITIVE else -1 if metric in NEGATIVE else 0
                    counts={}
                    if direction:
                        counts=dict(improved=sum(v*direction>1e-9 for v in vals),
                                    tied=sum(abs(v)<=1e-9 for v in vals),
                                    worse=sum(v*direction< -1e-9 for v in vals))
                    summary.append(dict(table=table,**dict(zip(DIMS,keys)),scope=scope,metric=metric,
                                        mean=value,n=n,scenes=ns,**counts))
                means={}
                for key in metrics.split():
                    if key not in rows[0] and not any(key in r for r in rows):
                        continue
                    by=defaultdict(list)
                    for r in subset:
                        if r.get(key):
                            by[r['scene']].append(float(r[key]))
                    values=[x for block in by.values() for x in block]
                    avg=None
                    if values:
                        avg=mean(values) if scope=='frames' else mean(mean(v) for v in by.values())
                    emit(key,avg,len(values),len(by),values)
                    means[key]=avg
                if table=='fixed':
                    d,o,a=[means[x] for x in ('D_mae','oracle_mae','mae')]
                    rec=None if d is None or d==o else 100*(d-a)/(d-o)
                    emit('recovery',rec,sum(bool(r['mae']) for r in subset),len({r['scene'] for r in subset if r['mae']}))
    write(root/'summary.csv',summary)
    return summary,scenes
