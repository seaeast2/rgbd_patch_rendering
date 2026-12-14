"""Evaluation only. No candidate selection."""
import numpy as np
from oracle_core import ae,ratio,image_cost
from seam_metrics import measure
from run_seams import point_images
from selection_rules import FILTERS

PRIMARY=('D','P+','PF','F')


def truth_sets(cost,cell,pos,m):
    low=np.full(m,np.iinfo('int64').max)
    high=np.full(m,-1)
    np.minimum.at(low,cell[pos],cost[pos])
    np.maximum.at(high,cell[pos],cost[pos])
    return low,high,pos & (cost==low[cell])


def lost_all(cell,best,excluded,m):
    return np.bincount(cell[best & ~excluded],minlength=m)==0


def replay(t,exact,ref):
    # The 3 supports and 12 integer cost/denominator pairs are checked separately.
    rows=[]
    def check(method,region,key,v,old,integer=True):
        cast=int if integer else float
        diff=abs(cast(v)-cast(old))
        rows.append(dict(method=method,region=region,metric=key,value=v,expected=old,
                         abs_diff=diff,passed=int(diff<=(0 if integer else 1e-6))))
    for key in ('U','M','M2'):
        check('all',key,'pixels',int(getattr(t,key).sum()),ref['support'][0][key])
    for r in ref['exact']:
        name,region=r['method'],r['region']
        mask=t.shared if region=='multi_child_M2' else getattr(t,region)
        pix=t.owner[mask]
        weights=np.bincount(pix,minlength=t.nc)
        # Subsets may contain parts of a cell. Verify from its rendered pixels.
        im=t.store.points(t.f,exact[name])
        assert im['valid'][mask].all()
        check(name,region,'denominator',int(weights.sum()),r['denominator'])
        check(name,region,'sum3',int(ae(im['rgb'][mask],t.gt[mask]).sum()),r['sum3'])
    for r in ref['full']:
        if r['lambda']=='64' and r['method'] in t.base:
            name=r['method']
            im=t.store.points(t.f,t.base[name])
            cost=image_cost(im,t.gt,t.U,64)
            check(name,'U','sum3',cost,r['sum3'])
            check(name,'U','L64',cost/(3*t.U.sum()),r['L'],False)
            check(name,'frame','coverage_pct',100*im['valid'].mean(),r['coverage_pct'],False)
    assert len(rows)==36
    return rows


def rates(row,mask,area,events):
    for suffix,weights in [('_cell',mask),('_area',area*mask)]:
        n=int(weights.sum())
        row['den'+suffix]=n
        for name,event in events.items():
            v=int(weights[event].sum())
            row[name+suffix]=v
            row[name+suffix+'_pct']=ratio(v*100,n)


def classify(t,r,choices,exact,add):
    k,cell,pos=t.count,t.piece,t.pos
    m=t.nc
    area=t.area
    visible=(area>0)&(k>=2)
    low,high,best=truth_sets(t.cost,cell,pos,m)
    diff=low<high
    d=choices['D']
    dc=t.cost[d]
    assert np.array_equal(low[area>0],t.cost[exact['D-Oracle'][area>0]])
    multi=k>=2
    # Area for input availability is B summed cell-wise, before any visibility competition.
    for name in [x[4:] for x in r if x.startswith('use_')]:
        active=r['use_'+name]
        sel=choices[name]
        for label,group,a in [('all_B',multi,r['B']),('M2',visible,area)]:
            row=dict(method=name,region=label,baseline='D',eligible_cells=int((k>0).sum()),
                     no_M_cells=int(((k>0)&(area==0)).sum()),empty_cells=int((k==0).sum()),
                     single_cells=int((k==1).sum()))
            rates(row,group,a,dict(usable=active,fallback=~active,changed=d!=sel,unchanged_usable=active&(d==sel)))
            add('availability',row)
    for name,sel in {**choices,**exact}.items():
        if name=='P':  # It may leave M empty. Only score P in the full render.
            continue
        valid=sel>=0
        assert valid[area>0].all()
        cost=t.cost[sel]
        gain=dc-cost
        change=d!=sel
        active=r.get('use_'+name,multi)
        good=cost==low
        worst=cost==high
        for region,group in [('M',area>0),('M2',visible),('applicable_M2',visible&active)]:
            n=int(area[group].sum())
            a,b,o=[int(v[group].sum()) for v in (cost,dc,low)]
            saved=int(gain[group & (gain>0)].sum())
            loss=int(-gain[group & (gain<0)].sum())
            assert a>=o and saved-loss==b-a and not (group & ~change & (gain!=0)).any()
            row=dict(method=name,region=region,baseline='D',pixels=n,sum3=a,D_sum3=b,oracle_sum3=o,
                     mae=ratio(a,3*n),D_mae=ratio(b,3*n),oracle_mae=ratio(o,3*n),excess=ratio(a-o,3*n),
                     gain=ratio(b-a,3*n),recovery=ratio(100*(b-a),b-o),saved3=saved,loss3=loss,
                     saved_mae=ratio(saved,3*n),lost_mae=ratio(loss,3*n))
            rates(row,group,area,dict(changed=change,improved=change&(gain>0),tied=change&(gain==0),worse=change&(gain<0)))
            add('fixed',row)
        groups=[('all',multi),('3plus',k>=3),('applicable',multi&active)]
        for size in range(2,6):
            groups.append((str(size),k==size))
            for label,mask in [('0',r['T']==0),('1-3',(r['T']>=1)&(r['T']<4)),('4+',r['T']>=4)]:
                groups.append((f'{size}_T{label}',(k==size)&mask))
        for label,mask in groups:
            group=mask & visible
            row=dict(method=name,region='M2',bucket=label,baseline='D',input_cells=int(mask.sum()),
                     input_usable=int((active&mask).sum()),input_usable_pct=ratio(100*int((active&mask).sum()),int(mask.sum())))
            rates(row,group,area,dict(best=good,D_best=dc==low,changed=change,usable=active))
            other={}
            rates(other,group&diff,area,dict(best=good,worst=worst,D_best=dc==low))
            row.update({'distinct_'+k:v for k,v in other.items()})
            add('by_candidate_count',row)
        if name in FILTERS:
            pre=r['reason_'+name]>0
            post=r['excluded_'+name]
            restore=r['restored_'+name]
            flagged=np.bincount(cell[pre],minlength=m)>0
            assert not post[sel[valid]].any()
            for stage,removed in [('pre',pre),('post',post)]:
                any_drop=np.bincount(cell[removed],minlength=m)>0
                lost=lost_all(cell,best,removed,m)
                for region,mask,a_ in [('all_B',multi,r['B']),('M2',visible,area),('excluded_M2',visible&any_drop,area)]:
                    row=dict(method=name,region=region,stage=stage,baseline='D',
                             excluded_obs=int((removed & mask[cell]).sum()),candidate_obs=int(k[mask].sum()))
                    events=dict(marked=flagged,dropped=any_drop,restored=restore,
                                marked_kept=flagged&~change&~restore,changed=change)
                    if region!='all_B':
                        events['lost_best']=lost
                    rates(row,mask,a_,events)
                    add('filter',row)
    return dict(U=t.U,M=t.M,M2=t.M2,owner=t.owner,cost=t.cost,best=best,area=area,
                **{name:exact[name] for name in ('D-Oracle','P+-Oracle')})


def compare(t,ims,add):
    gt=t.gt
    common=np.logical_and.reduce([ims[x]['valid'] for x in PRIMARY])
    total=common.size
    n=int(t.U.sum())
    for name,im in ims.items():
        v=im['valid']
        assert not (v & ~t.U).any()
        covered=int(v.sum())
        holes=n-covered
        a=int(ae(im['rgb'][v],gt[v]).sum())
        row=dict(method=name,region='U',U=n,total=total,covered=covered,coverage_pct=100*covered/total,
                 holes=holes,color_sum3=a,filled_mae=ratio(a,3*covered),color_term=ratio(a,3*n))
        for lam in (64,32,128):
            cost=image_cost(im,gt,t.U,lam)
            assert cost==a+3*lam*holes
            row[f'hole_term{lam}']=ratio(lam*holes,n)
            row[f'L{lam}']=ratio(cost,3*n)
            row[f'sum3_{lam}']=cost
        if name in PRIMARY:
            b=int(ae(im['rgb'][common],gt[common]).sum())
            row.update(four=int(common.sum()),four_pct=100*common.mean(),four_sum3=b,four_mae=ratio(b,3*int(common.sum())))
        add('full',row)
    pairs=[('D',x) for x in ims if x!='D']+[(x,'F') for x in ('P+','PF','F-GC','F-GH','F-CH')]
    for left,right in pairs:
        a,b=ims[left],ims[right]
        m=a['valid']&b['valid']
        metrics=measure(gt,a,b,radius=False)[0]
        row=dict(baseline=left,method=right,region='common',total=total,common=int(m.sum()),
                 common_pct=100*m.mean(),omega=metrics['omega'],coverage_change_pp=metrics['delta_pp'])
        for prefix,key,im in [('base','base',a),('test','distance',b)]:
            for field in ['edges','R','J','S']:
                row[prefix+'_'+field]=metrics[key+'_'+field]
            row[prefix+'_edge_error3']=round(metrics[key+'_S']*metrics['omega']*3)
            for label,mask in [('common',m),('only',im['valid']&~m)]:
                cnt=int(mask.sum())
                x=int(ae(im['rgb'][mask],gt[mask]).sum())
                row.update({prefix+'_'+label:cnt,prefix+'_'+label+'_sum3':x,prefix+'_'+label+'_mae':ratio(x,3*cnt)})
        row['gain']=row['base_common_mae']-row['test_common_mae']
        for key in ('S','J','R'):
            row['delta_'+key]=metrics['delta_'+key]
        for lam in (64,32,128):
            row[f'gain_L{lam}']=(image_cost(a,gt,t.U,lam)-image_cost(b,gt,t.U,lam))/(3*n)
        add('pairs',row)
    return common
