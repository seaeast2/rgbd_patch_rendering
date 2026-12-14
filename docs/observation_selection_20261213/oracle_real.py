"""ETH3D measurements. All image costs use integer channel sums."""
import numpy as np
from oracle_core import P,PLUS,D,PO,QO,DO,NAMES,SUBSETS,ae,ratio,image_cost
from oracle_figures import draw_b,draw_c


def baseline(ims,gt,reference):
    p,d=ims[P],ims[D]
    joint=p['valid']&d['valid']
    row=dict(common=int(joint.sum()),base_cov=p['valid'].mean()*100,
             distance_cov=d['valid'].mean()*100,
             base_mae=ae(p['rgb'][joint],gt[joint]).mean()/3,
             distance_mae=ae(d['rgb'][joint],gt[joint]).mean()/3)
    errors={k+'_absdiff':abs(v-float(reference[k])) for k,v in row.items()}
    passed=errors['common_absdiff']==0 and max(errors.values())<=1e-6
    return dict(row,**errors,status='OK' if passed else 'CHECK')


def arrays(t,images):
    out=dict(U=t.U,M=t.M,M2=t.M2,owner=t.owner,multiple_children=t.shared,
             possible=t.pos,eligible_count=t.count)
    for k,im in images.items():
        for a in ('choice','winner','valid'):
            out[k+'_'+a]=im[a]
    return out


def fixed(t,folder,rows,meta):
    t.score()
    exact=t.exact()
    im={k:t.direct(sel) for k,sel in exact.items()}
    n=int(t.M.sum())
    u=int(t.U.sum())
    multi=int(t.M2.sum())
    score={}
    for k,img in im.items():
        win=img['winner'][t.M]
        assert (win>=0).all() and np.array_equal(t.store.cell_per_point[win],t.owner[t.M])
        sel=exact[k]
        score[k]=int(t.cost[sel[sel>=0]].sum())
        for name,mask in [('M',t.M),('M2',t.M2),('multi_child_M2',t.shared)]:
            err=int(ae(img['rgb'][mask],t.gt[mask]).sum())
            if name=='M':
                assert err==score[k]
            rows['exact'].append(dict(meta,method=k,region=name,denominator=mask.sum(),
                                      sum3=err,mae=ratio(err,3*mask.sum())))
    assert score[DO]<=score[QO]<=score[PLUS] and score[DO]<=score[D]
    gain=np.zeros(t.nc,'int64')
    visible=t.area>0
    gain[visible]=t.cost[exact[QO][visible]]-t.cost[exact[DO][visible]]
    assert gain.min()>=0 and gain.sum()==score[QO]-score[DO]
    parent_count=parent_area=0
    examples=[]
    for cs,_ in t.blocks[PLUS]:
        parent=int(t.parent[cs[0]])
        area=int(t.area[cs].sum())
        diff=int(gain[cs].sum())
        if diff:
            parent_count+=1
            parent_area+=area
        used=cs[(t.area[cs]>0)&(t.count[cs]>1)]
        views=np.unique(t.view[exact[DO][used]])
        if len(views)>1:
            examples.append(parent)
        rows['parent_gains'].append(dict(meta,method='P+-Oracle minus D-Oracle',region='M',
             parent=parent,cells=len(cs),M_pixels=area,M2_cells=len(used),M2_pixels=t.area[used].sum(),
             distinct_D_oracle_views=len(views),sum3=diff,denominator=n,
             contribution=ratio(diff,3*n),parent_mae_gain=ratio(diff,3*area)))
    status=dict(meta,method='all',region='M',denominator=n,U=u,M=n,M2=multi,
                U_pct=100*t.U.mean(),M_pct=100*t.M.mean(),M2_pct=100*t.M2.mean(),
                M_over_U_pct=ratio(100*n,u),M2_over_M_pct=ratio(100*multi,n),
                multiple_child_pixels=int(t.shared.sum()),
                multiple_child_parents=len(np.unique(t.parent[t.owner[t.shared]])),
                duplicate_observations=len(t.duplicates),eligible_cells=int((t.count>0).sum()),
                filled_cells=int(((t.base[P]<0)&(t.base[D]>=0)).sum()),
                improving_parents=parent_count,improving_parent_area=parent_area,
                improving_cell_area=int(t.area[gain>0].sum()),
                cells_in_M=int(visible.sum()),mixed_parents=len(examples),
                D_room=ratio(score[D]-score[DO],3*n),
                parent_room=ratio(score[PLUS]-score[QO],3*n),
                additional_gain=ratio(score[QO]-score[DO],3*n))
    for i in range(1,max(5,int(t.count.max()))+1):
        use=t.count==i
        status[f'eligible_{i}']=int(use.sum())
        status[f'M_cells_{i}']=int((use&visible).sum())
        status[f'M_pixels_{i}']=int(t.area[use].sum())
    gap=np.zeros(t.nc,'int64')
    if visible.any():
        gap[visible]=t.cost[exact[D][visible]]-t.cost[exact[DO][visible]]
    assert gap.min()>=0
    for k,ok in [('single',t.count==1),('D_optimal',(t.count>1)&(gap==0)),('D_suboptimal',gap>0)]:
        status[k+'_cells']=int((ok&visible).sum())
        status[k+'_area']=int(t.area[ok].sum())
    assert status['single_area']+status['D_optimal_area']+status['D_suboptimal_area']==n
    rows['support'].append(status)
    rows['actions'].extend(dict(meta,**r) for r in t.mapping)
    extra=dict(candidate_sum3=t.cost,observation_cell=t.piece,observation_view=t.view,
               parent=t.parent,anchor=t.store.cells['candidate_first'])
    np.savez_compressed(folder/'exact.npz',**arrays(t,im),**extra)
    draw_b(folder,t,im,examples)
    return status


def loss(t,im,lam):
    return image_cost(im,t.gt,t.U,lam)


def full(t,func,folder,rows,meta,lam,audit=False):
    u=int(t.U.sum())
    info=dict(meta,**{'lambda':lam})
    ims={k:t.direct(sel) for k,sel in t.base.items()}
    starts={k:(k,'fixed') for k in ims}
    diagnostics={}
    alternatives={}
    for mode,name in [(P,PO),(PLUS,QO),(D,DO)]:
        initial={mode:t.base[mode]}
        if mode==D:
            initial[QO]=ims[QO]['choice']
        trials=[]
        packed=t.packed(mode)
        for label,sel in initial.items():
            for rev,order in enumerate(['asc','desc']):
                image,init,path=t.search(func,mode,packed,sel,lam,rev,audit)
                key=name+'_'+label+'_'+order
                alternatives[key]=image['choice']
                end=int(path[-1,0])
                assert end<=init and end==loss(t,image,lam)
                trials.append((end,label,order,image))
                for step,(total,changed,ns) in enumerate([(init,0,0),*path],0):
                    final=step==len(path)
                    rows['search_trace'].append(dict(info,method=name,region='U',denominator=u,
                        start=label,order=order,sweep=step,sum3=total,L=ratio(total,3*u),
                        changes=changed,seconds=ns/1e9,
                        stop=('limit' if changed else 'stable') if final else ''))
        best,label,order,im=min(trials,key=lambda r:r[0])
        ims[name]=im
        starts[name]=(label,order)
        independent=min(x[0] for x in trials if x[1]==mode)
        diagnostics[name]=dict(spread=ratio(max(x[0] for x in trials)-best,3*u),
                               independent_L=ratio(independent,3*u),warm_gain=ratio(independent-best,3*u))
        assert best<=loss(t,ims[mode],lam)
    assert loss(t,ims[DO],lam)<=loss(t,ims[QO],lam)
    common=np.logical_and.reduce([im['valid'] for im in ims.values()])
    for k,im in ims.items():
        mask=im['valid']
        err=ae(im['rgb'],t.gt)
        holes=int(u-mask.sum())
        total=loss(t,im,lam)
        start,order=starts[k]
        rows['full'].append(dict(info,method=k,region='U',denominator=u,start=start,order=order,
            sum3=total,L=ratio(total,3*u),coverage_pct=100*mask.mean(),holes=holes,
            color_term=ratio(err[mask].sum(),3*u),hole_term=ratio(lam*holes,u),
            filled_mae=ratio(err[mask].sum(),3*mask.sum()),common=int(common.sum()),
            common_pct=100*common.mean(),common_mae=ratio(err[common].sum(),3*common.sum()),
            **diagnostics.get(k,{})))
    for a,b in SUBSETS:
        x,y=ims[a],ims[b]
        ma,mb=x['valid'],y['valid']
        ea,eb=ae(x['rgb'],t.gt),ae(y['rgb'],t.gt)
        joint=ma&mb
        only_a,only_b=ma&~mb,mb&~ma
        rec=dict(info,method=a+' vs '+b,region='pair',denominator=joint.sum(),
                 left=a,right=b,left_start='/'.join(starts[a]),right_start='/'.join(starts[b]),
                 common_pct=100*joint.mean(),left_mae=ratio(ea[joint].sum(),3*joint.sum()),
                 right_mae=ratio(eb[joint].sum(),3*joint.sum()),
                 left_only=int(only_a.sum()),right_only=int(only_b.sum()),
                 left_only_mae=ratio(ea[only_a].sum(),3*only_a.sum()),
                 right_only_mae=ratio(eb[only_b].sum(),3*only_b.sum()),
                 gain_mae=ratio((ea[joint]-eb[joint]).sum(),3*joint.sum()),
                 gain_L=ratio(loss(t,x,lam)-loss(t,y,lam),3*u),
                 coverage_change_pp=100*(mb.mean()-ma.mean()))
        rows['pairs'].append(rec)
    np.savez_compressed(folder/f'full_{lam}.npz',**arrays(t,ims),**alternatives,all_common=common)
    if lam==64:
        draw_c(folder,t,ims)
    return {k:int(loss(t,im,lam)) for k,im in ims.items()}
