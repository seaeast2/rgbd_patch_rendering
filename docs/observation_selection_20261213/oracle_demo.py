"""Small fixtures use Store.points and the same optimizer as real frames."""
from itertools import product
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
from run_study import Store,camera_parent,renderer
from oracle_core import Domain,P,PLUS,D,PO,QO,DO,ints,ae,image_cost,ratio


def toy(groups,parents=None,off=(),width=2):
    # Each cell is a list of (camera, [(pixel,z,grey), ...]).
    views=[]
    pieces=[]
    first=[]
    points=[]
    for c,opts in enumerate(groups):
        first.append(len(views))
        for v,pts in opts:
            for x,z,k in pts:
                points.append((len(views),v,x,z,k))
            views.append(v)
            pieces.append(c)
    s=Store.__new__(Store)
    s.obs=dict(piece_id=ints(pieces),view_id=ints(views),local_patch_id=ints(range(len(views))))
    s.cells=dict(piece_id=ints(range(len(groups))),parent_id=ints(parents or [0]*len(groups)),
                 candidate_first=ints(first))
    s.centers=np.c_[np.arange(1,4),np.zeros((3,2))]
    s.xyz=np.array([[x*z,0,z] for o,v,x,z,k in points],float).reshape(-1,3)
    s.obs_per_point=ints([p[0] for p in points])
    s.cell_per_point=s.obs['piece_id'][s.obs_per_point]
    s.score=np.zeros(len(views))
    s.pts=dict(rgb=np.uint8([[p[4]]*3 for p in points]).reshape(-1,3),
               source_frame=ints([p[1] for p in points]))
    s.order=np.lexsort((np.arange(len(points)),s.pts['source_frame']))
    s.tie=np.argsort(s.order)
    s.colors=s.pts['rgb'][s.order]
    f=dict(camera=np.zeros(3),shape=(1,width),k=np.eye(3),e=np.eye(3,4),
           rgb=np.full((1,width,3),128,np.uint8))
    possible=np.ones(len(views),bool)
    possible[list(off)]=False
    args=s.obs,s.cells,possible,np.arange(1.,4.)
    p=camera_parent(*args) if possible.any() else np.full(len(groups),-1)
    d=renderer.select('B4',*args)[0]
    domain=Domain(s,f,possible,p,d)
    domain.score()
    return domain


def wall(a,b):
    return toy([[(0,[(i,4,a[i])]),(1,[(i,4,b[i])])] for i in range(2)])


def fixtures():
    yield 'identical',wall([128,128],[128,128])
    yield 'split',wall([128,160],[160,128])
    yield 'rank',wall([160,160],[128,128])
    yield 'merged',toy([[(0,[(0,4,128),(1,4,160)]),(1,[(0,4,160),(1,4,128)])]])
    yield 'fallback',toy([[(0,[(0,4,128)])],[(2,[(1,4,160)]),(1,[(1,4,128)])]],off=[1])
    yield 'hole',toy([[(0,[(0,4,128),(1,4,0)]),(1,[(0,4,128)])]])
    yield 'occlusion',toy([[(0,[(0,1,0)]),(1,[(1,1,128)])],[(2,[(0,2,128)])]],[0,1])
    yield 'tie',toy([[(1,[(0,2,0)])],[(0,[(0,2,128)])]],[0,1])
    yield 'precision',toy([[(0,[(0,2.000000001,0)])],[(1,[(0,2,128)])]],[0,1])
    yield 'outside',toy([[(0,[(-1,1,80),(2,1,99),(0,-1,99)])]])
    yield 'empty',toy([[(0,[(0,4,128)])]],off=[0])
    yield 'compression',toy([[(0,[(0,4,128),(0,5,0)]),(1,[(0,4,140)])],[(2,[(0,4.5,50)])]],[0,1])
    yield 'weighted',toy([[(0,[(0,2,128),(1,2,128)]),(1,[(0,2,148),(1,2,148)])],
                          [(0,[(2,2,158)]),(1,[(2,2,128)])]],width=3)


def exhaust(t,mode):
    for actions in product(*(a for _,a in t.blocks[mode])):
        sel=t.base[mode].copy()
        for (cs,_),a in zip(t.blocks[mode],actions):
            sel[cs]=a
        yield t.direct(sel)


def demo(func,folder=None):
    if folder:
        from oracle_figures import synthetic
    panels=[]
    rows=[]
    checks={}
    for case,t in fixtures():
        exact=t.exact()
        sims={k:list(exhaust(t,k)) for k in [P,PLUS,D]}
        def fixed(im):
            return int(ae(im['rgb'],t.gt)[t.M].sum())
        ims={k:t.direct(v) for k,v in exact.items()}
        base=t.direct(t.base[P])
        for k in (PLUS,D):
            for im in sims[k]:
                win=im['winner'][t.M]
                assert (win>=0).all() and np.array_equal(t.store.cell_per_point[win],t.owner[t.M])
        for k,oracle in [(PLUS,QO),(D,DO)]:
            assert fixed(ims[oracle])==min(map(fixed,sims[k]))==t.cost[exact[oracle][exact[oracle]>=0]].sum()
        if case in ('identical','split','rank','merged'):
            expected={'identical':[0]*4,'split':[16,16,16,0],'rank':[32,32,0,0],'merged':[16]*4}
            assert [fixed(i)/6 for i in (base,ims[D],ims[QO],ims[DO])]==expected[case]
            if case in ('split','rank'):
                panels.append((case,t,ims))
        if case=='fallback':
            assert t.base[P][1]==-1 and t.base[PLUS][1]==t.base[D][1]==2
        if case=='hole':
            assert base['valid'][0,1] and not base['rgb'][0,1].any() and not t.M[0,1]
        if case=='occlusion':
            assert base['winner'][0,0]==0 and sims[D][-1]['winner'][0,0]==2
        if case in ('tie','precision'):
            assert base['winner'][0,0]==1
        if case in ('outside','empty'):
            assert not t.U.any()
        if case=='compression':
            assert t.M[0,0] and fixed(ims[DO])==0
        if case=='weighted':
            assert fixed(ims[QO])==90
        for k,im in {P:base,**ims}.items():
            rows.append(dict(scene=case,frame='0000',method=k,region='M',denominator=t.M.sum(),
                             mae=ratio(fixed(im),3*t.M.sum())))
        for lam in (64,32,128):
            for k,oracle in [(P,PO),(PLUS,QO),(D,DO)]:
                optimum=min(image_cost(i,t.gt,t.U,lam) for i in sims[k])
                starts={k:t.base[k]}
                if k==D:
                    starts[QO]=warm
                best=None
                for label,initial in starts.items():
                    for reverse in (False,True):
                        im,initial_cost,path=t.search(func,k,t.packed(k),initial,lam,reverse,True)
                        result=int(path[-1,0])
                        assert result>=optimum
                        if best is None or result<best:
                            best=result
                            choice=im['choice']
                        rows.append(dict(scene=case,frame='0000',method=oracle,region='U',denominator=t.U.sum(),
                                         **{'lambda':lam},start=label,order='desc' if reverse else 'asc',
                                         loss_sum3=result,optimum_sum3=optimum,gap_sum3=result-optimum,
                                         gap=ratio(result-optimum,3*t.U.sum())))
                if k==PLUS:
                    warm=choice.copy()
                if k==D and case=='occlusion':
                    assert best==0
        checks[case]=dict(full_trial_checks=t.evaluated,enumerated={k:len(v) for k,v in sims.items()})
    if folder:
        synthetic(folder,panels)
    return rows,checks
