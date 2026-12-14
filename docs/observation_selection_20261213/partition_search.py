"""Only used after freezing the inputs. Reuse the unmodified integer experiment 8 kernel."""
import numpy as np
from oracle_core import ints,offsets,ae
from partition_select import winners,validate_render


def cost(rgb,gt,win,U):
    ok=win>=0
    assert not (ok & ~U).any()
    return int(ae(rgb[win[ok]],gt[ok]).sum()+192*(U.sum()-ok.sum()))


def search(kernel,c,idx,pr,f,choices,gt,one=False):
    pos=choices['possible']
    ids=ints(np.flatnonzero(pos))
    m=len(pos)
    n=pr.U.size
    rows=[]
    def trial(sel,start,order,passes,tests,initial,changes,win,value):
        assert np.array_equal(win,winners(idx,pr,sel)) and value==cost(c.rgb,gt,win,pr.U)
        rows.append(dict(start=start,order=order,passes=passes,evaluations=tests,initial3=initial,
                         changes=changes,sum3=value,L64=value/(3*pr.U.sum())))
        return value,sel,win
    results=[]
    if one:
        for i in ids:
            sel=ints([i])
            win=winners(idx,pr,sel)
            value=cost(c.rgb,gt,win,pr.U)
            results.append(trial(sel,str(idx.view[i]),'exhaustive',1,1,value,0,win,value))
    else:
        # Full sorted lists keep same-observation duplicates. The first active hit wins.
        obs=ints(idx.obs[pr.ids])
        ptr=offsets(pr.px,n)
        error=ints(ae(c.rgb[pr.ids],gt.reshape(-1,3)[pr.px]))
        reach=offsets(obs,m)
        hits=ints(pr.px[np.argsort(obs,kind='stable')])
        options=ints(ids[choices['k'][idx.cell[ids]]>1])
        cells=ints(idx.cell[options])
        counts=np.bincount(cells)
        first=ints(np.r_[0,np.cumsum(counts[counts>0])])
        start=ints(np.arange(len(options)+1))
        for seed in ('D','F'):
            for reverse in (0,1):
                sel=ints(choices[seed].copy())
                win=np.empty(n,'i')
                trace=np.zeros(16,'int64')
                args=(ptr,obs,pr.ids,error,reach,hits,first,start,cells,options,sel,win,trace)
                passes=kernel(n,m,idx.n,len(first)-1,192,reverse,*(a.ctypes.data for a in args),None)
                assert 1<=passes<=5
                hist=trace[1:1+3*passes].reshape(-1,3)
                diff=np.diff(np.r_[trace[0],hist[:,0]])
                assert (diff<=0).all() and np.array_equal(diff<0,hist[:,1]>0)
                assert trace[0]==cost(c.rgb,gt,winners(idx,pr,choices[seed]),pr.U)
                results.append(trial(sel,seed,('forward','reverse')[reverse],passes,len(options)*passes,
                                     int(trace[0]),int(hist[:,1].sum()),win.reshape(pr.U.shape),int(hist[-1,0])))
    best=min(range(len(results)),key=lambda i:results[i][0])
    loss,sel,win=results[best]
    assert loss<=cost(c.rgb,gt,winners(idx,pr,choices['D']),pr.U)
    for i,row in enumerate(rows):
        row.update(chosen=int(i==best),spread=max(r['L64'] for r in rows)-min(r['L64'] for r in rows))
    validate_render(c,idx,f,sel,win)
    return sel,win,rows
