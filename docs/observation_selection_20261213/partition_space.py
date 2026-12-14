"""Geometry only. Grid and octree receive xyz and a scalar budget."""
from itertools import product
import heapq
from time import perf_counter as clock
from types import SimpleNamespace as NS
import numpy as np


def dense(ids):
    # Region ID is always ordered by minimum original point ID.
    ids=np.asarray(ids,dtype='i')
    at=np.full(ids.max()+1,len(ids),'i')
    np.minimum.at(at,ids,np.arange(len(ids),dtype='i'))
    use=np.flatnonzero(at<len(ids))
    renumber=np.empty(len(at),'i')
    renumber[use[np.argsort(at[use])]]=np.arange(len(use))
    return renumber[ids]


def gridkeys(xyz,h,phase=(0,0,0),origin=None):
    if origin is None:
        origin=xyz.min(0)
    a,b,c=[np.floor((xyz[:,i]-origin[i])/h-phase[i]).astype('int64') for i in range(3)]
    # Signed axes, sparse keys. Up to 2^16 bins per dimension on the prescribed grid.
    assert max(np.ptp(v) for v in (a,b,c))<2**20
    return ((a*2**20)+b)*2**20+c


def grid(xyz,h,phase=(0,0,0)):
    return dense(np.unique(gridkeys(xyz,h,phase),return_inverse=True)[1])


def choose_h(xyz,K):
    origin=xyz.min(0)
    b=np.ptp(xyz,axis=0).max()
    if b==0:
        return [1.]*3,[dict(step=0,h=1.,regions=1)]
    table={}
    def test(j):
        if j not in table:
            h=b*2**(-j/16.)
            table[j]=(h,len(np.unique(gridkeys(xyz,h,origin=origin))))
    targets=[K/2,K,2*K]
    for j in range(0,257,8):
        test(j)
        if table[j][1]>=2*K:
            break
    # Refine both adjacent intervals of the closest coarse sample and all measured crossings.
    coarse=list(table)
    intervals=set()
    for t in targets:
        best=min(coarse,key=lambda j:(abs(table[j][1]-t),j))
        for j in coarse:
            if j==best or j+8==best or (j+8 in table and (table[j][1]-t)*(table[j+8][1]-t)<0):
                if j<256:
                    intervals.add(j)
    for j in sorted(intervals):
        for i in range(j,j+9):
            test(i)
    return [table[min(table,key=lambda j:(abs(table[j][1]-t),j))][0] for t in targets],[
        dict(step=j,h=h,regions=n) for j,(h,n) in sorted(table.items())]


def octree(xyz,K):
    # Integer indices at depth 24. Prefix bits give Morton order (x low, z high).
    origin=xyz.min(0)
    b=np.ptp(xyz,axis=0).max()
    q=np.minimum(np.floor((xyz-origin)/(np.nextafter(b,np.inf) if b else 1.)*(1<<24)),(1<<24)-1).astype('uint32')
    ids=np.arange(len(xyz),dtype='i')
    leaves={0:ids}
    heap=[(-len(ids),0,0,0)]
    serial=1
    def snapshot():
        a=np.empty(len(q),'i')
        for i,idx in enumerate(leaves.values()):
            a[idx]=i
        return dense(a)
    answers=[]
    for target in [K/2,K,2*K]:
        while heap and len(leaves)<target:
            _,depth,morton,key=heapq.heappop(heap)
            idx=leaves[key]
            x,y,z=q[idx].T
            if len(idx)==1 or (x.min()==x.max() and y.min()==y.max() and z.min()==z.max()):
                continue
            bit=23-depth
            code=((x>>bit)&1)+2*((y>>bit)&1)+4*((z>>bit)&1)
            order=np.argsort(code,kind='stable')
            edge=np.flatnonzero(np.diff(code[order],prepend=-1))
            n=len(leaves)
            del leaves[key]
            for lo,hi in zip(edge,np.r_[edge[1:],len(idx)]):
                child=idx[order[lo:hi]]
                leaves[serial]=child
                if len(child)>1 and depth<23:
                    heapq.heappush(heap,(-len(child),depth+1,morton*8+int(code[order[lo]]),serial))
                serial+=1
            if len(leaves)>=target:
                prev=(n,idx,serial-len(edge))
        # Several tiny budgets can straddle the same split.
        if len(leaves)>target and len(leaves)>1 and target-prev[0]<=len(leaves)-target:
            a=np.empty(len(q),'i')
            for j,(i,indices) in enumerate(leaves.items()):
                if i<prev[2]:
                    a[indices]=j
            a[prev[1]]=len(leaves)
            answers.append(dense(a))
        else:
            answers.append(snapshot())
    return answers


def spatial(xyz,K,rotate):
    t=clock()
    sizes,table=choose_h(xyz,K)
    search=clock()-t
    parts=[]
    for name,h,budget in zip(('Vhalf','V','Vdouble'),sizes,(.5,1,2)):
        t=clock()
        parts.append((name,grid(xyz,h),dict(h=h,phase='000',budget=budget,generate_s=clock()-t,search_s=search)))
    h=sizes[1]
    for phase in list(product((0,1),repeat=3))[1:]:
        t=clock()
        tag=''.join(map(str,phase))
        parts.append(('V'+tag,grid(xyz,h,np.array(phase)/2),dict(h=h,phase=tag,budget=1,generate_s=clock()-t)))
    if rotate:
        t=clock()
        c=np.sqrt(3)/2
        rotated=xyz@np.array([[c,.5,0],[-.5,c,0],[0,0,1]])
        parts.append(('Vrot',grid(rotated,h),dict(h=h,phase='000',rotation=30,budget=1,generate_s=clock()-t)))
    t=clock()
    aa=octree(xyz,K)
    elapsed=clock()-t
    for name,a,budget in zip(('Ahalf','A','Adouble'),aa,(.5,1,2)):
        parts.append((name,a,dict(budget=budget,tree_path_s=elapsed)))
    return parts,table


def index(labels,view,nview):
    key=labels.astype('int64')*nview+view
    count=np.bincount(key,minlength=(int(labels.max())+1)*nview)
    keys=np.flatnonzero(count)
    lookup=np.full(len(count),-1,'i')
    lookup[keys]=np.arange(len(keys))
    obs=lookup[key]
    cell=(keys//nview).astype('i')
    source=(keys%nview).astype('i')
    assert np.array_equal(cell[obs],labels) and np.array_equal(source[obs],view)
    assert np.array_equal(np.bincount(obs),count[keys])
    return NS(obs=obs,cell=cell,view=source,labels=labels,n=int(labels.max()+1))
