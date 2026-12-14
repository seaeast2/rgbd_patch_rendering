"""Fixed support, action sets and sparse exact-integer Z-buffer updates."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from run_study import render, freeze_manifest, renderer

P, PLUS, D = 'P', 'P+', 'D'
PO, QO, DO = 'P-Oracle', 'P+-Oracle', 'D-Oracle'
NAMES = (P, PLUS, D, PO, QO, DO)
SUBSETS = ((P,D),(P,PO),(PLUS,QO),(D,DO),(PO,DO),(QO,DO),(P,PLUS))


def ints(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def offsets(labels, n):
    return ints(np.r_[0, np.bincount(labels, minlength=n).cumsum()])


def ae(a,b):
    return np.abs(a.astype('int16')-b.astype('int16')).sum(-1)


def ratio(x,n):
    return float(x)/n if n else None


def image_cost(im, gt, union, lam):
    valid=im['valid']
    assert not (valid & ~union).any()
    return int(ae(im['rgb'][valid],gt[valid]).sum()+3*lam*(union.sum()-valid.sum()))


def compile_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'search.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',
                        str(Path(__file__).with_name('oracle_search.cpp')),'-o',str(so)],check=True)
        func=ct.CDLL(str(so)).sweep
        func.argtypes=[ct.c_int32]*6+[ct.c_void_p]*14
        func.restype=ct.c_int
        return func


class Domain:
    """Build all admissible actions before looking at reference colors."""
    def __init__(self,store,f,possible,p,d):
        self.store,self.f=store,f
        cells,obs=store.cells,store.obs
        self.view=obs['view_id']
        self.parent=cells['parent_id']
        self.nc=len(d)
        self.pos=possible
        self.ids=np.flatnonzero(possible)
        self.piece=obs['piece_id']
        cell=self.piece[self.ids]
        self.count=np.bincount(cell,minlength=self.nc)
        self.base={P:ints(p),PLUS:ints(np.where(p<0,d,p)),D:ints(d)}
        self.blocks={P:[],PLUS:[],D:[]}
        self.mapping=[]
        self.duplicates=[]
        self.parents()
        self.project()
        self.support()
        self.checks=0
        self.evaluated=0

    def parents(self):
        s=self.store
        dist=np.linalg.norm(s.centers-self.f['camera'],axis=1)
        first=s.cells['candidate_first']
        fallback=np.where(self.pos[first],first,-1)
        by_parent={}
        for o in self.ids:
            c=self.piece[o]
            by_parent.setdefault(int(self.parent[c]),{}).setdefault(int(c),[]).append(int(o))
        for parent,options in sorted(by_parent.items()):
            cs=ints(sorted(options))
            sources=sorted({int(self.view[o]) for opts in options.values() for o in opts})
            near=min(sources,key=lambda v:(dist[v],v))
            raw=np.tile(fallback[cs],(len(sources),1))
            for j,c in enumerate(cs):
                ids=sorted(options[c],key=lambda o:(self.view[o],o))
                self.blocks[D].append((ints([c]),ints(ids)[:,None]))
                seen=set()
                for o in ids:
                    v=int(self.view[o])
                    if v in seen:
                        self.duplicates.append([int(c),v,ids])
                    seen.add(v)
                    raw[sources.index(v),j]=o  # same last assignment as camera_parent
                best=min(ids,key=lambda o:(dist[self.view[o]],self.view[o],s.obs['local_patch_id'][o],o))
                assert self.base[D][c]==best
            for mode,actions in [(P,raw),(PLUS,np.where(raw<0,self.base[D][cs],raw))]:
                unique={}
                for v,a in zip(sources,actions):
                    index=unique.setdefault(a.tobytes(),len(unique))
                    self.mapping.append(dict(method=mode,parent=parent,preferred=v,action=index,
                                             nearest=int(v==near),cells=len(cs)))
                    if v==near:
                        assert np.array_equal(a,self.base[mode][cs])
                self.blocks[mode].append((cs,ints([np.frombuffer(k,dtype=actions.dtype) for k in unique])))
        self.blocks[D].sort(key=lambda b:b[0][0])
        for k,sel in self.base.items():
            self.validate(k,sel)

    def validate(self,mode,sel):
        used=sel>=0
        assert np.all(sel>=-1) and self.pos[sel[used]].all()
        assert np.array_equal(self.piece[sel[used]],np.flatnonzero(used))
        if mode!=P:
            assert np.array_equal(used,self.count>0)
        if mode!=D:
            for cs,actions in self.blocks[mode]:
                assert np.any(np.all(actions==sel[cs],axis=1))

    def project(self):
        s,f=self.store,self.f
        selected=np.flatnonzero(self.pos[s.obs_per_point])
        uv,z,positive=freeze_manifest.project(s.xyz[selected],f['k'],f['e'])
        hit,pix=render.raster_footprint(uv,f['shape'],'nearest')
        point=selected[positive][hit]
        obs=s.obs_per_point[point]
        # First compress per (pixel, observation), then merge by original key.
        tie=s.tie[point]
        z=z[hit]
        order=np.lexsort((tie,z,obs,pix))
        pair=pix[order].astype('int64')*len(self.pos)+obs[order]
        pick=order[np.unique(pair,return_index=True)[1]]
        idx=pick[np.lexsort((tie[pick],z[pick],pix[pick]))]
        self.px,self.obs,self.point=map(ints,(pix[idx],obs[idx],point[idx]))
        self.size=int(np.prod(f['shape']))
        self.ptr=offsets(self.px,self.size)
        self.reach=offsets(self.obs,len(self.pos))
        self.hits=ints(self.px[np.argsort(self.obs,kind='stable')])

    def support(self):
        # The first cell owns the pixel iff the sorted initial run includes
        # every one of that cell's eligible observations before any other cell.
        shape=self.f['shape']
        self.U=(np.diff(self.ptr)>0).reshape(shape)
        self.owner=np.full(shape,-1,np.int32)
        if self.px.size:
            c=self.piece[self.obs]
            start=np.flatnonzero(np.r_[True,(np.diff(self.px)!=0)|(np.diff(c)!=0)])
            length=np.diff(np.r_[start,len(c)])
            use=(start==self.ptr[self.px[start]]) & (length==self.count[c[start]])
            self.owner.flat[self.px[start[use]]]=c[start[use]]
        self.M=self.owner>=0
        self.area=np.bincount(self.owner[self.M],minlength=self.nc)
        self.M2=np.zeros_like(self.M)
        self.M2[self.M]=self.count[self.owner[self.M]]>=2
        ids=self.parent[(self.count>=2)&(self.area>0)]
        repeated=np.flatnonzero(np.bincount(ids)>=2)
        self.shared=np.zeros_like(self.M)
        self.shared[self.M2]=np.isin(self.parent[self.owner[self.M2]],repeated)

    def score(self):
        self.gt=self.f['rgb']
        self.error=ints(ae(self.store.pts['rgb'][self.point],self.gt.reshape(-1,3)[self.px]))
        belongs=self.owner.flat[self.px]==self.piece[self.obs]
        self.cost=np.zeros(len(self.pos),dtype='int64')
        np.add.at(self.cost,self.obs[belongs],self.error[belongs])
        assert belongs.sum()==self.area@self.count

    def exact(self):
        out={}
        for k,name in [(PLUS,QO),(D,DO)]:
            sel=self.base[k].copy()
            for cs,actions in self.blocks[k]:
                costs=self.cost[actions].sum(1)
                best=costs.argmin()
                if costs[best]<self.cost[sel[cs]].sum():
                    sel[cs]=actions[best]
            self.validate(k,sel)
            out[name]=sel
        return {PLUS:self.base[PLUS],D:self.base[D],**out}

    def direct(self,sel,incremental=None,lam=0,total=None):
        im=self.store.points(self.f,sel)
        self.checks+=1
        if incremental is None:
            active=np.zeros(len(self.pos),bool)
            active[sel[sel>=0]]=True
            indices=np.flatnonzero(active[self.obs])
            px=self.px[indices]
            win=indices[np.unique(px,return_index=True)[1]]
            incremental=np.full(self.size,-1,np.int32)
            incremental[self.px[win]]=self.point[win]
        winner=incremental.reshape(self.f['shape'])
        valid=winner>=0
        assert np.array_equal(im['winner'],winner) and np.array_equal(im['valid'],valid)
        assert np.array_equal(im['rgb'][valid],self.store.pts['rgb'][winner[valid]])
        assert not im['rgb'][~valid].any()
        if total is not None:
            assert image_cost(im,self.gt,self.U,lam)==total
        return im

    def packed(self,mode):
        # Single-action coordinates never need an update.
        blocks=[(cs,a) for cs,a in self.blocks[mode] if len(a)>1]
        first=[0]
        start=[0]
        cell=[]
        option=[]
        for cs,actions in blocks:
            first.append(first[-1]+len(actions))
            for a in actions:
                start.append(start[-1]+len(cs))
                cell.extend(cs)
                option.extend(a)
        return tuple(map(ints,(first,start,cell,option)))

    def search(self,func,mode,packed,initial,lam,reverse,audit=False):
        sel=initial.copy()
        self.validate(mode,sel)
        win=np.empty(self.size,np.int32)
        trace=np.zeros(16,np.int64)
        args=(self.ptr,self.obs,self.point,self.error,self.reach,self.hits,*packed,sel,win,trace)
        callback=None
        if audit:
            @ct.CFUNCTYPE(ct.c_int64,ct.POINTER(ct.c_int32))
            def callback(ptr):
                choice=np.ctypeslib.as_array(ptr,shape=(self.nc,))
                self.evaluated+=1
                return image_cost(self.store.points(self.f,choice),self.gt,self.U,lam)
        runs=func(self.size,len(self.pos),self.nc,len(packed[0])-1,3*lam,int(reverse),
                  *(a.ctypes.data for a in args),callback)
        assert 1<=runs<=5,(runs,mode,trace[0],sel,win,self.U,self.error,lam)
        self.direct(initial,lam=lam,total=trace[0])
        self.validate(mode,sel)
        im=self.direct(sel,win,lam,trace[3*runs-2])
        passes=trace[1:1+3*runs].reshape(-1,3)
        delta=np.diff(np.r_[trace[0],passes[:,0]])
        assert (delta<=0).all() and np.array_equal(delta<0,passes[:,1]>0)
        return im,trace[0],passes
