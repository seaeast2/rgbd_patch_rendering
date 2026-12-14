"""Evaluation of correspondence and retention on the infinite wall grid, before clipping."""
import numpy as np
from types import SimpleNamespace as NS


def fraction(a,b):
    return 100*int(a)/int(b) if b else None


def event(row,name,test):
    row[name+'_n']=len(test)
    row[name+'_num']=int(test.sum())
    row[name]=fraction(test.sum(),len(test))


def reference(side):
    xyz=side['xyz'].reshape(-1,3)
    surface=side['surface'].ravel()
    keys,inverse,n=np.unique(side['key'].ravel(),return_inverse=True,return_counts=True)
    m=len(keys)
    view=np.repeat(np.arange(3),surface.size//3)
    ids=np.arange(len(view))
    lookup=np.full((m,3),-1,'i')
    lookup[inverse,view]=ids
    assert np.array_equal(lookup[inverse,view],ids)
    assert np.max(abs(xyz[lookup.max(1)[inverse]]-xyz))<1e-10
    support=((lookup>=0)@[1,2,4])[inverse]
    i,j=np.triu_indices(3,1)
    a,b=lookup[:,i],lookup[:,j]
    ok=(a>=0)&(b>=0)
    pairs=(a[ok],b[ok])
    assert len(pairs[0])==np.sum(n*(n-1)//2)
    image=ids.reshape(side['key'].shape)
    x=np.r_[image[:,:,:-1].ravel(),image[:,:-1,:].ravel()]
    y=np.r_[image[:,:,1:].ravel(),image[:,1:,:].ravel()]
    border=surface[x]!=surface[y]
    # Trace both clean boundary keys through all cameras, deduplicating original pairs.
    left=lookup[inverse[x[border]]]
    right=lookup[inverse[y[border]]]
    u,v=np.where(~np.eye(3,dtype=bool))
    a,b=left[:,u],right[:,v]
    ok=(a>=0)&(b>=0)
    encoded=np.unique(np.minimum(a[ok],b[ok]).astype('int64')*len(view)+np.maximum(a[ok],b[ok]))
    cross=np.divmod(encoded,len(view))
    assert (view[cross[0]]!=view[cross[1]]).all() and (surface[cross[0]]!=surface[cross[1]]).all()
    equal=support[x]==support[y]
    return NS(q=inverse,n=n,keys=keys,lookup=lookup,surface=surface,pairs=pairs,cross=cross,
              boundary=(x[border],y[border]),same=(x[~border&equal],y[~border&equal]),
              different=(x[~border&~equal],y[~border&~equal]))


def correspondence(t,labels):
    row={}
    for name,(i,j),same in [('match_rate',t.pairs,True),('cross_error',t.cross,True),
                           ('native_kept',t.boundary,False),('support_cut',t.different,False),
                           ('uniform_cut',t.same,False)]:
        event(row,name,(labels[i]==labels[j])==same)
    packed=labels[t.lookup]
    overlap=t.n>=2
    event(row,'all_together',((packed==labels[t.lookup.max(1),None])|(t.lookup<0)).all(1)[overlap])
    counts=np.bincount(labels*2+t.surface.astype('i'),minlength=(labels.max()+1)*2).reshape(-1,2)
    v=int(counts.min(1).sum())
    row.update(mix_num=v,mix_n=len(labels),mix_pct=fraction(v,len(labels)))
    return row


def retention(n,q,mask):
    r=np.bincount(q[mask],minlength=len(n))
    assert (r<=n).all()
    row={}
    for name,test in [('all',n>0),('unique',n==1),('multi',n>1),('two',n==2),('three',n==3)]:
        z=r[test]
        for key,condition in [('missing',z==0),('one',z==1),('duplicate',z>=2)]:
            event(row,name+'_'+key,condition)
        assert sum(row[name+'_'+k+'_num'] for k in ('missing','one','duplicate'))==len(z)
    return row,r
