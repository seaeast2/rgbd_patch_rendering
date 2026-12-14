"""Calibrated observations and a separate evaluation sidecar. No synthetic patch labels."""
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace as NS
from itertools import permutations
import json
import numpy as np
from run_study import freeze_manifest as vp, build_patches as build, Store, digest
from scene_io import load_scene,_paths
from experiments.VP0_data.synthetic import camera
from normal_patches import segment

SHAPE=(192,320)
K=np.array([[240.,0,159.5],[0,240.,95.5],[0,0,1.]])
DELTAS=(0,1,-1,3,-3,6,-6)
CASES=('W','Bsame','Bcolor','O','T','Wbias')
PRIMARY=('P','S','V','A')
REAL=('corridor','office','pipes','meadow','terrace')


def ray(case,x):
    row,col=np.indices(SHAPE)
    rays=np.stack([col,row,np.ones(SHAPE)],-1)@np.linalg.inv(K).T
    z,w={'Bsame':(3.84,1.6),'Bcolor':(3.84,1.6),'O':(3.2,.8),'T':(3.2,.08)}.get(case,(4.,0))
    plate=(np.abs(x+rays[...,0]*z)<=w/2)&(np.abs(rays[...,1]*z)<=.8)&(w>0)
    depth=np.where(plate,z,4.)
    xyz=rays*depth[...,None]+[x,0,0]
    gray=np.where(plate & (case!='Bsame'),192,128)
    return np.repeat(gray[...,None],3,axis=2).astype('uint8'),depth,plate,xyz


def simulate(case,delta):
    views=[]
    truth=[]
    for j,x in enumerate((-.8,0.,.8)):
        rgb,z,surface,xyz=ray(case,x)
        row,col=np.indices(SHAPE)
        key=np.rint(col+240*x/z).astype('int32')+96+512*(row+192*surface.astype(int))
        truth.append((surface,xyz,key))
        if case=='Wbias':
            rgb[:]=[96,128,160][j]
        if j==1:
            mask=(~surface)&(abs(xyz[...,0])<=1.2)&(abs(xyz[...,1])<=.9)
            z[mask]*=1+delta/100
        e=camera(x)
        world,ids,_=vp.unproject(z,K,e)
        views.append(dict(rgb=rgb,depth=z,k=K,e=e,world=world,ids=ids))
    cams=[dict(k=K,e=camera(x),camera=np.array([x,0.,0.]),shape=SHAPE) for x in (-.2,.2)]
    side=dict(zip(('surface','xyz','key'),map(np.stack,zip(*truth))))
    side['target']=np.stack([ray(case,x)[0] for x in (-.2,.2)])
    return views,cams,side


def initial(depth,k,rgb,truth=None):
    # Specialize normal_patches.patches to A only. Every pixel in these scenes is valid.
    import cv2
    if truth is not None:
        raise ValueError('Reference labels forbidden')
    assert np.all(depth>0) and np.isfinite(depth).all()
    idx=np.arange(depth.size).reshape(depth.shape)
    a=np.r_[idx[:,:-1].ravel(),idx[:-1].ravel()]
    b=np.r_[idx[:,1:].ravel(),idx[1:].ravel()]
    lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB).reshape(-1,3)
    color=np.linalg.norm(lab[a]-lab[b],axis=1)/25.
    logz=np.log(depth.ravel()/np.median(depth))
    labels=segment(depth.size,a,b,color+4*abs(logz[a]-logz[b]))
    return (np.unique(labels,return_inverse=True)[1]+1).astype('int32')


def synthetic_cloud(views):
    assert all(set(v)=={'depth','rgb','k','e','ids','world'} for v in views)
    n=views[0]['depth'].size
    return NS(xyz=np.concatenate([v['world'] for v in views]).astype('f').astype(float),
              rgb=np.concatenate([v['rgb'].reshape(-1,3) for v in views]),
              view=np.repeat(np.arange(3,dtype='i'),n),pixel=np.tile(np.arange(n,dtype='i'),3),
              centers=np.stack([vp.center(v['e']) for v in views]))


def footprint(views,cloud,orders):
    start=clock()
    obs=[dict(v,labels=initial(v['depth'],v['k'],v['rgb'],truth=None)) for v in views]
    patch_time=clock()-start
    for perm in orders:
        t=clock()
        maps,anchors,*_=build.make_footprint_pieces(obs,.05,list(perm))
        p,o,c=build.materialize(obs,maps,anchors,list(perm))
        at=p['source_frame'].astype('int64')*np.prod(SHAPE)+p['source_pixel']
        cells=np.repeat(o['piece_id'],o['count'])
        assert np.array_equal(maps.ravel()[at],cells)
        assert np.array_equal(p['world_xyz'],cloud.xyz[at]) and np.array_equal(p['rgb'],cloud.rgb[at])
        assert np.array_equal(np.sort(at),np.arange(len(at)))
        yield ''.join(map(str,perm)),maps.ravel(),c['parent_id'][maps.ravel()],patch_time,clock()-t


def real_data(args,name):
    start=clock()
    data=load_scene(args.results,args.images,name)
    read_time=clock()-start
    vp0,vp1,_=_paths(args.results,name)
    mf=json.loads((vp0/'manifest.json').read_text())
    points=data['points']
    order=np.lexsort((points['source_pixel'],points['source_frame']))
    cloud=NS(xyz=points['world_xyz'][order].astype(float),rgb=points['rgb'][order],
             view=points['source_frame'][order].astype('i'),pixel=points['source_pixel'][order].astype('i'),
             centers=data['centers'])
    hashes={d.name+'/'+f:digest(d/f) for d,files in [(vp0,['manifest.json','camera_path.json']),
            (vp1,['manifest.json','views.json','points.npz','observations.npz','pieces.npz'])] for f in files}
    for i,row in enumerate(mf['views']):
        file=vp0.with_name(vp0.name.replace('-aligned-','-inference-'))/'cache'/row['id']/'prediction.npz'
        hashes[row['id']]=digest(file)
        assert hashes[row['id']]==row['prediction_sha256']
        rgb,z,k,e=vp.load_prediction(file)
        world,ids,_=vp.unproject(z,k,e)
        sub=cloud.view==i
        assert np.array_equal(ids,cloud.pixel[sub]) and np.array_equal(world.astype('f'),cloud.xyz[sub])
        assert np.array_equal(rgb.reshape(-1,3)[ids],cloud.rgb[sub])
    labels=np.repeat(data['obs']['piece_id'],data['obs']['count'])[order]
    parents=data['pieces']['parent_id'][labels]
    frames=data.pop('frames')
    cams=[{k:f[k] for k in ('k','e','camera','shape')} for f in frames]
    return cloud,labels,parents,cams,frames,data,hashes,read_time
