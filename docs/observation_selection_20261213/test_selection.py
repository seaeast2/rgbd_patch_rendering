"""Small analytic witnesses, using the same projection, scoring and selection code."""
import unittest
import numpy as np
from run_study import Store
from selection_inputs import connect
from selection_rules import choose, decide
from selection_metrics import truth_sets, lost_all


def fixture(groups,parents=None,tie=False):
    # (z, gray, x coordinates) for each observation in a cell
    view=[]; cells=[]; xyz=[]; gray=[]; counts=[]
    for c,opts in enumerate(groups):
        for i,(z,g,xs) in enumerate(opts):
            view.append(i)
            cells.append(c)
            counts.append(len(xs))
            for x in xs:
                xyz.append([x*z,0,z])
                gray.append([g]*3)
    count=np.array(counts)
    first=np.cumsum(count)-count
    v=np.array(view)
    k=np.array(list(map(len,groups)))
    centers=np.c_[np.ones(3) if tie else np.arange(1,4),np.zeros((3,2))]
    normal=np.tile([0.,0.,-1.],(len(v),1))
    obs=dict(count=count,first=first,view_id=v,piece_id=np.array(cells),local_patch_id=np.arange(len(v)),
             normal_valid=np.ones(len(v),bool),normal=normal,center=centers[v]+[0,0,4],
             aabb_min=np.minimum.reduceat(xyz,first),aabb_max=np.maximum.reduceat(xyz,first))
    patches=dict(piece_id=np.arange(len(k)),candidate_first=np.cumsum(k)-k,
                 parent_id=np.array(parents if parents is not None else [0]*len(k)))
    pts=dict(world_xyz=np.array(xyz),source_pixel=np.arange(len(xyz)),source_frame=np.repeat(v,count),
             rgb=np.uint8(gray))
    return Store(dict(points=pts,obs=obs,pieces=patches,centers=centers)),dict(
        camera=np.zeros(3),shape=(1,8),k=np.eye(3),e=np.eye(3,4))


def examples():
    rows=[]
    def record(case,expected,actual):
        ok=np.array_equal(expected,actual)
        rows.append(dict(case=case,expected=str(expected),actual=str(actual),passed=int(ok)))
        assert ok,(case,expected,actual)
    def run(group,tie=False):
        s,f=fixture([group],tie=tie)
        return choose(s,f,None)[0]
    a=(4,128,range(4))
    r=run([a,a,a],True)
    record('equal_distance_and_color',[0]*4,[int(r['sel_'+x][0]) for x in ('D','F','P+','PF')])
    r=run([(4.12,128,range(4)),a,a])
    record('depth_only',[1,0,0],r['reason_F'].tolist())
    record('G_distance_tie',[1,1,0],[int(r['sel_'+x][0]) for x in ('F','G','C')])
    group=[(4,160,range(4)),a,a]
    for truth,expected in [(128,32),(160,-32)]:
        r=run(group)
        record('color_only_'+str(truth),[2,0,0],r['reason_F'].tolist())
        choice=int(r['sel_F'][0])
        record('same_rule_gain_'+str(truth),[1,expected],[choice,abs(160-truth)-abs(group[choice][1]-truth)])
    r=run([(4.12,160,range(4)),a])
    record('two_candidates',[0,0,0],[int(r['sel_'+x][0]) for x in ('G','C','F')])
    r=run([(4,128,list(range(4))*3),(4,128,range(8))])
    record('duplicate_projections',[4,8],r['h'].tolist())
    record('coverage_and_count',[1,1,0],[int(r['sel_'+x][0]) for x in ('H','F-H','static')])
    s,f=fixture([[a,a]])
    s.obs['normal'][0]=[.8,0,-.6]
    q=np.repeat([1.,2.],4)
    r=choose(s,f,q)[0]
    record('normal_and_Q',[1,1],[int(r['sel_N'][0]),int(r['sel_Q'][0])])
    s.obs['normal_valid'][0]=False
    q[-1]=np.nan
    r=choose(s,f,q)[0]
    record('invalid_N_Q',[0,0],[int(r['sel_N'][0]),int(r['sel_Q'][0])])
    v=dict(grid_hw=[1,4],K=np.eye(3),world_to_camera=np.eye(3,4))
    pred=dict(rgb_processed=np.full((1,4,3),128),depth_raw=np.full((1,4),4),confidence_raw=np.ones((1,4)),
              intrinsics=v['K'],extrinsics=v['world_to_camera'])
    connect(pred,v,s.pts,0)
    pred['depth_raw'][0,1]=5
    try:
        connect(pred,v,s.pts,0)
        rejected=False
    except ValueError:
        rejected=True
    record('misaligned_Q',True,rejected)
    s,f=fixture([[a],[(4,128,[9])],[a,(4,64,range(4,8)),a]])
    r=choose(s,f,None)[0]
    record('single_empty_no_T',[0,-1,2],r['sel_F'].tolist())
    record('empty_T',0,r['T'][2])
    r=run([(4.12,128,range(8)),(4,160,range(8)),a])
    record('all_excluded',[1,2,4],r['reason_F'].tolist())
    record('restore',[0,1,0],[int(r['sel_F'][0]),int(r['restored_F'][0]),int(r['excluded_F'].sum())])
    s,f=fixture([[(1,0,[0]),(1,128,[1])],[(2,77,[0])],[(1,89,[0])]],[0,1,2])
    for sel,ids,gray in [([0,2,3],[0,-1],[0,0]),([1,2,3],[3,1],[89,128]),([1,2,-1],[2,1],[77,128])]:
        im=s.points(f,np.array(sel))
        record('tie_black_reveal_'+str(sel),[ids,gray,[int(i>=0) for i in ids]],
               [im['winner'][0,:2].tolist(),im['rgb'][0,:2,0].tolist(),im['valid'][0,:2].astype(int).tolist()])
    cell=np.repeat([0,1],3)
    lo,hi,best=truth_sets(np.array([0,0,10,1,1,1]),cell,np.ones(6,bool),2)
    record('tied_best',[False,False],lost_all(cell,best,np.array([1,0,0,1,0,1],bool),2).tolist())
    record('worst_denominator',1,int((lo<hi).sum()))
    s,f=fixture([[a,a],[a,a]])
    r=choose(s,f,None)[0]
    r['h'][0]=1
    decide(s,f,r,s.choose(f)[0])
    record('PF_joint_preference',[1,3],r['sel_PF'].tolist())
    record('F_independent',[1,2],r['sel_F'].tolist())
    return rows


class Tests(unittest.TestCase):
    def test_synthetic(self):
        self.assertTrue(examples())

    def test_block_extra_fields(self):
        s,f=fixture([[(4,128,range(4))]])
        for key in ['rgb','name','cost','M','M2','scene','oracle']:
            with self.assertRaises(ValueError):
                choose(s,dict(f,**{key:None}),None)

    def test_thresholds_and_eps(self):
        s,f=fixture([[(4,128,range(4))]*3])
        r=choose(s,f,None)[0]
        r['G'][:]=[.005,0,0]
        r['C'][:]=[6,0,0]
        r['h'][:]=[7,10,10]
        r['N'][:]=[1-5e-10,1,1]
        decide(s,f,r,s.choose(f)[0])
        self.assertFalse(r['reason_F'].any())
        self.assertEqual(r['sel_N'][0],0)


if __name__=='__main__':
    unittest.main(verbosity=2)
