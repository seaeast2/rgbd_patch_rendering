import unittest,tempfile,itertools
from pathlib import Path
import numpy as np
from partition_input import simulate,synthetic_cloud,initial,footprint,SHAPE
from partition_space import gridkeys,octree,index,dense
from partition_truth import reference,correspondence,retention
from partition_select import projection,winners,select,validate_render,distance
from partition_search import cost,search
from oracle_core import compile_kernel
from normal_patches import patches
from types import SimpleNamespace as NS


class PartitionTests(unittest.TestCase):
    def test_extremes(self):
        for ids,expected in [([0,0,0,0],[1,1]),([0,0,1,2],[1,2]),([0,1,2,3],[2,2])]:
            view=np.array([0,1,0,1])
            idx=index(np.array(ids),view,2)
            c=NS(centers=np.eye(2))
            d=distance(c,idx,dict(camera=c.centers[0]),np.ones(len(idx.cell),bool))
            row,r=retention(np.array([2,1,1]),np.array([0,0,1,2]),d[idx.labels]==idx.obs)
            self.assertEqual([r[0],r[1:].sum()],expected)
        t=reference(simulate('Bsame',3)[2])
        self.assertEqual(correspondence(t,np.zeros(len(t.q),'i'))['match_rate'],100)
        one=correspondence(t,np.arange(len(t.q)))
        self.assertEqual((one['mix_pct'],one['match_rate'],one['cross_error']),(0,0,0))
        self.assertEqual(retention(t.n,t.q,np.ones(len(t.q),bool))[0]['multi_duplicate'],100)

    def test_grid_and_tree(self):
        xyz=np.array([[-.01,0,0],[0,0,0],[.99,0,0],[1.,0,0],[1.01,0,0]])
        self.assertEqual((gridkeys(xyz,1,origin=np.zeros(3))//2**40).tolist(),[-1,0,0,1,1])
        for p in octree(np.zeros((10,3)),20):
            self.assertEqual(p.max(),0)
        a=np.array([[0,0,0],[0,0,0],[.00001,0,0],[1,1,1]])
        self.assertEqual(octree(a,3)[1].tolist(),[0,0,1,2])
        self.assertTrue(np.array_equal(dense([5,1,5,7]),[0,1,0,2]))

    def test_mode_A(self):
        v,_,_=simulate('T',3)
        with tempfile.TemporaryDirectory() as tmp:
            for j in (0,1):
                a=v[j]
                out,_=patches(a['depth'],a['k'],a['rgb'],Path(tmp),'test',truth=None)
                self.assertTrue(np.array_equal(out['A'],initial(a['depth'],a['k'],a['rgb'])))
        with self.assertRaises(ValueError):
            initial(None,None,None,truth=np.zeros(1))

    def test_labels_and_keys(self):
        for name in ('W','Bsame','Bcolor','O','T'):
            a=simulate(name,0)[2]
            b=simulate(name,-6)[2]
            self.assertTrue(np.array_equal(a['key'],b['key']))
            t=reference(a)
            self.assertEqual(bool(len(t.cross[0])),name!='W')

    def test_exhaustive(self):
        func=compile_kernel()
        f=dict(k=np.eye(3),e=np.eye(3,4),camera=np.zeros(3),shape=(1,4))
        c=NS(xyz=np.array([[0,0,1],[1,0,1],[0,0,1],[2,0,1],[2,0,2]],float),
             view=np.array([0,0,1,1,2]),rgb=np.repeat(np.uint8([0,40,128,99,255])[:,None],3,1),
             centers=np.eye(3))
        with self.assertRaises(ValueError):
            projection(c,dict(f,rgb=c.rgb))
        pr=projection(c,f)
        idx=index(np.array([0,1,0,1,2]),c.view,3)
        a=select(c,idx,f,pr,True)
        win=winners(idx,pr,None)
        self.assertEqual(win.tolist(),[[0,1,3,-1]])
        validate_render(c,idx,f,None,win)
        self.assertEqual(a['D'][2],4)
        for gray in (0,64,128,255):
            gt=np.full((1,4,3),gray,'uint8')
            best=min(cost(c.rgb,gt,winners(idx,pr,np.array(x)),pr.U)
                     for x in itertools.product([0,1],[2,3],[4]))
            _,win,r=search(func,c,idx,pr,f,a,gt)
            self.assertEqual(cost(c.rgb,gt,win,pr.U),best)
            self.assertEqual(len(r),4)


if __name__=='__main__':
    unittest.main(verbosity=2)
