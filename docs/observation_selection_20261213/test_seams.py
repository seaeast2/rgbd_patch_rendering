import unittest,tempfile
from pathlib import Path
import numpy as np
from seam_metrics import measure,fit,recolor
from seam_figures import synthetic

class Test(unittest.TestCase):
    def test_metrics(self):
        rgb=np.uint8([[[0]*3,[255]*3,[0]*3]])
        a=dict(valid=np.ones((1,3),bool),rgb=rgb,src=np.array([[0,1,1]]))
        b=dict(a,rgb=255-rgb,src=np.array([[0,0,1]]))
        out,edges,pix,*_=measure(rgb,a,b)
        self.assertEqual(out['base_J'],0)
        self.assertEqual(out['distance_J'],510)
        self.assertEqual(sum(x['count'] for x in edges),2)
        self.assertEqual(sum(x['contribution'] for x in edges),510)
        self.assertEqual(sum(x['contribution'] for x in pix[:4]),255)
        self.assertEqual(sum(x['count'] for x in pix[:4]),3)
        a['src'][:]=0
        o=measure(rgb,a,b)[0]
        self.assertEqual(o['base_S'],0)
        self.assertIsNone(o['base_J'])
        for mask in [[1,0,1],[0,0,0]]:
            a['valid']=np.array([mask],bool)
            o=measure(rgb,a,b)[0]
            self.assertEqual(o['omega'],0)
            self.assertIsNone(o['base_S'])
    def test_gain(self):
        logs,g=fit(3,[(0,1,np.log(1.21))])
        np.testing.assert_allclose(g,[1.1,1/1.1,1])
        np.testing.assert_equal(fit(2,[])[1],[1,1])
        a=dict(winner=np.array([[0,-1]]),valid=np.array([[True,False]]),src=np.array([[1,-1]]),rgb=np.zeros((1,2,3),np.uint8))
        b=recolor(a,np.uint8([[1,2,3]]))
        for k in ('valid','winner','src'):
            self.assertIs(a[k],b[k])
        self.assertEqual(b['rgb'].sum(),6)
    def test_wall(self):
        with tempfile.TemporaryDirectory() as f:
            rows=synthetic(Path(f))
            s=[r['S'] for r in rows if r['case']=='check25']
            self.assertAlmostEqual(s[-1]/s[0],15)
if __name__=='__main__':
    unittest.main()
