import unittest
import numpy as np
from oracle_demo import demo,toy,wall
from oracle_core import compile_kernel,DO,QO,D,PLUS,P

class TestOracle(unittest.TestCase):
    def test_exhaustive(self):
        rows,checks=demo(compile_kernel())
        self.assertEqual(len(checks),13)
        self.assertTrue(all(r['gap_sum3']>=0 for r in rows if 'gap_sum3' in r))

    def test_no_vote_ties(self):
        t=wall([128,160],[160,128])
        self.assertTrue(np.array_equal(t.exact()[QO],t.base[PLUS]))
        t=toy([[(0,[(0,1,50)]),(1,[(0,3,128)])],[(2,[(0,2,80)])]],[0,1])
        self.assertFalse(t.M.any())
        self.assertTrue(np.array_equal(t.exact()[DO],t.base[D]))

    def test_invalid_selection(self):
        t=wall([128,128],[128,128])
        with self.assertRaises(AssertionError):
            t.validate(D,np.array([-1,2]))
        with self.assertRaises(AssertionError):
            t.validate(P,np.array([0,3]))

    def test_duplicate_actions(self):
        t=toy([[(0,[(0,1,128)])],[(1,[(1,1,128)])]])
        self.assertEqual(len(t.mapping),4)
        self.assertEqual(len(t.blocks[PLUS][0][1]),1)

if __name__=='__main__':
    unittest.main(verbosity=2)
