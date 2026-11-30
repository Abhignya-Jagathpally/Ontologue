import unittest
import numpy as np
import scipy.sparse as sp
from ontologue_final.policy import combine, group_split, choose, CANDIDATES

class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.q=sp.csr_matrix([[.1,.6,0],[.5,0,.2]])
        self.h=sp.csr_matrix([[.8,.2,.7],[0,.6,0]])
        self.e=sp.csr_matrix([[.2,.1,.1],[.4,.3,.9]])
        self.c=np.array([4,200,10]); self.a=np.array([0,0,1])
    def get(self,name): return combine(name,self.q,self.h,self.e,self.c,self.a).toarray()
    def test_all_shapes_bounds(self):
        for n in CANDIDATES:
            r=self.get(n); self.assertEqual(r.shape,(2,3)); self.assertTrue((r>=0).all() and (r<=1).all())
    def test_rare_preserves_neural(self):
        r=self.get('rare-sharp'); np.testing.assert_allclose(r,[[.8,.6,.7],[.5,.15,.2]])
        self.assertTrue((r>=self.q.toarray()).all())
    def test_max_all(self):
        np.testing.assert_allclose(self.get('max-all'),[[.8,.6,.7],[.5,.6,.9]])
    def test_fallback(self):
        np.testing.assert_allclose(self.get('fallback'),[[.8,.2,.7],[0,.6,.2]])
    def test_groups(self):
        rows=[{'group':str(i//2)} for i in range(20)]
        a,b=group_split(rows); self.assertEqual(len(a)+len(b),20)
        self.assertFalse({rows[i]['group'] for i in a}&{rows[i]['group'] for i in b})
    def test_gate(self):
        s={'neural':{'mean_fixed_f':.5},'rare-sharp':{'mean_fixed_f':.503}}
        self.assertEqual(choose(s,'neural',.005),'neural')
        s['rare-sharp']['mean_fixed_f']=.51
        self.assertEqual(choose(s,'neural',.005),'rare-sharp')
    def test_tie(self):
        s={'sharp':{'mean_fixed_f':.5},'neural':{'mean_fixed_f':.5}}
        self.assertEqual(choose(s,'neural',0),'neural')

if __name__=='__main__': unittest.main()
