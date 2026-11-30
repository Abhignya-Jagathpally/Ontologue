import unittest
import numpy as np
import scipy.sparse as sp
from evolution.alignment import map_hsp, Hit, CODE
from evolution.profiles import Profiles,effective
from evolution.transfer import tilt,refine


class AlignmentTest(unittest.TestCase):
    def test_gapped_mapping(self):
        q,h=map_hsp(['q','r','50','40','1','4','1','4','AC-DE','A-CDE'],{'q':'ACDE'},{'r':'ACDE'})
        self.assertEqual(q,'q'); self.assertEqual(h.residues.tolist(),[CODE['A'],-1,CODE['D'],CODE['E']])
        self.assertEqual(h.qcov,1.)
    def test_corrupt_sequence(self):
        with self.assertRaises(ValueError): map_hsp(['q','r','50','40','1','2','1','2','AC','AT'],{'q':'AC'},{'r':'AC'})
    def test_bad_endpoint(self):
        with self.assertRaises(ValueError): map_hsp(['q','r','50','40','1','3','1','2','AC','AC'],{'q':'AC'},{'r':'AC'})


class ProfileTest(unittest.TestCase):
    def fixture(self,sequence='A'*16,identity=False,same_group=False):
        hits=[]; labels={}; groups={}
        for i in range(8):
            p=str(i); aa='A' if i<4 else 'C'; hits.append(Hit(p,40. if i<4 or not identity else 80.,30.,1.,1.,np.full(16,CODE[aa],np.int8)))
            labels[p]={'P','T'} if i<4 else {'P'}; groups[p]='clone' if same_group else p
        return Profiles(hits,sequence,labels,groups,17,'query')
    def test_positive_relative_enrichment(self):
        p=self.fixture(); e=p.measure('T',{'P'},'matched'); self.assertGreater(e.value,0); self.assertGreater(e.reliability,0); self.assertEqual(e.positions,16)
    def test_negative_relative_enrichment(self):
        p=self.fixture('C'*16); self.assertLess(p.measure('T',{'P'},'matched').value,0)
    def test_no_common_stratum_abstain(self):
        p=self.fixture(identity=True); self.assertEqual(p.measure('T',{'P'},'matched').reliability,0); self.assertGreater(p.measure('T',{'P'},'unmatched').reliability,0)
    def test_redundancy_abstain(self):
        p=self.fixture(same_group=True); self.assertEqual(p.measure('T',{'P'},'matched').reliability,0)
    def test_parent_background_required(self):
        p=self.fixture(); self.assertEqual(p.measure('P',set(),'matched').reliability,0)
    def test_hierarchy_failure(self):
        p=self.fixture()
        with self.assertRaises(ValueError): p.measure('T',{'missing'},'matched')
    def test_shuffle_determinism(self):
        p=self.fixture(); q=self.fixture(); self.assertEqual(p.shuffled,q.shuffled); np.testing.assert_array_equal(p.position_order,q.position_order)
    def test_group_effective_support(self):
        self.assertEqual(effective([1,1],['g','g']),1.)


class TransferTest(unittest.TestCase):
    def test_fallback_and_endpoints(self):
        v=np.array([0.,.3,.7,1.]); np.testing.assert_array_equal(tilt(v,3,0,1,.69),v); np.testing.assert_array_equal(tilt(v,3,1,0,.69),v)
        self.assertEqual(tilt(1.,-100.,1.,2.,.69),1.); self.assertEqual(tilt(0.,100.,1.,2.,.69),0.)
    def test_odds_bound(self):
        self.assertAlmostEqual(float(tilt(.5,100,1,1,np.log(2))),2/3)
        self.assertAlmostEqual(float(tilt(.5,-100,1,1,np.log(2))),1/3)
    def test_sparse_floor(self):
        s=sp.csr_matrix([[0,.5,.8],[.4,0,0]],dtype=np.float32); v=refine(s,[-1,1,1],[1,0,1],np.array([0,1,2]),[1,1,1],np.log(2)); self.assertLess(v[0,1],s[0,1]); self.assertEqual(v[0,2],s[0,2]); self.assertEqual(v[1,2],0)
        n=sp.csr_matrix([[.9,.6,0],[0,0,0]]); self.assertEqual(n.maximum(v)[0,1],.6)
    def test_invalid(self):
        with self.assertRaises(ValueError): tilt(.2,1,2,1,.1)
    def test_end_to_end_fixture(self):
        # Actual aligned letters -> matched profile -> sparse score -> neural floor.
        seq='A'*16; refs={str(i):('A' if i<4 else 'C')*16 for i in range(8)}
        hs=[map_hsp(['q',k,'40','30','1','16','1','16',seq,s],{'q':seq},refs)[1] for k,s in refs.items()]
        p=Profiles(hs,seq,{k:({'P','T'} if int(k)<4 else {'P'}) for k in refs},{k:k for k in refs},17,'q'); e=p.measure('T',{'P'},'matched'); s=sp.csr_matrix([[.5]],dtype=np.float32); v=refine(s,[e.value],[e.reliability],np.array([0]),[1],np.log(2)); self.assertGreater(v[0,0],.5)

if __name__=='__main__': unittest.main()
