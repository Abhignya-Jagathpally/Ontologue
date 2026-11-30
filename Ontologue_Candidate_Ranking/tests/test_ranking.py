import unittest
from types import SimpleNamespace
import numpy as np
from functional.ranking import CandidateRanker


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.vocab=SimpleNamespace(terms=['a','b','c','d'],aspects=np.array(['MF']*4),edges=[(1,0)])
        self.ranker=CandidateRanker({'embedding_candidates':1},self.vocab,np.ones(4)*.1,np.ones(4))

    def test_keep_homology(self):
        terms, features=self.ranker.features(np.array([.8,.7,0,0]),np.array([0,0,.9,.8]),np.zeros(7),12,'MF')
        np.testing.assert_array_equal(terms,[0,1,2]); self.assertEqual(features.shape,(3,18))

    def test_no_hit(self):
        terms,_=self.ranker.features(np.zeros(4),np.array([0,0,.9,.8]),np.zeros(7),12,'MF')
        np.testing.assert_array_equal(terms,[2])

    def test_no_candidates(self):
        terms,x=self.ranker.features(np.zeros(4),np.zeros(4),np.zeros(7),12,'MF')
        self.assertEqual(len(terms),0); self.assertEqual(x.shape,(0,18))

    def test_tie_break(self):
        np.testing.assert_array_equal(self.ranker.top(np.array([0,.8,.8,.2]),1),[1])

if __name__=='__main__': unittest.main()
