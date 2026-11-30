import itertools
import random
import unittest
from ontologue.sampling import observed_bce_sample

class SamplingTest(unittest.TestCase):
    def test_exact_expectation(self):
        # Forced positives plus all possible one-element uniform samples.
        values=[1.,2.,3.,4.]; estimates=[]
        class Pick:
            def __init__(self,t): self.t=t
            def sample(self,rest,n): return [self.t]
        for t in (1,2,3):
            selected, inclusion=observed_bce_sample({0},4,1,Pick(t))
            estimates.append(sum(values[j]/inclusion[j] for j in selected))
        self.assertAlmostEqual(sum(estimates)/len(estimates),sum(values))
    def test_full_sample(self):
        chosen,p=observed_bce_sample({0,1},4,10,random.Random(17))
        self.assertEqual(chosen,set(range(4))); self.assertTrue(all(v==1 for v in p.values()))
    def test_no_remainder(self):
        chosen,p=observed_bce_sample({0,1},2,1,random.Random(17))
        self.assertEqual(p,{0:1.,1:1.})

if __name__=='__main__': unittest.main()
