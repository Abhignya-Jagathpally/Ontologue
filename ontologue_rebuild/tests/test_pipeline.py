import unittest
from pathlib import Path
import numpy as np
import torch
from ontologue.ontology import Ontology,Vocabulary
from ontologue.data import load_proteins,split_development
from ontologue.metrics import TransferPolicy,curves
from ontologue.model import FixtureEncoder,FunctionPredictor
from ontologue.retrieval import HomologyTransfer

ROOT=Path(__file__).parent/'fixtures'


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.go=Ontology(ROOT/'go.obo')
        self.proteins=load_proteins({'path':ROOT/'proteins.jsonl'},self.go,'dev')
        self.vocab=Vocabulary(self.go,[p.labels for p in self.proteins])

    def test_closure(self):
        self.assertEqual(self.go.closure(['GO:9900002']),{'GO:9900001','GO:9900002'})
        scores=np.zeros((1,len(self.vocab.terms)),np.float32)
        scores[0,self.vocab.index['GO:9900002']]=.9
        self.assertGreater(self.vocab.violations(scores),0)
        self.assertEqual(self.vocab.violations(self.vocab.propagate(scores)),0)
        np.testing.assert_array_equal(self.vocab.propagate(self.vocab.propagate(scores)),self.vocab.propagate(scores))

    def test_groups(self):
        a,b=split_development(self.proteins,{'method':'fixture','validation_fraction':.3,'seed':17},ROOT)
        self.assertFalse({p.group for p in a}&{p.group for p in b})
        self.assertFalse({p.sequence for p in a}&{p.sequence for p in b})

    def test_protected_close(self):
        rng=np.random.default_rng(1)
        r=self.vocab.propagate(rng.random((3,len(self.vocab.terms))).astype('float32'))
        l=self.vocab.propagate(1-r)
        p=TransferPolicy(self.vocab,{'close_identity':.8,'close_coverage':.8})
        p.weights={a:1. for a in set(self.vocab.aspects)}
        result=p.predict(r,l,np.array([.99,.9,-1]),np.array([.9,.1,0]))
        np.testing.assert_array_equal(result[0],r[0]); np.testing.assert_array_equal(result[1:],l[1:])
        self.assertEqual(self.vocab.violations(result),0)

    def test_loss_gradient_and_explanation(self):
        model=FunctionPredictor(FixtureEncoder(),len(self.vocab.terms),{'pool':'attention','hidden':16,'dropout':0.})
        output=model(['ACDEFG','MNPQRS'])
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())
        explanation=model.explain('ACDEFG',0,width=2)
        self.assertAlmostEqual(sum(explanation['global_pool_attention']),1.,places=5)
        self.assertEqual(len(explanation['occlusion']),3)

    def test_perfect_metrics(self):
        y=np.array([[1,0],[0,1]],bool)
        rows=curves(y,y.astype(float),np.ones(2),[.5])
        self.assertEqual(rows[0]['f'],1.); self.assertEqual(rows[0]['s'],0.)

    def test_retrieval_aspect_normalization(self):
        ref=self.proteins[:4]
        transfer=HomologyTransfer(self.vocab,ref,{'method':'fixture'},ROOT)
        r,i,c=transfer.predict([ref[0]],'test')
        self.assertEqual(self.vocab.violations(r),0)
        self.assertAlmostEqual(float(i[0]),1.)
        for t in ref[0].labels:
            self.assertGreater(float(r[0,self.vocab.index[t]]),.9)


if __name__=='__main__':
    unittest.main()
