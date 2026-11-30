import unittest
from types import SimpleNamespace
import numpy as np
import torch
from scipy.sparse import csr_matrix
from functional.retrieval import Neighbours, AnnotationVote
from functional.evaluation import CandidateAudit


class RetrievalTests(unittest.TestCase):
    def test_cosine_order(self):
        ref=np.array([[1,0],[0,1],[-1,0]],np.float32)
        ids,w=Neighbours(ref,2,torch.device('cpu'),.1).search(ref[:1])
        self.assertEqual(ids[0,0],0)
        self.assertAlmostEqual(float(w.sum()),1,places=6)

    def test_aspect_missing_does_not_dilute(self):
        vocab=SimpleNamespace(aspects=np.array(['MF','CC']),propagate=lambda p:p)
        voter=AnnotationVote(csr_matrix([[1,0],[0,1]]),vocab)
        p=voter.predict(np.array([[0,1]]),np.array([[.1,.9]]))
        np.testing.assert_allclose(p,[[1,1]])

    def test_missing_positive_recovery(self):
        vocab=SimpleNamespace(aspects=np.array(['MF','MF']))
        audit=CandidateAudit(vocab,np.ones(2),[1])
        h=np.array([[1,0]],np.float32); q=np.array([[0,1]],np.float32)
        audit.update({'homology':h,'new':q},np.array([[0,1]]),h,[SimpleNamespace(group='a')],['no_hit'])
        self.assertEqual(audit.report()['MF']['1']['new']['all']['unsupported_positive_recall'],1.)
        self.assertEqual(audit.report()['MF']['1']['homology']['all']['unsupported_positive_recall'],0.)


if __name__=='__main__':
    unittest.main()
