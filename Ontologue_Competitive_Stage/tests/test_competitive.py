import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score

P=Path(__file__).resolve().parents[1]/'scripts'/'competitive_stage.py'
spec=importlib.util.spec_from_file_location('competitive_stage',P)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class TestCompetitive(unittest.TestCase):
    def test_windows(self):
        s='A'*2200; w=m.windows(s); self.assertEqual([len(x) for x in w],[1022,1022,156]); self.assertEqual(''.join(w),s)
    def test_sparse_labels(self):
        y=m.label_matrix([{'labels':['a','b']},{'labels':['c']}],['a','c'])
        np.testing.assert_array_equal(y.toarray(),[[1,0],[0,1]])
    def test_fallback_per_namespace(self):
        o=SimpleNamespace(ns=np.array([0,0,1,2])); h=sp.csr_matrix([[.8,0,0,.2],[0,0,.7,0]])
        q=sp.csr_matrix([[.9,.6,.5,.9],[.3,.2,.8,.4]])
        np.testing.assert_allclose(m.fallback(h,q,o).toarray(),[[.8,0,.5,.2],[.3,.2,.7,.4]])
    def test_hist_metrics(self):
        y=np.array([1,0,1,1,0,0]); scores=np.array([900,0,100,100,100,0]); p=np.bincount(scores[y==1],minlength=1001); n=np.bincount(scores[y==0],minlength=1001)
        ap,auc=m.ranking_from_hist(p,n); self.assertAlmostEqual(ap,average_precision_score(y,scores)); self.assertAlmostEqual(auc,roc_auc_score(y,scores))
    def test_components(self):
        x=np.array([[1.,2.,.5,2.],[1.,1.,1.,1.],[0.,0.,0.,1.]])
        np.testing.assert_allclose(m.component_f(x),[1/3,1,0])
    def test_native_head_contract_double(self):
        # A contract double, not the published PU-GO implementation.
        class Block(nn.Module):
            def __init__(self): super().__init__(); self.linear=nn.Linear(5120,8)
            def forward(self,x): return self.linear(x).relu()
        class Head(nn.Module):
            def __init__(self,n,prior,margin,loss,counts,device):
                super().__init__(); self.nb_gos=n; self.dgpro=nn.Module(); self.dgpro.net=nn.Sequential(Block(),nn.Linear(8,n))
            def predict(self,x): return self.dgpro.net(x).sigmoid()
        head=m.build_head(Head,['a','b'],[3,2],4,{'prior':1e-4},'cpu',17)
        x=np.ones((5,4),np.float32); p=m.sparse_scores(head,x,'cpu',2,1,0.)
        self.assertEqual(p.shape,(5,2)); self.assertEqual(p.nnz,5)
    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            c=SimpleNamespace(sha='example',rows={'train':[{'protein_id':'p'}]}); s={'key':'x','revision':'fixture'}; cache=m.FeatureCache(d,s,c)
            target=cache.root/'train.npy'; np.save(target,np.ones((1,2),np.float32)); m.dump(cache.root/'train.json',{'sha256':m.digest(target),'shape':[1,2],'ids':['p']})
            np.testing.assert_array_equal(cache.load('train'),[[1,1]])
            np.save(target,np.zeros((1,2),np.float32)); self.assertRaises(ValueError,cache.load,'train')

if __name__=='__main__': unittest.main()
