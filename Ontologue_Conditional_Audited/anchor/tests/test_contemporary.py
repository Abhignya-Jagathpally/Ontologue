import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from ontologue.io import digest, dump
from contemporary.data import Corpus, Partitions, seqhash
from contemporary.semantic import SemanticHead, term_features
from contemporary.cache import ReusableFeatures
from contemporary.pipeline import accept, choose_candidates, CONTROLS, CHALLENGERS
from competitive_stage import FeatureCache

OBO='''format-version: 1.2

[Term]
id: GO:0003674
name: molecular function
namespace: molecular_function

[Term]
id: GO:0000001
name: kinase activity
namespace: molecular_function
def: "phosphorylation of substrate" []
is_a: GO:0003674

[Term]
id: GO:0000002
name: ATP dependent kinase
namespace: molecular_function
def: "transfer phosphate from ATP" []
is_a: GO:0000001
alt_id: GO:0099999

[Term]
id: GO:0000003
name: RNA binding
namespace: molecular_function
def: "selective binding to RNA" []
is_a: GO:0003674
'''


def row(p,s,term='GO:0000002'):
    return {'protein_id':p,'sequence':s,'go_mf':[term],'go_mf_tier2':[],'go_bp':[],'go_bp_tier2':[],'go_cc':[],'go_cc_tier2':[]}


class ResearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.root=Path(self.tmp.name); self.obo=self.root/'go.obo'; self.obo.write_text(OBO)
    def tearDown(self): self.tmp.cleanup()

    def test_tier_merge_and_closure(self):
        c=Corpus(self.obo); r=row('A','ACD','GO:0099999'); r['go_mf_tier2']=['GO:0000003']; c.add(r,'a',set(),set()); c.add(row('A','ACD','GO:0000001'),'b',set(),set()); self.assertEqual(set(c.rows['A']['labels']),{'GO:0000001','GO:0000002','GO:0000003'}); self.assertEqual(c.rows['A']['sources'],['a','b'])

    def test_quarantine_and_conflict(self):
        c=Corpus(self.obo); c.add(row('A','ACD'),'a',{'A'},set()); c.add(row('B','ACD'),'a',set(),{seqhash('ACD')}); self.assertFalse(c.rows)
        c.add(row('C','ACD'),'a',set(),set()); c.add(row('C','ACE'),'b',set(),set()); c.add(row('C','ACD'),'c',set(),set()); self.assertNotIn('C',c.rows)

    def test_missing_tier_fails(self):
        c=Corpus(self.obo); r=row('A','ACD'); del r['go_mf_tier2']
        with self.assertRaises(ValueError): c.add(r,'a',set(),set())

    def test_exact_sequence_clusters_merge(self):
        c=Corpus(self.obo)
        for p,s in [('A','ACD'),('B','ACD'),('C','ACC'),('D','ACE'),('E','ACF'),('F','ACG')]: c.add(row(p,s),'a',set(),set())
        g,p=Partitions.assign(c.rows,{a:a for a in c.rows},17,.2); self.assertEqual(g['A'],g['B']); self.assertEqual(p[g['A']],p[g['B']]); self.assertEqual(set(p.values()),{'train','validation','audit'})

    def test_semantic_gradient_and_roundtrip(self):
        torch.manual_seed(17); c=Corpus(self.obo); terms=['GO:0000001','GO:0000002','GO:0000003']; f=term_features(self.obo,terms,c.go,2,17); shuffled=term_features(self.obo,terms,c.go,2,17,True)
        self.assertEqual(f.shape,shuffled.shape); self.assertFalse(np.allclose(f,shuffled)); model=SemanticHead(8,f,[18,6,2],24,rank=8); x=torch.randn(24,8); y=torch.zeros(24,3); y[:18,0]=1; y[:6,1]=1; y[20:22,2]=1
        opt=torch.optim.AdamW(model.parameters(),lr=.005); model.eval(); before=float(F.binary_cross_entropy_with_logits(model.logits(x),y).detach())
        for i in range(12):
            model.train(); opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(model.logits(x),y); loss.backward(); self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters())); opt.step()
        model.eval(); after=float(F.binary_cross_entropy_with_logits(model.logits(x),y).detach()); self.assertLess(after,before)
        path=self.root/'head.pt'; torch.save(model.state_dict(),path); other=SemanticHead(8,f,[18,6,2],24,rank=8); other.load_state_dict(torch.load(path,weights_only=True)); other.eval(); torch.testing.assert_close(model.predict(x),other.predict(x)); print(f'[fixture] semantic BCE {before:.6f} -> {after:.6f}; checkpoint parity passed; synthetic only')

    def test_reuse_exact_sequence_and_integrity(self):
        old=self.root/'old'; old.mkdir(); old_cache=self.root/'old_cache'; spec={'key':'esm650','name':'fixture','revision':'fixture','kind':'esm'}
        r={'protein_id':'A','sequence':'ACD','sequence_sha256':seqhash('ACD')}; (old/'train.jsonl').write_text(json.dumps(r)+'\n'); dump(old/'manifest.json',{'outputs':{'train.jsonl':digest(old/'train.jsonl')}})
        c=SimpleNamespace(sha=digest(old/'manifest.json'),rows={'train':[r]}); oc=FeatureCache(old_cache,spec,c); x=np.array([[1.,2.,3.]],np.float32); np.save(oc.root/'train.npy',x); dump(oc.root/'train.json',{'ids':['A'],'shape':[1,3],'sha256':digest(oc.root/'train.npy')})
        nc=FeatureCache(self.root/'new_cache',spec,SimpleNamespace(sha='new',rows={'validation':[dict(r,protein_id='B')]})); reuse=ReusableFeatures(nc,old,old_cache); reuse.extract('validation','cpu',128); np.testing.assert_array_equal(nc.load('validation'),x)
        np.save(oc.root/'train.npy',x+1)
        with self.assertRaises(ValueError): ReusableFeatures(nc,old,old_cache)

    def test_selection_rejects_failed_controls(self):
        cal={n:{'mean_fixed_f':.5} for n in (*CONTROLS,*CHALLENGERS)}; cal['sharp']['mean_fixed_f']=.51; cal['semantic']['mean_fixed_f']=.53
        self.assertEqual(choose_candidates(cal),('sharp','semantic')); self.assertTrue(accept(.02,.01,.2,.19,.005)); self.assertFalse(accept(.02,-.01,.2,.19,.005)); self.assertFalse(accept(.02,.01,.18,.19,.005))

if __name__=='__main__': unittest.main()
