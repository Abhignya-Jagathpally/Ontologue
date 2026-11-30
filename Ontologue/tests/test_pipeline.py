import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import yaml
from ontologue.calibration import AspectCalibration
from ontologue.data import Protein, load_proteins
from ontologue.metrics import curves, paired_group_ci, calibration_metrics
from ontologue.ontology import Ontology, Vocabulary
from ontologue.partition import Cohorts
from ontologue.retrieval import HomologyTransfer, Hit
from ontologue.routing import EvidenceRouter, fallback, identity_bins
from ontologue.sequence import GOFunctionHead, ResidueStore
from ontologue.training import SequenceTrainer, targets


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2); torch.manual_seed(5)
        cls.cfg=yaml.safe_load(Path('configs/smoke.yaml').read_text())
        cls.ontology=Ontology('tests/fixture.obo')
        cls.rows=load_proteins(cls.cfg['data']['development'],cls.ontology,'fixture')
        cls.tmp=tempfile.TemporaryDirectory(); cls.work=Path(cls.tmp.name)
        cls.splits=Cohorts.build(cls.rows,cls.cfg['split'],cls.work)
        cls.train=cls.splits['train']; cls.vocab=Vocabulary(cls.ontology,[p.labels for p in cls.train])
        cls.transfer=HomologyTransfer(cls.vocab,cls.train,cls.cfg['retrieval'],cls.work)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_closure_idempotence_and_multiple_aspects(self):
        p=np.random.default_rng(1).random((20,len(self.vocab.terms)))
        closed=self.vocab.propagate(p)
        self.assertEqual(self.vocab.violations(closed),0)
        np.testing.assert_array_equal(closed,self.vocab.propagate(closed))
        self.assertTrue(np.all(closed>=p))

    def test_splits_and_restoration(self):
        Cohorts.validate(self.splits)
        restored=Cohorts.restore(self.rows,self.work/'splits.json')
        self.assertEqual(self.splits,restored)
        bad=dict(self.splits); bad['audit']=[self.train[0]]
        with self.assertRaises(ValueError): Cohorts.validate(bad)

    def test_retrieval_vote_and_partial_aspects(self):
        ns=self.ontology.namespace
        p1=Protein('R1','R1','AAAA',frozenset(self.ontology.closure(['GO:9900002'])),frozenset(['GO:9900002']))
        p2=Protein('R2','R2','AAAC',frozenset(self.ontology.closure(['GO:9900003','GO:9900012'])),frozenset(['GO:9900003','GO:9900012']))
        q=Protein('Q','Q','AAAT',frozenset(),frozenset())
        transfer=HomologyTransfer(self.vocab,[p1,p2],self.cfg['retrieval'],self.work)
        hits={'Q':[Hit('R1',.9,100,1,1),Hit('R2',.8,80,.9,.5)]}
        ev=transfer.transfer([q],hits,'test')
        a=100/(100+80*np.exp(-.1/.05))
        self.assertAlmostEqual(ev.scores[0,self.vocab.index['GO:9900002']],a,places=6)
        self.assertAlmostEqual(ev.scores[0,self.vocab.index['GO:9900012']],1.,places=6)
        self.assertEqual(ev.summary[0,transfer.aspect_index['cellular_component'],3],0)
        self.assertEqual(ev.summary[0,transfer.aspect_index['biological_process'],2],.5)
        self.assertEqual(self.vocab.violations(ev.scores),0)

    def test_fixture_exercises_multiple_regimes(self):
        rows=self.splits['audit']; ev=self.transfer.transfer(rows,self.transfer.search(rows,'test_regimes'),'test_regimes')
        bins=identity_bins(ev)
        self.assertGreater(bins['no_hit'].sum(),0)
        self.assertGreater(bins['close_covered'].sum(),0)
        self.assertGreater(bins['remote_30_50'].sum(),0)
        self.assertEqual(sum(v.sum() for v in bins.values()),len(rows))

    def test_router_missing_protection_and_gradient(self):
        route=EvidenceRouter(self.vocab,self.transfer.frequency,self.cfg['router'])
        r=torch.full((3,len(self.vocab.terms)),.98); q=torch.full_like(r,.94)
        s=torch.ones((3,3,7)); s[0,:,3]=0
        s[1,:,0:3]=.9; s[2,:,0]=.4
        out,g=route(r,q,s)
        torch.testing.assert_close(out[0],q[0]); torch.testing.assert_close(g[0],torch.ones_like(g[0]))
        torch.testing.assert_close(out[1],r[1]); torch.testing.assert_close(g[1],torch.zeros_like(g[1]))
        out[2].sum().backward(); self.assertGreater(route.weight.grad.abs().sum().item(),0)
        self.assertTrue(torch.isfinite(route.weight.grad).all())
        self.assertTrue(((out>=torch.minimum(r,q))&(out<=torch.maximum(r,q))).all())

    def test_protein_gate_ablation_is_constant_within_aspect(self):
        cfg=dict(self.cfg['router'],granularity='protein_aspect')
        route=EvidenceRouter(self.vocab,self.transfer.frequency,cfg)
        r=torch.rand(2,len(self.vocab.terms)); q=torch.rand_like(r); summary=torch.ones(2,3,7)
        with torch.no_grad(): route.weight.normal_()
        _,g=route(r,q,summary)
        for a in set(self.vocab.aspects):
            v=g[:,self.vocab.aspects==a]
            torch.testing.assert_close(v,v[:,0:1].expand_as(v))

    def test_attention_padding_gradient_and_explanation(self):
        h=GOFunctionHead(26,self.vocab,self.cfg['model']).eval(); x=torch.randn(2,12,26)
        mask=torch.arange(12)[None,:]<torch.tensor([8,12])[:,None]
        p=h(x,mask); x2=x.clone(); x2[0,8:]=1000
        torch.testing.assert_close(p,h(x2,mask)); p.mean().backward()
        self.assertTrue(torch.isfinite(h.terms.grad).all())
        e=h.explain(x[:1],mask[:1],0,width=3)
        self.assertAlmostEqual(sum(e['term_conditioned_attention_component']),1.,places=5)
        self.assertEqual(e['embedding_occlusion'][-1]['end'],8)

    def test_missing_aspect_loss_mask(self):
        model=GOFunctionHead(26,self.vocab,self.cfg['model'])
        t=SequenceTrainer(model,None,self.vocab,self.cfg['training'],'cpu')
        y=torch.zeros((1,len(self.vocab.terms))); cols=self.vocab.aspects=='molecular_function'
        y[0,self.vocab.index['GO:9900002']]=1
        p=torch.zeros_like(y); p2=p.clone(); p2[:,~cols]=20
        w=torch.ones(y.shape[1]); self.assertAlmostEqual(t.loss(p,y,w)[1].item(),t.loss(p2,y,w)[1].item())

    def test_cache_roundtrip(self):
        root=self.work/'cache'; rows=self.train[:5]
        s=ResidueStore(root,rows,self.cfg['encoder'],'cpu',3); a,m=s.batch(rows,'cpu')
        reopened=ResidueStore(root,rows,self.cfg['encoder'],'cpu',3); b,n=reopened.batch(rows,'cpu')
        torch.testing.assert_close(a,b); torch.testing.assert_close(m,n)
        with self.assertRaises(ValueError): ResidueStore(root,rows[:-1],self.cfg['encoder'],'cpu',3)

    def test_monotonic_calibration_and_perfect_metrics(self):
        p=np.random.default_rng(1).random((32,len(self.vocab.terms))).astype(np.float32)
        closed=self.vocab.propagate(p)
        cal=AspectCalibration({a:[2.,-1.] for a in set(self.vocab.aspects)})
        self.assertEqual(self.vocab.violations(cal.predict(closed,self.vocab)),0)
        y=targets(self.train[:32],self.vocab); scores=y.astype(float)
        points=curves(y,scores,np.ones(y.shape[1])); self.assertEqual(max(r['f'] for r in points),1.)
        self.assertEqual(min(r['s'] for r in points),0.)
        self.assertEqual(calibration_metrics(y,scores)['brier'],0.)

    def test_paired_bootstrap_and_nohit_fallback(self):
        rows=self.splits['audit'][:20]; y=targets(rows,self.vocab); q=y.astype(np.float32)
        ev=self.transfer.transfer(rows,{p.key:[] for p in rows},'none')
        np.testing.assert_array_equal(fallback(q,ev,self.vocab),q)
        stat=paired_group_ci(y,q,q,np.ones(y.shape[1]),.5,.5,[p.group for p in rows],50,19)
        self.assertEqual(stat['delta'],0.); self.assertEqual(stat['ci95'],[0.,0.])


if __name__=='__main__':
    unittest.main()
