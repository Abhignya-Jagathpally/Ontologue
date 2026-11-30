import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from conditional.protocol import grouped_folds, matched_text_permutation, choose_thresholds
from conditional.trainer import Trainer
from conditional.data import ProteinEvidence
from conditional.frontier import FrontierDecoder
from conditional.temporal import TemporalCohort, identity_bin, expand_aliases
from conditional.report import FrozenReport
from conditional.diagnostics import calibration
from conditional.biology import BiologicalStore
from ontologue.io import Ontology, digest


class AuditTests(unittest.TestCase):
    def test_sparse_observed_calibration_matches_dense(self):
        yy=np.array([[1.,0.,1.],[0.,0.,0.]])
        pp=np.array([[.7,0.,.3],[.2,0.,0.]])
        z=calibration(sp.csr_matrix(yy),sp.csr_matrix(pp),bins=5)
        self.assertAlmostEqual(z['observed_brier'],float(np.mean((yy-pp)**2)))
        self.assertEqual(z['pairs'],6)
        self.assertEqual(sum(b['n'] for b in z['bins']),6)
        empty=calibration(sp.csr_matrix(yy),sp.csr_matrix(yy.shape))
        self.assertAlmostEqual(empty['observed_brier'],float(yy.mean()))
        self.assertEqual(empty['bins'][0]['n'],6)

    def test_group_crossfit_partitions(self):
        rows=[{'group':str(i//2)} for i in range(12)]
        seen=[]
        for train,held in grouped_folds(rows,np.arange(10),3,17):
            self.assertFalse({rows[i]['group'] for i in train}&{rows[i]['group'] for i in held})
            seen.extend(held)
        self.assertEqual(sorted(seen),list(range(10)))

    def test_text_control_matching(self):
        ns=np.array([0,0,0,1,1,1,2]); counts=np.array([3,4,16,3,4,16,0]); p=matched_text_permutation(ns,counts,17)
        np.testing.assert_equal(ns[p],ns); np.testing.assert_equal(np.floor(np.log2(counts[p]+1)),np.floor(np.log2(counts+1)))
        self.assertEqual(p[0],1); self.assertEqual(p[3],4); self.assertEqual(p[-1],6)

    def test_fixed_anchor_and_separate_calibration(self):
        class Fake:
            def score(self,p): return {a:{'threshold':.3} for a in ('BP','CC','MF')}
        mat=sp.csr_matrix([[.5]])
        orig={'BP':.54,'CC':.60,'MF':.61}
        t=choose_thresholds({'anchor':mat,'anchor-recalibrated':mat},Fake(),[0],orig)
        self.assertEqual(t['anchor'],orig); self.assertEqual(t['anchor-recalibrated']['BP'],.3)

    def test_ensemble_before_topk(self):
        # Neither member ranks term 1 highest, but its mean outranks terms 0/2.
        probs=[torch.tensor([[.9,.8,.01]]),torch.tensor([[.01,.8,.9]])]
        class Dummy:
            def eval(self): pass
        a=Trainer.__new__(Trainer); a.data=SimpleNamespace(mode=None); a.namespace=torch.tensor([0,0,0]); a.cfg={'export_top':1,'export_min':0.}
        batch={'target':torch.tensor([[0.,1.,0.]]),'observed':torch.tensor([[True,False,False]])}
        a.loader=lambda ids:[batch]; m1,m2=Dummy(),Dummy(); a.forward=lambda model,b,mode:(torch.logit(probs[0 if model is m1 else 1]),b,None)
        p,r=a.predict_ensemble([m1,m2],[0],'global',True)
        self.assertEqual(p.indices.tolist(),[1]); self.assertAlmostEqual(float(p.data[0]),.8,places=6); self.assertEqual(r['scored_pairs'],3)

    def test_shuffled_text_retains_biology(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'go.obo'; t='GO:0000001'; p.write_text(f'[Term]\nid: {t}\nnamespace: molecular_function\n')
            class Encoder:
                def encode(self,seq): return np.ones((len(seq),4),np.float32)
            class Bio:
                def encode(self,row): return np.ones((len(row['sequence']),10),np.float32),{'residue_contact_map':np.array([[0,2]])}
            rows=[{'protein_id':'q','sequence':'ACD','group':'q','labels':[t]}]
            ds=ProteinEvidence(rows,np.ones((1,5)),[sp.csr_matrix([[.5]])]*3,sp.csr_matrix([[1.]]),np.array([0]),{},[t],Ontology(p),{},Encoder(),Bio(),{'local_terms_per_aspect':1,'seed':17})
            ds.proposals=sp.csr_matrix([[.4]]); ds.mode='full'; x=ds[0]; ds.mode='shuffle-text'; y=ds[0]
            for k in ('bio','profile','position','neighbor','candidates'): np.testing.assert_equal(x[k],y[k])
            self.assertGreater(x['bio'].sum(),0); self.assertGreater(x['neighbor'].sum(),0)

    def test_frontier_roundtrip_no_zero_fabrication(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'go.obo'; terms=['GO:0000001','GO:0000002']; p.write_text(''.join(f'[Term]\nid: {t}\nnamespace: molecular_function\n' for t in terms))
            o=Ontology(p); decoder=FrontierDecoder(o,terms).fit(np.array([[.8,.3],[.2,.9]]),[terms,[terms[1]]])
            restored=FrontierDecoder(o,terms).restore(decoder.model.coef_,decoder.model.intercept_)
            self.assertEqual(restored.decode(np.array([[.8,.3]])),decoder.decode(np.array([[.8,.3]])))
            self.assertEqual(restored.decode(np.zeros((1,2))),[set()])

    def test_temporal_archive_fixture(self):
        # A software fixture only. No biological performance claim.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); cutoff='2024-02-09'; end='2025-03-01'
            def rec(name,body,release):
                f=p/name; f.write_text(body); return {'path':name,'sha256':digest(f),'source':'fixture','release':release,'release_date':release}
            a='GO:0000001'; b='GO:0000002'; go=rec('go.obo',f'[Term]\nid: {a}\nnamespace: molecular_function\n[Term]\nid: {b}\nnamespace: molecular_function\nis_a: {a}\n',cutoff)
            before='>ref\nAAAA\n>q\nACDE\n>alias\nCCCC\n>duplicate\nAAAA\n>changed\nDEFG\n>old\nLMNP\n'
            after=before.replace('>changed\nDEFG','>changed\nDEFA')
            def line(pid,term,day,qual='enables',ev='IDA'):
                return '\t'.join(['UniProtKB',pid,pid,qual,term,'PMID:1',ev,'','F','name','','protein','taxon:1',day,'UniProt','',''])+'\n'
            prior=line('q',a,'20240201')+line('old',b,'20240201')
            later=prior+line('q',b,'20250201')+line('alias',b,'20250201')+line('duplicate',b,'20250201')+line('changed',b,'20250201')+line('old',b,'20250201')
            cfg={'cutoff':cutoff,'end':end,'before_fasta':rec('before.fa',before,cutoff),'after_fasta':rec('after.fa',after,end),'before_gaf':rec('before.gaf',prior,cutoff),'after_gaf':rec('after.gaf',later,end),'reference':rec('ref.fa','>ref\nAAAA\n',cutoff),'aliases':rec('aliases.tsv','prior\talias\n',end),'organisms':rec('org.tsv',''.join(f'{k}\ttaxon:1\n' for k in ['ref','q','alias','duplicate','changed','old']),end),'ontology':go,'archive_eligibility_attestation':'fixture'}
            cfg['exclude_fastas']={k:[rec(k+'.fa',f'>{name}\n{seq}\n',cutoff)] for k,name,seq in [('train','ref','AAAA'),('validation','prior','YYYY'),('audit','a','WWWW'),('opened_external','ext','RRRR')]}
            (p/'registry.json').write_text(json.dumps(cfg)); report=TemporalCohort(p/'registry.json',p/'out').build(align=False)
            self.assertEqual(report['proteins'],1); self.assertEqual((p/'out/novel_terms.tsv').read_text(),f'q\t{b}\n'); self.assertFalse(report['native_alignment_completed']); self.assertFalse(report['temporal_training_eligibility_established'])
            self.assertEqual(report['exclusions']['previous_overlap'],3)

    def test_identity_boundaries_and_alias_closure(self):
        self.assertEqual([identity_bin(x) for x in (None,29,30,50,80,95)],['no-hit','lt30','30-50','50-80','80-95','ge95'])
        self.assertEqual(expand_aliases({'a'},[('a','b'),('b','c')]),{'a','b','c'})

    def test_frozen_history_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(__file__).resolve().parents[1]; out=Path(tmp)/'report'; FrozenReport(root,out).build(); report=json.loads((out/'manifest.json').read_text())
            self.assertEqual(len(report['input_hashes']),3); self.assertIn('contemporary_external_diagnostic.tsv',report['outputs'])

    def test_real_oof_proposal_software_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            rows=[{'protein_id':str(i),'group':str(i//2),'sequence':'ACDE','labels':['GO:0000001']} for i in range(12)]
            class DummyData:
                mode='global'; namespaces=np.array([0,0,1]); features=np.ones((12,4),np.float32)
                def __init__(self): self.rows=rows
                def __len__(self): return len(rows)
                def __getitem__(self,i): return {'protein':np.ones(4,np.float32),'scores':np.zeros((3,3),np.float32),'hit_context':np.zeros(3,np.float32),'target':np.array([i%2,1.,0.],np.float32),'observed':np.array([True,False,False]),'index':i}
            cfg={'seed':17,'rank':4,'adapter_rank':2,'batch':2,'epochs':1,'lr':.001,'residue_dim':6,'candidate_chunk':2,'export_top':3,'export_min':0.,'proposal_folds':3}
            trainer=Trainer(DummyData(),np.ones((3,2),np.float32),np.ones(3),100,cfg,'cpu')
            mat=trainer.crossfit_proposals(np.arange(8),np.arange(8,10),np.arange(10,12),Path(d)); self.assertEqual(mat.shape,(12,3))
            lock=json.loads((Path(d)/'proposal_crossfit.json').read_text()); all_held=[]
            for fold in lock['folds']:
                self.assertFalse(set(fold['training_ids'])&set(fold['held_ids'])); self.assertFalse(set(fold['training_ids'])&{'8','9','10','11'}); all_held+=fold['held_ids']
            self.assertEqual(sorted(all_held),list(map(str,range(8))))

if __name__=='__main__': unittest.main()
