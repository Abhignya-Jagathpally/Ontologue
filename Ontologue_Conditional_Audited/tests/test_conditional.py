import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from conditional.model import FunctionalPredictor, observed_bce
from conditional.data import ProteinEvidence, candidates_from_scores, collate
from conditional.biology import BiologicalStore, msa_conservation, structure, distances
from conditional.trainer import Trainer
from ontologue.io import Ontology


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(7)
        self.m=FunctionalPredictor(8,6,np.random.default_rng(7).normal(size=(6,5)),[3,2,0,1,4,0],10,8,3)
        self.x=torch.randn(2,8); self.s=torch.zeros(2,6,3); self.ctx=torch.zeros(2,3)
        self.r=torch.randn(2,5,6); self.mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
        self.bio=torch.zeros(2,5,10); self.ids=torch.tensor([[0,2,4],[1,3,5]]); self.p=torch.zeros(2,3,2); self.pos=torch.zeros(2,3,5,2)

    def test_full_vocab_no_homology(self):
        logits,_=self.m(self.x,self.s,self.ctx)
        self.assertEqual(logits.shape,(2,6)); self.assertTrue((logits.sigmoid()>0).all()); self.assertTrue((logits.sigmoid()<1).all())

    def test_local_replaces_both_directions(self):
        baseline,_=self.m(self.x,self.s,self.ctx)
        with torch.no_grad(): self.m.local[-1].weight.zero_(); self.m.local[-1].bias.fill_(12)
        args=(self.x,self.s,self.ctx,self.r,self.mask,self.bio,self.ids,self.p,self.pos)
        high,att=self.m(*args,return_attention=True); self.assertTrue((high.gather(1,self.ids)>baseline.gather(1,self.ids)).all())
        with torch.no_grad(): self.m.local[-1].bias.fill_(-12)
        low,_=self.m(*args); self.assertTrue((low.gather(1,self.ids)<baseline.gather(1,self.ids)).all())
        outside=torch.ones_like(baseline,dtype=torch.bool).scatter(1,self.ids,False); torch.testing.assert_close(low[outside],baseline[outside]); self.assertTrue((att[0,:,3:]==0).all())

    def test_local_gradient_and_mask(self):
        z,_=self.m(self.x,self.s,self.ctx,self.r,self.mask,self.bio,self.ids,self.p,self.pos)
        y=torch.zeros_like(z); y[:,0]=1; ns=torch.tensor([0,0,1,1,2,2]); a=torch.tensor([[1,0,1],[1,1,1]],dtype=torch.bool)
        loss=observed_bce(z,y,ns,a); opt=torch.optim.SGD(self.m.parameters(),lr=.1); loss.backward(); opt.step(); opt.zero_grad(); z,_=self.m(self.x,self.s,self.ctx,self.r,self.mask,self.bio,self.ids,self.p,self.pos); loss=observed_bce(z,y,ns,a); loss.backward(); self.assertGreater(self.m.low_b.weight.grad.abs().sum().item(),0); self.assertTrue(torch.isfinite(loss))

    def test_candidate_selection_without_labels(self):
        s=np.zeros((6,4)); s[1,3]=1;s[3,2]=1;s[5,1]=1
        ids=candidates_from_scores(s,np.array([0,0,1,1,2,2]),2); self.assertEqual(len(set(ids)),6)

    def test_structure_msa_and_site_firewall(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); pdb=path/'q.pdb'
            pdb.write_text(''.join(f'ATOM  {i+1:5d}  CA  {aa} A{i+1:4d}    {i*3.0:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{90.:6.2f}           C\n' for i,aa in enumerate(['ALA','CYS','ASP'])))
            coords,edges,_=structure(pdb,'ACD','A'); self.assertEqual(len(edges),3); self.assertEqual(float(distances(coords,[0],[2])[0]),6)
            msa=path/'msa.fa'; msa.write_text('>q\nACD\n>r1\nACD\n>r2\nAED\n')
            refs={'r1':{'sequence':'ACD','group':'g1'},'r2':{'sequence':'AED','group':'g2'}}
            c,m=msa_conservation(msa,'q','ACD',refs); self.assertGreater(c[0],c[1]); self.assertTrue(m.all())
            from ontologue.io import digest
            manifest=path/'bio.jsonl'; row={'protein_id':'q','sequence':'ACD','sequence_sha256':hashlib.sha256(b'ACD').hexdigest()}; rec={'protein_id':'q','sequence_sha256':row['sequence_sha256'],'structure':{'path':'q.pdb','chain':'A','kind':'alphafold','source':'fixture','release':'fixture','sha256':digest(pdb)},'msa':{'path':'msa.fa','source':'fixture','release':'fixture','sha256':digest(msa)}}
            manifest.write_text(json.dumps(rec)+'\n'); a,_=BiologicalStore(manifest,refs).encode(row)
            rec['active_site_positions']=[{'position':2,'residue':'C','source':'fixture','release':'fixture','reference':'fixture'}]; manifest.write_text(json.dumps(rec)+'\n'); b,side=BiologicalStore(manifest,refs).encode(row); np.testing.assert_equal(a,b); self.assertEqual(side['active_site_positions'][0]['position'],2)
            with self.assertRaises(ValueError): structure(pdb,'AAA','A')

    def test_train_predict_roundtrip(self):
        # Software fixture only. No scientific metric is reported from it.
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); onto=path/'go.obo'; terms=[f'GO:{i:07}' for i in range(1,7)]
            onto.write_text('\n'.join(f'[Term]\nid: {t}\nname: test\nnamespace: molecular_function\n' for t in terms)); o=Ontology(onto)
            rows=[{'protein_id':f'p{i}','sequence':'ACDE','labels':[terms[i%6]],'group':str(i)} for i in range(9)]; rng=np.random.default_rng(4); x=rng.normal(size=(9,8)).astype(np.float32); priors=[sp.csr_matrix((9,6),dtype=np.float32)]*3; labels=sp.csr_matrix((np.ones(9,np.float32),(np.arange(9),np.arange(9)%6)),shape=(9,6))
            class Encoder:
                def encode(self,sequence): return np.ones((len(sequence),6),np.float32)
            cfg={'residue_dim':6,'rank':8,'adapter_rank':3,'seed':7,'batch':2,'lr':.001,'epochs':2,'local_terms_per_aspect':1,'candidate_chunk':2,'alpha':2,'min_support':2,'min_positions':2,'export_top':6,'export_min':0.,'profile_cache_size':2}
            ds=ProteinEvidence(rows,x,priors,labels,np.array([0,0,1,1,2,2]),{},terms,o,{},Encoder(),BiologicalStore(None,{}),cfg)
            trainer=Trainer(ds,np.ones((6,5),np.float32),np.ones(6),10,cfg,'cpu'); model=trainer.fit('global',np.arange(4),path/'fit',7); ds.proposals,_=trainer.predict(model,np.arange(9),'global',False)
            for mode in ['context','full','shuffle-positions','shuffle-labels','shuffle-text','unconditioned','local-only']:
                model=trainer.fit(mode,np.arange(4),path/'fit',7); p,report=trainer.predict(model,np.arange(4,9),mode); self.assertEqual(p.shape,(5,6)); self.assertTrue(np.isfinite(report['observed_log_loss'])); copy=trainer.new(7); copy.load_state_dict(torch.load(path/'fit'/f'{mode}-7.pt',weights_only=True)); q,_=trainer.predict(copy,np.arange(4,9),mode); np.testing.assert_allclose(p.toarray(),q.toarray())

if __name__=='__main__': unittest.main()
