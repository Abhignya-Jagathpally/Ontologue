import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from ontologue.evidence import msa_conservation,sparse_distances
from ontologue.data import EvidenceJoin
from ontologue.model import FunctionModel,ProteinEncoder
from ontologue.pilot import batches
from ontologue.retrieval import SharpTransfer


class CoreTests(unittest.TestCase):
    def test_msa_mapping(self):
        self.assertEqual(msa_conservation('AC','A-C',['A-C','A-C','A-C']),[1.,1.])
        with self.assertRaises(ValueError): msa_conservation('AC','ABC',['ABC'])
    def test_structure_mapping(self):
        p=sparse_distances('ACD','ACD',[[0,0,0],[4,0,0],[12,0,0]])
        self.assertEqual(p['residue_contact_map'],[[1,2]])
        EvidenceJoin('2023-01-01',True).validate('structure',p,3)
        p['residue_contact_map']=[]
        with self.assertRaises(ValueError): EvidenceJoin('2023-01-01',True).validate('structure',p,3)
    def test_sites(self):
        with self.assertRaises(ValueError): EvidenceJoin('2023-01-01',True).validate('sites',{'active_site_positions':[0],'ligand_binding_residues':[]},4)
    def test_attention_mask(self):
        model=FunctionModel(ProteinEncoder({'kind':'fixture'}),3,{'width':8,'readout':'local'})
        h,m=model.encode(['AC','ACDE'],torch.device('cpu')); s,a=model.score(h,m,torch.arange(3),True)
        self.assertTrue(torch.allclose(a.sum(1),torch.ones(2,3)))
        self.assertEqual(float(a[0,2:].sum().detach()),0.)
        s.sum().backward(); self.assertIsNotNone(model.queries.weight.grad)
    def test_batch_budget(self):
        rows=[{'sequence':'A'*n} for n in (10,20,5,15)]
        for b in batches(rows,40,4): self.assertLessEqual((max(len(r['sequence']) for r in b)+2)*len(b),40)
    def test_vote(self):
        from types import SimpleNamespace
        go=SimpleNamespace(aspect={'a':'MF','b':'BP'})
        r=[{'protein_id':'x','labels':['a']},{'protein_id':'y','labels':['b']}]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'h.tsv';p.write_text('q\tx\t90\t100\nq\ty\t80\t100\n')
            score=SharpTransfer(r,go,['a','b']).vote([{'protein_id':'q'},{'protein_id':'nohit'}],p)
            np.testing.assert_allclose(score,[[1,1],[0,0]])

if __name__=='__main__': unittest.main()
